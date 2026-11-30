# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""``HyperparameterOptimizer``: start a hyperparameter sweep as a Processing job.

``optimize()`` starts the sweep and returns at once; the sweep keeps going after
the caller's process exits. Billing: the Processing job (one small CPU instance,
for as long as the sweep runs, up to 5 days) plus every fine-tune, evaluation and
retry it starts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from importlib import metadata
from typing import Any, Dict, List, Optional, Sequence

from sagemaker.core.experimental import experimental
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter

from sagemaker.train.hyperparameter_optimization import _bootstrap, _config, _manifest
from sagemaker.train.hyperparameter_optimization._config import ConfigInvalid
from sagemaker.train.hyperparameter_optimization._experimental import SINCE
from sagemaker.train.hyperparameter_optimization.configs import SweepArguments, finetune_from_json
from sagemaker.train.hyperparameter_optimization.run import (
    SWEEP_JOB_PREFIX,
    HyperparameterOptimizationRun,
    find_sweep_job,
)

logger = logging.getLogger(__name__)

#: Where the job's code is mounted. ProcessingInput local paths must sit under
#: /opt/ml/processing/.
CONTAINER_CODE_DIR = "/opt/ml/processing/input/code"
SWEEP_LABEL_TAG = "sagemaker:hpo-sweep-label"
#: The key the trial runner tags every trial's jobs with, so one tag finds all of a
#: sweep's jobs.
SWEEP_ID_TAG = "hpo:sweep-id"
#: The SDK appends "-" and a 23-character timestamp to the base job name and cuts a
#: longer base from the end; SageMaker allows 63 characters in all.
MAX_SWEEP_JOB_BASE_NAME = 63 - len("-YYYY-MM-DD-HH-MM-SS-mmm")
#: Staged as loose files: the job's first process runs before the SDK is installed.
BOOTSTRAP_MODULES = ("_bootstrap.py", "_config.py")
#: The searcher the sweep runs; the ask/tell entry point moved in 0.16.
# The job installs this exact wheel, checked against _bootstrap.SYNE_TUNE_WHEEL_SHA256.
SYNE_TUNE_REQUIREMENT = _bootstrap.SYNE_TUNE_REQUIREMENT
#: What the job installs from PyPI when no wheels are given.
PYPI_SDK_DISTRIBUTIONS = ("sagemaker-core", "sagemaker-train")
#: Set by ``sagemaker.core.telemetry.set_attribution``; forwarded to the job.
CREATED_BY_ENV_VAR = "SAGEMAKER_PYSDK_CREATED_BY"
#: Staged list of wheel hashes; its own hash goes in HPO_INSTALL_SHA256.
INSTALL_MANIFEST = "install_sha256.json"
#: CreateProcessingJob's cap on each environment value.
MAX_ENV_VALUE_LENGTH = 256


class SweepAlreadyRunning(RuntimeError):
    """A live sweep job already writes this project's manifests."""


def pypi_sdk_requirements() -> List[str]:
    """The caller's SDK versions, for a job that installs from PyPI.

    Raises:
        ValueError: If an SDK distribution was installed from a path, a URL or an
            editable checkout. PyPI may not have that version, or may have
            different code under the same number.
    """
    requirements = []
    for name in PYPI_SDK_DISTRIBUTIONS:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        # pip writes direct_url.json for path, URL and editable installs (PEP 610).
        if dist.read_text("direct_url.json") is not None:
            raise ValueError(
                f"{name} {dist.version} is installed from a path or URL, not from PyPI, "
                f"so the job cannot install the same build. Pass its wheels with "
                f"optimize(sdk_wheels=[...])."
            )
        requirements.append(f"{name}=={dist.version}")
    return requirements


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_source_dir(config_bytes: bytes, sdk_wheels: Sequence[str]):
    """Copy what the job needs into a fresh temp dir, laid out as the job expects.

    Returns ``(staged_dir, install_manifest_sha256)``. Each staged wheel's SHA-256
    is listed in ``install_sha256.json`` in the staged dir, and the second value
    is that file's own SHA-256. The job checks both before installing anything.
    A digest of the list, not the list itself, goes in the job's environment,
    since each environment value is capped at 256 characters.
    """
    staged = tempfile.mkdtemp(prefix="hpo-sweep-")
    try:
        package_dir = os.path.dirname(os.path.abspath(__file__))
        for name in BOOTSTRAP_MODULES:
            shutil.copy2(os.path.join(package_dir, name), staged)
        # The bytes read once, never the file re-read: what is staged is what was
        # validated and hashed.
        with open(os.path.join(staged, "sweep_config.json"), "wb") as handle:
            handle.write(config_bytes)
        install_sha256 = {}
        if sdk_wheels:
            os.makedirs(os.path.join(staged, "wheels"))
        for wheel in sdk_wheels:
            target = os.path.join(staged, "wheels", os.path.basename(wheel))
            shutil.copy2(wheel, target)
            # Hashed from the staged copy, so the hash is of the bytes uploaded.
            install_sha256[f"wheels/{os.path.basename(wheel)}"] = _sha256_file(target)
        install_manifest = json.dumps(install_sha256, sort_keys=True).encode("utf-8")
        with open(os.path.join(staged, INSTALL_MANIFEST), "wb") as handle:
            handle.write(install_manifest)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return staged, hashlib.sha256(install_manifest).hexdigest()


def check_env_values(env: Dict[str, str]) -> None:
    """Refuse an environment value SageMaker would reject, before anything is uploaded.

    ``CreateProcessingJob`` caps each environment value at 256 characters. Checking
    here names the variable, instead of a rejected request after the code upload.
    """
    for key, value in env.items():
        if len(value) > MAX_ENV_VALUE_LENGTH:
            raise ValueError(
                f"the job environment value {key} is {len(value)} characters, over the "
                f"{MAX_ENV_VALUE_LENGTH}-character limit: {value!r}"
            )


def refuse_if_sweep_running(boto_session, region: str, manifest_prefix: str) -> None:
    """Refuse to launch while another sweep job syncs the same manifests.

    Two live jobs on one prefix overwrite each other's manifest files and start
    the same trial indices. Stopping still makes a final sync, so it counts as live.
    """
    from sagemaker.core.resources import ProcessingJob

    for status in ("InProgress", "Stopping"):
        for job in ProcessingJob.get_all(
            name_contains=SWEEP_JOB_PREFIX,
            status_equals=status,
            session=boto_session,
            region=region,
        ):
            # Each item is already fully described, environment included.
            environment = job.environment if isinstance(job.environment, dict) else {}
            if environment.get("HPO_MANIFEST_S3_PREFIX") == manifest_prefix:
                raise SweepAlreadyRunning(
                    f"Sweep job {job.processing_job_name} is {status} and writes to "
                    f"{manifest_prefix}. Wait for it to finish, or stop it and wait "
                    f"until it reports Stopped, before launching again."
                )


def resolve_remote_sweep_id(boto_session, bucket: str, manifest_key_prefix: str, label: str) -> str:
    """This sweep's id: read back from its S3 pointer, or minted and stored there now.

    The job reads the same pointer when it starts, so the id in the job's name and
    tag is the one its trials carry, and a new sweep's id is in S3 before anything
    is submitted. A pointer that cannot be read, or is empty, stops the launch,
    because minting a second id would start a fresh sweep that pays for every
    trial again.
    """
    from botocore.exceptions import BotoCoreError, ClientError

    s3 = boto_session.client("s3")
    with tempfile.TemporaryDirectory() as local_dir:
        pointer = _manifest.sweep_id_pointer(local_dir)
        key = manifest_key_prefix + os.path.basename(pointer)
        stored = ""
        try:
            s3.download_file(bucket, key, pointer)
        except (BotoCoreError, ClientError) as exc:
            missing = isinstance(exc, ClientError) and (
                exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey")
            )
            if not missing:
                raise RuntimeError(
                    f"cannot read the sweep id at s3://{bucket}/{key} ({exc}). "
                    f"{_config.NOTHING_SUBMITTED}"
                ) from exc
        else:
            with open(pointer, "r", encoding="utf-8") as handle:
                stored = handle.read().strip()
            # resolve_sweep_id treats an empty pointer like a missing one and mints over
            # it, which would abandon the sweep the pointer belonged to.
            if not stored:
                raise RuntimeError(
                    f"the sweep id at s3://{bucket}/{key} is empty, so this launch cannot "
                    f"tell a resume from a new sweep. Write back the id named by the "
                    f"manifest beside it (sweep_<id>.jsonl). {_config.NOTHING_SUBMITTED}"
                )
        sweep_id = _manifest.resolve_sweep_id(local_dir, slug=label)
        if sweep_id != stored:
            s3.upload_file(pointer, bucket, key)
    return sweep_id


def sweep_job_base_name(sweep_id: str) -> str:
    """``hpo-sweep-<sweep_id>``, short enough that the SDK keeps it whole.

    The SDK would cut a longer base from the end, dropping the id's random suffix,
    which is what tells two sweeps with one label apart; so the label is cut
    instead. The "hpo-sweep" prefix stays, since the running-sweep check and
    :meth:`HyperparameterOptimizer.latest_run` search on it.
    """
    name = f"{SWEEP_JOB_PREFIX}-{sweep_id}"
    if len(name) <= MAX_SWEEP_JOB_BASE_NAME:
        return name
    label, _, suffix = sweep_id.rpartition("-")
    room = max(MAX_SWEEP_JOB_BASE_NAME - len(f"{SWEEP_JOB_PREFIX}-") - len(suffix) - 1, 0)
    label = label[:room].rstrip("-")
    return f"{SWEEP_JOB_PREFIX}-{label}-{suffix}" if label else f"{SWEEP_JOB_PREFIX}-{suffix}"


#: The sweep's own Processing job; not set by the caller.
SWEEP_JOB_INSTANCE_TYPE = _config.DEFAULT_INSTANCE_TYPE
SWEEP_JOB_MAX_RUNTIME_IN_SECONDS = _config.DEFAULT_MAX_RUNTIME_IN_SECONDS
#: Stands in for a value only AWS can supply (role, account, MLflow app), so the
#: checks that need no AWS call can run when the optimizer is built.
_PLACEHOLDER_ACCOUNT = "000000000000"
_PLACEHOLDER_ROLE = f"arn:aws:iam::{_PLACEHOLDER_ACCOUNT}:role/placeholder"
_PLACEHOLDER_MLFLOW = f"arn:aws:sagemaker:us-east-1:{_PLACEHOLDER_ACCOUNT}:mlflow-app/placeholder"
#: Job config names as they appear in a problem, and the argument the caller passes,
#: longest first so a shorter name never replaces part of a longer one.
_PUBLIC_NAMES = (
    ("objective.source eval_score", "evaluation"),
    ("objective.eval.", "evaluation."),
    ("objective.eval", "evaluation"),
    ("objective.source", "evaluation"),
    ("finetune.model_package_group_name", "finetune.model_package_group"),
    ("finetune.base_model", "finetune.model"),
    ("project.sagemaker_project_id", "project_id"),
    ("project.mlflow_experiment_name", "mlflow_experiment_name"),
    ("project.mlflow_app_arn", "mlflow_resource_arn"),
    ("project.sweep_label", "base_job_name"),
    ("project.name", "project_name"),
    ("aws.endpoint_url", "the session's SageMaker endpoint"),
    ("aws.account_id", "account_id"),
    ("aws.role_arn", "role"),
    ("aws.region", "the session's region"),
)


def _public_problem(problem: _config.Problem) -> _config.Problem:
    """``problem`` with job config names replaced by the caller's argument names."""
    path, message = problem.path, problem.message
    for internal, public in _PUBLIC_NAMES:
        path = path.replace(internal, public)
        message = message.replace(internal, public)
    return _config.Problem(path, problem.rule, message)


def session_endpoint(sagemaker_session) -> str:
    """The SageMaker endpoint the caller's calls go to, or ``""`` for the default.

    ``AWS_ENDPOINT_URL_SAGEMAKER`` when set, else the session client's endpoint when
    it is not the Region's public one. A trailing ``/`` is dropped: it changes nothing
    for boto3, and the job config refuses it.
    """
    env = os.environ.get("AWS_ENDPOINT_URL_SAGEMAKER", "").strip().rstrip("/")
    if env:
        return env
    meta = getattr(getattr(sagemaker_session, "sagemaker_client", None), "meta", None)
    url = getattr(meta, "endpoint_url", None)
    if not isinstance(url, str) or not url:
        return ""
    url = url.strip().rstrip("/")
    region = getattr(meta, "region_name", None) or ""
    public = (
        f"https://api.sagemaker.{region}.amazonaws.com",
        f"https://sagemaker.{region}.amazonaws.com",
    )
    return "" if url in public else url


@experimental(since=SINCE)
class HyperparameterOptimizer:
    """Search for better fine-tuning hyperparameters with a Bayesian sweep.

    Each trial is one serverless LoRA fine-tune (SFT, DPO, RLVR or RLAIF) plus one
    evaluation of the model package it registers, which scores the trial. A TPE
    searcher proposes each candidate from the results so far, and trials that fall
    behind are stopped early. The sweep runs as a SageMaker Processing job, resumes
    from manifests it syncs to S3, and keeps going after the caller's process exits.

    This differs from :class:`sagemaker.train.tuner.HyperparameterTuner`, which runs
    SageMaker automatic model tuning jobs for a ``ModelTrainer``.

    An SFT sweep scored by an evaluation job::

        from sagemaker.train.hyperparameter_optimization import (
            HyperparameterOptimizationBudgetConfig,
            HyperparameterOptimizationEvalConfig,
            HyperparameterOptimizationSFTConfig,
            HyperparameterOptimizer,
        )

        hpo = HyperparameterOptimizer(
            project_name="support-bot",
            finetune=HyperparameterOptimizationSFTConfig(
                model="huggingface-llm-qwen2-5-7b-instruct",
                training_dataset="s3://amzn-s3-demo-bucket/data/train.jsonl",
                s3_output_path="s3://amzn-s3-demo-bucket/hpo-finetune/",
                accept_eula=True,
            ),
            evaluation=HyperparameterOptimizationEvalConfig(
                evaluation_criteria="<the criteria's Hub ARN>",
                dataset="s3://amzn-s3-demo-bucket/data/eval.jsonl",
                s3_output_path="s3://amzn-s3-demo-bucket/hpo-eval/",
                objective_metric="<metric name>",
                maximize=True,
            ),
            budget=HyperparameterOptimizationBudgetConfig(n_trials=10),
        )
        run = hpo.optimize()

    Other techniques use their own fine-tune config:
    :class:`HyperparameterOptimizationDPOConfig`,
    :class:`HyperparameterOptimizationRLVRConfig` (adds ``custom_reward_function``),
    :class:`HyperparameterOptimizationRLAIFBuiltinConfig` and
    :class:`HyperparameterOptimizationRLAIFCustomPromptConfig` (add
    ``reward_model_id`` and ``reward_prompt``). Each technique tunes its own search
    space: ``learning_rate``, ``lora_rank`` and ``max_epochs``, plus ``adam_beta``
    for DPO and ``kl_loss_coef`` for RLVR and RLAIF.

    The evaluation needs ``accept_eula=True`` on the fine-tune config.

    The same arguments can be saved as JSON and loaded with :meth:`from_config_file`.

    Building the optimizer makes no AWS call. It checks every argument, and lists
    every problem at once in one :class:`ConfigInvalid`. :meth:`validate` adds the
    checks that need AWS.

    Args:
        project_name (str): The S3 prefix the sweep writes under. A second
            :meth:`optimize` with the same name resumes the sweep.
        finetune: The fine-tune config for one technique, for example
            :class:`HyperparameterOptimizationSFTConfig`.
        evaluation (HyperparameterOptimizationEvalConfig): The evaluation job that
            scores each trial.
        budget (Optional[HyperparameterOptimizationBudgetConfig]): How many trials,
            and how many at once. Not set uses its defaults.
        role (Optional[str]): The IAM role the sweep job and its fine-tunes run as.
            Not set uses the caller's role.
        sagemaker_session (Optional[Session]): Gives the region, the SageMaker
            endpoint and the credentials. Not set creates a default session.
        account_id (Optional[str]): The 12-digit account the sweep must run in. Not
            set uses the session's account.
        base_job_name (Optional[str]): The start of the sweep id and job names. Not
            set uses ``project_name``.
        project_id (Optional[str]): A SageMaker project id to tag every job with.
        mlflow_resource_arn (Optional[str]): The MLflow app every fine-tune and
            evaluation logs to. Not set uses the account's default MLflow app, which
            :meth:`optimize` creates if there is none.
        mlflow_experiment_name (Optional[str]): Not set uses ``project_name``.
        tags (Optional[List[Dict[str, str]]]): ``{"Key": ..., "Value": ...}`` tags
            added to every job. The keys the sweep sets itself are refused.

    Raises:
        sagemaker.train.hyperparameter_optimization.ConfigInvalid: If an argument is
            wrong; every problem is listed at once.
    """

    def __init__(
        self,
        *,
        project_name: str,
        finetune: Any,
        evaluation: Any,
        budget: Any = None,
        role: Optional[str] = None,
        sagemaker_session: Any = None,
        account_id: Optional[str] = None,
        base_job_name: Optional[str] = None,
        project_id: Optional[str] = None,
        mlflow_resource_arn: Optional[str] = None,
        mlflow_experiment_name: Optional[str] = None,
        tags: Optional[List[Dict[str, str]]] = None,
    ):
        fields = dict(
            project_name=project_name,
            finetune=finetune,
            evaluation=evaluation,
            budget=budget,
            role=role,
            account_id=account_id,
            base_job_name=base_job_name,
            project_id=project_id,
            mlflow_resource_arn=mlflow_resource_arn,
            mlflow_experiment_name=mlflow_experiment_name,
            tags=tags,
        )
        self._arguments = SweepArguments.build("HyperparameterOptimizer", fields)
        self.sagemaker_session = sagemaker_session
        # Every check that needs no AWS call, now.
        self._check(
            self._arguments.job_config(
                region="placeholder",
                endpoint_url=session_endpoint(sagemaker_session),
                account_id=self._arguments.account_id or _PLACEHOLDER_ACCOUNT,
                role=self._arguments.role or _PLACEHOLDER_ROLE,
                mlflow_resource_arn=self._arguments.mlflow_resource_arn or _PLACEHOLDER_MLFLOW,
            ),
            # The criteria's account is compared only once the real account is known.
            skip_rules=() if self._arguments.account_id else ("criteria_in_other_account",),
        )

    @classmethod
    def from_config_file(
        cls, path: str, sagemaker_session: Any = None
    ) -> "HyperparameterOptimizer":
        """Build an optimizer from a JSON file.

        The file holds the same arguments as the constructor, under the same names,
        with each config block as an object and the fine-tune technique in
        ``finetune.technique``::

            {
                "project_name": "support-bot",
                "finetune": {
                    "technique": "sft",
                    "model": "huggingface-llm-qwen2-5-7b-instruct",
                    "training_dataset": "s3://amzn-s3-demo-bucket/data/train.jsonl",
                    "s3_output_path": "s3://amzn-s3-demo-bucket/hpo-finetune/",
                    "accept_eula": true
                },
                "evaluation": {
                    "evaluation_criteria": "<the criteria's Hub ARN>",
                    "dataset": "s3://amzn-s3-demo-bucket/data/eval.jsonl",
                    "s3_output_path": "s3://amzn-s3-demo-bucket/hpo-eval/",
                    "objective_metric": "exact_match",
                    "maximize": true
                },
                "budget": {"n_trials": 10}
            }

        ``technique`` is one of ``"sft"``, ``"dpo"``, ``"rlvr"``, ``"rlaif_builtin"``
        or ``"rlaif_custom_prompt"``. :attr:`config` returns this shape.

        Args:
            path (str): Path to the JSON file.
            sagemaker_session (Optional[Session]): As in the constructor.

        Returns:
            HyperparameterOptimizer: The optimizer for that file.

        Raises:
            sagemaker.train.hyperparameter_optimization.ConfigError: If the file is
                not readable JSON.
            sagemaker.train.hyperparameter_optimization.ConfigInvalid: If a value is
                wrong; every problem is listed at once.
        """
        data = _config.load(path).data
        if not isinstance(data, dict):
            raise ConfigInvalid(
                [_config.Problem(path, "schema", f"{path}: expected an object, got {data!r}")]
            )
        data = dict(data)
        problems = []
        if "finetune" in data:
            try:
                data["finetune"] = finetune_from_json(data["finetune"])
            except ConfigInvalid as exc:
                # Reported with the rest of the file's problems, not alone.
                problems.extend(exc.problems)
                del data["finetune"]
        try:
            # Named as in the file: "budget.n_trials", not a class name.
            arguments = SweepArguments.build("", data)
        except ConfigInvalid as exc:
            problems.extend(p for p in exc.problems if not (problems and p.path == "finetune"))
        _config.raise_for_errors(problems)
        # A Pydantic model iterates as (field, value) pairs, the blocks kept as objects.
        return cls(sagemaker_session=sagemaker_session, **dict(arguments))

    @property
    def config(self) -> Dict[str, Any]:
        """The arguments as the JSON :meth:`from_config_file` reads; unset ones left out."""
        return self._arguments.to_json()

    def _session(self):
        if self.sagemaker_session is None:
            from sagemaker.core.helper.session_helper import Session

            self.sagemaker_session = Session()
        return self.sagemaker_session

    @staticmethod
    def _check(data: Dict[str, Any], skip_rules: Sequence[str] = ()) -> None:
        problems = [
            _public_problem(problem)
            for problem in _config.validate(data, os.environ.get("AWS_ENDPOINT_URL_SAGEMAKER"))
            if problem.rule not in skip_rules
        ]
        _config.raise_for_errors(problems)

    def _prepare(self, create_mlflow_app: bool):
        """The job config with every value AWS supplies, checked. Submits nothing.

        Returns ``(job_config, session, region)``.
        """
        from sagemaker.train.common_utils.finetune_utils import _resolve_mlflow_resource_arn

        arguments = self._arguments
        session = self._session()
        region = getattr(session, "boto_region_name", None)
        if not region:
            raise ConfigInvalid(
                [
                    _config.Problem(
                        "sagemaker_session",
                        "no_region",
                        "sagemaker_session: has no region; pass a session for the region "
                        "the sweep should run in.",
                    )
                ]
            )
        # Before the trainer is imported: some SDK modules build a boto3 client at
        # import time and need a region in the environment, not only in the session.
        _config.apply_env({"aws": {"region": region, "endpoint_url": session_endpoint(session)}})
        account_id = arguments.account_id or session.account_id()
        role = arguments.role or session.get_caller_identity_arn()
        mlflow_arn = arguments.mlflow_resource_arn or _resolve_mlflow_resource_arn(
            session, None, dry_run=not create_mlflow_app
        )
        if mlflow_arn is None and create_mlflow_app:
            raise ConfigInvalid(
                [
                    _config.Problem(
                        "mlflow_resource_arn",
                        "no_mlflow_app",
                        "mlflow_resource_arn: no MLflow app was found or could be created "
                        "in this account; pass one.",
                    )
                ]
            )
        if mlflow_arn is None:
            logger.info("No MLflow app found; optimize() will create one for the sweep.")
        data = arguments.job_config(
            region=region,
            endpoint_url=session_endpoint(session),
            account_id=account_id,
            role=role,
            # Only a dry run gets here without one; the app is created by optimize().
            mlflow_resource_arn=mlflow_arn or _PLACEHOLDER_MLFLOW,
        )
        self._check(data)
        self._check_trainer(data, session, mlflow_arn)
        self._check_evaluation(data, session, region, mlflow_arn)
        if mlflow_arn is None:
            del data["project"]["mlflow_app_arn"]
        return data, session, region

    @staticmethod
    def _check_trainer(data: Dict[str, Any], session, mlflow_arn: Optional[str]) -> None:
        """Build the trial's trainer once, as the job will, so its own checks run here.

        The trainer looks up the model and its fine-tune options and checks the EULA
        and the reward settings. Nothing is submitted, and no model package group is
        created.
        """
        from sagemaker.train.hyperparameter_optimization._trial_runner import TrialRunner

        resolved = _config.resolved(data)
        try:
            runner = TrialRunner(
                sweep_id="validate",
                technique=resolved["technique"],
                base_model=resolved["base_model"],
                # A name only; the trainer does not look the group up.
                model_package_group=resolved["model_package_group_name"] or "hpo-validate",
                training_dataset=resolved["training_dataset"],
                s3_output_path=resolved["s3_output_path"],
                role=resolved["role_arn"],
                sagemaker_session=session,
                objective_source="ft_loss",
                accept_eula=resolved["accept_eula"],
                custom_reward_function=resolved["custom_reward_function"],
                reward_model_id=resolved["reward_model_id"],
                reward_prompt=resolved["reward_prompt"],
                mlflow_experiment_name=resolved["mlflow_experiment_name"],
                mlflow_app_arn=mlflow_arn,
            )
            runner._build_trainer({})  # pylint: disable=protected-access
        except (ValueError, TypeError) as exc:
            raise ConfigInvalid(
                [
                    _public_problem(
                        _config.Problem(
                            "finetune",
                            "trainer",
                            f"finetune: the {resolved['technique']} trainer refused these "
                            f"settings: {exc}",
                        )
                    )
                ]
            ) from exc

    @staticmethod
    def _check_evaluation(data: Dict[str, Any], session, region, mlflow_arn) -> None:
        """Build trial 1's GenAIEvaluator once, as the job will, so its checks run here.

        Uses a stand-in model package, since no trial has trained yet;
        GenAIEvaluator checks only an ARN's shape. Nothing is submitted.
        """
        from sagemaker.train.hyperparameter_optimization._trial_runner import (
            EvaluationSpec,
            TrialRunner,
        )

        resolved = _config.resolved(data)
        evaluation = EvaluationSpec.from_resolved(resolved, region)
        if evaluation is None:
            return
        try:
            TrialRunner(
                sweep_id="validate",
                technique=resolved["technique"],
                base_model=resolved["base_model"],
                model_package_group=resolved["model_package_group_name"] or "hpo-validate",
                training_dataset=resolved["training_dataset"],
                s3_output_path=resolved["s3_output_path"],
                role=resolved["role_arn"],
                sagemaker_session=session,
                evaluation=evaluation,
                accept_eula=resolved["accept_eula"],
                custom_reward_function=resolved["custom_reward_function"],
                reward_model_id=resolved["reward_model_id"],
                reward_prompt=resolved["reward_prompt"],
                mlflow_app_arn=mlflow_arn or _PLACEHOLDER_MLFLOW,
                tags=resolved["tags"],
            ).validate_evaluation()
        except (ValueError, TypeError) as exc:
            raise ConfigInvalid(
                [
                    _config.Problem(
                        "evaluation",
                        "evaluator",
                        f"evaluation: GenAIEvaluator refused these settings: {exc}",
                    )
                ]
            ) from exc

    def validate(self) -> None:
        """Run every check :meth:`optimize` runs, and submit nothing.

        Builds on the checks the constructor ran, with the values only AWS can give:
        the session's region and endpoint, the account, the default role and the
        MLflow app. It then builds the trial's fine-tune trainer once, as the job will,
        so the trainer's own checks run here: the model is looked up, and the EULA and
        reward settings are checked. It also builds trial 1's ``GenAIEvaluator`` with
        a stand-in model package, so the evaluation's own checks run here too. Nothing
        is written or created; if the account has
        no MLflow app yet, :meth:`optimize` creates one.

        Like :meth:`optimize`, this sets ``AWS_REGION``, ``AWS_DEFAULT_REGION`` and
        the SageMaker endpoint variables to match the session, for the rest of the
        process, because some SDK modules the trainer imports need them.

        Raises:
            sagemaker.train.hyperparameter_optimization.ConfigInvalid: On any
                problem; every problem from one stage is listed at once.
        """
        self._prepare(create_mlflow_app=False)

    @_telemetry_emitter(Feature.HYPERPARAMETER_OPTIMIZATION, "HyperparameterOptimizer.optimize")
    def optimize(self, sdk_wheels: Optional[Sequence[str]] = None) -> HyperparameterOptimizationRun:
        """Check everything, start the sweep's Processing job and return at once.

        Runs every :meth:`validate` check first, so a bad setting fails before any S3
        write or charge. Starting again after the job stopped or failed resumes the
        same sweep from its manifests. Raising ``n_trials`` and starting again extends
        it.

        The job's image has no SageMaker SDK, so the job installs it first, with
        ``syne-tune==0.16.0`` from its PyPI wheel, checked against a pinned SHA-256.
        pip resolves the other dependencies within the SDK's
        own version ranges, as ``pip install sagemaker`` would:

        * With ``sdk_wheels``, the job installs those wheel files. Use this for an
          SDK build that is not on PyPI; pass every SageMaker wheel of that build.
        * Without, it installs this environment's ``sagemaker-core`` and
          ``sagemaker-train`` versions from PyPI.

        The job checks the SHA-256 of the staged config and of every staged wheel
        before it installs anything. The staged job code itself
        (``_bootstrap.py``, ``_config.py``) is not hash-checked.

        This call sets ``AWS_REGION`` and ``AWS_DEFAULT_REGION`` to the session's
        region, and sets or removes ``AWS_ENDPOINT_URL_SAGEMAKER`` (and sets
        ``AWS_STS_REGIONAL_ENDPOINTS`` with an endpoint) to match the session. These
        stay set for the rest of the process.

        Args:
            sdk_wheels (Optional[Sequence[str]]): Paths of SageMaker SDK wheel
                files for the job to install.

        Returns:
            HyperparameterOptimizationRun: The run, for status, results and stop.

        Raises:
            sagemaker.train.hyperparameter_optimization.ConfigInvalid: If a check
                fails; nothing is submitted.
            SweepAlreadyRunning: If a live sweep job already writes this project's
                manifests.
            ValueError: If a path in ``sdk_wheels`` is not a ``.whl`` file; if a job
                environment value is over 256 characters; or, without
                ``sdk_wheels``, if the SDK was installed from a path or URL.
        """
        from sagemaker.core import image_uris
        from sagemaker.core.processing import Processor
        from sagemaker.core.s3 import S3Uploader
        from sagemaker.core.shapes import ProcessingInput, ProcessingS3Input

        wheels = list(sdk_wheels or ())
        for wheel in wheels:
            if not (wheel.endswith(".whl") and os.path.isfile(wheel)):
                raise ValueError(f"sdk_wheels must be .whl files, got: {wheel!r}")
        # Before any S3 write, so a path or URL install fails with nothing changed.
        requirements = ([] if wheels else pypi_sdk_requirements()) + [SYNE_TUNE_REQUIREMENT]
        data, session, region = self._prepare(create_mlflow_app=True)
        # Every client built from here on uses the session's region and endpoint.
        _config.apply_env(data)
        raw = json.dumps(data, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        config_sha256 = hashlib.sha256(raw).hexdigest()
        resolved = _config.resolved(data)
        boto_session = session.boto_session
        bucket, manifest_key_prefix, manifest_prefix = self._manifest_prefix(session)
        refuse_if_sweep_running(boto_session, region, manifest_prefix)
        # Only once no live job owns the prefix, since a new sweep's id is written there.
        sweep_id = resolve_remote_sweep_id(
            boto_session, bucket, manifest_key_prefix, resolved["sweep_label"]
        )
        staged, install_manifest_sha256 = stage_source_dir(raw, wheels)
        try:
            code_prefix = (
                f"s3://{bucket}/{resolved['project_name']}/tuning/hpo-jobs/"
                f"{os.path.basename(staged)}/code"
            )
            env = {
                "HPO_MANIFEST_S3_PREFIX": manifest_prefix,
                "HPO_CONFIG_PATH": f"{CONTAINER_CODE_DIR}/sweep_config.json",
                # The job checks the staged config against this hash before installing
                # anything; status reads the staged copy back to show the current target.
                "HPO_CONFIG_SHA256": config_sha256,
                "HPO_CONFIG_S3_URI": f"{code_prefix}/sweep_config.json",
                # SHA-256 of the staged install_sha256.json, which lists each wheel's.
                "HPO_INSTALL_SHA256": install_manifest_sha256,
                "HPO_INSTALL_REQUIREMENTS": json.dumps(requirements),
            }
            if os.environ.get(CREATED_BY_ENV_VAR):
                env[CREATED_BY_ENV_VAR] = os.environ[CREATED_BY_ENV_VAR]
            check_env_values(env)
            code_uri = S3Uploader.upload(staged, code_prefix, sagemaker_session=session)
        finally:
            shutil.rmtree(staged, ignore_errors=True)

        tags = [
            {"Key": SWEEP_ID_TAG, "Value": sweep_id},
            {"Key": SWEEP_LABEL_TAG, "Value": resolved["sweep_label"]},
        ]
        if resolved["sagemaker_project_id"] is not None:
            tags.append({"Key": "sagemaker:project-id", "Value": resolved["sagemaker_project_id"]})
        tags.extend(resolved["tags"])  # already in the AWS API shape

        processor = Processor(
            role=resolved["role_arn"],
            # Small image with Python and pip. 1.4-2 is published under the training
            # scope only.
            image_uri=image_uris.retrieve(
                framework="sklearn",
                region=region,
                version="1.4-2",
                py_version="py3",
                image_scope="training",
                instance_type=SWEEP_JOB_INSTANCE_TYPE,
            ),
            instance_count=1,
            instance_type=SWEEP_JOB_INSTANCE_TYPE,
            # Python as the main process receives the stop signal directly, so the
            # sweep can stop its in-flight fine-tunes and evaluations.
            entrypoint=["python3", f"{CONTAINER_CODE_DIR}/_bootstrap.py"],
            max_runtime_in_seconds=SWEEP_JOB_MAX_RUNTIME_IN_SECONDS,
            base_job_name=sweep_job_base_name(sweep_id),
            sagemaker_session=session,
            env=env,
            tags=tags,
        )
        processor.run(
            inputs=[
                ProcessingInput(
                    input_name="code",
                    s3_input=ProcessingS3Input(
                        s3_uri=code_uri,
                        local_path=CONTAINER_CODE_DIR,
                        s3_data_type="S3Prefix",
                        s3_input_mode="File",
                    ),
                )
            ],
            wait=False,
            logs=False,
        )
        job_name = processor.latest_job.processing_job_name
        logger.info("Started sweep job %s in %s for sweep %s.", job_name, region, sweep_id)
        logger.info("Manifests sync to %s; config sha256=%s", manifest_prefix, config_sha256)
        logger.info(
            "You are billed for this job plus every fine-tune, evaluation and retry it starts."
        )
        return HyperparameterOptimizationRun(
            job_name=job_name,
            region=region,
            config_sha256=config_sha256,
            job_arn=processor.latest_job.processing_job_arn,
        )

    def _manifest_prefix(self, session):
        bucket = session.default_bucket()
        # Mirrors <PROJECT_DIR>/manifests/tuning/hpo/ in the job. Job code goes in
        # hpo-jobs/ beside it; the trailing "/" keeps a prefix match from catching it.
        key_prefix = f"{self._arguments.project_name}/tuning/hpo/"
        return bucket, key_prefix, f"s3://{bucket}/{key_prefix}"

    @_telemetry_emitter(Feature.HYPERPARAMETER_OPTIMIZATION, "HyperparameterOptimizer.latest_run")
    def latest_run(self) -> Optional[HyperparameterOptimizationRun]:
        """Return this project's newest sweep job, or None if it has none.

        Looks through the newest sweep jobs in the session's account and Region for
        the one that writes this ``project_name``'s manifest prefix.

        Like :meth:`optimize`, this sets ``AWS_REGION``, ``AWS_DEFAULT_REGION`` and
        the SageMaker endpoint variables to match the session, for the rest of the
        process.

        Returns:
            Optional[HyperparameterOptimizationRun]: The run, or None.
        """
        session = self._session()
        region = session.boto_region_name
        _config.apply_env({"aws": {"region": region, "endpoint_url": session_endpoint(session)}})
        _, _, manifest_prefix = self._manifest_prefix(session)
        job = find_sweep_job(session.boto_session, region, manifest_prefix)
        if job is None:
            return None
        return HyperparameterOptimizationRun(
            job_name=job.processing_job_name,
            region=region,
            job_arn=job.processing_job_arn,
        )
