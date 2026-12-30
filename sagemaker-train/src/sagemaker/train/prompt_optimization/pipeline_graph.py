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
"""Pure builders for the prompt-optimization pipeline graph (design sections 3, 5.8, 5.9, 6).

Every per-run value the definition needs is either a pipeline Parameter
(``RunId``, ``ConfigUri``, ``TargetModel``), an expression on an upstream step
(``Get`` on step properties, ``JsonGet`` on a ``PropertyFile``), or a literal that
lives in exactly one place in this module so a later system pipeline can turn it
into a Parameter (design section 11).

This module imports ``sagemaker.mlops`` and ``sagemaker.core.workflow``; only the
pipeline orchestrator imports it, lazily, so the package stays import-light.
"""

from __future__ import absolute_import

import hashlib
import io
import logging
import os
import tarfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sagemaker.core.helper.pipeline_variable import PipelineVariable
from sagemaker.core.workflow.execution_variables import ExecutionVariables
from sagemaker.core.workflow.functions import Join, JsonGet
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.properties import PropertyFile
from sagemaker.mlops.workflow.retry import (
    SageMakerJobExceptionTypeEnum,
    SageMakerJobStepRetryPolicy,
    StepExceptionTypeEnum,
    StepRetryPolicy,
)

from .pipeline_layout import (  # noqa: F401 -- re-exported
    BOOTSTRAP_NAME,
    CODE_LOCAL_PATH,
    CONFIG_LOCAL_PATH,
    DELETE,
    CONTAINER_OPTIMIZE_CAP_S,
    EVAL_INITIAL,
    EVAL_OPTIMIZED,
    FINALIZE,
    OPTIMIZE,
    PREP,
    Part,
    S3Layout,
    SHORT_STEP_CAP_S,
    SOURCE_NAME,
    STATE_FILES,
    STATE_LOCAL_PATH,
    STATE_OUTPUT,
    STEP_CAPS_S,
    STEP_GROUPS,
    model_step_name,
    EVAL_STEPS,
    canonical_step_name,
    TARGET_CONFIG,
    TARGET_ENDPOINT,
    TARGET_MODEL,
    s3_join,
)

_logger = logging.getLogger(__name__)


# =========================================================================== #
# 2.1 Retry policies and caps
# =========================================================================== #
def retry_policies() -> Tuple[StepRetryPolicy, SageMakerJobStepRetryPolicy]:
    """The step-level and job-level retry policies (design 3.2, Req 11.4-11.5).

    Capacity, throttling, service-fault and resource-limit errors are retried at most
    3 times with exponential backoff; any other failure is not retried. This is the
    same exception set ``feature_scheduler.py`` uses.
    """
    step = StepRetryPolicy(
        exception_types=[StepExceptionTypeEnum.SERVICE_FAULT, StepExceptionTypeEnum.THROTTLING],
        interval_seconds=30,
        backoff_rate=2.0,
        max_attempts=3,
    )
    job = SageMakerJobStepRetryPolicy(
        exception_types=[
            SageMakerJobExceptionTypeEnum.CAPACITY_ERROR,
            SageMakerJobExceptionTypeEnum.INTERNAL_ERROR,
            SageMakerJobExceptionTypeEnum.RESOURCE_LIMIT,
        ],
        interval_seconds=60,
        backoff_rate=2.0,
        max_attempts=3,
    )
    return step, job


def processing_retry() -> List[Any]:
    """The step policy alone, for our ProcessingSteps.

    No job-level policy: a failed step is left for the caller's ``retry()``. The
    step policy only retries the create call (throttling / service faults).
    """
    return step_only_retry()


def step_only_retry() -> List[Any]:
    """The step policy alone (ModelStep rejects SageMakerJobStepRetryPolicy)."""
    return [retry_policies()[0]]


def step_cap(step_name: str) -> int:
    """Runtime cap in seconds for one of our ProcessingSteps."""
    return STEP_CAPS_S[step_name]


# =========================================================================== #
# 2.2 PropertyFile / JsonGet helpers
# =========================================================================== #
def property_file(step: str, name: Optional[str] = None) -> PropertyFile:
    """The ``PropertyFile`` a step's ``state`` output declares (``prep.json`` etc.)."""
    return PropertyFile(
        name="%s-state" % step,
        output_name=STATE_OUTPUT,
        path=name or STATE_FILES[step],
    )


def state_value(step: str, pf: PropertyFile, path: str) -> JsonGet:
    """``JsonGet`` of one field of a step's state file."""
    return JsonGet(step_name=step, property_file=pf, json_path=path)


# =========================================================================== #
# 2.3 Parameters and the S3 layout
# =========================================================================== #
RUN_ID = "RunId"
CONFIG_URI = "ConfigUri"
TARGET_MODEL_PARAM = "TargetModel"


def pipeline_parameters() -> Dict[str, ParameterString]:
    """``RunId``, ``ConfigUri`` and ``TargetModel`` (design 3.4). No ``ManifestUri``."""
    return {
        RUN_ID: ParameterString(name=RUN_ID, default_value="run"),
        CONFIG_URI: ParameterString(name=CONFIG_URI, default_value=""),
        TARGET_MODEL_PARAM: ParameterString(name=TARGET_MODEL_PARAM, default_value=""),
    }


# =========================================================================== #
# 2.4 Content-addressed code staging
# =========================================================================== #
# Staged next to the tarball and run as the step entrypoint. It installs the pinned
# boto3, unpacks the code, sets up a synthetic parent package (the package uses
# relative imports) and hands every remaining argument to ``job_runner.cli``.
BOOTSTRAP = (
    "import subprocess, sys, tarfile, types\n"
    "root = '%s'\n"
    "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U',\n"
    "                       'boto3==1.43.65', 'botocore==1.43.65'])\n"
    "with tarfile.open(root + '/%s') as tar:\n"
    "    tar.extractall(root)\n"
    "sys.path.insert(0, root)\n"
    "pkg = types.ModuleType('smtrain')\n"
    "pkg.__path__ = [root]\n"
    "sys.modules['smtrain'] = pkg\n"
    "from smtrain.prompt_optimization import job_runner\n"
    "raise SystemExit(job_runner.cli(sys.argv[1:]))\n"
) % (CODE_LOCAL_PATH, SOURCE_NAME)


def package_tarball(package_dir: Optional[str] = None) -> bytes:
    """A byte-stable gzip tarball of the package: same code -> same bytes -> same hash.

    Files are added in sorted order with zeroed times and owners, and caches are
    skipped, so the hash names the code and nothing else.
    """
    import gzip

    package_dir = package_dir or os.path.dirname(os.path.abspath(__file__))
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for dirpath, dirnames, filenames in os.walk(package_dir):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for filename in sorted(filenames):
                if filename.endswith((".pyc", ".pyo")):
                    continue
                path = os.path.join(dirpath, filename)
                arcname = os.path.join(
                    "prompt_optimization", os.path.relpath(path, package_dir)
                ).replace(os.sep, "/")
                info = tar.gettarinfo(path, arcname=arcname)
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with open(path, "rb") as handle:
                    tar.addfile(info, handle)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(raw.getvalue())
    return out.getvalue()


def code_sha256(tarball: bytes, bootstrap: str = BOOTSTRAP) -> str:
    """The content address of a code version (tarball + bootstrap)."""
    digest = hashlib.sha256()
    digest.update(tarball)
    digest.update(bootstrap.encode())
    return digest.hexdigest()


def stage_code_once(layout: S3Layout, s3_client, package_dir: Optional[str] = None) -> str:
    """Upload the step code under its content hash unless that version is already there.

    Returns the code prefix URI. The definition holds this literal URI, so a retried
    execution runs the code its pipeline version names (Req 7.3).
    """
    tarball = package_tarball(package_dir)
    sha = code_sha256(tarball)
    uri = layout.code_uri(sha)
    key_prefix = layout.key(uri)
    source_key = "%s/%s" % (key_prefix, SOURCE_NAME)
    bootstrap_key = "%s/%s" % (key_prefix, BOOTSTRAP_NAME)
    try:
        s3_client.head_object(Bucket=layout.bucket, Key=source_key)
        s3_client.head_object(Bucket=layout.bucket, Key=bootstrap_key)
        _logger.info("pipeline: step code %s already staged", sha[:12])
        return uri
    except Exception:  # noqa: BLE001 -- missing (or unreadable): upload it
        pass
    s3_client.put_object(Bucket=layout.bucket, Key=source_key, Body=tarball)
    s3_client.put_object(Bucket=layout.bucket, Key=bootstrap_key, Body=BOOTSTRAP.encode())
    _logger.info("pipeline: staged step code %s", sha[:12])
    return uri


def stage_config(layout: S3Layout, s3_client, run_id: str, config_json: str) -> str:
    """Upload the run's ``config.json``; return its prefix (the ``ConfigUri`` value)."""
    uri = layout.config_uri(run_id)
    s3_client.put_object(
        Bucket=layout.bucket, Key="%s/config.json" % layout.key(uri), Body=config_json.encode()
    )
    return uri


# =========================================================================== #
# 2.13 Endpoint steps (design 5.9)
# =========================================================================== #
def endpoint_name_expr(run_id: Part, literal_run_id: Optional[str] = None):
    """``po-<RunId>``: the endpoint and endpoint-config name the steps request.

    A run id that already reads ``po-...`` (the contract's ``po-<yyyymmdd>-<8 hex>``)
    is the name as is, so ``literal_run_id`` (the run this definition is built for)
    picks whether the ``RunId`` expression gets the prefix.
    """
    from .target_deploy import DEPLOY_PREFIX, deploy_name

    if isinstance(run_id, PipelineVariable):
        if str(literal_run_id or "").lower().startswith(DEPLOY_PREFIX):
            return Join(on="", values=[run_id])
        return Join(on="", values=[DEPLOY_PREFIX, run_id])
    return deploy_name(run_id)


def endpoint_steps(ctx, pipeline_session, run_id: Part):
    """``target-model``, ``target-config`` and ``target-endpoint`` for a JumpStart target.

    There is also one ``target-model-<n>`` per distinct backup container.

    Returns ``(model_steps, config_step, endpoint_step)``. The config names its
    models by ``ModelStep`` property and the endpoint names its config by
    ``EndpointConfigStep`` property, so the order comes from the references and the
    names hold whether or not the service suffixes them (F16). The endpoint step
    uses the service's own wait for InService (Req 11.3); it is not retryable.
    """
    from sagemaker.mlops.workflow.endpoint_step import EndpointConfigStep, EndpointStep
    from sagemaker.mlops.workflow.model_step import ModelStep

    from .target_deploy import (
        deploy_config_step_args,
        deploy_endpoint_step_args,
        deploy_model_step_args,
    )

    name = endpoint_name_expr(run_id, getattr(ctx, "run_id", None))
    model_steps = []
    refs = {}
    for index, (spec_name, args) in enumerate(deploy_model_step_args(ctx, pipeline_session)):
        step_name = model_step_name(index)
        step = ModelStep(name=step_name, step_args=args, retry_policies=step_only_retry())
        model_steps.append(step)
        refs[spec_name] = step.properties.ModelName
    config_step = EndpointConfigStep(
        name=TARGET_CONFIG,
        step_args=deploy_config_step_args(ctx, pipeline_session, name, refs),
        retry_policies=step_only_retry(),
    )
    endpoint_step = EndpointStep(
        name=TARGET_ENDPOINT,
        step_args=deploy_endpoint_step_args(
            ctx, pipeline_session, name, config_step.properties.EndpointConfigName
        ),
    )
    return model_steps, config_step, endpoint_step


# =========================================================================== #
# 2.16-2.17 Our ProcessingSteps, the eval JobSteps, and the whole graph
# =========================================================================== #
class StepEnv:
    """What every one of our ProcessingSteps shares: session, image, role, plane."""

    def __init__(
        self,
        session,
        image_uri: str,
        role: Optional[str],
        instance_type: str,
        environment: Dict[str, str],
        tags: List[Dict[str, str]],
        code_uri: str,
        layout: S3Layout,
        params: Dict[str, ParameterString],
    ):
        self.session = session
        self.image_uri = image_uri
        self.role = role
        self.instance_type = instance_type
        self.environment = environment
        self.tags = tags
        self.code_uri = code_uri
        self.layout = layout
        self.params = params


def processing_step(
    name: str,
    env: StepEnv,
    args: Sequence[Part] = (),
    depends_on=None,
    max_runtime_s: Optional[int] = None,
):
    """One of our ``ProcessingStep``s: runs ``job_runner`` group ``name`` (design 5.6).

    Mounts the content-addressed code (a literal URI) and the run's config
    (``ConfigUri``), passes ``--in-*`` flags as container arguments, writes the
    group's state file to the ``state`` output (declared as a ``PropertyFile``),
    and carries its own 30-minute cap and the step retry policy.
    """
    from sagemaker.core.processing import Processor
    from sagemaker.core.shapes import (
        ProcessingInput,
        ProcessingOutput,
        ProcessingS3Input,
        ProcessingS3Output,
    )
    from sagemaker.mlops.workflow.steps import ProcessingStep

    run_id = env.params[RUN_ID]
    inputs = [
        ProcessingInput(
            input_name="code",
            s3_input=ProcessingS3Input(
                s3_uri=env.code_uri,
                s3_data_type="S3Prefix",
                local_path=CODE_LOCAL_PATH,
                s3_input_mode="File",
            ),
        ),
        ProcessingInput(
            input_name="config",
            s3_input=ProcessingS3Input(
                s3_uri=env.params[CONFIG_URI],
                s3_data_type="S3Prefix",
                local_path=CONFIG_LOCAL_PATH,
                s3_input_mode="File",
            ),
        ),
    ]
    property_files = []
    outputs = []
    if name in STATE_FILES:
        outputs.append(
            ProcessingOutput(
                output_name=STATE_OUTPUT,
                s3_output=ProcessingS3Output(
                    s3_uri=env.layout.state_prefix(run_id, name),
                    local_path=STATE_LOCAL_PATH,
                    s3_upload_mode="EndOfJob",
                ),
            )
        )
        property_files.append(property_file(name))
    processor = Processor(
        role=env.role,
        image_uri=env.image_uri,
        instance_count=1,
        instance_type=env.instance_type,
        entrypoint=["python3", "%s/%s" % (CODE_LOCAL_PATH, BOOTSTRAP_NAME)],
        # The pipeline keeps job names as prefixes (use_custom_job_prefix), so each
        # step job reads ``apo-<step>-...`` instead of ``pipelines-<id>-<step>-...``.
        base_job_name="apo-%s" % STEP_GROUPS.get(name, name),
        max_runtime_in_seconds=max_runtime_s or step_cap(name),
        sagemaker_session=env.session,
        env=dict(env.environment),
        tags=list(env.tags),
    )
    group = STEP_GROUPS.get(name, name)
    arguments = ["--config", "%s/config.json" % CONFIG_LOCAL_PATH, "--phases", group] + list(args)
    return ProcessingStep(
        name=name,
        step_args=processor.run(inputs=inputs, outputs=outputs or None, arguments=arguments),
        property_files=property_files,
        depends_on=depends_on,
        retry_policies=processing_retry(),
    )


def eval_candidate(ctx, endpoint_step=None) -> Dict[str, Any]:
    """The eval candidate.

    It is the endpoint the run deployed (from its step), the caller's existing endpoint (with its
    inference component when it has one), or a Bedrock model id (Req 4.9).
    """
    if endpoint_step is not None:
        return {
            "inference_provider": "SAGEMAKER",
            "endpoint_arn": endpoint_step.properties.EndpointArn,
        }
    if ctx.endpoint_name:
        arn = "arn:aws:sagemaker:%s:%s:endpoint/%s" % (
            ctx.region or "us-west-2",
            ctx.account,
            ctx.endpoint_name,
        )
        candidate = {"inference_provider": "SAGEMAKER", "endpoint_arn": arn}
        # An IC endpoint needs the component on every invoke (B2). optimize() names
        # it: the caller's, or the endpoint's only one (what the pre-flight picks).
        component = getattr(ctx, "inference_component", None)
        if component:
            candidate["inference_component_name"] = component
        return candidate
    if str(ctx.model).startswith("arn:aws:sagemaker"):
        raise ValueError(
            "[PySDK Error] gen-2 eval needs a resolved endpoint for a SageMaker-ARN model; "
            "pass endpoint=... (or a JumpStart hub model ARN to deploy one)."
        )
    return {"model": ctx.model}


def eval_tags(
    ctx, prompt_template_arn: Part, prompt: Optional[str] = None
) -> List[Dict[str, Part]]:
    """Provenance tags of one eval job (Req 10.2-10.4); run-time values are expressions.

    ``prompt`` (``initial`` / ``optimized``) labels the row's base model, so the
    run's two rows on the leaderboard differ (see :func:`tags.base_model_label`).
    """
    tags: List[Dict[str, Part]] = []
    for key, value in (
        ("sagemaker:project-id", ctx.project_id),
        ("sagemaker:leaderboard-arn", ctx.leaderboard_arn),
        ("sagemaker:prompt-template-arn", prompt_template_arn),
    ):
        if value is not None and value != "":
            tags.append({"Key": key, "Value": value})
    from .tags import BASE_MODEL_ID_KEY, caller_tags, leaderboard_label_tags

    # The caller's base model comes back suffixed in the labels; send it once.
    own = [t for t in caller_tags(ctx) if t["Key"] != BASE_MODEL_ID_KEY]
    return tags + leaderboard_label_tags(ctx, prompt) + own


_EVAL_JOB_BASE_MAX = 63 - len("-0123456789ab-0123456789")


def eval_prompt_key(step_name: str) -> Optional[str]:
    """``initial`` / ``optimized`` for an eval step's name, else ``None``."""
    keys = {step: key for key, step in EVAL_STEPS.items()}
    return keys.get(canonical_step_name(step_name))


def eval_job_base_name(run_id: Optional[str], step_name: str) -> str:
    """``apo-eval-<run_id>-<initial|optimized>``: the readable name the leaderboard shows for the row.

    The service appends "-<execution id>-<10 random>" (24 characters, seen live on beta), so the
    base is cut to 39 to stay inside the 63-character JobName limit.
    """
    import re

    key = eval_prompt_key(step_name) or step_name
    raw = "apo-eval-%s-%s" % (run_id or "run", key)
    name = re.sub(r"[^A-Za-z0-9-]", "-", raw)
    name = re.sub(r"-+", "-", name).strip("-")
    if len(name) > _EVAL_JOB_BASE_MAX:
        # Keep the key: it tells the two rows apart.
        name = name[: _EVAL_JOB_BASE_MAX - len(key) - 1].rstrip("-") + "-" + key
    return name


def eval_step(
    name: str,
    ctx,
    session,
    dataset: Part,
    output_path: Part,
    prompt_template_arn: Part,
    candidate: Dict[str, Any],
    depends_on,
    plane_url: Optional[str] = None,
):
    """``eval-initial`` / ``eval-optimized``: a ``JobStep`` around one GenAIEvaluation ``CreateJob``.

    It carries the three provenance tags (Req 1.6). No container polls it; the service stops it when
    the execution is stopped (Req 5.1).
    """
    from sagemaker.core.telemetry.telemetry_logging import _suppress_telemetry
    from sagemaker.mlops.workflow.steps import JobStep

    from sagemaker.train.evaluate.genai_evaluator import GenAIEvaluator

    from .context import eval_inference_params

    if not ctx.evaluation_criteria:
        raise ValueError("[PySDK Error] the eval steps need evaluation_criteria (a criteria ARN)")
    if not ctx.eval_role_arn:
        raise ValueError("[PySDK Error] the eval steps need eval_role_arn (the eval job role)")
    count = ctx.eval_sample_record_count
    if count is not None and not 1 <= count <= 50:
        raise ValueError(
            "[PySDK Error] 'eval_sample_record_count' must be 1-50 or None; got %r." % (count,)
        )
    evaluator = GenAIEvaluator(
        # The leaderboard shows the eval job's name as the row name.
        job_name=eval_job_base_name(ctx.run_id, name),
        evaluation_criteria=ctx.evaluation_criteria,
        dataset=dataset,
        s3_output_path=output_path,
        mlflow_resource_arn=ctx.mlflow_resource_arn,
        judge_model=ctx.eval_judge_model,
        # The held-out rows the eval scores at most.
        sampling_config={"MaxRecords": count} if count is not None else None,
        # D1: only the caller's max_tokens / temperature; unset => model default.
        inference_params=eval_inference_params(ctx) or None,
        role=ctx.eval_role_arn,
        region=ctx.region or "us-west-2",
        endpoint_url=plane_url,
        # Today's eval sends no AcceptEula decision of its own for these targets.
        accept_eula=True,
        sagemaker_session=session,
        tags=eval_tags(ctx, prompt_template_arn, eval_prompt_key(name)),
        **candidate,
    )
    # Rendering the request is not a real evaluation: optimize() sends the event.
    with _suppress_telemetry():
        step_args = evaluator.evaluate()
    return JobStep(
        name=name,
        step_args=step_args,
        depends_on=depends_on,
        retry_policies=None,  # C1b: beta rejects RetryPolicies on Job steps
    )


def mock_optimize_step(env: StepEnv, prep):
    """The mock ``optimize`` step: ``EchoAPOBackend`` in a ProcessingStep (Req 2)."""
    prep_pf = property_file(PREP)
    return processing_step(
        OPTIMIZE,
        env,
        args=["--in-apo-input-s3", state_value(PREP, prep_pf, "apo_input_s3")],
        depends_on=[prep],
    )


def container_optimize_step(env: StepEnv, prep):
    """``optimize_step="container"``: real Bedrock APO run from inside a ProcessingStep.

    Same graph position and outputs as the mock (``optimize.json``), so ``finalize``
    and the evals are unchanged. The container submits the job, waits for it and
    stops it on SIGTERM. The step's cap is ``CONTAINER_OPTIMIZE_CAP_S`` (6 h), not
    the 30-minute cap of the short steps.
    """
    prep_pf = property_file(PREP)
    return processing_step(
        OPTIMIZE,
        env,
        args=[
            "--in-apo-input-s3",
            state_value(PREP, prep_pf, "apo_input_s3"),
            "--in-target-identifier",
            state_value(PREP, prep_pf, "target_identifier"),
            "--in-apo-mode",
            "container",
        ],
        depends_on=[prep],
        max_runtime_s=CONTAINER_OPTIMIZE_CAP_S,
    )


def optimize_outputs(optimize) -> Tuple[Part, Part]:
    """``(apo_job_arn, apo_output_s3)`` for later steps.

    They come from the ``optimize`` step's ``optimize.json`` (written the same way by the container
    and the mock step).
    """
    pf = property_file(OPTIMIZE)
    return state_value(OPTIMIZE, pf, "apo_job_arn"), state_value(OPTIMIZE, pf, "apo_output_s3")


def target_cleanup_args(model_steps, config_step, endpoint_step) -> List[Part]:
    """``--in-endpoint-name`` / ``--in-endpoint-config-name`` / ``--in-model-name``.

    They come from the deploy steps' properties: what ``Release`` deletes. No other step gets them:
    a failed step deletes nothing, so ``retry()`` reuses the endpoint (D7).
    """
    args: List[Part] = [
        "--in-endpoint-name",
        endpoint_step.properties.EndpointName,
        "--in-endpoint-config-name",
        config_step.properties.EndpointConfigName,
    ]
    for model_step in model_steps:
        args += ["--in-model-name", model_step.properties.ModelName]
    return args


# State fields a step may write as "" (never pass them as container arguments
# unless the graph knows they are set: an empty JsonGet becomes a null argument).
MAYBE_EMPTY_STATE = {
    (PREP, "initial_dataset_s3"),  # "" without an initial eval
    (PREP, "grader_lambda_arn"),  # "" unless the run made its own grader Lambda
    (FINALIZE, "initial_dataset_s3"),
    (FINALIZE, "optimized_dataset_s3"),  # "" without an optimized eval
}


def run_owns_grader_lambda(ctx) -> bool:
    """True when ``Prepare`` makes a run-owned grader Lambda (and so writes its ARN).

    That is a code grader on the per-run path (no per-hash ``function_name``). A caller's Lambda, a
    judge, the default grader, a per-hash Lambda and an APO input file own none.
    """
    spec = getattr(ctx, "grader_spec", None)
    if getattr(ctx, "apo_input_file", None) or getattr(ctx, "offline", False):
        return False
    return spec is not None and spec.kind == "code" and not spec.function_name


def assemble_steps(ctx, env: StepEnv, optimize_factory=None, plane_url=None):
    """Every step of the run's graph, in order (design 3.1).

    JumpStart target: ``Model`` (+ ``Model2``.. backups) -> ``EndpointConfig`` ->
    ``Endpoint`` -> ``Prepare`` -> ``PromptOptimization`` -> ``Finalize`` ->
    ``EvaluateInitial`` | ``EvaluateOptimized`` (those ``ctx.eval_keys`` names) ->
    ``Release`` (a normal dependency: it runs only when the run succeeds; absent
    with ``cleanup_after_run=False``). Bedrock model or existing endpoint: the same
    without the deploy steps and ``Release``. ``optimize_factory(env, prep)`` builds
    the ``optimize`` step (the mock by default).
    """
    from .target_deploy import is_package_deploy, needs_deploy

    run_id = env.params[RUN_ID]
    steps: List[Any] = []
    deploy = needs_deploy(ctx)
    model_steps, config_step, endpoint_step = [], None, None
    prep_args: List[Part] = []
    cleanup_args: List[Part] = []
    if deploy:
        model_steps, config_step, endpoint_step = endpoint_steps(ctx, env.session, run_id)
        steps += model_steps + [config_step, endpoint_step]
        prep_args += [
            "--in-target-endpoint-name",
            endpoint_step.properties.EndpointName,
            "--in-target-endpoint-arn",
            endpoint_step.properties.EndpointArn,
        ]
        cleanup_args = target_cleanup_args(model_steps, config_step, endpoint_step)
        if is_package_deploy(ctx):
            # Prepare creates the ONE inference component on the run's model; Release
            # deletes it first (its name is the endpoint's, po-<run id>).
            component = endpoint_name_expr(run_id, getattr(ctx, "run_id", None))
            prep_args += ["--in-component-model-name", model_steps[0].properties.ModelName]
            cleanup_args = ["--in-inference-component-name", component] + cleanup_args
    # Release's flags: the deploy steps' names and the grader Lambda prep made -- only
    # when the run makes one: Prepare writes "" otherwise, and the pipeline turns an
    # empty JsonGet into a null container argument, which CreateProcessingJob rejects.
    grader_args: List[Part] = []
    if deploy and run_owns_grader_lambda(ctx):
        grader_args = [
            "--in-grader-lambda-arn",
            state_value(PREP, property_file(PREP), "grader_lambda_arn"),
        ]
    prep = processing_step(
        PREP, env, args=prep_args, depends_on=[endpoint_step] if endpoint_step else None
    )
    prep_pf = property_file(PREP)
    optimize = (optimize_factory or mock_optimize_step)(env, prep)
    apo_job_arn, apo_output_s3 = optimize_outputs(optimize)
    keys = list(getattr(ctx, "eval_keys", ("initial", "optimized")))
    finalize_args: List[Part] = [
        "--in-apo-job-arn",
        apo_job_arn,
        "--in-apo-output-s3",
        apo_output_s3,
        "--in-initial-prompt-version-arn",
        state_value(PREP, prep_pf, "initial_prompt_version_arn"),
    ]
    if "initial" in keys:
        # Prepare writes it only for an initial eval (else "", a null argument: L1).
        finalize_args += [
            "--in-initial-dataset-s3",
            state_value(PREP, prep_pf, "initial_dataset_s3"),
        ]
    finalize_args += [
        "--in-target-identifier",
        state_value(PREP, prep_pf, "target_identifier"),
        # results.json names the execution it belongs to.
        "--in-pipeline-execution-arn",
        ExecutionVariables.PIPELINE_EXECUTION_ARN,
    ]
    finalize = processing_step(FINALIZE, env, args=finalize_args, depends_on=[optimize])
    summary_pf = property_file(FINALIZE)
    evals = []
    if keys:
        candidate = eval_candidate(ctx, endpoint_step)
        if deploy and is_package_deploy(ctx):
            # Not live-tested: the eval job targets the endpoint's one component.
            candidate["inference_component_name"] = endpoint_name_expr(
                run_id, getattr(ctx, "run_id", None)
            )
        eval_paths = env.layout.eval_paths(run_id)
    if "initial" in keys:
        evals.append(
            eval_step(
                EVAL_INITIAL,
                ctx,
                env.session,
                dataset=state_value(PREP, prep_pf, "initial_dataset_s3"),
                output_path=eval_paths["initial"],
                prompt_template_arn=state_value(PREP, prep_pf, "initial_prompt_version_arn"),
                candidate=candidate,
                depends_on=[finalize],
                plane_url=plane_url,
            )
        )
    if "optimized" in keys:
        evals.append(
            eval_step(
                EVAL_OPTIMIZED,
                ctx,
                env.session,
                dataset=state_value(FINALIZE, summary_pf, "optimized_dataset_s3"),
                output_path=eval_paths["optimized"],
                # Keyed on the optimized prompt's Prompt Management version, like the
                # initial row: the leaderboard's Prompt template column shows and links
                # a prompt, and an APO job ARN is not one.
                prompt_template_arn=state_value(
                    FINALIZE, summary_pf, "optimized_prompt_version_arn"
                ),
                candidate=candidate,
                depends_on=[finalize],
                plane_url=plane_url,
            )
        )
    steps += [prep, optimize, finalize] + evals
    if deploy and getattr(ctx, "cleanup_after_run", True):
        # D7: Release runs only when every eval succeeded (a normal dependency, not
        # Trigger Any), so a failed run keeps its endpoint for retry(); a retry that
        # then succeeds runs it. With no evaluation it follows Finalize.
        steps.append(
            processing_step(
                DELETE,
                env,
                args=list(cleanup_args) + grader_args,
                depends_on=evals or [finalize],
            )
        )
    return steps


def describe_graph(definition: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``[{name, type, depends_on}]`` from a pipeline definition, for ``preview()``.

    ``depends_on`` lists the explicit dependencies plus the steps an argument
    references (``Get Steps.<name>`` / ``JsonGet`` on a PropertyFile).
    """
    rows = []
    for step in definition.get("Steps", []):
        deps: List[str] = []
        for dep in step.get("DependsOn") or []:
            if isinstance(dep, dict):
                label = dep.get("Step", "?")
                if dep.get("Trigger"):
                    label += " (Trigger: %s)" % dep["Trigger"]
                deps.append(label)
            else:
                deps.append(str(dep))
        for ref in sorted(_referenced_steps(step.get("Arguments"))):
            if ref != step["Name"] and not any(d.split(" ")[0] == ref for d in deps):
                deps.append(ref)
        rows.append({"name": step["Name"], "type": step["Type"], "depends_on": deps})
    return rows


def format_graph(rows: List[Dict[str, Any]]) -> str:
    """The step graph as aligned text lines (``name  type  <- deps``)."""
    width = max([len(r["name"]) for r in rows] + [4])
    type_width = max([len(r["type"]) for r in rows] + [4])
    lines = []
    for row in rows:
        deps = ", ".join(row["depends_on"]) or "-"
        lines.append(
            "%s  %s  <- %s" % (row["name"].ljust(width), row["type"].ljust(type_width), deps)
        )
    return "\n".join(lines)


def _referenced_steps(node) -> set:
    found = set()
    if isinstance(node, dict):
        get = node.get("Get")
        if isinstance(get, str) and get.startswith("Steps."):
            found.add(get.split(".")[1])
        for value in node.values():
            found |= _referenced_steps(value)
    elif isinstance(node, list):
        for value in node:
            found |= _referenced_steps(value)
    elif isinstance(node, str) and node.startswith("{") and "Steps." in node:
        # JobStep encodes its document as a JSON string: look inside it.
        try:
            import json

            found |= _referenced_steps(json.loads(node))
        except ValueError:
            pass
    return found
