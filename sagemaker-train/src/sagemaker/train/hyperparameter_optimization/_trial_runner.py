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
"""Run one trial: a serverless fine-tune, then an evaluation of its model package.

Runs inside the sweep's Processing job; not part of the public API.
"""

# Trial Runner

# Runs one trial: a serverless fine-tune, then an evaluation of the model package it
# produced. Candidate hyperparameters are applied by assignment and read back, not
# via `overrides=`, which silently drops keys the recipe template lacks (see
# `apply_candidate`). Launch wiring follows the SDK's fine-tuning trainers and the
# evaluation follows the GenAIEvaluator flow; this module only
# drives them in a loop. The evaluation config is resolved once per sweep and pinned,
# so every trial is scored against the same yardstick.

# Imports

import logging
import math
import re
import threading
import time

from botocore.exceptions import ClientError
from sagemaker.core.resources import Action, Association
from sagemaker.core.shapes import ActionSource
from sagemaker.train.common import TrainingType
from sagemaker.train.dpo_trainer import DPOTrainer
from sagemaker.train.evaluate import GenAIEvaluationExecution, GenAIEvaluator
from sagemaker.train.evaluate.constants import JOB_SUCCESS_STATUS, JOB_TERMINAL_STATUSES
from sagemaker.train.rlaif_trainer import RLAIFTrainer
from sagemaker.train.rlvr_trainer import RLVRTrainer
from sagemaker.train.sft_trainer import SFTTrainer

LOG = logging.getLogger(__name__)

#: Fine-tunes and evaluation jobs both report "Completed".
SUCCESS_STATUSES = frozenset({"Completed"})

#: End states of TrainingJobStatus. "Stopping" is not one: the job's final fields
#: are not written yet.
TERMINAL_TRAINING_STATUSES = frozenset({"Completed", "Failed", "Stopped"})

#: SecondaryStatus values before the training script runs. Listed rather than
#: waiting for "Training", so a status SageMaker adds later starts the clock.
PRE_TRAINING_SECONDARY_STATUSES = frozenset(
    {
        "Pending",
        "Starting",
        "LaunchingMLInstances",
        "PreparingTrainingStack",
        "Downloading",
        "DownloadingTrainingImage",
    }
)

#: Evaluation job statuses a resume adopts instead of submitting another.
#: Includes "Stopping": it may still be draining and billing (as in
#: `adopt_existing_job`). "Completed" counts only when it reports no failure.
ADOPTABLE_EVALUATION_STATUSES = frozenset({"InProgress", "Stopping", "Completed"})

#: Status recorded when the sweep lost sight of a job. Not a failure: the job may
#: have finished fine.
UNKNOWN_STATUS = "Unknown"

#: Prefix of every job this capability creates.
JOB_NAME_PREFIX = "hpo"

#: Tags on every job, for cost attribution. Names are what discovery searches on.
SWEEP_ID_TAG = "hpo:sweep-id"
TRIAL_INDEX_TAG = "hpo:trial-index"

#: Suffix of the trial component SageMaker auto-creates for a training job.
TRAINING_TRIAL_COMPONENT_SUFFIX = "-aws-training-job"
#: ActionType and SourceType of the lineage node standing for the sweep job.
LINEAGE_ACTION_TYPE = "ProcessingJob"
#: CreateAction error codes meaning the Action already exists (a concurrent trial
#: or an earlier run made it), so it is described instead. ValidationException
#: counts only when its message says so; otherwise it is a real create error.
ACTION_EXISTS_CODES = frozenset({"ValidationException", "ResourceInUse"})
LINEAGE_ATTEMPTS = 3

#: Training job names cap at 63 characters and the SDK appends a 15-char timestamp.
MAX_BASE_JOB_NAME = 48

#: Four techniques as five values (RLAIF is split by how its judge prompt is
#: supplied).
TECHNIQUES = ("sft", "dpo", "rlvr", "rlaif_builtin", "rlaif_custom_prompt")

#: The trainer behind a model's recipe. Each logs its own metric names, so the
#: objective and early-stopping metric are chosen per family.
RECIPE_FAMILIES = ("llmft", "verl", "nova")

#: GenAIEvaluator appends "-<epoch>-<6 hex>" to its job-name base, and JobName caps
#: at 63 characters.
MAX_EVAL_JOB_NAME_BASE = 45

#: Tries of an evaluation submit refused by throttling. On top of botocore's own
#: retries, so a burst does not cost a trial whose fine-tune has already billed.
#: Backoff doubles from the base.
MAX_THROTTLE_TRIES = 4
THROTTLE_BACKOFF_SECONDS = 5

#: Error codes AWS uses for throttling, matched on a raised botocore ClientError.
THROTTLE_CODES = frozenset(
    {
        "Throttling",
        "ThrottlingException",
        "ThrottledException",
        "RequestLimitExceeded",
        "TooManyRequestsException",
        "SlowDown",
        "RequestThrottled",
        "ProvisionedThroughputExceededException",
    }
)

#: Re-reads, one poll apart, of a completed fine-tune whose description names no
#: model package yet, in case registration lands after the job reports Completed.
#: Without the package there is nothing to evaluate.
MODEL_PACKAGE_REREADS = 10


#: Seconds between re-reads of a job being waited on.
DEFAULT_POLL_SECONDS = 30

#: Per-job watch ceiling (the SDK's 12-hour training wait default), so a job that
#: never reaches a recognised end state fails loudly instead of hanging the sweep.
DEFAULT_MAX_WAIT_SECONDS = 43200

#: Interval for "still waiting" logs, to tell a long wait from a hang.
DEFAULT_PROGRESS_SECONDS = 900

#: Page size for job searches: the API maximum, because ListTrainingJobs applies
#: NameContains per page. See TrialRunner._list_trial_jobs.
LIST_PAGE_SIZE = 100

#: Page bound for searches (10,000 jobs). Reaching it is reported as "did not find
#: out", not "nothing there".
MAX_LIST_PAGES = 100

# Trial Results


class TrialError(RuntimeError):
    """A trial could not be run: nothing was submitted, or submission failed.

    A trial that ran and failed is a :class:`JobResult` instead, since it cost money.
    """

    def __init__(self, message, job_name=None):
        super().__init__(message)
        self.job_name = job_name


class NothingToAdopt(RuntimeError):
    """An adopt-only trial has no job worth adopting.

    Not a :class:`TrialError`, which counts against retries: the trial must be
    re-attempted through the sweep's normal path, which checks limits and writes a
    Started record before submitting.
    """

    def __init__(self, message, fine_tune=None):
        super().__init__(message)
        #: The trial's newest job if it ended Failed or Stopped (a :class:`JobResult`),
        #: so the record keeps the tokens it billed. None if there was no such job.
        self.fine_tune = fine_tune


class TrialAborted(RuntimeError):
    """The sweep was interrupted, so this trial stopped. Not a failure."""


class JobResult:
    """One job's outcome, in the shape the sweep loop reads."""

    def __init__(
        self,
        job_name,
        status,
        failure_reason=None,
        billable_tokens=None,
        seconds=None,
        output_model_package_arn=None,
        hyperparameters=None,
    ):
        self.job_name = job_name
        self.status = status
        self.failure_reason = failure_reason
        self.billable_tokens = billable_tokens
        self.seconds = seconds
        self.output_model_package_arn = output_model_package_arn
        #: The job's own hyperparameters as the service reports them, so an adopted
        #: job is recorded against what it actually ran with.
        self.hyperparameters = hyperparameters or {}

    @property
    def succeeded(self):
        """Whether the job ended in a success status."""
        return self.status in SUCCESS_STATUSES


class PairOutcome:
    """A trial's fine-tune and, unless the mode says otherwise, its evaluation."""

    def __init__(self, fine_tune, evaluation=None, pruned=False, asha_rungs=None):
        self.fine_tune = fine_tune
        self.evaluation = evaluation
        #: True when early stopping cut the fine-tune short: no evaluation, no
        #: objective, and not a failure.
        self.pruned = pruned
        #: Rung readings taken while the fine-tune ran.
        self.asha_rungs = asha_rungs or {}


# Evaluation Configuration


class EvaluationSpec:
    """The sweep's evaluation, resolved once and pinned for every trial.

    Only the model package varies, so the objective means the same in every trial,
    including across a resume. The fields are GenAIEvaluator's; the candidate, job
    name, tags and session come from the trial.
    """

    def __init__(
        self,
        evaluation_criteria,
        dataset,
        s3_output_path,
        region,
        role,
        objective_metric,
        maximize=True,
        sample_record_count=None,
        judge_model=None,
        options=None,
    ):
        if not objective_metric:
            # Criteria score several metrics, and none is the objective by default.
            raise ValueError(
                "an evaluation writes several metrics; objective_metric names the one "
                "to optimize, as it appears in the evaluation's scores"
            )
        self.evaluation_criteria = evaluation_criteria
        self.dataset = dataset
        self.s3_output_path = s3_output_path
        self.region = region
        #: Always passed: unset, the SDK runs the job as whatever identity the sweep
        #: itself signs with.
        self.role = role
        self.objective_metric = objective_metric
        #: Which direction is better. Not discoverable from the SDK, and it matters:
        #: a metric like Harmfulness must be minimized.
        self.maximize = maximize
        #: None scores the whole dataset.
        self.sample_record_count = sample_record_count
        #: Only for criteria that use a built-in LLM judge.
        self.judge_model = judge_model
        #: Other GenAIEvaluator fields, under their own names (see
        #: _config.EVAL_OPTION_KEYS); GenAIEvaluator checks them.
        self.options = dict(options or {})

    @classmethod
    def from_resolved(cls, resolved, region):
        """The evaluation of a resolved job config, or None when it has none."""
        if resolved.get("eval_criteria") is None:
            return None
        return cls(
            evaluation_criteria=resolved["eval_criteria"],
            dataset=resolved["eval_dataset"],
            s3_output_path=resolved["eval_s3_output_path"],
            region=region,
            role=resolved["eval_role_arn"],
            objective_metric=resolved["eval_objective_metric"],
            maximize=resolved["maximize"],
            sample_record_count=resolved["eval_sample_record_count"],
            judge_model=resolved["eval_judge_model"],
            options=resolved.get("eval_options"),
        )

    def evaluator(
        self,
        base_model,
        model_package_arn,
        job_name,
        accept_eula,
        sagemaker_session,
        tags,
        mlflow_resource_arn=None,
    ):
        """One trial's GenAIEvaluator: the pinned fields plus the trial's own.

        ``mlflow_resource_arn`` is the sweep's app, used unless the evaluation names
        its own.

        No ``endpoint_url``: evaluate() then submits through the session's own
        client, which ``sweep_config.apply_env`` already pointed at the configured
        endpoint, and the returned job is read through that same client.
        """
        options = dict(self.options)
        options["mlflow_resource_arn"] = options.get("mlflow_resource_arn") or mlflow_resource_arn
        return GenAIEvaluator(
            # SAGEMAKER, because the candidate is the trial's own model package,
            # named together with the base model it was fine-tuned from.
            inference_provider="SAGEMAKER",
            model=base_model,
            input_model_package_arn=model_package_arn,
            evaluation_criteria=self.evaluation_criteria,
            judge_model=self.judge_model,
            dataset=self.dataset,
            sample_record_count=self.sample_record_count,
            s3_output_path=self.s3_output_path,
            accept_eula=accept_eula,
            job_name=job_name,
            role=self.role,
            region=self.region,
            sagemaker_session=sagemaker_session,
            tags=tags,
            **options,
        )

    def fingerprint(self):
        """What was pinned, for the manifest header and the final report."""
        return {
            "evaluation_criteria": self.evaluation_criteria,
            "dataset": self.dataset,
            "sample_record_count": self.sample_record_count,
            "judge_model": self.judge_model,
            "objective_metric": self.objective_metric,
            "maximize": self.maximize,
            "s3_output_path": self.s3_output_path,
            "region": self.region,
            **self.options,
        }


# The Trial Runner


class TrialRunner:
    """Launches the fine-tune/evaluation pair for one candidate."""

    def __init__(
        self,
        sweep_id,
        technique,
        base_model,
        model_package_group,
        training_dataset,
        s3_output_path,
        role,
        sagemaker_session,
        evaluation=None,
        objective_source="eval_score",
        accept_eula=None,
        custom_reward_function=None,
        reward_model_id=None,
        reward_prompt=None,
        mlflow_experiment_name=None,
        mlflow_app_arn=None,
        project_id=None,
        tags=None,
        asha=None,
        poll_seconds=DEFAULT_POLL_SECONDS,
        max_wait_seconds=DEFAULT_MAX_WAIT_SECONDS,
        lineage_source_arn=None,
        on_evaluation_submitted=None,
    ):
        self.sweep_id = normalize_sweep_id(sweep_id)
        if technique not in TECHNIQUES:
            raise ValueError(f"technique must be one of {TECHNIQUES}, got {technique!r}")
        if objective_source not in ("eval_score", "ft_loss"):
            raise ValueError(
                f"objective_source must be 'eval_score' or 'ft_loss', got {objective_source!r}"
            )
        if objective_source == "eval_score" and evaluation is None:
            raise ValueError(
                "objective_source='eval_score' needs an EvaluationSpec: the objective is "
                "the evaluation job's score."
            )

        # Per-technique requirements, checked before the first paid submission.
        if technique == "rlvr" and not custom_reward_function:
            raise ValueError("rlvr needs custom_reward_function (a SageMaker Hub Evaluator ARN)")
        if technique.startswith("rlaif"):
            if not reward_model_id:
                raise ValueError(f"{technique} needs reward_model_id (the Bedrock judge model)")
            if not reward_prompt:
                raise ValueError(
                    f"{technique} needs reward_prompt: a builtin name such as "
                    f"'Builtin.Summarize' for rlaif_builtin, or the ARN of a prompt registered "
                    f"via Evaluator.create(type=REWARD_PROMPT) for rlaif_custom_prompt"
                )

        # Meta models need EULA acceptance, which is the user's to give, so only the
        # literal True counts.
        self.is_meta_model = str(base_model).startswith("meta-")
        if self.is_meta_model and accept_eula is not True:
            raise ValueError(
                f"{base_model} is a Meta model, so its EULA must be accepted before any "
                f"fine-tune can run. Set accept_eula=True — the literal True, and only after "
                f"the user has been shown the license and has agreed to it in the conversation."
            )
        # Every evaluation job declares the base model's EULA accepted, and the
        # evaluator has no default, so it too is the user's to give.
        if objective_source == "eval_score" and accept_eula is not True:
            raise ValueError(
                f"objective_source='eval_score' evaluates models fine-tuned from "
                f"{base_model}, and each evaluation job declares its EULA accepted. Set "
                f"accept_eula=True, the literal True, and only after the user has been "
                f"shown the license and has agreed to it in the conversation."
            )

        self.technique = technique
        self.base_model = base_model
        #: Set by the first trainer built (see recipe_family).
        self.recipe_family = None
        self.model_package_group = model_package_group
        self.training_dataset = training_dataset
        self.s3_output_path = s3_output_path
        self.role = role
        self.sagemaker_session = sagemaker_session
        self.evaluation = evaluation
        self.objective_source = objective_source
        self.accept_eula = accept_eula
        self.custom_reward_function = custom_reward_function
        self.reward_model_id = reward_model_id
        self.reward_prompt = reward_prompt
        self.mlflow_experiment_name = mlflow_experiment_name
        #: The MLflow app for every fine-tune and evaluation.
        #: None (ft_loss only): each fine-tune's SDK picks an app, creates one, or logs
        #: to none if its lookup fails.
        self.mlflow_app_arn = mlflow_app_arn
        self.project_id = project_id
        #: Extra tags from the config's tags, as [{"Key", "Value"}], for every fine-tune and evaluation.
        self.tags = list(tags or [])
        #: An AshaController, or None. The sweep always supplies one; see asha.py.
        self.asha = asha
        self.poll_seconds = poll_seconds
        self.max_wait_seconds = max_wait_seconds
        #: ARN of the Processing job running the sweep, linked in lineage to each
        #: fine-tune. None outside the job.
        self.lineage_source_arn = lineage_source_arn
        #: ARN of the lineage Action standing for that job, made on first use.
        self._lineage_action_arn = None
        #: Set on interrupt. Checked before each submission and on every poll, so
        #: worker threads stop instead of submitting more.
        self._abort = threading.Event()
        #: Called as ``(trial_index, job_name, model_package_arn)`` once an evaluation
        #: is submitted, so the sweep records the name before the long wait: the SDK
        #: cannot list evaluation jobs, so the name is all a resume can find one by.
        self.on_evaluation_submitted = on_evaluation_submitted
        #: trial_index -> name of the evaluation job being watched, so stop_trial_jobs
        #: can stop it. Guarded by _evals_lock, never held across an AWS call.
        self._evals = {}
        self._evals_lock = threading.Lock()

    def request_abort(self):
        """Make every trial on this runner stop before it next submits or polls.

        Worker threads cannot be killed, so this keeps one from submitting after the
        sweep has stopped every job it knew about.
        """
        self._abort.set()

    def clear_abort(self):
        """Re-arm a runner reused after an interrupt, which would otherwise abort every trial at once."""
        self._abort.clear()

    def _raise_if_aborted(self):
        if self._abort.is_set():
            raise TrialAborted("the sweep was interrupted, so this trial is stopping")

    # -- talking to the service --------------------------------------------

    def _sagemaker_client(self):
        """The boto client of this runner's SageMaker session."""
        client = getattr(self.sagemaker_session, "sagemaker_client", None)
        if client is None:
            raise TrialError(
                "this SageMaker session has no client, so no job can be watched or read"
            )
        return client

    def _describe_training_job(self, job_name):
        return self._sagemaker_client().describe_training_job(TrainingJobName=job_name)

    def _await_training_job(self, job_name):
        """Wait for a fine-tune to reach an end state. Returns ``(status, description)``.

        The description is the authority for the record, so it is not re-read
        through an SDK resource afterwards.
        """
        return poll_until_terminal(
            describe=lambda: self._describe_training_job(job_name),
            status_key="TrainingJobStatus",
            terminal_states=TERMINAL_TRAINING_STATUSES,
            label=f"training job {job_name}",
            poll_seconds=self.poll_seconds,
            max_wait_seconds=self.max_wait_seconds,
            check_abort=self._raise_if_aborted,
        )

    def _is_job_running(self, job_name):
        """Report, for ASHA, whether a watched job is still running.

        A failed read reports "still running": ending the watch would silently
        disable early stopping.
        """
        # ASHA calls this outside its own error handling, so an interrupt reaches
        # supervision here.
        self._raise_if_aborted()
        try:
            described = self._describe_training_job(job_name)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            LOG.warning(
                "could not read %s while supervising it (%s); assuming it is still running",
                job_name,
                exc,
            )
            return True
        return described.get("TrainingJobStatus") not in TERMINAL_TRAINING_STATUSES

    def _has_training_started(self, job_name):
        """Report, for ASHA, that provisioning is over and the rung budget may start.

        A failed read reports "started": the budget then starts, so a sweep that
        cannot read the job still ends supervision rather than wait on it forever.
        """
        try:
            described = self._describe_training_job(job_name)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            LOG.warning(
                "could not read %s's progress (%s); starting its early-stopping clock",
                job_name,
                exc,
            )
            return True
        return described.get("SecondaryStatus") not in PRE_TRAINING_SECONDARY_STATUSES

    # -- search-space validation -------------------------------------------

    def clamp_search_space(self, search_space):
        """The search space cut to the base model's recipe limits.

        Recipes set each knob's limits per model, so a default range can reach past
        what a given model accepts; every trial drawn there would fail at submission. The limits are read from a
        throwaway trainer, the same source that validates each assignment.
        """
        specs = getattr(self._build_trainer({}).hyperparameters, "_specs", None)
        if not isinstance(specs, dict):
            # Without the limits a range past them launches and then fails trial by
            # trial, so refuse rather than search unclamped.
            raise ValueError(
                "could not read the recipe's hyperparameter limits from the SDK "
                "(FineTuningOptions._specs), so the search space cannot be checked "
                "against them."
            )
        clamped, notes = clamp_to_recipe(search_space, specs)
        for note in notes:
            LOG.warning("%s", note)
        return clamped

    def validate_search_space(self, search_space):
        """Refuse to start unless every knob to be tuned is real and settable.

        Applies one representative value per knob to a throwaway trainer, so unknown
        names and illegal values raise and every value is read back (see
        :func:`apply_candidate`). Returns the search space to sweep, without
        ``lora_rank`` when the recipe fixes the adapter rank.
        """
        probe = {name: representative_value(spec) for name, spec in search_space.items()}
        trainer = self._build_trainer(probe)
        resolve = getattr(trainer, "get_resolved_recipe", None)
        resolved = resolve() if resolve else None  # pylint: disable=using-constant-test
        if "lora_rank" in search_space:
            # verl's Megatron recipes (the Nemotron models) fix model.lora.rank, which
            # that engine reads, and route lora_rank to model.lora_rank, which only the
            # FSDP engine reads. Every trial would then train at the fixed rank.
            fixed = adapter_rank(resolved)
            if fixed is not None and fixed != probe["lora_rank"]:
                LOG.info(
                    "%s's recipe fixes the adapter rank at %s and ignores lora_rank, "
                    "so lora_rank is dropped from the search space.",
                    self.base_model,
                    fixed,
                )
                search_space = {
                    name: spec for name, spec in search_space.items() if name != "lora_rank"
                }
        LOG.info(
            "search space validated against %s (%s recipe): %s",
            self.base_model,
            self.recipe_family,
            sorted(search_space),
        )
        return search_space

    def validate_evaluation(self):
        """Refuse to start unless the SDK accepts the evaluation as configured.

        Builds trial 1's evaluator and its job document offline, so a value the SDK
        rejects fails here rather than after the first fine-tune has billed. Returns
        the job document, or None when the objective is not an evaluation.
        """
        if self.evaluation is None:
            return None
        # A package in the sweep's own group; the SDK checks only an ARN's shape.
        account = str(self.role).split(":")[4]
        package = (
            f"arn:aws:sagemaker:{self.evaluation.region}:{account}:model-package/"
            f"{self.model_package_group}/1"
        )
        document = self._evaluator(package, trial_index=1).build_config()
        LOG.info(
            "evaluation validated: criteria %s on %s",
            self.evaluation.evaluation_criteria,
            self.evaluation.dataset,
        )
        return document

    # -- the trial ---------------------------------------------------------

    def run_pair(
        self,
        candidate,
        trial_index,
        may_have_existing_job=False,
        adopt_only=False,
        known_evaluation=None,
    ):
        """Fine-tune ``candidate``, then evaluate the model package it registered.

        ``known_evaluation`` is ``(job_name, model_package_arn)`` from the trial's
        last recorded evaluation, adopted instead of paying for another when it
        evaluated the same package and is running or completed.
        """
        fine_tune, pruned, rungs = self._run_fine_tune(
            candidate, trial_index, may_have_existing_job, adopt_only
        )
        if pruned:
            # Skipping the evaluation, the expensive half, is the point of pruning.
            LOG.info("trial %d was pruned; skipping its evaluation", trial_index)
            return PairOutcome(fine_tune, None, pruned=True, asha_rungs=rungs)
        if not fine_tune.succeeded:
            return PairOutcome(fine_tune, asha_rungs=rungs)
        if self.objective_source == "ft_loss":
            # One job per trial by design.
            return PairOutcome(fine_tune, asha_rungs=rungs)
        if not fine_tune.output_model_package_arn:
            fine_tune.output_model_package_arn = self._await_model_package(
                fine_tune.job_name, trial_index
            )
        if not fine_tune.output_model_package_arn:
            # Unexpected; said aloud so the trial does not look healthy with no
            # objective.
            LOG.warning(
                "trial %d: the fine-tune %s completed but registered no model package, "
                "so there is nothing to evaluate and this trial cannot be scored. Check "
                "whether MODEL_PACKAGE_GROUP is writable by the execution role.",
                trial_index,
                fine_tune.job_name,
            )
            return PairOutcome(fine_tune, asha_rungs=rungs)
        evaluation = self._run_evaluation(
            fine_tune.output_model_package_arn, trial_index, known_evaluation
        )
        return PairOutcome(fine_tune, evaluation, asha_rungs=rungs)

    def base_job_name(self, trial_index):
        """``hpo-<sweep_id>-tNN``, the job-name prefix for one trial of this sweep.

        Discovery searches by this prefix, so the sweep id stops a trial from
        adopting another sweep's job for the same trial index.
        """
        return f"{JOB_NAME_PREFIX}-{self.sweep_id}-t{trial_index:02d}"

    def eval_job_base_name(self, trial_index):
        """:meth:`base_job_name`, cut to the evaluator's job-name base limit.

        The evaluator appends a unique suffix and a resume finds the job by its full
        recorded name, so the cut never makes two evaluations collide; the tags carry
        the full sweep id.
        """
        name = self.base_job_name(trial_index)
        if len(name) <= MAX_EVAL_JOB_NAME_BASE:
            return name
        suffix = f"-t{trial_index:02d}"
        return name[: MAX_EVAL_JOB_NAME_BASE - len(suffix)].rstrip("-") + suffix

    def _build_trainer(self, candidate, trial_index=None):
        kwargs = dict(
            model=self.base_model,
            model_package_group=self.model_package_group,
            training_dataset=self.training_dataset,
            s3_output_path=self.s3_output_path,
            sagemaker_session=self.sagemaker_session,
            role=self.role,
        )
        if trial_index is not None:
            kwargs["base_job_name"] = self.base_job_name(trial_index)
            kwargs.setdefault("tags", []).extend(
                [
                    {"key": SWEEP_ID_TAG, "value": self.sweep_id},
                    {"key": TRIAL_INDEX_TAG, "value": str(trial_index)},
                ]
            )
        if self.is_meta_model:
            # Omitted for non-Meta models; only Meta models need EULA acceptance here.
            kwargs["accept_eula"] = self.accept_eula
        if self.mlflow_experiment_name:
            kwargs["mlflow_experiment_name"] = self.mlflow_experiment_name
        if self.mlflow_app_arn:
            kwargs["mlflow_resource_arn"] = self.mlflow_app_arn
        if self.project_id is not None:
            kwargs.setdefault("tags", []).append(
                {"key": "sagemaker:project-id", "value": self.project_id}
            )
        if self.tags:
            kwargs.setdefault("tags", []).extend(
                {"key": t["Key"], "value": t["Value"]} for t in self.tags
            )

        if self.technique == "sft":
            trainer = SFTTrainer(training_type=TrainingType.LORA, **kwargs)
        elif self.technique == "dpo":
            trainer = DPOTrainer(training_type=TrainingType.LORA, **kwargs)
        elif self.technique == "rlvr":
            trainer = RLVRTrainer(custom_reward_function=self.custom_reward_function, **kwargs)
        else:
            trainer = RLAIFTrainer(
                reward_model_id=self.reward_model_id, reward_prompt=self.reward_prompt, **kwargs
            )
        self.recipe_family = recipe_family(self.base_model, trainer.hyperparameters)
        if self.recipe_family == "verl" and hasattr(trainer.hyperparameters, "warmup_steps"):
            # A fixed warmup count can outlast a short trial, and the trainer then
            # refuses to start. 0 makes it size warmup as a ratio (10%) of the trial's steps.
            trainer.hyperparameters.warmup_steps = 0
            if hasattr(trainer.hyperparameters, "lr_warmup_steps_ratio"):
                trainer.hyperparameters.lr_warmup_steps_ratio = 0.1
        return apply_candidate(trainer, candidate)

    # -- finding, adopting and stopping a trial's own jobs ------------------

    def _list_trial_jobs(self, trial_index):
        """``(jobs, lookup_error)`` for this trial's fine-tunes, newest first.

        Empty with no error means the account was read to exhaustion. Empty with an
        error (unreadable, or MAX_LIST_PAGES reached) is NOT evidence that no job
        exists. Paginated because ListTrainingJobs applies ``NameContains`` per page,
        so a match can sit past the first page, and every trial pushes it further.
        """
        prefix = self.base_job_name(trial_index)
        if getattr(self.sagemaker_session, "sagemaker_client", None) is None:
            return [], "this SageMaker session has no client"

        token = None
        for _ in range(MAX_LIST_PAGES):
            kwargs = dict(
                NameContains=prefix,
                SortBy="CreationTime",
                SortOrder="Descending",
                MaxResults=LIST_PAGE_SIZE,
            )
            if token:
                kwargs["NextToken"] = token
            try:
                response = self._sagemaker_client().list_training_jobs(**kwargs)
            except Exception as exc:  # noqa: BLE001 - reported to the caller, never raised
                LOG.warning("could not list jobs for %s*: %s", prefix, exc)
                return [], str(exc)

            jobs = [
                summary
                for summary in response.get("TrainingJobSummaries", [])
                # prefix + "-": `:02d` is a minimum width, so `...-t10` would also
                # match trial 100's `...-t100-<timestamp>`. The SDK always appends
                # "-<timestamp>".
                if summary.get("TrainingJobName", "").startswith(prefix + "-")
            ]
            if jobs:
                # Newest first, so later pages cannot hold a newer match.
                return jobs, None
            next_token = response.get("NextToken")
            if not next_token or next_token == token:
                # Paging guard: exhausted, or the API handed back the same token.
                # Without the second check a repeating token would spin to
                # MAX_LIST_PAGES and turn "no job" into a lookup error. Same guard as
                # `scorer.FineTuneLossScorer._job_log_streams`.
                return [], None
            token = next_token

        return [], (
            f"stopped searching for {prefix}* after {MAX_LIST_PAGES} pages of "
            f"{LIST_PAGE_SIZE}; a job may exist beyond them"
        )

    def find_trial_jobs(self, trial_index):
        """This trial's fine-tunes, newest first; empty if the account cannot be listed.

        Use :meth:`_list_trial_jobs` to tell "none" from "could not tell".
        """
        jobs, _ = self._list_trial_jobs(trial_index)
        return jobs

    def adopt_existing_job(self, trial_index, may_have_existing_job=False):
        """The name of this trial's existing job if it is worth keeping, else None.

        After an interruption, monitor the existing job rather than start another.
        Adopted when the newest job is ``Completed`` (reuse) or ``InProgress`` /
        ``Stopping`` (still spending); not when ``Failed`` (re-attempt) or
        ``Stopped`` (stopped on purpose). The caller watches it exactly like a fresh
        submission, supervision included.
        """
        jobs, lookup_error = self._list_trial_jobs(trial_index)
        if lookup_error and may_have_existing_job:
            # Refuse only on a re-attempt, where an earlier job may be in flight and
            # a duplicate would double-bill. A first attempt has nothing to protect.
            raise TrialError(
                f"trial {trial_index} is being re-attempted, but the account could not "
                f"be listed ({lookup_error}), so whether the earlier attempt left a "
                f"fine-tune running is unknown. Refusing to submit — a duplicate would "
                f"pay for this trial twice. Re-run once the account can be listed "
                f"again; the sweep resumes from the manifest."
            )
        if not jobs:
            return None
        latest = jobs[0]
        name = latest.get("TrainingJobName")
        status = latest.get("TrainingJobStatus")
        if status not in ("Completed", "InProgress", "Stopping"):
            LOG.info(
                "trial %d: existing job %s is %s; a fresh one is needed", trial_index, name, status
            )
            return None

        LOG.info(
            "trial %d: adopting the existing job %s (%s) instead of submitting " "another",
            trial_index,
            name,
            status,
        )
        return name

    def _ended_job_result(self, trial_index):
        """The newest job's :class:`JobResult` if it ended Failed or Stopped, else None.

        A job that ended without being adopted still billed. The list summary has no
        BillableTokenCount, so one describe is needed. Best effort: failures are logged.
        """
        jobs = self.find_trial_jobs(trial_index)
        if not jobs or jobs[0].get("TrainingJobStatus") not in ("Failed", "Stopped"):
            return None
        name = jobs[0].get("TrainingJobName")
        try:
            return self._job_result(self._describe_training_job(name))
        except Exception as exc:  # noqa: BLE001 - best effort; the trial is re-attempted anyway
            LOG.warning("could not describe %s to record its tokens: %s", name, exc)
            return None

    def stop_trial_jobs(self, trial_index):
        """Stop anything still running for this trial. Returns the names stopped.

        Uses this session's client rather than an SDK resource's ``stop()``, which
        reaches for a process-wide cached client.
        """
        stopped = []
        for summary in self.find_trial_jobs(trial_index):
            if summary.get("TrainingJobStatus") not in ("InProgress", "Stopping"):
                continue
            name = summary.get("TrainingJobName")
            try:
                self._sagemaker_client().stop_training_job(TrainingJobName=name)
            except Exception as exc:  # noqa: BLE001 - best effort; never mask the real failure
                LOG.warning("could not stop %s: %s", name, exc)
                continue
            LOG.info("stopped trial %d's running job %s", trial_index, name)
            stopped.append(name)
        # Popped under the lock so exactly one of this and the worker's abort path
        # stops the evaluation; the stop runs outside the lock as it calls the service.
        with self._evals_lock:
            job_name = self._evals.pop(trial_index, None)
        if job_name is not None:
            # _stop_evaluation swallows its own failures and returns None.
            if self._stop_evaluation(job_name) is None:
                LOG.warning("could not stop %s", job_name)
            else:
                LOG.info("stopped trial %d's running evaluation %s", trial_index, job_name)
                stopped.append(job_name)
        return stopped

    def _run_fine_tune(self, candidate, trial_index, may_have_existing_job=False, adopt_only=False):
        """Adopt or launch the fine-tune and see it through. Returns (result, pruned, rungs).

        With ``adopt_only`` nothing is submitted: no adoptable job raises
        :class:`NothingToAdopt`.
        """
        supervised = self.asha is not None and getattr(self.asha.config, "enabled", False)

        adopted = self.adopt_existing_job(trial_index, may_have_existing_job)
        if adopted is None and adopt_only:
            # An adopt runs outside the sweep's limits and writes no Started record,
            # so it must never submit.
            raise NothingToAdopt(
                f"trial {trial_index}: nothing was running to adopt, so nothing was "
                f"submitted; the trial is re-attempted instead",
                fine_tune=self._ended_job_result(trial_index),
            )
        if adopted is not None:
            # Supervised like a fresh job, so re-attempts still feed the
            # early-stopping baseline.
            return self._watch_fine_tune(adopted, trial_index, supervised)

        LOG.info("trial %d: launching %s fine-tune with %s", trial_index, self.technique, candidate)
        try:
            # Inside the try: apply_candidate raises ValueError per candidate (start-up
            # validation probes one value per knob), and _run_one_trial catches only
            # TrialError.
            trainer = self._build_trainer(candidate, trial_index)
            # Submit only; waiting is always our own poll, so both modes fail the same
            # way. This is the last point an interrupt can prevent a submission.
            self._raise_if_aborted()
            job = trainer.train(wait=False)
        except TrialAborted:
            # Nothing was submitted.
            raise
        except Exception as exc:
            # A failed submission may still have left a job running.
            raise self._trial_error_for_unfinished_launch(trial_index, exc) from exc
        if job is None:
            raise TrialError(f"trial {trial_index}: no training job was submitted")
        job_name = assigned(job, "training_job_name")
        if not job_name:
            raise self._trial_error_for_unfinished_launch(
                trial_index,
                "the submitted job came back without a name, so it cannot be watched",
            )

        self._link_to_sweep_job(assigned(job, "training_job_arn"), trial_index)
        return self._watch_fine_tune(job_name, trial_index, supervised)

    def _link_to_sweep_job(self, training_job_arn, trial_index):
        """Record in lineage that the sweep's Processing job started this fine-tune.

        The source is an Action standing for the Processing job, not the job's own
        trial component: AddAssociation rejects trial component -> trial component.

        Best effort: failures are logged. Retried because the training job's trial
        component can appear a moment after CreateTrainingJob returns.
        """
        if not self.lineage_source_arn or not training_job_arn:
            return
        session = getattr(self.sagemaker_session, "boto_session", None)
        region = training_job_arn.split(":")[3]
        destination = trial_component_arn(training_job_arn, TRAINING_TRIAL_COMPONENT_SUFFIX)
        for attempt in range(1, LINEAGE_ATTEMPTS + 1):
            try:
                Association.add(
                    source_arn=self._lineage_action(session, region),
                    destination_arn=destination,
                    association_type="ContributedTo",
                    session=session,
                    region=region,
                )
                LOG.info(
                    "trial %d: linked %s to the sweep job in lineage", trial_index, destination
                )
                return
            except Exception as exc:  # noqa: BLE001 - lineage is best effort
                # A retried call whose first attempt succeeded server-side reports the
                # association as already existing: the link is in place.
                if (
                    isinstance(exc, ClientError)
                    and "already exists"
                    in str(exc.response.get("Error", {}).get("Message", "")).lower()
                ):
                    LOG.info(
                        "trial %d: %s already linked to the sweep job in lineage",
                        trial_index,
                        destination,
                    )
                    return
                if attempt == LINEAGE_ATTEMPTS:
                    LOG.warning(
                        "trial %d: could not record lineage for %s: %s",
                        trial_index,
                        destination,
                        exc,
                    )
                    return
                time.sleep(5 * attempt)

    def _lineage_action(self, session, region):
        """ARN of the Action (named after the Processing job) that stands for the sweep.

        Made once per runner. Concurrent trials, or a resumed sweep, may find it
        already exists; CreateAction then fails and the Action is described instead.
        """
        if self._lineage_action_arn:
            return self._lineage_action_arn
        name = self.lineage_source_arn.rpartition("/")[2]
        try:
            action = Action.create(
                action_name=name,
                source=ActionSource(
                    source_uri=self.lineage_source_arn, source_type=LINEAGE_ACTION_TYPE
                ),
                action_type=LINEAGE_ACTION_TYPE,
                status="InProgress",
                properties={"ProcessingJobArn": self.lineage_source_arn},
                session=session,
                region=region,
            )
        except ClientError as exc:
            error = exc.response.get("Error", {})
            code = error.get("Code")
            if code not in ACTION_EXISTS_CODES:
                raise
            if (
                code == "ValidationException"
                and "already exists" not in str(error.get("Message", "")).lower()
            ):
                # Not an existing Action: let the caller's retry log the real error.
                raise
            action = Action.get(action_name=name, session=session, region=region)
        self._lineage_action_arn = action.action_arn
        return self._lineage_action_arn

    def _watch_fine_tune(self, job_name, trial_index, supervised):
        """See one fine-tune to an end state. Returns (result, pruned, rungs).

        Keeps two outcomes apart. A job that failed is stopped and accounted for
        (`_trial_error_for_unfinished_launch`). A job the sweep lost sight of
        (WatchTimeout, ReadsExhausted) is left running: a failed read is not evidence
        the job failed, and a resume adopts it.
        """
        pruned, rungs = False, {}
        try:
            if supervised:
                pruned, rungs = self.asha.supervise(
                    job_name,
                    lambda: self._is_job_running(job_name),
                    lambda: self._has_training_started(job_name),
                )
            # After supervision, so a stop has landed before final fields are read.
            _, described = self._await_training_job(job_name)
        except TrialError:
            # Already accounted for; re-wrapping would stop the job twice.
            raise
        except TrialAborted:
            # The sweep stops the jobs itself; this is not a failed trial.
            raise
        except (WatchTimeout, ReadsExhausted) as exc:
            # Lost sight, not failed. Before the generic handler, which stops the job.
            raise self._trial_error_for_lost_sight(trial_index, job_name, exc) from exc
        except Exception as exc:
            raise self._trial_error_for_unfinished_launch(trial_index, exc) from exc

        result = self._job_result(described)
        if pruned and result.status != "Stopped":
            # The stop did not take: the job ended on its own and billed in full, so
            # the service's status wins and the paid-for result is scored. Usually the
            # rung came too late; see asha.py's header on the fixed rungs.
            LOG.warning(
                "%s: early stopping asked for a stop, but the job finished as %s and "
                "billed %s token(s). Nothing was saved, so this trial will be SCORED "
                "rather than recorded as pruned, because its result has already been "
                "paid for. The rungs are fixed, so early stopping pays only on long "
                "fine-tunes.",
                job_name,
                result.status,
                result.billable_tokens,
            )
            pruned = False
        return result, pruned, rungs

    def _trial_error_for_lost_sight(self, trial_index, job_name, exc):
        """A TrialError for a job the sweep can no longer see, WITHOUT stopping it.

        For the watch deadline and exhausted reads. Unlike
        :meth:`_trial_error_for_unfinished_launch` it leaves the job alone, since
        stopping would destroy paid-for work; the sweep still halts and a resume
        adopts the job.

        KNOWN GAP: the sweep's shared TrialError handler records this as
        `status="Failed"` with no `ft_status`, although the job's real state is
        unknown (it may still be running).
        """
        return TrialError(
            f"trial {trial_index}: stopped watching fine-tune {job_name}: {exc} "
            f"The job has NOT been stopped, so it may still be running and billing — "
            f"check it in the console. Re-running this sweep adopts it rather than "
            f"submitting another.",
            job_name=job_name,
        )

    def _trial_error_for_unfinished_launch(self, trial_index, exc):
        """A TrialError for a failed launch that accounts for its job, if any.

        Anything still running is stopped; a finished job is named so a resume
        adopts it instead of paying twice.
        """
        stopped = self.stop_trial_jobs(trial_index)
        if stopped:
            return TrialError(
                f"trial {trial_index}: fine-tune did not complete: {exc}. Its job "
                f"({', '.join(stopped)}) was still running and has been stopped, so it "
                f"is no longer billing.",
                job_name=stopped[0],
            )

        existing, lookup_error = self._list_trial_jobs(trial_index)
        if existing:
            latest = existing[0]
            return TrialError(
                f"trial {trial_index}: fine-tune did not complete: {exc}. Its job "
                f"{latest.get('TrainingJobName')} is {latest.get('TrainingJobStatus')}; "
                f"re-running this sweep will pick it up rather than submit another.",
                job_name=latest.get("TrainingJobName"),
            )

        if lookup_error:
            # Whether a job is running is unknown, so do not claim it is not.
            return TrialError(
                f"trial {trial_index}: fine-tune did not complete: {exc}. Whether it left "
                f"a job running could NOT be checked ({lookup_error}), so a job under "
                f"{self.base_job_name(trial_index)}* may still be billing — check the "
                f"console. Re-running this sweep will adopt it if it is there.",
                job_name=None,
            )

        return TrialError(
            f"trial {trial_index}: fine-tune did not complete: {exc}. No job was found "
            f"under {self.base_job_name(trial_index)}*, so nothing is running and nothing "
            f"is billing.",
            job_name=None,
        )

    def _job_result(self, described):
        """One fine-tune's outcome, from the description that ended its wait.

        Used directly: no extra call, and a boto response has no ``Unassigned``
        sentinels to break the manifest append.
        """
        return JobResult(
            job_name=described.get("TrainingJobName"),
            status=described.get("TrainingJobStatus"),
            failure_reason=described.get("FailureReason"),
            billable_tokens=described.get("BillableTokenCount"),
            seconds=described.get("TrainingTimeInSeconds"),
            output_model_package_arn=described.get("OutputModelPackageArn"),
            hyperparameters=described.get("HyperParameters") or {},
        )

    # -- the trial's evaluation ---------------------------------------------

    def _await_model_package(self, job_name, trial_index):
        """The completed fine-tune's model package ARN, re-read for a while, or None."""
        for attempt in range(1, MODEL_PACKAGE_REREADS + 1):
            self._raise_if_aborted()
            time.sleep(self.poll_seconds)
            try:
                arn = self._describe_training_job(job_name).get("OutputModelPackageArn")
            except Exception as exc:  # noqa: BLE001 - one failed read; the next may succeed
                LOG.warning("could not re-read %s for its model package: %s", job_name, exc)
                continue
            if arn:
                LOG.info(
                    "trial %d: %s named its model package %s on re-read %d",
                    trial_index,
                    job_name,
                    arn,
                    attempt,
                )
                return arn
        return None

    def _evaluation(self, job_name):
        """An SDK handle on one evaluation job, by name.

        Built from the name alone because that is all a resume has. Uses this
        session's client, so it reads through the endpoint and credentials the
        submit used.
        """
        return GenAIEvaluationExecution(
            job_name=job_name,
            region=self.evaluation.region,
            client=self._sagemaker_client(),
            boto_session=getattr(self.sagemaker_session, "boto_session", None),
        )

    def adopt_existing_evaluation(  # pylint: disable=too-many-return-statements
        self, trial_index, model_package_arn, known_evaluation
    ):
        """``(job_name, lookup_error)`` for the trial's recorded evaluation, if worth keeping.

        Stops a resume paying twice for the expensive half of a trial. Only the job
        the manifest recorded can be found, so one submitted just before a crash,
        and not yet recorded, is paid for again.
        """
        job_name, evaluated = known_evaluation or (None, None)
        if not job_name:
            return None, None
        if evaluated != model_package_arn:
            LOG.info(
                "trial %d: not adopting %s, which evaluated %s, not %s",
                trial_index,
                job_name,
                evaluated,
                model_package_arn,
            )
            return None, None
        execution = self._evaluation(job_name)
        try:
            execution.refresh()
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ResourceNotFound":
                # Nothing exists that a new submission could double-bill.
                LOG.info(
                    "trial %d: its recorded evaluation %s does not exist", trial_index, job_name
                )
                return None, None
            return None, f"reading the recorded evaluation {job_name}: {exc}"
        except Exception as exc:  # noqa: BLE001 - reported as a lookup error
            return None, f"reading the recorded evaluation {job_name}: {exc}"
        status, reason = execution.job_status, execution.failure_reason
        if status not in ADOPTABLE_EVALUATION_STATUSES or (status == JOB_SUCCESS_STATUS and reason):
            LOG.info(
                "trial %d: the recorded evaluation %s is %s%s; submitting another",
                trial_index,
                job_name,
                status,
                f" ({reason})" if reason else "",
            )
            return None, None
        LOG.info(
            "trial %d: adopting the evaluation %s (%s) instead of submitting "
            "and paying for another",
            trial_index,
            job_name,
            status,
        )
        return job_name, None

    def _evaluator(self, model_package_arn, trial_index):
        """Build this trial's GenAIEvaluator.

        It is tagged like the trial's fine-tune and logs to the sweep's MLflow app.
        """
        evaluator = self.evaluation.evaluator(
            base_model=self.base_model,
            model_package_arn=model_package_arn,
            job_name=self.eval_job_base_name(trial_index),
            # Checked True for eval_score in __init__; the evaluator has no default.
            accept_eula=self.accept_eula is True,
            sagemaker_session=self.sagemaker_session,
            # Capitalised Key/Value on purpose; the trainer uses lowercase.
            # evaluate() hands the tags to CreateJob verbatim, so the AWS API shape is
            # what reaches the service.
            tags=[
                {"Key": SWEEP_ID_TAG, "Value": self.sweep_id},
                {"Key": TRIAL_INDEX_TAG, "Value": str(trial_index)},
                *self.tags,
            ],
            mlflow_resource_arn=self.mlflow_app_arn,
        )
        return evaluator

    def _submit_evaluation(self, evaluator, trial_index):
        """``evaluator.evaluate()``, retried only while CreateJob is throttled.

        A throttled CreateJob is refused before anything is created, and each call
        mints a fresh job name, so a retry starts no second evaluation.
        """
        for attempt in range(1, MAX_THROTTLE_TRIES + 1):
            LOG.info("trial %d: submitting its evaluation (attempt %d)", trial_index, attempt)
            try:
                return evaluator.evaluate()
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                if code not in THROTTLE_CODES or attempt == MAX_THROTTLE_TRIES:
                    raise
                delay = THROTTLE_BACKOFF_SECONDS * 2 ** (attempt - 1)
                LOG.warning(
                    "trial %d: the evaluation submit was throttled (%s); retry %d of %d " "in %ds",
                    trial_index,
                    code,
                    attempt,
                    MAX_THROTTLE_TRIES - 1,
                    delay,
                )
            time.sleep(delay)
            # An interrupt during the backoff must not submit.
            self._raise_if_aborted()
        # Unreachable: the last throttled try raises above.
        raise RuntimeError("the evaluation was not started: throttled")

    def _record_submitted_evaluation(self, trial_index, job_name, model_package_arn):
        """Hand a new evaluation's name to the sweep before the long wait.

        Best effort: the job is already running, and a lost record only means a
        resume from here cannot find it.
        """
        if self.on_evaluation_submitted is None:
            return
        try:
            self.on_evaluation_submitted(trial_index, job_name, model_package_arn)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            LOG.warning(
                "trial %d: could not record the evaluation %s (%s); a resume from here "
                "would not find it and would submit another",
                trial_index,
                job_name,
                exc,
            )

    def _run_evaluation(self, model_package_arn, trial_index, known_evaluation=None):
        """Evaluate one trial's model package. Returns a :class:`JobResult`.

        ``known_evaluation`` is the trial's last recorded evaluation; see
        :meth:`adopt_existing_evaluation`.
        """
        known_name = (known_evaluation or (None, None))[0]
        job_name, lookup_error = self.adopt_existing_evaluation(
            trial_index, model_package_arn, known_evaluation
        )
        if lookup_error:
            return JobResult(
                # Kept, so the next resume still knows which job to look for.
                job_name=known_name,
                status=UNKNOWN_STATUS,
                failure_reason=(
                    f"could not determine whether trial {trial_index} already has an "
                    f"evaluation ({lookup_error}), so none was submitted. An evaluation "
                    f"may be running and billing right now, and submitting another "
                    f"would pay for the expensive half of this trial twice. Re-run once "
                    f"the recorded evaluation can be read."
                ),
            )

        if job_name is None:
            LOG.info(
                "trial %d: evaluating %s against %s",
                trial_index,
                model_package_arn,
                self.evaluation.evaluation_criteria,
            )
            # Outside the try below: an interrupt is not a failed evaluation.
            self._raise_if_aborted()
            try:
                execution = self._submit_evaluation(
                    self._evaluator(model_package_arn, trial_index), trial_index
                )
            except TrialAborted:
                # Interrupted during a throttle backoff; nothing was submitted.
                raise
            except Exception as exc:  # noqa: BLE001 - recorded, not raised; see below
                # Not a TrialError: the fine-tune has billed, and raising would drop
                # its job name and tokens from the record. The loop halts on this
                # failed evaluation just the same.
                LOG.warning("trial %d: the evaluation could not be started: %s", trial_index, exc)
                return JobResult(
                    job_name=None,
                    status="Failed",
                    failure_reason=f"the evaluation could not be started: {exc}",
                )
            if execution is None:
                # evaluate() submits nothing under a PipelineSession.
                return JobResult(
                    job_name=None,
                    status="Failed",
                    failure_reason="the evaluator submitted no job, so there is nothing to score",
                )
            job_name = execution.job_name
            self._record_submitted_evaluation(trial_index, job_name, model_package_arn)

        # Registered for fresh and adopted evaluations alike, so stop_trial_jobs can
        # stop it until the watch ends.
        with self._evals_lock:
            self._evals[trial_index] = job_name
        try:
            status, described = self._await_evaluation(job_name)
        except TrialAborted:
            # Whichever of this and stop_trial_jobs pops the entry first does the
            # stop: never twice, never left running.
            with self._evals_lock:
                still_ours = self._evals.get(trial_index) == job_name
                if still_ours:
                    del self._evals[trial_index]
            if still_ours:
                self._stop_evaluation(job_name)
            raise
        except (WatchTimeout, ReadsExhausted) as exc:
            # Lost sight, not failed: same rule as `_watch_fine_tune`. Stopping would
            # also defeat the resume, which adopts a running evaluation.
            LOG.warning("trial %d: stopped watching evaluation %s: %s", trial_index, job_name, exc)
            return JobResult(
                job_name=job_name,
                status=UNKNOWN_STATUS,
                failure_reason=(
                    f"the evaluation could not be watched to completion: {exc} It has "
                    f"NOT been stopped, so it may still be running and billing. "
                    f"Re-running this sweep adopts it rather than submitting another."
                ),
            )
        except Exception as exc:  # noqa: BLE001 - see below
            # Everything else: the fine-tune has billed, and propagating past
            # _run_one_trial (TrialError only) would lose the record. A genuine
            # failure, so the evaluation is stopped.
            LOG.warning("trial %d: evaluation could not be watched: %s", trial_index, exc)
            stopped = self._stop_evaluation(job_name)
            if stopped is None:
                aftermath = (
                    f" It could NOT be confirmed stopped, so it may still be running and "
                    f"billing; check the evaluation job {job_name}."
                )
            else:
                aftermath = f" It is now {stopped}, so it is not going to keep billing."
            return JobResult(
                job_name=job_name,
                # Not "Failed": the watch failed, not necessarily the evaluation.
                status=stopped if stopped in JOB_TERMINAL_STATUSES else UNKNOWN_STATUS,
                failure_reason=(
                    f"the evaluation could not be watched to completion: {exc}{aftermath}"
                ),
            )
        finally:
            # Watch over; remove only our own entry.
            with self._evals_lock:
                if self._evals.get(trial_index) == job_name:
                    del self._evals[trial_index]

        failure_reason = described.get("FailureReason")
        if status == JOB_SUCCESS_STATUS and failure_reason:
            # The service ends some failed jobs Completed, with the error only in
            # FailureReason; such a job wrote no scores.
            status = "Failed"
            failure_reason = f"the evaluation job ended Completed but reported: {failure_reason}"
        return JobResult(job_name=job_name, status=status, failure_reason=failure_reason)

    def _await_evaluation(self, job_name):
        """Wait for one evaluation to reach an end state. Returns ``(status, description)``.

        Polls ``refresh()`` instead of using ``execution.wait()``; see the polling note
        in the Helpers section. The description holds the two fields the result needs.
        """
        execution = self._evaluation(job_name)

        def describe():
            execution.refresh()
            return {"JobStatus": execution.job_status, "FailureReason": execution.failure_reason}

        return poll_until_terminal(
            describe=describe,
            status_key="JobStatus",
            terminal_states=JOB_TERMINAL_STATUSES,
            label=f"evaluation {job_name}",
            poll_seconds=self.poll_seconds,
            max_wait_seconds=self.max_wait_seconds,
            check_abort=self._raise_if_aborted,
        )

    def _stop_evaluation(self, job_name):
        """Stop an evaluation that may be running. Returns its status, or None.

        Reports what the service says after the stop, not merely that one was asked for.
        """
        execution = self._evaluation(job_name)
        try:
            if execution.refresh().is_terminal:
                LOG.info(
                    "evaluation %s is already %s; nothing to stop", job_name, execution.job_status
                )
                return execution.job_status
            execution.stop()
            confirmed = execution.refresh().job_status
        except Exception as exc:  # noqa: BLE001 - never mask the failure that got us here
            LOG.warning("could not stop evaluation %s: %s", job_name, exc)
            return None
        # "Stopping" counts: the stop was accepted.
        if execution.is_terminal or confirmed == "Stopping":
            LOG.info("stopped the still-running evaluation %s (now %s)", job_name, confirmed)
            return confirmed
        LOG.warning(
            "asked to stop evaluation %s but it still reports %s; it may still be billing",
            job_name,
            confirmed,
        )
        return None


# Helpers


def normalize_sweep_id(sweep_id):
    """Check a sweep id can go in a job name, and return it stripped."""
    if not sweep_id or not str(sweep_id).strip():
        raise ValueError(
            "a sweep needs an id: it goes in every job name, and it is what tells "
            "this sweep's jobs apart from another sweep's when resuming."
        )
    cleaned = str(sweep_id).strip()
    if not re.fullmatch(r"[a-zA-Z0-9](-*[a-zA-Z0-9])*", cleaned):
        raise ValueError(
            f"sweep_id {cleaned!r} cannot go in a job name: use letters, digits and "
            f"single hyphens, starting and ending with a letter or digit."
        )
    # Room for "hpo-", the trial suffix and the SDK timestamp. "-t9999" matches
    # manifest.TRIAL_SUFFIX_ROOM, since `:02d` is a minimum width.
    budget = MAX_BASE_JOB_NAME - len(JOB_NAME_PREFIX) - len("-") - len("-t9999")
    if len(cleaned) > budget:
        raise ValueError(
            f"sweep_id {cleaned!r} is {len(cleaned)} characters; at most {budget} fit "
            f"in a job name alongside the prefix, the trial number and the timestamp."
        )
    return cleaned


def recipe_family(base_model, hyperparameters):
    """Which trainer runs the recipe, read from the knobs the recipe declares.

    Nova is told by model name, as the SDK does, since its knobs overlap verl's.
    """
    if "nova" in base_model.lower():
        return "nova"
    if hasattr(hyperparameters, "warmup_steps") or hasattr(hyperparameters, "rollout_n"):
        return "verl"
    if hasattr(hyperparameters, "logging_steps"):
        return "llmft"
    raise ValueError(
        f"cannot tell which trainer runs {base_model}'s recipe (its knobs match none "
        f"of {RECIPE_FAMILIES}), so the sweep does not know which metrics it logs."
    )


def adapter_rank(resolved_recipe):
    """The rank in a resolved recipe's ``lora`` block, or None when it has none."""
    stack = [resolved_recipe]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            lora = node.get("lora")
            if isinstance(lora, dict) and isinstance(lora.get("rank"), int):
                return lora["rank"]
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


def apply_candidate(trainer, candidate):
    """Set a candidate's values on the trainer by assignment, and prove they took.

    Not `overrides=`: it merges against the recipe template and silently drops keys
    the template lacks (e.g. `lora_rank`), so the job trains at the default.
    Assignment validates: an unknown name raises AttributeError and an illegal value
    ValueError, both re-raised as ValueError since either way the candidate cannot run.
    """
    hyperparameters = trainer.hyperparameters
    for name, value in candidate.items():
        try:
            setattr(hyperparameters, name, value)
        except AttributeError as exc:
            raise ValueError(
                f"{name!r} is not a tunable hyperparameter for this model and "
                f"technique, so a sweep over it would vary nothing. {exc}"
            ) from exc
        except ValueError as exc:
            raise ValueError(f"{name}={value!r} is outside what the recipe allows: {exc}") from exc

    # Read back: an assignment that silently did not take is what this guards against.
    for name, value in candidate.items():
        applied = assigned(hyperparameters, name)
        if not _same_value(applied, value):
            raise ValueError(
                f"{name} was set to {value!r} but reads back as {applied!r}; the SDK did "
                f"not accept it, and a sweep over it would report a search it never ran."
            )
    return trainer


def _same_value(applied, requested):
    """Whether a read-back value is the one that was set, numbers compared as numbers."""
    if applied is None:
        return False
    try:
        return float(applied) == float(requested)
    except (TypeError, ValueError):
        return str(applied) == str(requested)


# -- waiting for a job --------------------------------------------------------

# Polling note: why this polls instead of using the SDK waits (checked on sagemaker
# 3.13.1; re-check on an SDK bump). Both mishandle a failed read or a failed job.
# `TrainingJob.wait()` returns early only via an exception, which `sagemaker_train`
# turns into a generic RuntimeError indistinguishable from a job failure.
# `GenAIEvaluationExecution.wait()` gives up on the third failed read in a row,
# returns a Completed job that reported a failure as a success, and defaults to a
# one-hour timeout that a fine-tuned model's evaluation can outlast. Either way a
# trial is recorded wrongly: a healthy job as Failed while it runs on and bills, or a
# failed evaluation as scored.
#
# Reading, listing and stopping fine-tunes here uses boto3 (describe/stop_training_job,
# list_training_jobs) rather than the SDK, because the SDK has no wait that
# reports "can no longer see it". Trainers and evaluations stay on the SDK (the
# evaluation is read and stopped through GenAIEvaluationExecution). Revisit when
# PySDK gains such a wait; only the poll below would change.


class ReadsExhausted(RuntimeError):
    """Too many consecutive reads failed, so the sweep stopped watching the job.

    Like :class:`WatchTimeout`, it means "cannot see the job", not "the job failed".
    `_watch_fine_tune` matches on this type to leave the job running, so the
    underlying botocore error must not be re-raised instead.
    """


class WatchTimeout(RuntimeError):
    """Gave up waiting. The job may well still be running."""


#: Consecutive failed reads tolerated in a poll. Small because botocore already
#: retries: this rides out a blip, not an outage.
MAX_TRANSIENT_READ_FAILURES = 5


def poll_until_terminal(
    describe,
    status_key,
    terminal_states,
    label,
    poll_seconds=DEFAULT_POLL_SECONDS,
    max_wait_seconds=DEFAULT_MAX_WAIT_SECONDS,
    progress_seconds=DEFAULT_PROGRESS_SECONDS,
    sleep=None,
    check_abort=None,
):
    """Wait for something to reach an end state. Returns ``(status, description)``.

    ``describe`` makes the API call directly (see the polling note above). The only
    exits: a status in ``terminal_states``; :class:`ReadsExhausted`; or
    :class:`WatchTimeout` after ``max_wait_seconds``. ``check_abort`` runs at the
    top of each iteration, outside the read's error handling, and may raise to end
    the wait. An unrecognised status counts as still running.
    """
    sleep = time.sleep if sleep is None else sleep
    started = time.monotonic()
    deadline = None if max_wait_seconds is None else started + max_wait_seconds
    announced = started
    transient = 0
    while True:
        if check_abort is not None:
            check_abort()
        try:
            described = describe()
        except Exception as exc:  # noqa: BLE001 - see below
            # A failed read is not a failed job, and letting it through would reach
            # the stopping path. Tolerated a few times; the deadline still applies.
            transient += 1
            if transient > MAX_TRANSIENT_READ_FAILURES:
                # ReadsExhausted, not the botocore error, so callers leave the job.
                raise ReadsExhausted(
                    f"{label} could not be read {transient} times in a row, the last "
                    f"time with: {exc}. This trial stopped watching it. The job has "
                    f"NOT been stopped — a read that fails is not evidence the job "
                    f"did, and it may still be running and billing."
                ) from exc
            LOG.warning(
                "could not read %s (%s); attempt %d of %d before giving up",
                label,
                exc,
                transient,
                MAX_TRANSIENT_READ_FAILURES,
            )
            sleep(poll_seconds)
            continue
        transient = 0
        status = described.get(status_key)
        if status in terminal_states:
            return status, described

        now = time.monotonic()
        if deadline is not None and now >= deadline:
            raise WatchTimeout(
                f"{label} was still {status!r} after {(now - started) / 60:.0f} minute(s), "
                f"so this trial stopped watching it. The job has NOT been stopped and "
                f"may still be running and billing."
            )
        if now - announced >= progress_seconds:
            announced = now
            LOG.info("%s is still %s after %.0f minute(s)", label, status, (now - started) / 60)
        sleep(poll_seconds)


def trial_component_arn(job_arn, suffix):
    """``arn:...:training-job/NAME`` -> ``arn:...:experiment-trial-component/NAME<suffix>``."""
    prefix, _, name = job_arn.rpartition("/")
    return f"{prefix.rsplit(':', 1)[0]}:experiment-trial-component/{name}{suffix}"


def assigned(obj, name):
    """A field's value, or None when the SDK left it as an ``Unassigned`` sentinel.

    The sentinel is not serializable, so it would break a manifest append. Mirrors
    the SDK's own ``_clean_unassigned_value``.
    """
    value = getattr(obj, name, None)
    if value is not None and "Unassigned" in type(value).__name__:
        return None
    return value


def clamp_to_recipe(search_space, specs):
    """``(clamped, notes)``: each numeric range cut to its recipe ``min``/``max``.

    Only the ends past a limit move. A range that falls wholly outside the limits
    raises, since no trial in it could run. Choice knobs are left as they are; the
    startup probe and each assignment still validate them.
    """
    clamped, notes = {}, []
    for name, spec in search_space.items():
        limits = specs.get(name)
        kind = spec[0]
        if kind == "choice" or not isinstance(limits, dict):
            clamped[name] = spec
            continue
        lo, hi = spec[1], spec[2]
        new_lo = max(lo, limits["min"]) if "min" in limits else lo
        new_hi = min(hi, limits["max"]) if "max" in limits else hi
        if kind == "int":
            new_lo, new_hi = int(math.ceil(new_lo)), int(math.floor(new_hi))
        if new_lo > new_hi:
            raise ValueError(
                f"{name}: the search range {lo} to {hi} lies outside what the recipe "
                f"allows ({limits.get('min')} to {limits.get('max')}), so no trial could run."
            )
        if (new_lo, new_hi) != (lo, hi):
            notes.append(
                f"{name}: searching {new_lo} to {new_hi}, cut from {lo} to {hi} to fit "
                f"the recipe's limits ({limits.get('min')} to {limits.get('max')})."
            )
        clamped[name] = (kind, new_lo, new_hi)
    return clamped, notes


def representative_value(spec):
    """One legal value per knob for the startup probe; deterministic and searcher-free."""
    kind = spec[0]
    if kind == "log":
        return float((float(spec[1]) * float(spec[2])) ** 0.5)
    if kind == "linear":
        return float((float(spec[1]) + float(spec[2])) / 2.0)
    if kind == "int":
        return int(spec[1])
    if kind == "choice":
        return list(spec[1])[0]
    raise ValueError(f"unknown search-space kind {kind!r}")
