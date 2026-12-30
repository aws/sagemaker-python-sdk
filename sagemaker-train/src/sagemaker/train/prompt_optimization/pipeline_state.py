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
"""Pipeline-mode run state (design 5.3, Req 8).

In pipeline mode the run state is the pipeline execution, its step metadata and
the steps' PropertyFile outputs -- the same data the project UI reads -- not a
``RunManifest``. ``PipelineRunState`` reads it: ``DescribePipelineExecution``,
``ListPipelineExecutionSteps``, ``DescribeProcessingJob`` (for a step's ``state``
output) and S3.
"""

from __future__ import absolute_import

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from .manifest import RunStatus
from .pipeline_layout import (
    DELETE,
    EVAL_INITIAL,
    EVAL_OPTIMIZED,
    EVAL_STEPS,
    FINALIZE,
    OPTIMIZE,
    PREP,
    TARGET_CONFIG,
    TARGET_ENDPOINT,
    TARGET_MODEL,
    canonical_step_name,
)

_logger = logging.getLogger(__name__)

TERMINAL = ("Succeeded", "Failed", "Stopped", "CompletedWithFailures")
GENAI_JOB_CATEGORY = "GenAIEvaluation"

# The run phase a running step stands for (RunStatus stays the caller-visible type).
# Keyed by the D9 names; a pre-D9 name is mapped first (canonical_step_name).
_STEP_PHASE = {
    TARGET_CONFIG: RunStatus.PROVISIONING_TARGET,
    TARGET_ENDPOINT: RunStatus.PROVISIONING_TARGET,
    PREP: RunStatus.PREPARING_DATA,
    OPTIMIZE: RunStatus.OPTIMIZING,
    FINALIZE: RunStatus.PUBLISHING,
    EVAL_INITIAL: RunStatus.EVALUATING,
    EVAL_OPTIMIZED: RunStatus.EVALUATING,
    DELETE: RunStatus.CLEANING_UP,
}


def step_phase(name: str) -> Optional[RunStatus]:
    """The ``RunStatus`` a step stands for (``Model``, ``Model2``... -> provisioning)."""
    name = canonical_step_name(name)
    if name.startswith(TARGET_MODEL):
        return RunStatus.PROVISIONING_TARGET
    return _STEP_PHASE.get(name)


def _split_s3(uri: str) -> Tuple[str, str]:
    bucket, _, key = str(uri)[len("s3://") :].partition("/")
    return bucket, key


class PipelineRunState:
    """Read one execution's state. Clients are built lazily on the run's plane."""

    def __init__(
        self,
        execution_arn: str,
        sagemaker_client=None,
        s3_client=None,
        region: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        sagemaker_session: Any = None,
    ):
        if not execution_arn:
            raise ValueError("[PySDK Error] no pipeline execution ARN for this run")
        self.execution_arn = execution_arn
        self.region = region or _region_of(execution_arn)
        self.endpoint_url = endpoint_url
        self.sagemaker_session = sagemaker_session  # the caller's (D10); None => default
        self._sm = sagemaker_client
        self._s3 = s3_client

    # --- clients ----------------------------------------------------------- #
    @property
    def sm(self):
        """The SageMaker client for the run's plane, created on first use."""
        if self._sm is None:
            from .target_deploy import plane_sagemaker_client

            self._sm = plane_sagemaker_client(
                self.region, self.endpoint_url, self.sagemaker_session
            )
        return self._sm

    @property
    def s3(self):
        """The S3 client, created on first use."""
        if self._s3 is None:
            from .aws_clients import client

            self._s3 = client(self.sagemaker_session, "s3", self.region)
        return self._s3

    # --- execution --------------------------------------------------------- #
    def describe(self) -> Dict[str, Any]:
        """``DescribePipelineExecution`` for this run's execution."""
        return self.sm.describe_pipeline_execution(PipelineExecutionArn=self.execution_arn)

    def status(self) -> str:
        """``DescribePipelineExecution.PipelineExecutionStatus``."""
        return self.describe().get("PipelineExecutionStatus", "Executing")

    def steps(self) -> Dict[str, Dict[str, Any]]:
        """``{step_name: {status, failure_reason, metadata, attempts}}``, newest attempt."""
        out: Dict[str, Dict[str, Any]] = {}
        token = None
        while True:
            kwargs = {"PipelineExecutionArn": self.execution_arn, "SortOrder": "Descending"}
            if token:
                kwargs["NextToken"] = token
            resp = self.sm.list_pipeline_execution_steps(**kwargs)
            for step in resp.get("PipelineExecutionSteps", []):
                # Pre-D9 executions report the old names; key them by the new ones.
                name = canonical_step_name(step.get("StepName") or "")
                if name in out:  # older attempt of a retried step
                    continue
                out[name] = {
                    "status": step.get("StepStatus"),
                    "failure_reason": step.get("FailureReason"),
                    "metadata": step.get("Metadata") or {},
                    "attempts": step.get("AttemptCount"),
                    "start": step.get("StartTime"),
                    "end": step.get("EndTime"),
                }
            token = resp.get("NextToken")
            if not token:
                return out

    def current_step(self, steps=None) -> Optional[str]:
        """The step now Executing (or Starting), else None."""
        steps = self.steps() if steps is None else steps
        for name, step in steps.items():
            if step.get("status") in ("Executing", "Starting"):
                return name
        return None

    def deployed_names(self, steps=None) -> Dict[str, Any]:
        """What the run's deploy steps made, by name: ``{endpoint, config, models}``.

        Read from the ``Model*`` / ``EndpointConfig`` / ``Endpoint`` step metadata;
        empty for a run that deployed nothing (a Bedrock model or a caller endpoint).
        """
        steps = self.steps() if steps is None else steps

        def name_of(step_name, key):
            arn = ((steps.get(step_name) or {}).get("metadata") or {}).get(key, {}).get("Arn")
            return str(arn).rsplit("/", 1)[-1] if arn else None

        models = [
            name_of(n, "Model")
            for n in sorted(steps)
            if n == TARGET_MODEL
            or (n.startswith(TARGET_MODEL) and n[len(TARGET_MODEL) :].isdigit())
        ]
        return {
            "endpoint": name_of(TARGET_ENDPOINT, "Endpoint"),
            "config": name_of(TARGET_CONFIG, "EndpointConfig"),
            "models": [m for m in models if m],
        }

    def failed_steps(self, steps=None) -> List[Tuple[str, Optional[str]]]:
        """``[(step name, failure reason)]`` of failed steps (Req 8.9)."""
        steps = self.steps() if steps is None else steps
        return [(n, self._failure_reason(s)) for n, s in steps.items() if s["status"] == "Failed"]

    def _failure_reason(self, step: Dict[str, Any]) -> Optional[str]:
        """The step's reason, or its processing job's ``ExitMessage`` when it has one.

        A processing container's own error reaches the caller only through
        ``/opt/ml/output/message`` -> ``ExitMessage``; the step's ``FailureReason``
        is then just ``AlgorithmError: , exit code: 1``.
        """
        reason = step.get("failure_reason")
        job_arn = ((step.get("metadata") or {}).get("ProcessingJob") or {}).get("Arn")
        if not job_arn:
            return reason
        try:
            desc = self.sm.describe_processing_job(ProcessingJobName=job_arn.rsplit("/", 1)[-1])
        except Exception as exc:  # noqa: BLE001 -- keep the step's own reason
            _logger.info("could not read %s for its exit message: %r", job_arn, exc)
            return reason
        message = str(desc.get("ExitMessage") or "").strip()
        if not message:
            return reason
        return "%s (%s)" % (message, reason) if reason else message

    def run_status(self, execution_status=None, steps=None) -> RunStatus:
        """The caller-visible ``RunStatus`` for this execution."""
        execution_status = execution_status or self.status()
        if execution_status == "Succeeded":
            return RunStatus.COMPLETED
        if execution_status in TERMINAL:
            return RunStatus.FAILED
        steps = self.steps() if steps is None else steps
        running = [n for n, s in steps.items() if s["status"] in ("Executing", "Starting")]
        for name in running:
            phase = step_phase(name)
            if phase is not None:
                return phase
        return RunStatus.CREATED if not steps else RunStatus.PREPARING_DATA

    def parameters(self) -> Dict[str, str]:
        """The execution's Parameters (``RunId``, ``ConfigUri``, ``TargetModel``)."""
        out: Dict[str, str] = {}
        kwargs: Dict[str, Any] = {"PipelineExecutionArn": self.execution_arn}
        while True:
            resp = self.sm.list_pipeline_parameters_for_execution(**kwargs)
            for param in resp.get("PipelineParameters", []):
                out[param.get("Name")] = param.get("Value")
            if not isinstance(resp.get("NextToken"), str) or not resp["NextToken"]:
                return out
            kwargs["NextToken"] = resp["NextToken"]

    def run_prefix(self, params=None) -> Optional[str]:
        """``s3://.../prompt-optimization/<run id>/``: the parent of ``ConfigUri``.

        None for a run started before the one-prefix layout (S9).
        """
        params = self.parameters() if params is None else params
        config = str(params.get("ConfigUri") or "").rstrip("/")
        if not config.endswith("/config") or "/prompt-optimization/" not in config:
            return None
        return config[: -len("config")]

    def results_document(self, steps=None, primary_metric=None, params=None):
        """``results.json`` plus the eval part read from the eval steps (S12).

        Falls back to ``summary.json`` for a run that wrote no ``results.json``.
        """
        from .results import RESULTS_FILE, with_evaluation

        steps = self.steps() if steps is None else steps
        prefix = self.run_prefix(params)
        document = None
        if prefix:
            bucket, key = _split_s3(prefix + RESULTS_FILE)
            try:
                body = self.s3.get_object(Bucket=bucket, Key=key)["Body"].read()
                document = json.loads(body)
            except Exception as exc:  # noqa: BLE001 -- older run or not written yet
                _logger.info("results: no %s at %s: %r", RESULTS_FILE, prefix, exc)
        if document is None:
            document = _document_from_summary(self.summary(steps), self.execution_arn)
        return with_evaluation(
            document, self.eval_scores(primary_metric, steps), self.eval_job_arns(steps)
        )

    # --- step outputs ------------------------------------------------------ #
    def state_output_uri(self, step_name: str, output_name: str = "state", steps=None) -> str:
        """The S3 URI of a ProcessingStep's output, from its job (``DescribeProcessingJob``)."""
        steps = self.steps() if steps is None else steps
        meta = (steps.get(canonical_step_name(step_name)) or {}).get("metadata") or {}
        job_arn = (meta.get("ProcessingJob") or {}).get("Arn")
        if not job_arn:
            raise RuntimeError("[PySDK Error] step %s has no processing job yet" % step_name)
        job = self.sm.describe_processing_job(ProcessingJobName=job_arn.split("/")[-1])
        for output in (job.get("ProcessingOutputConfig") or {}).get("Outputs", []):
            if output.get("OutputName") == output_name:
                return output["S3Output"]["S3Uri"]
        raise RuntimeError("[PySDK Error] step %s has no %r output" % (step_name, output_name))

    def state_file(self, step_name: str, file_name: str, steps=None) -> Dict[str, Any]:
        """A step's state JSON (``prep.json`` / ``optimize.json`` / ``summary.json``)."""
        uri = self.state_output_uri(step_name, steps=steps).rstrip("/") + "/" + file_name
        bucket, key = _split_s3(uri)
        return json.loads(self.s3.get_object(Bucket=bucket, Key=key)["Body"].read())

    def summary(self, steps=None) -> Dict[str, Any]:
        """``finalize``'s ``summary.json`` (Req 8.4)."""
        return self.state_file(FINALIZE, "summary.json", steps=steps)

    def eval_job_arns(self, steps=None) -> Dict[str, str]:
        """``{"initial": arn, "optimized": arn}`` from the eval steps' ``Job`` metadata.

        Only the eval steps the run has.
        """
        steps = self.steps() if steps is None else steps
        out = {}
        for key, step_name in EVAL_STEPS.items():
            meta = (steps.get(step_name) or {}).get("metadata") or {}
            arn = (meta.get("Job") or {}).get("Arn")
            if arn:
                out[key] = arn
        return out

    def eval_scores(self, primary_metric=None, steps=None) -> Dict[str, Dict[str, Any]]:
        """Normalized held-out scores of each finished eval job.

        They are read the way ``GenAIEvaluationJob.scores()`` reads them (the job's
        ``_scores.json``).
        """
        from .evaluation import GenAIEvaluationJob, normalize_scores

        scores = {}
        for key, arn in self.eval_job_arns(steps).items():
            try:
                desc = self.sm.describe_job(
                    JobName=arn.split("/")[-1], JobCategory=GENAI_JOB_CATEGORY
                )
                document = desc.get("JobConfigDocument") or "{}"
                if isinstance(document, str):
                    document = json.loads(document)
                output = (document.get("OutputDataConfig") or {}).get("S3OutputPath")
                if not output:
                    continue
                reader = GenAIEvaluationJob(
                    role_arn="",
                    criteria_arn="",
                    dataset_s3uri="",
                    output_s3_base=output,
                    region=self.region,
                    bedrock_model_id="unused",
                )
                reader.output_s3 = output
                scores[key] = normalize_scores(reader.scores(), reader.criteria(), primary_metric)
            except Exception as exc:  # noqa: BLE001 -- a missing score is not fatal
                _logger.warning("results: no scores for %s (%s): %r", key, arn, exc)
        return scores


def _document_from_summary(summary: Dict[str, Any], execution_arn: str) -> Dict[str, Any]:
    """A ``results.json``-shaped record from a pre-S12 run's ``summary.json``."""
    return {
        "run_id": None,
        "pipeline_execution_arn": execution_arn,
        "apo_job_arn": summary.get("apo_job_arn"),
        "initial_prompt_version_arn": summary.get("initial_prompt_version_arn"),
        "optimized_prompt": {
            "text": "",
            "parts": {},
            "variables": [],
            "prompt_version_arn": summary.get("optimized_prompt_version_arn"),
            "target_model": None,
            "apo_train_score": None,
            "apo_initial_score": None,
        },
        "evaluated": ["initial", "optimized"],
    }


def _region_of(arn: str) -> str:
    parts = str(arn).split(":")
    return parts[3] if len(parts) > 3 and parts[3] else "us-west-2"
