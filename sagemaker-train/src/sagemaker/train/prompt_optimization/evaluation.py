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
"""Held-out evaluation (Decision 6): the gen-2 ``GenAIEvaluation`` job.

Scoring is delegated to the SageMaker gen-2 ``GenAIEvaluation`` service, one job per
prompt (the pipeline's ``EvaluateInitial`` / ``EvaluateOptimized`` steps). This module
holds the dataset writer (:func:`render_and_upload`), the job wrapper
(:class:`GenAIEvaluationJob`) and the score mapping (:func:`normalize_scores`).
"""

from __future__ import absolute_import

import json
import logging
import re
import time
import uuid
from typing import Any, Dict, List, Optional

from .prompt_template import _VAR_RE, PromptTemplate

_logger = logging.getLogger(__name__)

# gen-2 GenAIEvaluation jobs use the default SageMaker client (like GenAIEvaluator),
# so they land on the caller's plane: prod, or whatever AWS_ENDPOINT_URL_SAGEMAKER
# points at. The project's criteria, MLflow app and leaderboard live on that plane.
GENAI_JOB_CATEGORY = "GenAIEvaluation"
GENAI_SCHEMA_VERSION = "1.0.0"
_GENAI_TERMINAL = {"Completed", "Failed", "Stopped", "DeleteFailed"}


# --------------------------------------------------------------------------- #
# Gen-2 GenAIEvaluation path (Decision 6)
#
# Evaluation delegates scoring to the SageMaker gen-2 ``GenAIEvaluation``
# service; the SDK does not score responses itself. In *candidate* mode the
# service invokes the candidate (a SageMaker endpoint or a Bedrock model) using
# each dataset row's ``system`` prompt + ``query``, grades the response against
# the row's reference / the criteria, writes ``_scores.json`` plus the criteria
# verdict (``_criteria.json``, or the run summary record for an EvaluationCriteria
# v0.1.0 document) to S3, logs an MLflow run, and (via provenance tags) ingests a
# leaderboard row.
#
# This chain was validated live end-to-end (see the team's eval-wiring writeup):
# Bedrock *and* SageMaker-endpoint candidates, CLI *and* code paths, with the
# MLflow run + leaderboard row confirmed. ``prompt`` never appears in the job
# payload -- it travels in the uploaded dataset's rows (``system`` + ``query``),
# which is what ``render_and_upload`` produces (one dataset per prompt-under-test).
# --------------------------------------------------------------------------- #


def normalize_scores(
    scores_json: Dict[str, Any],
    criteria_json: Optional[Dict[str, Any]] = None,
    primary_metric: Optional[str] = None,
) -> Dict[str, Any]:
    """Map a gen-2 ``_scores.json`` (+ optional criteria verdict) to the per-prompt score shape.

    This is the shape the results read (``quality`` and the verdict fields).

    ``_scores.json`` is keyed by task/metric name, each a dict with a ``mean``::

        {"correctness": {"mean": 2.0, "stderr": 0.0, "correctness": 2.0}}

    ``quality`` is the primary metric's mean (``primary_metric`` when it is
    present, else the first task). ``criteria_json`` is the verdict
    :meth:`GenAIEvaluationJob.criteria` returns: ``_criteria.json`` for an
    EvaluationCriteria v2.0.0 document, or the run summary record for a v0.1.0
    document. Either is mapped onto ``passed`` / ``pass_rate`` / ``n`` /
    ``unevaluable`` / ``criteria_metrics``.
    """
    metrics = {
        task: stats["mean"]
        for task, stats in (scores_json or {}).items()
        if isinstance(stats, dict) and "mean" in stats
    }
    if primary_metric and primary_metric in metrics:
        primary = primary_metric
    else:
        primary = next(iter(metrics), None)
    out: Dict[str, Any] = {
        "quality": metrics.get(primary) if primary else None,
        "metrics": metrics,
        "primary_metric": primary,
    }
    if criteria_json and isinstance(criteria_json.get("attributes"), dict):
        out.update(_run_summary_verdict(criteria_json["attributes"]))
    elif criteria_json:
        counts = criteria_json.get("rowCounts") or {}
        out["passed"] = criteria_json.get("passed")
        out["pass_rate"] = criteria_json.get("passRate")
        out["n"] = counts.get("total")
        out["unevaluable"] = counts.get("unevaluable")
        # The service leaves passRate null when any row could not be graded (e.g.
        # one judge call failed). The passed count is still there, so report
        # passed / total rather than losing the number.
        if out["pass_rate"] is None and counts.get("total") and counts.get("passed") is not None:
            out["pass_rate"] = counts["passed"] / counts["total"]
        # Per-metric means of a custom scorer (its _scores.json carries only the
        # aggregate under the task name).
        if isinstance(criteria_json.get("jobMetrics"), dict):
            out["criteria_metrics"] = dict(criteria_json["jobMetrics"])
    return out


def _run_summary_verdict(attributes: Dict[str, Any]) -> Dict[str, Any]:
    """Map an EvaluationCriteria v0.1.0 run summary record's attributes to verdict fields.

    These are the verdict fields ``normalize_scores`` reports.

    ``passed`` is True for a ``PASS`` verdict, False for ``FAIL``, and None for
    ``NOT_EVALUABLE`` or ``NONE`` (a criteria without BenchmarkPassConditions has no
    verdict). The record carries sample counts, not a pass rate. ``pass_rate`` is the
    samples that passed their PerSamplePassConditions over the samples that could be
    decided (passed + failed), as the criteria counts a pass rate: a sample that
    could not be evaluated counts toward ``n`` and ``unevaluable``, not the rate.
    It is None when the criteria has no PerSamplePassConditions or no sample could be
    decided. ``criteria_metrics`` holds each scorer metric's mean and each
    MetricAggregation, by name.
    """
    # Imported here, as pipeline_graph does, so importing this module does not load
    # the evaluator stack.
    from sagemaker.train.evaluate.genai_evaluator import strip_run_summary_prefix

    attrs = strip_run_summary_prefix(attributes)
    verdict = attrs.get("verdict")
    passed_samples = attrs.get("samples.passed")
    failed_samples = attrs.get("samples.failed")
    decided = (passed_samples or 0) + (failed_samples or 0)
    out: Dict[str, Any] = {
        "verdict": verdict,
        "passed": {"PASS": True, "FAIL": False}.get(verdict),
        "n": attrs.get("samples.total"),
        "unevaluable": attrs.get("samples.not_evaluable"),
        "pass_rate": (passed_samples / decided if passed_samples is not None and decided else None),
    }
    if attrs.get("explanation"):
        out["explanation"] = attrs["explanation"]
    criteria_metrics: Dict[str, Any] = {}
    for name, value in attrs.items():
        if name.startswith("metric.") and name.endswith(".mean"):
            criteria_metrics[name[len("metric.") : -len(".mean")]] = value
        elif name.startswith("aggregation."):
            criteria_metrics[name[len("aggregation.") :]] = value
    if criteria_metrics:
        out["criteria_metrics"] = criteria_metrics
    return out


_TOKEN_RE = re.compile(r"\{\{\s*[a-zA-Z0-9_]+\s*\}\}")


def _fill(text: str, row: Dict[str, Any]) -> str:
    """``text`` with each ``{{var}}`` replaced by ``row[var]`` ("" when absent)."""
    return _VAR_RE.sub(lambda m: str(row.get(m.group(1), "")), text)


def _eval_row(template: PromptTemplate, row: Dict[str, Any], query_field: str) -> Dict[str, Any]:
    """The ``system``/``query`` half of one eval row (see :func:`render_and_upload`)."""
    if len(template.variables) <= 1:
        return {
            "system": _TOKEN_RE.sub("", template.template).strip(),
            "query": row.get(query_field, ""),
        }
    if template.system and not _VAR_RE.search(template.system):
        return {"system": template.system, "query": _fill(template.user, row)}
    return {"query": _fill(template.folded_template(), row)}


def render_and_upload(
    template: PromptTemplate,
    rows: List[Dict[str, Any]],
    key: str,
    ctx: Any,
    reference_field: str = "response",
) -> str:
    """Build the gen-2 eval dataset for one prompt-under-test and upload it to S3.

    Emits the candidate-mode row shape ``{system, query, response}`` where
    ``system`` IS the prompt under test (``template`` -- initial or optimized),
    ``query`` is the row's prompt variable, and ``response`` is the row's
    reference. Returns the ``s3://`` URI to pass as the job's dataset.

    Two row shapes, chosen by the template's variable count:

    * **One variable** (or none): ``system`` is the prompt with its ``{{var}}`` token
      stripped, and ``query`` is the row's ``prompt_variable`` column. The per-row
      input travels only in ``query``, so a literal ``{{input}}`` never reaches the
      model. This is the step-6 baseline layout (prompt in the system turn).
    * **Several variables**: each ``{{var}}`` is filled from the row column of the
      same name, the way ``rows_to_apo_samples`` binds APO's rows, so the eval model
      sees the same inputs APO optimized on. The filled user part is ``query``; a
      variable-free ``system`` part stays in ``system``, else the row has no
      ``system`` key (the prompt is all in the user turn).
    """
    import boto3  # lazy: keep the package import-light / offline

    base = (ctx.s3_base or "").rstrip("/")
    if not base.startswith("s3://"):
        raise ValueError("[PySDK Error] gen-2 eval needs an s3_base ('s3://bucket/prefix')")
    bucket, _, prefix = base[len("s3://") :].partition("/")
    run_id = getattr(ctx, "run_id", None) or "run"
    query_field = getattr(ctx, "prompt_variable", "query")
    if not isinstance(template, PromptTemplate):
        template = PromptTemplate(str(template))

    lines = [
        json.dumps(dict(_eval_row(template, row, query_field), response=row.get(reference_field)))
        for row in rows
    ]
    body = ("\n".join(lines) + "\n").encode() if lines else b""

    from .pipeline_layout import RUN_ROOT

    # Under the run prefix: <s3_base>/prompt-optimization/<run id>/eval/<key>.jsonl
    run_key = "%s/%s/eval/%s.jsonl" % (RUN_ROOT, run_id, key)
    obj_key = "%s/%s" % (prefix.rstrip("/"), run_key) if prefix else run_key
    region = getattr(ctx, "region", None) or "us-west-2"
    boto3.client("s3", region_name=region).put_object(Bucket=bucket, Key=obj_key, Body=body)
    uri = "s3://%s/%s" % (bucket, obj_key)
    _logger.info("EVALUATING: uploaded %d rows for %r -> %s", len(lines), key, uri)
    return uri


class GenAIEvaluationJob:
    """One gen-2 ``GenAIEvaluation`` job: build the payload, submit, poll, read scores.

    Owns the ``CreateJob`` payload directly (rather than the eval team's
    ``GenAIEvaluator``) so it can set ``MlflowConfig`` / ``InferenceParams`` /
    provenance tags and an ``EndpointArn`` candidate -- the knobs the feature needs
    that ``GenAIEvaluator`` does not expose. The candidate is exactly one of
    ``bedrock_model_id`` / ``endpoint_arn``. ``boto3`` is imported lazily.
    """

    def __init__(
        self,
        *,
        role_arn: str,
        criteria_arn: str,
        dataset_s3uri: str,
        output_s3_base: str,
        region: str = "us-west-2",
        endpoint_url: Optional[str] = None,
        bedrock_model_id: Optional[str] = None,
        endpoint_arn: Optional[str] = None,
        inference_params: Optional[Dict[str, Any]] = None,
        judge_model: Optional[str] = None,
        accept_eula: bool = True,
        sample_record_count: Optional[int] = None,
        mlflow_resource_arn: Optional[str] = None,
        tags: Optional[List[Dict[str, str]]] = None,
        job_name_base: str = "apo-eval",
    ):
        if bool(bedrock_model_id) == bool(endpoint_arn):
            raise ValueError("[PySDK Error] pass exactly one of bedrock_model_id / endpoint_arn")
        self.role_arn = role_arn
        self.criteria_arn = criteria_arn
        self.dataset_s3uri = dataset_s3uri
        self.output_s3_base = output_s3_base.rstrip("/")
        self.region = region
        self.endpoint_url = endpoint_url  # None => default client (follows the env)
        self.bedrock_model_id = bedrock_model_id
        self.endpoint_arn = endpoint_arn
        self.inference_params = inference_params
        self.judge_model = judge_model
        self.accept_eula = accept_eula
        self.sample_record_count = sample_record_count
        self.mlflow_resource_arn = mlflow_resource_arn
        self.tags = tags or []
        self.job_name_base = job_name_base
        self.job_name: Optional[str] = None
        self.job_arn: Optional[str] = None
        self.output_s3: Optional[str] = None
        self._sm = None

    def _client(self, service, endpoint_url=None):
        import boto3  # lazy

        if service == "sagemaker":
            from sagemaker.core.utils.utils import SageMakerClient

            kwargs = {"endpoint_url": endpoint_url} if endpoint_url else {}
            return SageMakerClient(region_name=self.region, **kwargs).sagemaker_client
        if endpoint_url:
            return boto3.client(service, region_name=self.region, endpoint_url=endpoint_url)
        return boto3.client(service, region_name=self.region)

    def _model_block(self) -> Dict[str, Any]:
        if self.endpoint_arn:
            return {
                "InferenceProvider": "SAGEMAKER",
                "ModelIdentity": {"EndpointArn": self.endpoint_arn},
            }
        block: Dict[str, Any] = {
            "InferenceProvider": "BEDROCK",
            "ModelIdentity": {"ModelId": self.bedrock_model_id},
        }
        if self.inference_params:
            block["InferenceParams"] = {k: str(v) for k, v in self.inference_params.items()}
        return block

    def build_config(self) -> Dict[str, Any]:
        """Build the job configuration dict for the ``CreateJob`` request."""
        candidate: Dict[str, Any] = {"Models": [self._model_block()]}
        if self.accept_eula is not None:
            candidate["AcceptEula"] = self.accept_eula
        method: Dict[str, Any] = {"EvaluationCriteria": self.criteria_arn}
        if self.judge_model:
            method["JudgeModelConfig"] = {"ModelIdentity": {"ModelId": self.judge_model}}
        dataset: Dict[str, Any] = {
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": self.dataset_s3uri}}
        }
        out: Dict[str, Any] = {"S3OutputPath": self.output_s3}
        if self.mlflow_resource_arn:
            out["MlflowConfig"] = {"MlflowResourceArn": self.mlflow_resource_arn}
        config: Dict[str, Any] = {
            "EvaluationCandidate": candidate,
            "EvaluationMethod": method,
            "EvaluationDataset": dataset,
            "OutputDataConfig": out,
        }
        if self.sample_record_count:
            config["SamplingConfig"] = {"MaxRecords": self.sample_record_count}
        return config

    def submit(self, name: Optional[str] = None) -> "GenAIEvaluationJob":
        """Submit the eval job, named ``name`` or else a generated name, and return it."""
        self.job_name = name or "%s-%d-%s" % (
            self.job_name_base,
            int(time.time()),
            uuid.uuid4().hex[:6],
        )
        # Scope output per job so scores() reads only this job's run-* dirs.
        self.output_s3 = "%s/%s" % (self.output_s3_base, self.job_name)
        if self._sm is None:
            self._sm = self._client("sagemaker", endpoint_url=self.endpoint_url)
        request: Dict[str, Any] = {
            "JobName": self.job_name,
            "RoleArn": self.role_arn,
            "JobCategory": GENAI_JOB_CATEGORY,
            "JobConfigSchemaVersion": GENAI_SCHEMA_VERSION,
            "JobConfigDocument": json.dumps(self.build_config()),
        }
        if self.tags:
            request["Tags"] = self.tags
        resp = self._sm.create_job(**request)
        self.job_arn = resp["JobArn"]
        _logger.info("EVALUATING: submitted gen-2 eval job %s", self.job_arn)
        return self

    def describe(self, name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Describe a job by name; return None if it does not exist yet."""
        from botocore.exceptions import ClientError

        if self._sm is None:
            self._sm = self._client("sagemaker", endpoint_url=self.endpoint_url)
        job_name = name or self.job_name
        try:
            return self._sm.describe_job(JobName=job_name, JobCategory=GENAI_JOB_CATEGORY)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in ("ResourceNotFound", "ResourceNotFoundException"):
                return None
            raise

    def resolve(self, base_name: str, max_attempts: int = 3) -> "GenAIEvaluationJob":
        """Idempotently bind to a usable existing job, or submit a new one.

        Uses a DETERMINISTIC name per (run, prompt) so a crash between submit and
        persistence can't spawn a duplicate -- describe-by-name finds the prior job
        on a re-run. A completed or in-progress job is reused as-is; a
        terminally-FAILED job is skipped to the next attempt name and resubmitted
        (rather than re-attached, which would hang waiting on a dead job).
        """
        for attempt in range(1, max_attempts + 1):
            name = base_name if attempt == 1 else "%s-r%d" % (base_name, attempt)
            desc = self.describe(name)
            if desc is None:
                return self.submit(name)
            status = desc.get("JobStatus")
            if status == "Completed" or status not in _GENAI_TERMINAL:
                self.job_name = name
                self.job_arn = desc.get("JobArn")
                self.output_s3 = "%s/%s" % (self.output_s3_base, name)
                _logger.info("EVALUATING: reusing gen-2 eval job %s (%s)", name, status)
                return self
            _logger.info("EVALUATING: prior eval job %s is %s; resubmitting", name, status)
        raise RuntimeError(
            "[PySDK Error] gen-2 eval exhausted %d attempts for %s (all terminal-failed)"
            % (max_attempts, base_name)
        )

    def wait(self, poll: int = 30, timeout: int = 1800) -> "GenAIEvaluationJob":
        """Poll until the job reaches a terminal status and return it; raise if it did not complete."""
        if self._sm is None:
            self._sm = self._client("sagemaker", endpoint_url=self.endpoint_url)
        deadline = time.time() + timeout
        while True:
            r = self._sm.describe_job(JobName=self.job_name, JobCategory=GENAI_JOB_CATEGORY)
            status = r.get("JobStatus")
            if status in _GENAI_TERMINAL:
                if status != "Completed":
                    raise RuntimeError(
                        "[PySDK Error] gen-2 eval job %s ended %s: %s"
                        % (self.job_name, status, r.get("FailureReason"))
                    )
                return self
            if time.time() > deadline:
                raise TimeoutError(
                    "[PySDK Error] gen-2 eval job %s still %s" % (self.job_name, status)
                )
            time.sleep(poll)

    def _read_json(self, suffix: str) -> Optional[Dict[str, Any]]:
        """Read the newest ``run-*/eval_results/<suffix>`` object under the job output."""
        s3 = self._client("s3")
        bucket, _, prefix = self.output_s3[len("s3://") :].partition("/")
        prefix = prefix.rstrip("/") + "/"
        best = None
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/eval_results/" + suffix) and "/run-" in key:
                    if best is None or obj["LastModified"] > best["LastModified"]:
                        best = obj
        if best is None:
            return None
        body = s3.get_object(Bucket=bucket, Key=best["Key"])["Body"].read()
        return json.loads(body)

    def scores(self) -> Dict[str, Any]:
        """Read the job's ``_scores.json``; raise ``FileNotFoundError`` when there is none."""
        scores = self._read_json("_scores.json")
        if scores is None:
            raise FileNotFoundError("[PySDK Error] no _scores.json under %s" % self.output_s3)
        return scores

    def criteria(self) -> Optional[Dict[str, Any]]:
        """The criteria verdict; None if absent.

        ``_criteria.json`` for an EvaluationCriteria v2.0.0 document, else the run
        summary record (``_run_summary_record.json``) a v0.1.0 document's run writes
        in its place.
        """
        verdict = self._read_json("_criteria.json")
        if verdict is None:
            verdict = self._read_json("_run_summary_record.json")
        return verdict
