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
"""APO backends: how the ``optimize`` step talks to Bedrock APO.

``EchoAPOBackend`` is the mock ``optimize`` step (no Bedrock call); ``BedrockAPOBackend``
submits a real ``CreateAdvancedPromptOptimizationJob`` and waits for it. ``boto3`` is
imported lazily inside the real backend so nothing network-y loads at import time.
"""

from __future__ import absolute_import

import abc
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)

_APO_JSONL_VERSION = "bedrock-2026-05-14"
_TERMINAL = {"Completed", "PartiallyCompleted", "Failed", "Stopped", "Expired"}
# Terminal states whose results JSONL is readable. PartiallyCompleted means some
# template/model entries failed; ``_read_output`` uses the first SUCCESS entry.
_SUCCEEDED = {"Completed", "PartiallyCompleted"}
# A real APO job over 100 samples can run for over an hour (Bedrock docs).
DEFAULT_APO_TIMEOUT_S = 4 * 3600


def _canonical_status(raw: Optional[str]) -> str:
    """Map an APO job status onto the API's CamelCase enum, case-insensitively."""
    lookup = {name.upper(): name for name in _TERMINAL | {"InProgress", "Stopping"}}
    key = (raw or "InProgress").replace("_", "").upper()
    return lookup.get(key, raw or "InProgress")


def apo_inference_config(ctx) -> dict:
    """The ``inferenceConfig`` for the APO job's target model (D1).

    ``temperature`` is always sent (the caller's, else 0) so the target's answers
    stay repeatable. ``maxTokens`` is sent only when the caller set ``max_tokens``:
    APO also applies it to its own optimizer model, which writes each rewrite as a
    long edit block (about 1-3k output tokens), so unset leaves both models on their
    own limits. A small set value cuts every rewrite off and APO returns the initial
    prompt unchanged; ``contract_rules.check_decoding`` warns below 4000.
    """
    from .context import apo_temperature

    config = {"temperature": apo_temperature(ctx)}
    if getattr(ctx, "max_tokens", None) is not None:
        config["maxTokens"] = int(ctx.max_tokens)
    return config


def apo_client_token(run_id: Optional[str], replaces: Optional[str] = None) -> str:
    """Idempotency token for ``CreateAdvancedPromptOptimizationJob``.

    Stable per run, so a retried submit returns the job the first attempt created.
    A resubmit after a terminally-failed job salts the token with that job's id, so
    it creates a new job instead of getting the failed one back. Fits the API's
    ``[a-zA-Z0-9]([-a-zA-Z0-9]{0,254}[a-zA-Z0-9])?`` pattern.
    """
    raw = "apo-%s" % (run_id or "run")
    if replaces:
        raw += "-after-%s" % str(replaces).split("/")[-1]
    token = re.sub(r"[^a-zA-Z0-9-]", "-", raw)[:256]
    return token.strip("-") or "apo-run"


def create_apo_job(create, ctx, **request):
    """``create(**request)`` with the managed policy's tags.

    The tags are the marker, the run id and the project id, in Bedrock's ``[{key, value}]`` form.
    The policy requires them on ``CreateAdvancedPromptOptimizationJob`` and admits no other key, so
    the caller's tags stay off the job (they go on the SageMaker resources instead).
    """
    from .tags import as_bedrock_list, policy_tags

    return create(**dict(request, tags=as_bedrock_list(policy_tags(ctx))))


RESULTS_FILE = "advanced_prompt_optimization_results.jsonl"


def _split_s3(uri: str):
    rest = str(uri)[len("s3://") :]
    bucket, _, key = rest.partition("/")
    return bucket, key


def apo_input_doc(ctx, samples=None, grader=None) -> Dict[str, Any]:
    """The APO input document (one JSONL line) for ``ctx``."""
    samples = samples if samples is not None else list(getattr(ctx, "apo_samples", []) or [])
    if not samples:
        raise ValueError("[PySDK Error] no evaluation samples for APO")
    doc = {
        "version": _APO_JSONL_VERSION,
        "templateId": "%s-apo" % ctx.project_name,
        "promptTemplate": ctx.prompt.to_apo_template("v1"),
        "evaluationSamples": samples,
    }
    doc.update(grader or getattr(ctx, "grader_fields", {}) or {})
    return doc


def write_apo_input(
    ctx, s3, input_uri: str, samples=None, grader=None, expected_owner: Optional[str] = None
) -> str:
    """Write APO's ``input.jsonl`` for ``ctx`` to ``input_uri``; return the URI.

    Shared by the real backend and the pipeline's ``prep`` step, so both send APO
    the same document.
    """
    bucket, key = _split_s3(input_uri)
    kwargs = {"ExpectedBucketOwner": expected_owner} if expected_owner else {}
    body = (json.dumps(apo_input_doc(ctx, samples, grader)) + "\n").encode()
    s3.put_object(Bucket=bucket, Key=key, Body=body, **kwargs)
    return input_uri


def apo_results_key(output_uri: str, job_arn: str):
    """``(bucket, key)`` of the results JSONL APO writes for ``job_arn``.

    Layout (confirmed against a real completed job):
        <output prefix><jobId>/advanced_prompt_optimization_results.jsonl
    """
    bucket, prefix = _split_s3(output_uri)
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return bucket, "%s%s/%s" % (prefix, str(job_arn).split("/")[-1], RESULTS_FILE)


def read_apo_output(s3, job_arn: str, output_uri: str, expected_owner: Optional[str] = None):
    """Read the APO results JSONL and map it onto ``(optimized_template, scores)``.

    One code path for the real APO output and the mock's (Req 2.4). Raises if the
    output is missing or every entry failed.
    """
    bucket, key = apo_results_key(output_uri, job_arn)
    kwargs = {"ExpectedBucketOwner": expected_owner} if expected_owner else {}
    try:
        body = s3.get_object(Bucket=bucket, Key=key, **kwargs)["Body"].read().decode()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "[PySDK Error] APO output not found at s3://%s/%s: %r" % (bucket, key, exc)
        )
    lines = body.strip().splitlines()
    if not lines:
        raise RuntimeError("[PySDK Error] APO output is empty: %s" % key)
    doc = json.loads(lines[0])
    results = doc.get("promptOptimizationResults") or []
    if not results:
        raise RuntimeError("[PySDK Error] APO output has no results: %s" % key)
    # PartiallyCompleted jobs can carry failed entries; use the first SUCCESS one.
    first = next((r for r in results if r.get("status") == "SUCCESS"), None)
    if first is None:
        raise RuntimeError(
            "[PySDK Error] APO optimization entry failed: %s"
            % results[0].get("failureReason", "unknown")
        )
    orig_m = first.get("originalPromptMetrics", {})
    opt_m = first.get("optimizedPromptMetrics", {})
    scores = {
        "initial": {"quality": orig_m.get("averageScore")},
        "optimized": {"quality": opt_m.get("averageScore")},
        "metric_label": doc.get("customEvaluationMetricLabel"),
        "original_metrics": orig_m,
        "optimized_metrics": opt_m,
    }
    return first.get("optimizedPromptTemplate"), scores


@dataclass
class OptimizeResult:
    """What a backend returns from a single APO run."""

    apo_job_arn: Optional[str] = None
    apo_input_s3: Optional[str] = None
    apo_output_s3: Optional[str] = None
    job_status: Optional[str] = None
    optimized_template: Optional[str] = None
    scores: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


class APOBackend(abc.ABC):
    """Runs one APO optimization for a run context."""

    @abc.abstractmethod
    def optimize(self, ctx: "Any", on_submit=None) -> OptimizeResult:
        """Submit (and optionally await) an APO job for ``ctx``."""


class EchoAPOBackend(APOBackend):
    """Mock backend: makes NO Bedrock ``CreateAdvancedPromptOptimizationJob`` call.

    It returns the initial prompt unchanged, so a downstream A/B evaluates the same prompt twice.

    Used for end-to-end wiring tests where APO itself is out of scope (e.g. the model
    is not APO-eligible, or we only want to exercise provision -> publish -> gen-2
    eval -> leaderboard). Selected by ``optimize_step="mock"`` (also chosen for
    ``apo_mock=True`` / ``offline=True``).

    With ``output_s3`` set (the pipeline's mock ``optimize`` step), it also writes an
    output with the real APO layout under that prefix, holding the initial prompt as
    the optimized prompt (Req 2.2), so ``finalize`` reads it through
    :func:`read_apo_output` like real output. The initial prompt is read from the APO
    input document at ``input_s3`` when given (what real APO would read), else from
    ``ctx.prompt``.
    """

    def __init__(self, output_s3: Optional[str] = None, input_s3: Optional[str] = None, s3=None):
        self.output_s3 = output_s3
        self.input_s3 = input_s3
        self._s3 = s3

    def _client(self, region):
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3", region_name=region)
        return self._s3

    def optimize(self, ctx, on_submit=None) -> OptimizeResult:
        """Return the initial prompt as the optimized one, without calling Bedrock."""
        region = ctx.region or "us-west-2"
        account = getattr(ctx, "account", None) or "000000000000"
        run_id = getattr(ctx, "run_id", None) or "run"
        initial = ctx.prompt.template if getattr(ctx, "prompt", None) else None
        job_arn = "arn:aws:bedrock:%s:%s:advanced-prompt-optimization-job/echo-%s" % (
            region,
            account,
            run_id,
        )
        _logger.info("OPTIMIZING (echo mock): returning initial prompt unchanged for %s", ctx.model)
        if on_submit:
            on_submit(job_arn)  # same persist-the-ARN contract the real backend honors
        if self.output_s3:
            s3 = self._client(region)
            if self.input_s3:
                bucket, key = _split_s3(self.input_s3)
                line = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode()
                initial = json.loads(line.strip().splitlines()[0])["promptTemplate"]
            doc = {
                "promptOptimizationResults": [
                    {
                        "status": "SUCCESS",
                        "optimizedPromptTemplate": initial,
                        "originalPromptMetrics": {},
                        "optimizedPromptMetrics": {},
                    }
                ]
            }
            bucket, key = apo_results_key(self.output_s3, job_arn)
            # Overwritten on a retry: the step is idempotent.
            s3.put_object(Bucket=bucket, Key=key, Body=(json.dumps(doc) + "\n").encode())
        return OptimizeResult(
            apo_job_arn=job_arn,
            apo_input_s3=self.input_s3,
            apo_output_s3=self.output_s3,
            job_status="Completed",
            optimized_template=initial,
            scores={},
        )


class BedrockAPOBackend(APOBackend):
    """Real backend: build input JSONL -> S3 -> CreateAdvancedPromptOptimizationJob.

    Then poll GetAdvancedPromptOptimizationJob and read the output prefix.

    The target modelId is ``ctx.target_ref.identifier`` when an endpoint/component
    was resolved (a SageMaker endpoint or inference-component ARN, which the prod
    Bedrock control plane accepts), otherwise ``ctx.model`` (a Bedrock model id).

    Submission is idempotent: ``clientToken`` is derived from the run id (and the
    failed job it replaces, on a resubmit), so a step retried after a crash between
    ``CreateAdvancedPromptOptimizationJob`` and persisting the ARN gets the same job
    back instead of a second billed one.

    Samples and the S3 bucket are injected here because dataset preparation
    (PREPARING_DATA) is still a stub; wire this to the real DataSet later.

    Args:
        samples: APO ``evaluationSamples`` entries, e.g.
            ``[{"inputVariables": [{"ticket": "..."}], "referenceResponse": "billing"}]``.
        bucket: S3 bucket for input/output (must exist).
        region: AWS region.
        grader: optional APO grader fields merged into the input doc
            (``steeringCriteria`` / ``customLLMJConfig`` / ``evaluationMetricLambdaArn``
            + ``customEvaluationMetricLabel``). Empty => APO's default judge.
        poll / timeout_s / interval_s: await behavior. poll=False just submits.
        existing_job_arn: reuse a job instead of creating one (read-only path).
        endpoint_url: Bedrock control-plane endpoint override (None => the regional
            prod endpoint, or ``AWS_ENDPOINT_URL_BEDROCK`` when set). Only needed to
            test against a pre-release Bedrock stage.
        prefix: key prefix inside ``bucket`` (the run's ``s3_base`` prefix); the
            job's files go to ``<prefix>/apo/<run_id>/``.
    """

    def __init__(
        self,
        bucket: str,
        samples: Optional[List[Dict[str, Any]]] = None,
        region: str = "us-west-2",
        grader: Optional[Dict[str, Any]] = None,
        input_key: str = "apo/input.jsonl",
        output_prefix: str = "apo/out/",
        poll: bool = True,
        timeout_s: int = DEFAULT_APO_TIMEOUT_S,
        interval_s: int = 30,
        max_interval_s: int = 120,
        existing_job_arn: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        prefix: str = "",
    ):
        self.samples = samples
        self.bucket = bucket
        self.prefix = prefix or ""
        self.region = region
        self.grader = grader or {}
        self.input_key = input_key
        self.output_prefix = output_prefix
        self.poll = poll
        self.timeout_s = timeout_s
        self.interval_s = interval_s
        self.max_interval_s = max_interval_s
        self.existing_job_arn = existing_job_arn
        self.endpoint_url = endpoint_url

    def optimize(self, ctx, on_submit=None) -> OptimizeResult:
        """Run one APO job end to end (needs ``poll=True``): submit it, wait for it and read the output."""
        if not self.poll:
            raise ValueError("[PySDK Error] inline optimize requires poll=True")
        import boto3  # lazy: keep the package import-light / offline

        s3 = boto3.client("s3", region_name=self.region)
        bedrock = (
            boto3.client("bedrock", region_name=self.region, endpoint_url=self.endpoint_url)
            if self.endpoint_url
            else boto3.client("bedrock", region_name=self.region)
        )
        if self.endpoint_url:
            _logger.info("OPTIMIZING: Bedrock control plane %s", self.endpoint_url)
        account = boto3.client("sts", region_name=self.region).get_caller_identity()["Account"]

        run_id = getattr(ctx, "run_id", None) or "run"
        # Under the run's s3_base prefix (not the bucket root), next to the rest of
        # the run's files, so a role scoped to the project prefix can write them.
        root = "%s/" % self.prefix.strip("/") if self.prefix.strip("/") else ""
        input_key = "%sapo/%s/input.jsonl" % (root, run_id)
        output_prefix = "%sapo/%s/out/" % (root, run_id)
        input_uri = "s3://%s/%s" % (self.bucket, input_key)
        output_uri = "s3://%s/%s" % (self.bucket, output_prefix)
        model_id = ctx.target_ref.identifier if ctx.target_ref else ctx.model

        # Resume: reuse a job already submitted for this run rather than resubmit.
        job_arn = self.existing_job_arn or getattr(ctx, "apo_job_arn", None)
        replaces = None  # the terminally-failed job a resubmit replaces (token salt)
        if job_arn and not self.existing_job_arn:
            # Carried over from a prior attempt: resubmit only if it failed terminally
            # (a transient describe error keeps the ARN; _await rides transients out).
            try:
                prior = bedrock.get_advanced_prompt_optimization_job(jobIdentifier=job_arn).get(
                    "jobStatus"
                )
            except Exception:  # noqa: BLE001
                prior = None
            if prior in ("Failed", "Stopped", "Expired"):
                _logger.info("OPTIMIZING: prior job %s is %s; resubmitting", job_arn, prior)
                replaces = job_arn
                job_arn = None
        if not job_arn:
            write_apo_input(
                ctx,
                s3,
                input_uri,
                samples=self.samples,
                grader=self.grader or None,
                expected_owner=account,
            )
            from .pipeline_layout import apo_job_base_name, apo_resubmit_name

            # APO job names are unique per account: a resubmit needs its own name.
            job_name = apo_job_base_name(ctx.project_name, run_id)
            if replaces is not None:
                job_name = apo_resubmit_name(job_name, replaces)
            resp = create_apo_job(
                bedrock.create_advanced_prompt_optimization_job,
                ctx,
                jobName=job_name,
                clientToken=apo_client_token(run_id, replaces),
                inputConfig={"s3Uri": input_uri},
                outputConfig={"s3Uri": output_uri},
                modelConfigurations=[
                    {"modelId": model_id, "inferenceConfig": apo_inference_config(ctx)}
                ],
            )
            job_arn = resp["jobArn"]
            _logger.info("OPTIMIZING: submitted APO job %s (target=%s)", job_arn, model_id)
            if on_submit:
                on_submit(job_arn)  # persist the ARN so a crash mid-poll can resume it

        status = self._await(bedrock, job_arn)  # raises unless Completed/PartiallyCompleted
        optimized, scores = self._read_output(s3, job_arn, output_prefix, account)
        return OptimizeResult(
            apo_job_arn=job_arn,
            apo_input_s3=input_uri,
            apo_output_s3=output_uri,
            job_status=status,
            optimized_template=optimized,
            scores=scores,
        )

    def _await(self, bedrock, job_arn: str) -> str:
        """Poll until the job is Completed or PartiallyCompleted and return that status.

        Raise on any other terminal state or on timeout (stopping the job). APO emits no EventBridge
        events, so we poll with exponential backoff (``interval_s`` growing to ``max_interval_s``).
        Status is compared case-insensitively (the API returns ``Completed``; some callers saw
        ``COMPLETED``).
        """
        deadline = time.time() + self.timeout_s
        transient = 0
        delay = self.interval_s
        while time.time() < deadline:
            try:
                resp = bedrock.get_advanced_prompt_optimization_job(jobIdentifier=job_arn)
            except Exception as exc:  # noqa: BLE001 -- ride out throttles / blips
                transient += 1
                if transient >= 5:
                    raise
                _logger.warning("OPTIMIZING: transient describe error %d/5: %r", transient, exc)
                time.sleep(delay)
                delay = min(delay * 1.5, self.max_interval_s)
                continue
            transient = 0
            raw = resp.get("jobStatus", "InProgress")
            status = _canonical_status(raw)
            if status in _SUCCEEDED:
                _logger.info("OPTIMIZING: job %s %s", job_arn, status)
                return status
            if status in _TERMINAL:
                raise RuntimeError(
                    "[PySDK Error] APO job %s ended %s: %s"
                    % (job_arn, status, resp.get("failureMessage", ""))
                )
            time.sleep(delay)
            delay = min(delay * 1.5, self.max_interval_s)
        try:
            bedrock.stop_advanced_prompt_optimization_job(jobIdentifier=job_arn)
        except Exception:  # noqa: BLE001 -- best-effort stop on timeout
            pass
        raise TimeoutError(
            "[PySDK Error] APO job %s not terminal after %ss" % (job_arn, self.timeout_s)
        )

    def _read_output(self, s3, job_arn, output_prefix, account):
        """Read the APO results for ``job_arn`` (see :func:`read_apo_output`)."""
        return read_apo_output(
            s3, job_arn, "s3://%s/%s" % (self.bucket, output_prefix), expected_owner=account
        )
