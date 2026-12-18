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
"""Submitting a labeling job, re-attaching to one, and reading its result back.

The job is a SyntheticDataGeneration job in labeling mode, created through
:class:`~sagemaker.ai_registry.data_preparer.preparer.DataPreparer`. This module adds
what a long-running client loop needs around that call:

* **Transfer**: upload a spec or demos text to S3, size-checked where the service has a
  limit (the byte transfers themselves are :mod:`._s3`).
* **Submission**: a unique job name recorded *before* ``CreateJob`` so a crashed run can
  re-attach; transient account-limit and throttle errors retried with jittered backoff
  within a wait budget; a re-attach that reads a Completed job, waits on a running one and
  resubmits only a Failed, Stopped or unknown one; and the classification of a refusal
  (:class:`CreateJobRefused`, :class:`OptionRefused`, :class:`LabelingBackendUnavailable`).
* **Read-back**: :func:`read_job_results` walks the Hub pointer through
  :class:`~sagemaker.ai_registry.data_preparer.auto_labeling.LabelingSummary` and downloads
  the artifacts the job's index names.

Nothing here writes a local file except the downloads the caller asks for by path.
"""

from __future__ import absolute_import

import json
import logging
import random
import re
import time
import uuid
from pathlib import Path

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerError
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _s3
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.request import (
    INDEX_ARTIFACTS,
    INDEX_FILENAME,
    LABELING_SCHEMA_VERSION,
    LABELING_SUBDIR,
    TOKEN_USAGE_FILENAME,
    LabelingRequestError,
    to_dataset_job_config,
)
from sagemaker.ai_registry.data_preparer._schema_resolver import _SchemaResolver
from sagemaker.ai_registry.data_preparer.constants import JobCategory

_log = logging.getLogger(__name__)


def _sdg_output_field(sagemaker_session):
    """The OutputDataConfig field name the deployed SDG schema declares.

    Reads the resolved v2 schema; prefers S3OutputPath when both spellings are
    present (service has not yet flipped, so only OutputS3Uri appears today).
    Falls back to OutputS3Uri on any error so a schema fetch failure does not
    break job submission.
    """
    try:
        _, schema = _SchemaResolver.get_schema(
            JobCategory.SYNTHETIC_DATA_GENERATION,
            version=LABELING_SCHEMA_VERSION,
            sagemaker_session=sagemaker_session,
        )
        props = schema.get("properties", {}).get("OutputDataConfig", {}).get("properties", {})
        if "S3OutputPath" in props:
            return "S3OutputPath"
        if "OutputS3Uri" in props:
            return "OutputS3Uri"
    except Exception:  # pylint: disable=broad-except
        _log.debug(
            "Could not read SDG schema to detect output field name; using OutputS3Uri",
            exc_info=True,
        )
    return "OutputS3Uri"  # deployed spelling today


# The three errors below are also ``RuntimeError``s, as the command line's were, so a caller
# that catches ``RuntimeError`` (the skill's ``except RuntimeError``) still catches them.


class CreateJobRefused(DataPreparerError, RuntimeError):
    """``CreateJob`` refused the request, so no job exists (the caller drops its job record)."""


class OptionRefused(CreateJobRefused):
    """``CreateJob`` refused an opt-in option field the caller sent (``option_fields``)."""


class LabelingBackendUnavailable(DataPreparerError, RuntimeError):
    """The control plane refused labeling mode itself.

    Its published SDG schema does not carry ``DatasetOptions`` yet, or labeling is not
    deployed there. A caller halts on this: there is no other labeling path.
    """


class JobWaitError(DataPreparerError, RuntimeError):
    """A job could not be described, waited on or resubmitted safely.

    The message says what to do: re-run with the same run id, or stop the job in the
    console.
    """


def _region_bound_session(region):
    """A region-bound V3 SDK ``Session`` so the job runs in ``region``, not the ambient default.

    ``DataPreparer`` has no region parameter, so the region arrives through its session.
    """
    import boto3

    from sagemaker.core.helper.session_helper import Session

    return Session(boto_session=boto3.Session(region_name=_s3.resolve_region(region)))


def upload_text(text, s3_uri, region, *, field, max_bytes=None):
    """Upload ``text`` to ``s3_uri`` after checking its size against ``max_bytes``.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling import MAX_SPEC_BYTES, upload_text

        upload_text(spec_text, spec_uri, "us-west-2", field="Spec", max_bytes=MAX_SPEC_BYTES)

    Raises:
        LabelingRequestError: Over ``max_bytes``; names ``field`` (the service's spec and
            demos limits).
    """
    data = text.encode("utf-8")
    if max_bytes is not None and len(data) > max_bytes:
        raise LabelingRequestError(
            f"{field} is {len(data):,} bytes; the service takes at most {max_bytes:,}"
        )
    _s3.put_object(s3_uri, data, region)
    return s3_uri


# ---------------------------------------------------------------------------
# Submission: retry, re-attach, and the HALT on an un-upgraded control plane
# ---------------------------------------------------------------------------

# Retry job submission on transient account-limit / throttle errors. The account limit
# is shared by every run on the account, so the retry is bounded by a total wait
# budget with jittered backoff, and capped at _MAX_SUBMIT_ATTEMPTS.
_MAX_SUBMIT_ATTEMPTS = 40
_SUBMIT_MAX_WAIT_S = 3600
_SUBMIT_BACKOFF_BASE_S = 30
_SUBMIT_BACKOFF_CAP_S = 300
_JOB_RETRY_MARKERS = (
    "ResourceLimitExceeded",
    "ThrottlingException",
    "ThrottledException",
    "LimitExceededException",
    "TooManyRequests",
    "service limit",
    "concurrent synthetic data generation jobs",
)
_SDG_JOB_CATEGORY = "SyntheticDataGeneration"
_JOB_DONE = "Completed"
_JOB_DEAD = ("Failed", "Stopped")
_REATTACH_POLL_S = 60
_REATTACH_MAX_WAIT_S = 24 * 3600
_clock = time.monotonic
_DESCRIBE_ATTEMPTS = 5
_NOT_FOUND_CODES = ("ResourceNotFound", "ResourceNotFoundException")
_NOT_FOUND_PHRASES = ("does not exist", "not found")
# The service rejects a ModelId outside its allow-list synchronously at submit.
_UNSUPPORTED_MODEL_MARKER = "contains unsupported model"
# A job that produced nothing ends Failed with this generic message.
_INVALID_INPUT_MARKER = "invalid input or configuration"
# The container's report.json carries the real cause of that failure in error_message.
_REPORT_NAME = "report.json"
_REPORT_LIST_MAX_KEYS = 1000
_REPORT_MAX_BYTES = 1024 * 1024
_ERROR_MESSAGE_MAX_CHARS = 400
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
# What the container writes when the failure is not about the customer's input.
_NO_DETAIL_MESSAGE = "See service logs for details"
# The control plane does not carry labeling mode: the schema gate (server side, or the
# SDK's client-side copy of the published schema) rejects the labeling fields by name.
_LABELING_FIELDS = ("DatasetOptions", "InputDatasetArn")
_SCHEMA_REJECTION_MARKERS = (
    "not allowed by the schema",
    "additionalProperties",
    "Extra inputs are not permitted",
    "extra_forbidden",
    "NumSamples",
    "schema version",
)


def _is_job_not_found(e, job_name):
    code = ((getattr(e, "response", None) or {}).get("Error") or {}).get("Code")
    if code in _NOT_FOUND_CODES or type(e).__name__ in _NOT_FOUND_CODES:
        return True
    msg = str(e).lower()
    return job_name.lower() in msg and any(p in msg for p in _NOT_FOUND_PHRASES)


def job_name_for(base_job_name):
    """A unique, pattern-valid SDG job name (<= 63 chars)."""
    base = re.sub(r"[^A-Za-z0-9-]+", "-", base_job_name or "autolabel").strip("-")
    return f"{(base or 'autolabel')[:54]}-{uuid.uuid4().hex[:8]}"


def _submit_backoff_s(attempt, rng=random):
    """Jittered exponential backoff before retry number `attempt` (1-based)."""
    ceiling = min(_SUBMIT_BACKOFF_CAP_S, _SUBMIT_BACKOFF_BASE_S * (2 ** (attempt - 1)))
    return ceiling / 2.0 + rng.uniform(0, ceiling / 2.0)


def _invalid_input_hint(msg, container_message=None):
    """The generic-failure text, with the container's own reason when it could be read."""
    if container_message:
        return (
            f"{msg}\n\nThe job's own report gives the reason: {container_message}\n"
            "Fix the input and resubmit."
        )
    return (
        f"{msg}\n\nThe SDG service also reports this when the labeling job produced no "
        "row. Read the job's CloudWatch log for the container's reason (a spec the "
        "program could not parse, a corpus row missing a text field, a model that "
        "returned no text) and fix the input before resubmitting."
    )


def is_generic_invalid_input(msg):
    """True when ``msg`` is the service's generic failure text for a job that exited 1."""
    return _INVALID_INPUT_MARKER in str(msg or "").lower()


def _job_report_key(s3, bucket, prefixes, job_name):
    """The key of the one ``report.json`` the job wrote under ``prefixes``, else ``None``."""
    found = []
    for prefix in prefixes:
        resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=_REPORT_LIST_MAX_KEYS)
        for obj in resp.get("Contents") or []:
            key = obj.get("Key") or ""
            if key == prefix + _REPORT_NAME or key.endswith("/" + _REPORT_NAME):
                found.append(key)
    # The parent prefix contains the first one, so one report can be listed twice.
    found = list(dict.fromkeys(found))
    if len(found) > 1 and job_name:
        found = [k for k in found if job_name in k]
    return found[0] if len(found) == 1 else None


def container_error_message(output_s3_uri, region, job_name=None):
    """The container's ``error_message`` from the job's ``report.json``, or ``None``.

    The service reports an exit-1 labeling failure with one generic text; the container
    writes the real cause for the customer's own input into ``report.json`` under the
    job's output prefix. Best effort: a missing, unreadable, access-denied, oversized or
    malformed report, or an error message that is not a string, gives ``None`` and the
    caller keeps the generic hint. Nothing here raises, and nothing logs the location.

    Reading the reason needs ``s3:ListBucket`` on the bucket and ``s3:GetObject`` on the
    job's output prefix; without them the generic hint stays.
    """
    try:
        bucket, key = _s3.split_s3_uri(output_s3_uri)
        base = key.rstrip("/") + "/"
        prefixes = [base]
        parent, _, last = base.rstrip("/").rpartition("/")
        if parent and last == "output":
            prefixes.append(parent + "/")
        s3 = _s3.s3_client(region)
        report_key = _job_report_key(s3, bucket, prefixes, job_name)
        if report_key is None:
            return None
        body = s3.get_object(Bucket=bucket, Key=report_key)["Body"].read(_REPORT_MAX_BYTES + 1)
        if len(body) > _REPORT_MAX_BYTES:
            return None
        message = json.loads(body).get("error_message")
    except Exception as e:  # noqa: BLE001 - advisory read; the generic hint stands
        _log.debug("could not read the job's report.json (%s)", type(e).__name__)
        return None
    if not isinstance(message, str):
        return None
    message = _CONTROL_CHARS.sub(" ", message).strip()[:_ERROR_MESSAGE_MAX_CHARS].strip()
    if not message or message == _NO_DETAIL_MESSAGE:
        return None
    return message


def is_labeling_schema_rejection(exc):
    """True when ``exc`` (and its cause chain) is a schema-gate rejection of the labeling fields.

    The control plane this request went to does not accept labeling mode yet.
    """
    seen, e = [], exc
    while e is not None and e not in seen:
        seen.append(e)
        e = e.__cause__ or e.__context__
    hay = " ".join(f"{type(x).__name__} {x}" for x in seen)
    names_field = any(f in hay for f in _LABELING_FIELDS)
    schema_shaped = any(m.lower() in hay.lower() for m in _SCHEMA_REJECTION_MARKERS)
    return names_field and schema_shaped


def labeling_unavailable_message(exc, endpoint=None):
    """The HALT message for a control plane that rejected labeling mode."""
    where = f" at {endpoint}" if endpoint else ""
    return (
        f"The SDG control plane{where} does not accept labeling mode: its published "
        f"SyntheticDataGeneration schema rejected the labeling fields "
        f"({type(exc).__name__}: {str(exc)[:400]}).\n"
        "HALT. Labeling runs only through the SDG labeling job; do not label the rows "
        "another way (no direct Bedrock call, no inline labels). Point the SDK at a "
        "stage that carries the labeling schema (AWS_ENDPOINT_URL_SAGEMAKER) or wait "
        "for the deployment, then re-run with the same --run-id."
    )


def _describe_job(session, job_name):
    """One ``DescribeJob`` for an SDG job, or ``None`` when the service has no such job.

    Retries throttling; any other error is raised, because resubmitting a job we cannot
    see could start a duplicate.
    """
    client = session.sagemaker_client
    for attempt in range(1, _DESCRIBE_ATTEMPTS + 1):  # pragma: no branch - returns or raises
        try:
            return client.describe_job(JobName=job_name, JobCategory=_SDG_JOB_CATEGORY)
        except Exception as e:  # noqa: BLE001 - classify, then retry / None / raise
            hay = (type(e).__name__ + " " + str(e)).lower()
            if _is_job_not_found(e, job_name):
                return None
            if any(t.lower() in hay for t in _JOB_RETRY_MARKERS) and attempt < _DESCRIBE_ATTEMPTS:
                time.sleep(_submit_backoff_s(attempt))
                continue
            raise JobWaitError(
                f"could not describe the SDG job {job_name!r} ({type(e).__name__}: {e}); "
                "not resubmitting it, because a duplicate job could run. Check the job in "
                "the console, then re-run with the same --run-id."
            ) from e


def _job_arn_field(job, key):
    """``key`` from a ``DescribeJob`` response.

    Top level, else the overlay Hub finalization puts on the echoed
    ``JobConfigDocument`` once it has minted the ARN.
    """
    if not job:
        return None
    if job.get(key):
        return job[key]
    doc = job.get("JobConfigDocument")
    if isinstance(doc, str):
        try:
            doc = json.loads(doc)
        except ValueError:
            doc = None
    if isinstance(doc, dict):
        return doc.get(key) or None
    return None


def job_dataset_arn(job):
    """The labeled DataSet ARN a DescribeJob response carries (`DatasetArn`)."""
    return _job_arn_field(job, "DatasetArn")


def job_review_dataset_arn(job):
    """The review DataSet ARN a routing job's ``DescribeJob`` carries, or ``None``."""
    return _job_arn_field(job, "ReviewDatasetArn")


def _wait_for_job(session, job_name, poll_s=_REATTACH_POLL_S, max_wait_s=_REATTACH_MAX_WAIT_S):
    """Poll an in-flight job to a terminal state; returns the DescribeJob response."""
    deadline = _clock() + max_wait_s
    while True:
        job = _describe_job(session, job_name)
        status = (job or {}).get("JobStatus")
        if job is None or status in _JOB_DEAD or status == _JOB_DONE:
            return job
        if _clock() >= deadline:
            raise JobWaitError(
                f"SDG job {job_name} is still {status} after waiting {max_wait_s}s; not "
                "submitting a duplicate. Stop the job in the SageMaker console and re-run "
                "with the same --run-id, or re-run with a new --run-id."
            )
        time.sleep(min(poll_s, max(0.0, deadline - _clock())))


def classify_submit_error(
    e, option_fields=(), endpoint=None, job_name=None, output_s3_uri=None, region=None
):
    """What a submit error stands for, or ``None`` when it is not a known refusal.

    A synchronous refusal means no job exists: :class:`OptionRefused` when the rejected
    key or path is an option field the caller sent (checked before the schema reading),
    :class:`LabelingBackendUnavailable`, or :class:`CreateJobRefused` (any other
    ``ValidationException``). The generic "invalid input" failure comes from a job that
    ran and ended Failed: a :class:`JobWaitError` naming the job.
    """
    msg = str(e)
    resp = getattr(e, "response", None)
    code = (resp.get("Error") or {}).get("Code", "") if isinstance(resp, dict) else ""
    path = re.sub(
        r"input_value=.*?(input_type=\w+|$)", "", msg, flags=re.S
    )  # the echoed request is no path
    if _UNSUPPORTED_MODEL_MARKER in msg:
        # The service names the allowed ids in its own message; relay it as is.
        return CreateJobRefused(msg)
    for f in option_fields:
        if re.search(rf"(^|[^\w]){f}([^\w]|$)", path) and (
            "ValidationException" in f"{code} {msg}" or f"'{f}' was unexpected" in msg
        ):
            return OptionRefused(msg)
    if is_labeling_schema_rejection(e):
        return LabelingBackendUnavailable(labeling_unavailable_message(e, endpoint))
    if (code == "ValidationException" or "(ValidationException)" in msg) and not any(
        t.lower() in msg.lower() for t in _JOB_RETRY_MARKERS
    ):  # a limit is retried, not refused
        return CreateJobRefused(
            f"CreateJob refused the request, so no job was created; the service says: "
            f"{msg}\nFix what it names and rerun; the same --run-id works."
        )
    if is_generic_invalid_input(msg):
        reason = container_error_message(output_s3_uri, region, job_name) if output_s3_uri else None
        return JobWaitError(f"SDG job {job_name}: {_invalid_input_hint(msg, reason)}")
    return None


def submit_labeling_job(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    document,
    *,
    region,
    role_arn=None,
    base_job_name="autolabel",
    session=None,
    submit_max_wait_s=None,
    on_submit=None,
    resume_job=None,
    endpoint=None,
    option_fields=(),
    wait=True,
    before_submit=None,
):
    """Create the labeling job (and, by default, wait for it); the job record.

    Use it for every labeling job once :func:`build_labeling_request` passed.
    ``on_submit({"job_name", "output_s3_uri", "dataset_name"})`` is called *before*
    ``CreateJob`` so the caller can persist the name; a later run passes that record back
    as ``resume_job``: a Completed job is read instead of resubmitted, a running one is
    waited on, and only a Failed, Stopped or unknown job is submitted again. Never call it
    twice for the same round without ``resume_job``: that is how duplicate jobs happen.
    With ``wait=False`` it returns as soon as the job is submitted, or, on a re-attach, as
    soon as it has described a job that is still running: ``job_status`` is then the job's
    current status (``InProgress``), its DataSet ARNs may still be ``None``, and the caller
    calls it again with the same ``resume_job`` to collect the finished job.
    It tags the process as the SageMaker agent plugin (telemetry attribution) before the
    first service call.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling import submit_labeling_job

        job = submit_labeling_job(document, region="us-west-2", role_arn=role_arn,
                                  on_submit=lambda text: open("proj/job/dev/job.json", "w").write(text))
        job["status"], job["dataset_arn"]

    Args:
        document: :func:`build_labeling_request`'s return.
        region: The region the job runs in.
        role_arn: The job's execution role; the SDK's default when ``None``.
        base_job_name: The job name's prefix; a unique suffix is added.
        session: A region-bound session, when the caller has one.
        submit_max_wait_s: The budget for retrying transient account-limit and throttle
            errors (jittered backoff), one hour by default.
        on_submit: Called with the job record before ``CreateJob``.
        resume_job: An earlier run's record, to re-attach.
        endpoint: The control-plane endpoint, named in a HALT message.
        option_fields: The opt-in request fields sent, so a refusal naming one is an
            :class:`OptionRefused`.
        wait: ``True`` (the default) waits until the job ends; ``False`` returns once the
            job is submitted, or described as still running on a re-attach.
        before_submit: Called with no arguments once a new job is to be submitted (not on
            a re-attach), before ``on_submit``; the caller uploads the job's inputs there.

    Returns:
        ``{"job_name", "job_arn", "job_status", "dataset_arn", "review_dataset_arn",
        "output_s3_uri", "reattached", "failure_reason"}``.

    Raises:
        CreateJobRefused: The service refused the request; no job exists.
        LabelingBackendUnavailable: The control plane does not carry labeling mode; halt.
        JobWaitError: A job could not be described or waited on safely; the message says
            how to re-attach.
    """
    DataPreparer = _data_preparer_class()  # pylint: disable=invalid-name
    if session is None:
        session = _region_bound_session(region)
    # Accept either field spelling; normalize to what the deployed schema declares.
    # The service has not yet renamed the field; _sdg_output_field flips automatically
    # on the day it does, with no SDK release.
    output_cfg = document["OutputDataConfig"]
    # A document missing both spellings is a programming error — fail clearly rather
    # than submitting an empty output location.
    output_s3_uri = output_cfg.get("S3OutputPath") or output_cfg.get("OutputS3Uri")
    if not output_s3_uri:
        raise LabelingRequestError(
            "OutputDataConfig carries neither S3OutputPath nor OutputS3Uri; "
            "cannot determine the output location for the labeling job"
        )
    # Always rebuild OutputDataConfig with exactly the declared field so the service
    # never sees both spellings in the same request (additionalProperties=False rejects
    # any extra key).
    output_field = _sdg_output_field(session)
    new_odc = {output_field: output_s3_uri}
    new_odc.update(
        {k: v for k, v in output_cfg.items() if k not in ("S3OutputPath", "OutputS3Uri")}
    )
    document = {**document, "OutputDataConfig": new_odc}
    if resume_job and resume_job.get("job_name"):
        name = resume_job["job_name"]
        job = _describe_job(session, name)
        status = (job or {}).get("JobStatus")
        if job is not None and status not in _JOB_DEAD:
            if status != _JOB_DONE and not wait:
                _log.info("SDG job %s from an earlier run is still %s", name, status)
                return _job_record(job, name, output_s3_uri, reattached=True)
            if status != _JOB_DONE:
                _log.warning(
                    "SDG job %s from an earlier run is still %s; waiting for it "
                    "instead of submitting a duplicate",
                    name,
                    status,
                )
                job = _wait_for_job(session, name)
                status = (job or {}).get("JobStatus")
            if job is not None and status == _JOB_DONE:
                _log.info("reusing the output of SDG job %s submitted by an earlier run", name)
                return _job_record(job, name, output_s3_uri, reattached=True)
        _log.warning(
            "in-flight SDG job %s from an earlier run is %s; submitting it again",
            name,
            status or "not found",
        )

    if before_submit is not None:
        before_submit()
    job_name = job_name_for(base_job_name)
    if on_submit is not None:
        on_submit(
            {
                "job_name": job_name,
                "output_s3_uri": output_s3_uri,
                "dataset_name": document["DatasetName"],
            }
        )
    cfg = to_dataset_job_config(document)
    dp_kwargs = {"base_job_name": base_job_name, "sagemaker_session": session}
    if role_arn:
        dp_kwargs["role"] = role_arn
    budget = _SUBMIT_MAX_WAIT_S if submit_max_wait_s is None else max(0, submit_max_wait_s)
    waited = 0.0
    # A review-only job (Config.Review) registers no DataSet, so the SDK's wait, which
    # rehydrates the DataSet, would fail on a job that succeeded: submit it without the
    # wait and poll it to a terminal state the way a re-attach does.
    review_only = bool(document["GenerationConfig"]["DatasetOptions"]["Config"].get("Review"))
    sdk_wait = wait and not review_only
    for attempt in range(1, _MAX_SUBMIT_ATTEMPTS + 1):  # pragma: no branch - returns or raises
        try:
            if sdk_wait:
                ds = DataPreparer(**dp_kwargs).generate(cfg, job_name=job_name)
            else:
                DataPreparer(**dp_kwargs).generate(cfg, job_name=job_name, wait=False)
                ds = None
            break
        except Exception as e:  # noqa: BLE001 - classify, re-raise if not transient
            ended = _job_ended_record(e, session, job_name, output_s3_uri)
            if ended is not None:
                return ended
            msg = str(e)
            refused = classify_submit_error(
                e, option_fields, endpoint, job_name, output_s3_uri, region
            )
            if refused is not None:
                raise refused from e
            cause = e.__cause__ or e.__context__
            hay = " ".join(f"{type(x).__name__} {x}" for x in (e, cause) if x is not None).lower()
            transient = any(t.lower() in hay for t in _JOB_RETRY_MARKERS)
            if not transient or attempt == _MAX_SUBMIT_ATTEMPTS:
                raise
            delay = min(_submit_backoff_s(attempt), max(0.0, budget - waited))
            if delay <= 0:
                raise
            _log.warning(
                "SDG CreateJob for %s hit a transient limit (attempt %d, waited "
                "%.0fs of %ss); retrying in %.0fs: %s",
                document["DatasetName"],
                attempt,
                waited,
                budget,
                delay,
                msg[:200],
            )
            waited += delay
            time.sleep(delay)
    job = (
        _wait_for_job(session, job_name)
        if (review_only and wait)
        else _describe_job(session, job_name)
    ) or {}
    record = _job_record(job, job_name, output_s3_uri, reattached=False)
    if not wait and record["job_status"] is None:
        # CreateJob succeeded but DescribeJob has not caught up: the job is running.
        record["job_status"] = "InProgress"
    # The SDK rehydrates the DataSet by name; its ARN is the fallback when DescribeJob
    # carries none.
    record["dataset_arn"] = record["dataset_arn"] or getattr(ds, "arn", None)
    return record


# DataPreparer.generate(wait=True) raises these (sagemaker.ai_registry exceptions) when the
# job it waited on ends Failed or Stopped, or the wait times out; it returns only on success.
_SDK_JOB_ENDED = {"DataPreparerJobFailedError": "Failed", "DataPreparerJobStoppedError": "Stopped"}
_SDK_JOB_TIMEOUT = "DataPreparerJobTimeoutError"


def _job_ended_record(e, session, job_name, output_s3_uri):
    """The job record for an SDK error that reports the submitted job ended Failed or Stopped.

    ``None`` for any other error. A wait timeout raises :class:`JobWaitError`: the job may
    still be running, so it is re-attached by the same run id, never resubmitted.
    """
    names = {c.__name__ for c in type(e).__mro__}
    if _SDK_JOB_TIMEOUT in names:
        raise JobWaitError(
            f"SDG job {job_name} did not finish within the SDK's wait ({e}); it may still be "
            "running. Re-run with the same --run-id and --stage to wait for it again; that "
            "does not submit a duplicate."
        ) from e
    status = next((v for k, v in _SDK_JOB_ENDED.items() if k in names), None)
    if status is None:
        return None
    try:
        job = _describe_job(session, job_name) or {}
    except JobWaitError:
        job = {}
    record = _job_record(job, job_name, output_s3_uri, reattached=False)
    record["job_status"] = job.get("JobStatus") or status
    record["job_arn"] = record["job_arn"] or getattr(e, "job_arn", None)
    record["failure_reason"] = (
        record["failure_reason"] or getattr(e, "failure_reason", None) or str(e)
    )
    return record


def _job_record(job, job_name, output_s3_uri, *, reattached):
    job = job or {}
    return {
        "job_name": job_name,
        "job_arn": job.get("JobArn"),
        "job_status": job.get("JobStatus"),
        "dataset_arn": job_dataset_arn(job),
        "review_dataset_arn": job_review_dataset_arn(job),
        "output_s3_uri": output_s3_uri,
        "reattached": reattached,
        "failure_reason": job.get("FailureReason"),
    }


# ---------------------------------------------------------------------------
# Reading the result
# ---------------------------------------------------------------------------


def _data_preparer_class():
    """The SDK's ``DataPreparer`` (one place, so tests can stub the submission)."""
    from sagemaker.ai_registry.data_preparer.preparer import DataPreparer

    return DataPreparer


def _labeling_summary_class():
    """The SDK's ``LabelingSummary`` (one place, so tests can stub the read-back)."""
    from sagemaker.ai_registry.data_preparer.auto_labeling import LabelingSummary

    return LabelingSummary


# The fields `LabelingSummary.from_dataset` resolves itself, not part of the container's
# labeling_summary.json; `read_job_results` returns them under their own keys.
_SUMMARY_RESOLVED_FIELDS = frozenset({"artifacts", "labeled_dataset_arn", "review_dataset_arn"})


def _token_usage_uri_for(index_uri):
    """The S3 URI of a labeling job's ``token_usage_report.json``, from its index URI.

    The job writes the report at its output root, beside ``report.json`` and one level
    above ``labeling/index.json``; ``index.json`` does not list it, so the URI is derived
    from the index's, not looked up.

    Args:
        index_uri: The job's ``.../labeling/index.json`` URI.

    Returns:
        The report's URI, or ``None`` when ``index_uri`` is not in a ``labeling/`` folder.
    """
    marker = f"/{LABELING_SUBDIR}/"
    if not isinstance(index_uri, str) or marker not in index_uri:
        return None
    return index_uri.rsplit(marker, 1)[0] + "/" + TOKEN_USAGE_FILENAME


def _read_token_usage(token_usage_uri, region):
    """A labeling job's ``token_usage_report.json`` document, best-effort.

    The report is the one every SDG job writes: ``aggregate`` (``input_tokens``,
    ``output_tokens``, ``cache_read_input_tokens``, ``cache_write_input_tokens``,
    ``total_tokens``, ...) and ``per_model`` (the same counts per ``region`` and
    ``model_id``). The service reports tokens, not dollars. ``aggregate`` also carries
    ``input_tpm``, the customer's tokens-per-minute setting: a rate limit, not a count,
    so it is never summed.

    The counts are a floor. They cover the job's last container attempt only: each
    attempt starts a fresh gateway, which writes its own report over the earlier
    attempt's, so a job that restarted used at least this many tokens.

    Args:
        token_usage_uri: The report's S3 URI (:func:`_token_usage_uri_for`), or ``None``.
        region: The region.

    Returns:
        The document as written, or ``None`` when there is no URI, the object is missing
        or unreadable, or it carries no ``aggregate`` object. It never raises: token
        usage is a report aid, never a reason to fail a run.
    """
    if not token_usage_uri:
        return None
    try:
        bucket, key = _s3.split_s3_uri(token_usage_uri)
        body = _s3.s3_client(region).get_object(Bucket=bucket, Key=key)["Body"].read()
        doc = json.loads(body)
    except Exception as e:  # noqa: BLE001 - best-effort: a missing or bad report is no failure
        _log.info("no token usage read from %s: %s: %s", token_usage_uri, type(e).__name__, e)
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("aggregate"), dict):
        _log.info("no token usage in %s: it carries no aggregate object", token_usage_uri)
        return None
    return doc


def read_job_results(*, region, dataset_arn, dest_dir, names=None, review_dataset_arn=None):
    """Read a finished labeling job's result through the SDK and download its artifacts.

    ``LabelingSummary.from_dataset`` walks the Hub pointer (DataSet document ->
    ``JobMetadata.MetadataS3Uri`` -> ``labeling/index.json`` -> ``labeling_summary.json``)
    and resolves the review DataSet ARN from the labeled entry's keywords; this downloads
    the artifacts the index names (all, or ``names``) under ``dest_dir`` with their
    contract file names (``INDEX_ARTIFACTS``).

    Args:
        region: The region.
        dataset_arn: The labeled DataSet ARN the job registered.
        dest_dir: Where to download the artifacts.
        names: The artifact names to download; all when ``None``.
        review_dataset_arn: ``DescribeJob``'s ``ReviewDatasetArn`` when the caller has it.

    Returns:
        A dict with ``index_uri``, ``files`` (artifact name to local path), ``summary``,
        ``labeled_dataset_arn``, ``review_dataset_arn``, ``artifact_uris``, ``token_usage``
        and ``token_usage_uri``; ``summary`` is the container's ``labeling_summary.json``
        document as written (PascalCase keys). ``token_usage`` is the job's
        ``token_usage_report.json`` as written (``aggregate`` and ``per_model``), read from
        the job output root, and ``token_usage_uri`` its S3 URI; both are ``None`` when the
        report is missing or unreadable, which never fails the read. The counts cover the
        job's last container attempt only, so they are a floor for a job that restarted.

    Raises:
        FileNotFoundError: No DataSet ARN, or the DataSet carries no labeling result to
            read; the job may have failed before the finalizer wrote its summary.
    """
    if not dataset_arn:
        raise FileNotFoundError(
            "the job returned no labeled DataSet ARN, so its labeling result cannot be "
            "located. The job may have failed before the finalizer registered its output; "
            "read its FailureReason."
        )
    LabelingSummary = _labeling_summary_class()  # pylint: disable=invalid-name
    try:
        summary = LabelingSummary.from_dataset(
            dataset_arn, sagemaker_session=_region_bound_session(region)
        )
    except Exception as e:  # noqa: BLE001 - the SDK's DataPreparerError, or a Describe failure
        raise FileNotFoundError(
            f"cannot read the labeling result of {dataset_arn}: {type(e).__name__}: {e}. The "
            "job may have failed before the finalizer wrote its summary; read its "
            "FailureReason."
        ) from e
    uris = {name: uri for name, uri in (summary.artifacts or {}).items() if uri}
    if not uris.get("LabelingSummary"):
        raise FileNotFoundError(f"the labeling index of {dataset_arn} names no summary")
    index_uri = uris["LabelingSummary"].rsplit("/", 1)[0] + "/" + INDEX_FILENAME
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, uri in uris.items():
        if names and name not in names:
            continue
        local = dest / INDEX_ARTIFACTS.get(name, uri.rsplit("/", 1)[-1])
        _s3.download_file(uri, local, region)
        files[name] = str(local)
    document = summary.model_dump(
        by_alias=True, exclude_none=True, exclude=_SUMMARY_RESOLVED_FIELDS
    )
    token_usage_uri = _token_usage_uri_for(index_uri)
    token_usage = _read_token_usage(token_usage_uri, region)
    if token_usage is None:
        token_usage_uri = None  # name no report the run could not read
    return {
        "index_uri": index_uri,
        "files": files,
        "summary": document,
        "labeled_dataset_arn": summary.labeled_dataset_arn or dataset_arn,
        "review_dataset_arn": review_dataset_arn or summary.review_dataset_arn,
        "artifact_uris": uris,
        "token_usage": token_usage,
        "token_usage_uri": token_usage_uri,
    }
