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
"""Public job submission, reattachment, polling, and result read-back APIs."""

from __future__ import absolute_import

import importlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from sagemaker.ai_registry.data_preparer.auto_labeling.summary import LabelingSummary
from sagemaker.core.experimental import experimental
from sagemaker.core.telemetry import Feature, _telemetry_emitter

_TERMINAL_JOB_STATUSES = frozenset(("Completed", "Failed", "Stopped"))


def _job_client():
    """Load the legacy implementation only when an API operation needs it."""
    return importlib.import_module(
        "sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.client"
    )


@experimental(
    since="3.32.0",
    note="The auto-labeling job-result facade may change based on user feedback.",
)
@dataclass(frozen=True)
class LabelingUsage:
    """Normalized token usage reported by an auto-labeling job.

    The service does not report billed cost. ``raw`` preserves the full service document,
    including future fields, while the named fields expose the aggregate token counters.
    The reported counts cover only the last container attempt and are therefore a floor
    when the job restarted.
    """

    input_tokens: Optional[int]
    output_tokens: Optional[int]
    cache_read_input_tokens: Optional[int]
    cache_write_input_tokens: Optional[int]
    total_tokens: Optional[int]
    by_model: Tuple[Mapping[str, Any], ...]
    raw: Mapping[str, Any]

    @classmethod
    def from_document(cls, document: Optional[Mapping[str, Any]]) -> Optional["LabelingUsage"]:
        """Build a typed usage value from a service usage document.

        Args:
            document: The optional ``token_usage_report.json`` document returned by the service.

        Returns:
            A normalized usage value, or ``None`` when the service did not provide a report.
        """
        if not isinstance(document, Mapping):
            return None
        aggregate = document.get("aggregate")
        aggregate = aggregate if isinstance(aggregate, Mapping) else {}
        per_model = document.get("per_model")
        by_model = (
            tuple(item for item in per_model if isinstance(item, Mapping))
            if isinstance(per_model, list)
            else ()
        )
        return cls(
            input_tokens=_token_count(aggregate.get("input_tokens")),
            output_tokens=_token_count(aggregate.get("output_tokens")),
            cache_read_input_tokens=_token_count(aggregate.get("cache_read_input_tokens")),
            cache_write_input_tokens=_token_count(aggregate.get("cache_write_input_tokens")),
            total_tokens=_token_count(aggregate.get("total_tokens")),
            by_model=by_model,
            raw=dict(document),
        )


def _token_count(value: Any) -> Optional[int]:
    """Return a non-boolean integer token counter, or ``None`` for an unknown value."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@experimental(
    since="3.32.0",
    note="The auto-labeling job-result facade may change based on user feedback.",
)
@dataclass(frozen=True)
class LabelingResult:
    """Typed read-back for a completed auto-labeling job.

    ``local_artifacts`` contains only the indexed artifacts requested by the caller. A
    successful read does not imply that the complete input corpus or every labeled row was
    downloaded. ``data_availability`` is ``"local_artifacts"`` only when at least one indexed
    artifact was written locally; otherwise callers have service references only.
    """

    job_name: str
    job_arn: Optional[str]
    job_status: Optional[str]
    labeled_dataset_arn: str
    review_dataset_arn: Optional[str]
    index_uri: str
    artifact_uris: Mapping[str, str]
    local_artifacts: Mapping[str, str]
    raw_summary: Mapping[str, Any]
    summary: LabelingSummary
    usage: Optional[LabelingUsage]
    usage_uri: Optional[str]
    data_availability: str


@experimental(
    since="3.32.0",
    note="The auto-labeling job-result facade may change based on user feedback.",
)
@dataclass
class LabelingJob:
    """A public handle for an auto-labeling job record.

    Construct a handle with :meth:`from_record` to reattach to a record persisted by an
    earlier process, or obtain one from :func:`submit_labeling`. The handle never requires a
    project directory and only exposes the supported result contract.
    """

    region: str
    job_name: str
    job_arn: Optional[str] = None
    job_status: Optional[str] = None
    labeled_dataset_arn: Optional[str] = None
    review_dataset_arn: Optional[str] = None
    output_s3_uri: Optional[str] = None
    failure_reason: Optional[str] = None
    reattached: bool = False
    _session: Any = field(default=None, repr=False, compare=False)

    @classmethod
    @_telemetry_emitter(Feature.DATA_PREPARATION, "LabelingJob.from_record")
    def from_record(
        cls, record: Mapping[str, Any], *, region: str, session: Any = None
    ) -> "LabelingJob":
        """Create a handle from a prior submission record.

        Args:
            record: The record returned by :func:`submit_labeling` or a persisted equivalent.
            region: The AWS Region containing the job.
            session: An optional existing SDK session used for polling.

        Returns:
            A public job handle that can poll or read the completed result.

        Raises:
            ValueError: If the record has no job name or the Region is empty.
        """
        if not isinstance(record, Mapping) or not record.get("job_name"):
            raise ValueError("a labeling job record must contain a non-empty 'job_name'")
        if not region:
            raise ValueError("region must be non-empty")
        return cls(
            region=region,
            job_name=str(record["job_name"]),
            job_arn=_string_or_none(record.get("job_arn")),
            job_status=_string_or_none(record.get("job_status")),
            labeled_dataset_arn=_string_or_none(record.get("dataset_arn")),
            review_dataset_arn=_string_or_none(record.get("review_dataset_arn")),
            output_s3_uri=_string_or_none(record.get("output_s3_uri")),
            failure_reason=_string_or_none(record.get("failure_reason")),
            reattached=bool(record.get("reattached", False)),
            _session=session,
        )

    @property
    def record(self) -> Dict[str, Any]:
        """Return a serializable record suitable for later :meth:`from_record` reattachment."""
        return {
            "job_name": self.job_name,
            "job_arn": self.job_arn,
            "job_status": self.job_status,
            "dataset_arn": self.labeled_dataset_arn,
            "review_dataset_arn": self.review_dataset_arn,
            "output_s3_uri": self.output_s3_uri,
            "failure_reason": self.failure_reason,
            "reattached": self.reattached,
        }

    @_telemetry_emitter(Feature.DATA_PREPARATION, "LabelingJob.status")
    def status(self) -> Optional[str]:
        """Refresh this handle from the service and return its current status.

        Raises:
            JobWaitError: If the job cannot be described safely.
        """
        self._refresh()
        return self.job_status

    @_telemetry_emitter(Feature.DATA_PREPARATION, "LabelingJob.wait")
    def wait(self, poll_interval_s: float = 60, timeout_s: float = 86400) -> "LabelingJob":
        """Poll until the job completes, fails, stops, or exhausts the supplied timeout.

        Args:
            poll_interval_s: Seconds between ``DescribeJob`` calls. Defaults to ``60``.
            timeout_s: Maximum seconds to wait. Defaults to ``86400`` (24 hours).

        Returns:
            This refreshed job handle, including terminal status and DataSet ARNs when present.

        Raises:
            ValueError: If either wait value is negative.
            TimeoutError: If the job is not terminal before ``timeout_s``.
            JobWaitError: If the job cannot be described safely.
        """
        if poll_interval_s < 0 or timeout_s < 0:
            raise ValueError("poll_interval_s and timeout_s must be non-negative")
        started = time.monotonic()
        while True:
            status = self.status()
            if status in _TERMINAL_JOB_STATUSES:
                return self
            elapsed = time.monotonic() - started
            remaining = timeout_s - elapsed
            if remaining <= 0:
                raise TimeoutError(
                    f"labeling job {self.job_name} did not reach a terminal status within "
                    f"{timeout_s} seconds"
                )
            time.sleep(min(poll_interval_s, remaining))

    @_telemetry_emitter(Feature.DATA_PREPARATION, "LabelingJob.result")
    def result(
        self, dest_dir: str, artifact_names: Optional[Sequence[str]] = None
    ) -> LabelingResult:
        """Download selected indexed artifacts and return typed and raw result data.

        Args:
            dest_dir: Local directory where requested indexed artifacts are written.
            artifact_names: Artifact names to download. All indexed artifacts are downloaded
                when this is ``None``.

        Returns:
            A result with local artifact paths, immutable service references, raw summary data,
            typed summary fields, and normalized token usage.

        Raises:
            RuntimeError: If the refreshed job has not completed.
            FileNotFoundError: If the completed job has no labeled DataSet ARN or no readable
                labeling result.
        """
        self._refresh()
        if self.job_status != "Completed":
            detail = f"; failure reason: {self.failure_reason}" if self.failure_reason else ""
            raise RuntimeError(
                f"labeling job {self.job_name} is {self.job_status or 'in an unknown state'}; "
                f"results are available only after it reaches Completed{detail}"
            )
        if not self.labeled_dataset_arn:
            detail = f"; failure reason: {self.failure_reason}" if self.failure_reason else ""
            raise FileNotFoundError(
                f"labeling job {self.job_name} has no labeled DataSet ARN, so its result cannot "
                f"be read{detail}"
            )
        client = _job_client()
        result = client.read_job_results(
            region=self.region,
            dataset_arn=self.labeled_dataset_arn,
            dest_dir=dest_dir,
            names=artifact_names,
            review_dataset_arn=self.review_dataset_arn,
        )
        raw_summary = dict(result["summary"])
        return LabelingResult(
            job_name=self.job_name,
            job_arn=self.job_arn,
            job_status=self.job_status,
            labeled_dataset_arn=result["labeled_dataset_arn"],
            review_dataset_arn=result["review_dataset_arn"],
            index_uri=result["index_uri"],
            artifact_uris=dict(result["artifact_uris"]),
            local_artifacts=dict(result["files"]),
            raw_summary=raw_summary,
            summary=LabelingSummary.model_validate(raw_summary),
            usage=LabelingUsage.from_document(result.get("token_usage")),
            usage_uri=result.get("token_usage_uri"),
            data_availability="local_artifacts" if result["files"] else "references_only",
        )

    def _refresh(self) -> None:
        client = _job_client()
        session = self._session
        if session is None:
            session = client._region_bound_session(self.region)
            self._session = session
        service_job = client._describe_job(session, self.job_name)
        if service_job is None:
            raise FileNotFoundError(f"labeling job {self.job_name} no longer exists")
        refreshed = client._job_record(
            service_job,
            self.job_name,
            self.output_s3_uri,
            reattached=True,
        )
        self.job_arn = refreshed["job_arn"] or self.job_arn
        self.job_status = refreshed["job_status"]
        self.labeled_dataset_arn = refreshed["dataset_arn"] or self.labeled_dataset_arn
        self.review_dataset_arn = refreshed["review_dataset_arn"] or self.review_dataset_arn
        self.failure_reason = refreshed["failure_reason"] or self.failure_reason
        self.reattached = True


def _string_or_none(value: Any) -> Optional[str]:
    """Preserve string values from an untyped persisted record."""
    return value if isinstance(value, str) else None


@experimental(
    since="3.32.0",
    note="The auto-labeling job-result facade may change based on user feedback.",
)
@_telemetry_emitter(Feature.DATA_PREPARATION, "submit_labeling")
def submit_labeling(document: Mapping[str, Any], *, region: str, **kwargs: Any) -> LabelingJob:
    """Submit an auto-labeling request and return a public typed job handle.

    The accepted keyword arguments and underlying submission behavior match the existing
    auto-labeling client, including duplicate-safe ``resume_job`` reattachment. The wrapper
    is additive; existing submission helpers remain unchanged for current callers.

    Args:
        document: A request document from ``build_labeling_request``.
        region: The AWS Region where the job runs.
        **kwargs: Existing submission options, including ``session``, ``wait`` and
            ``resume_job``.

    Returns:
        A typed public handle for the submitted or reattached job.
    """
    record = _job_client().submit_labeling_job(document, region=region, **kwargs)
    return LabelingJob.from_record(record, region=region, session=kwargs.get("session"))


__all__ = ["LabelingJob", "LabelingResult", "LabelingUsage", "submit_labeling"]
