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
"""Focused unit tests for the public auto-labeling job/result facade."""

from __future__ import absolute_import

from unittest.mock import Mock

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling import api
from sagemaker.ai_registry.data_preparer.auto_labeling.api import LabelingJob, submit_labeling
from sagemaker.core.telemetry.telemetry_logging import FEATURE_TO_CODE

LABELED = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/AIRegistry/DataSet/ds/1.0.0"
REVIEW = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/AIRegistry/DataSet/review/1.0.0"


class _Client:
    def __init__(self, states=()):
        self.states = iter(states)
        self.submissions = []
        self.reads = []

    def submit_labeling_job(self, document, *, region, **kwargs):
        self.submissions.append((document, region, kwargs))
        return {
            "job_name": "job-1",
            "job_arn": "arn:job-1",
            "job_status": "InProgress",
            "dataset_arn": None,
            "review_dataset_arn": None,
            "output_s3_uri": "s3://bucket/output/",
            "reattached": False,
            "failure_reason": None,
        }

    def _describe_job(self, session, job_name):
        assert session == "session" and job_name == "job-1"
        return next(self.states)

    @staticmethod
    def _job_record(job, job_name, output_s3_uri, *, reattached):
        return {
            "job_name": job_name,
            "job_arn": job.get("JobArn"),
            "job_status": job.get("JobStatus"),
            "dataset_arn": job.get("DatasetArn"),
            "review_dataset_arn": job.get("ReviewDatasetArn"),
            "output_s3_uri": output_s3_uri,
            "reattached": reattached,
            "failure_reason": job.get("FailureReason"),
        }

    def read_job_results(self, **kwargs):
        self.reads.append(kwargs)
        return {
            "index_uri": "s3://bucket/output/labeling/index.json",
            "files": {} if kwargs["names"] == () else {"Labels": "/tmp/labels.jsonl"},
            "summary": {"Status": "Certified", "RowsLabeled": 3, "NewServiceField": "kept"},
            "labeled_dataset_arn": LABELED,
            "review_dataset_arn": REVIEW,
            "artifact_uris": {"Labels": "s3://bucket/output/output/labels.jsonl"},
            "token_usage": {
                "aggregate": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
                "per_model": [{"model_id": "model", "input_tokens": 4}],
            },
            "token_usage_uri": "s3://bucket/output/token_usage_report.json",
        }


def _record(**overrides):
    record = {
        "job_name": "job-1",
        "job_arn": "arn:job-1",
        "job_status": "Completed",
        "dataset_arn": LABELED,
        "review_dataset_arn": REVIEW,
        "output_s3_uri": "s3://bucket/output/",
        "reattached": True,
        "failure_reason": None,
    }
    record.update(overrides)
    return record


@pytest.fixture
def telemetry(monkeypatch):
    """Capture telemetry locally without resolving an SDK session or making a request."""
    session = Mock()
    session.sagemaker_config = None
    session.local_mode = False
    send = Mock()
    monkeypatch.setattr(
        "sagemaker.core.telemetry.telemetry_logging._get_default_sagemaker_session",
        lambda: session,
    )
    monkeypatch.setattr(
        "sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config",
        lambda **_: False,
    )
    monkeypatch.setattr("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request", send)
    return send


def _telemetry_event_names(send):
    """Return the public operation name from each locally captured telemetry event."""
    expected_feature = FEATURE_TO_CODE["DATA_PREPARATION"]
    events = []
    for call in send.call_args_list:
        status, features, _, reason, _, extra = call.args
        assert status == 1
        assert features == [expected_feature]
        assert reason is None
        events.append(extra.split("&", 1)[0])
    return events


def test_submit_labeling_emits_data_preparation_telemetry(monkeypatch, telemetry):
    client = _Client()
    monkeypatch.setattr(api, "_job_client", lambda: client)

    job = submit_labeling({"request": "document"}, region="us-west-2")

    assert job.job_name == "job-1"
    assert _telemetry_event_names(telemetry) == ["LabelingJob.from_record", "submit_labeling"]


def test_from_record_emits_data_preparation_telemetry(telemetry):
    job = LabelingJob.from_record(_record(), region="us-west-2")

    assert job.job_name == "job-1"
    assert _telemetry_event_names(telemetry) == ["LabelingJob.from_record"]


def test_status_emits_data_preparation_telemetry(monkeypatch, telemetry):
    client = _Client([{"JobStatus": "Completed", "JobArn": "arn:job-1", "DatasetArn": LABELED}])
    monkeypatch.setattr(api, "_job_client", lambda: client)
    job = LabelingJob(region="us-west-2", job_name="job-1", _session="session")

    assert job.status() == "Completed"
    assert _telemetry_event_names(telemetry) == ["LabelingJob.status"]


def test_wait_emits_data_preparation_telemetry(monkeypatch, telemetry):
    job = LabelingJob(region="us-west-2", job_name="job-1")
    monkeypatch.setattr(job, "status", lambda: "Completed")

    assert job.wait(poll_interval_s=0, timeout_s=1) is job
    assert _telemetry_event_names(telemetry) == ["LabelingJob.wait"]


def test_result_emits_data_preparation_telemetry(monkeypatch, telemetry, tmp_path):
    client = _Client([{"JobStatus": "Completed", "JobArn": "arn:job-1", "DatasetArn": LABELED}])
    monkeypatch.setattr(api, "_job_client", lambda: client)
    job = LabelingJob(
        region="us-west-2",
        job_name="job-1",
        job_status="Completed",
        labeled_dataset_arn=LABELED,
        review_dataset_arn=REVIEW,
        output_s3_uri="s3://bucket/output/",
        _session="session",
    )

    result = job.result(str(tmp_path))

    assert result.job_name == "job-1"
    assert _telemetry_event_names(telemetry) == ["LabelingJob.result"]


def test_from_record_reattaches_polls_and_preserves_terminal_fields(monkeypatch):
    client = _Client(
        [
            {"JobStatus": "InProgress", "JobArn": "arn:job-1"},
            {"JobStatus": "Completed", "JobArn": "arn:job-1", "DatasetArn": LABELED},
        ]
    )
    monkeypatch.setattr(api, "_job_client", lambda: client)

    job = LabelingJob.from_record(
        _record(job_status="InProgress", dataset_arn=None), region="us-west-2", session="session"
    )

    assert job.wait(poll_interval_s=0, timeout_s=1) is job
    assert job.job_status == "Completed"
    assert job.labeled_dataset_arn == LABELED
    assert job.record["reattached"] is True


def test_wait_times_out_and_rejects_negative_wait_values(monkeypatch):
    client = _Client([{"JobStatus": "InProgress"}])
    monkeypatch.setattr(api, "_job_client", lambda: client)
    job = LabelingJob.from_record(
        _record(job_status="InProgress"), region="us-west-2", session="session"
    )

    with pytest.raises(TimeoutError, match="did not reach a terminal status"):
        job.wait(poll_interval_s=0, timeout_s=0)
    with pytest.raises(ValueError, match="non-negative"):
        job.wait(poll_interval_s=-1)


@pytest.mark.parametrize(
    "current_status, failure_reason",
    [
        ("InProgress", None),
        ("Failed", "invalid specification"),
        ("Stopped", "stopped by caller"),
    ],
)
def test_result_refreshes_and_rejects_non_completed_jobs(
    monkeypatch, current_status, failure_reason
):
    client = _Client(
        [
            {
                "JobStatus": current_status,
                "JobArn": "arn:job-1",
                "DatasetArn": LABELED,
                "FailureReason": failure_reason,
            }
        ]
    )
    monkeypatch.setattr(api, "_job_client", lambda: client)
    job = LabelingJob.from_record(
        _record(job_status="InProgress", dataset_arn=LABELED),
        region="us-west-2",
        session="session",
    )

    with pytest.raises(RuntimeError, match=f"job-1 is {current_status}"):
        job.result("/tmp/unused")

    assert client.reads == []


def test_wait_false_handle_refreshes_before_reading_stale_dataset(monkeypatch, tmp_path):
    client = _Client([{"JobStatus": "InProgress", "JobArn": "arn:job-1", "DatasetArn": LABELED}])
    monkeypatch.setattr(api, "_job_client", lambda: client)

    job = submit_labeling(
        {"request": "document"}, region="us-west-2", wait=False, session="session"
    )
    job.labeled_dataset_arn = LABELED  # Simulate a stale persisted submission record.

    with pytest.raises(RuntimeError, match="InProgress"):
        job.result(str(tmp_path))

    assert client.reads == []


def test_result_selects_artifacts_and_preserves_raw_and_typed_summaries(monkeypatch, tmp_path):
    client = _Client([{"JobStatus": "Completed", "JobArn": "arn:job-1", "DatasetArn": LABELED}])
    monkeypatch.setattr(api, "_job_client", lambda: client)
    job = LabelingJob.from_record(_record(), region="us-west-2", session="session")

    result = job.result(str(tmp_path), artifact_names=("Labels",))

    assert client.reads == [
        {
            "region": "us-west-2",
            "dataset_arn": LABELED,
            "dest_dir": str(tmp_path),
            "names": ("Labels",),
            "review_dataset_arn": REVIEW,
        }
    ]
    assert result.local_artifacts == {"Labels": "/tmp/labels.jsonl"}
    assert result.data_availability == "local_artifacts"
    assert result.raw_summary["NewServiceField"] == "kept"
    assert result.summary.rows_labeled == 3
    assert result.summary.model_extra["NewServiceField"] == "kept"
    assert result.usage.input_tokens == 4 and result.usage.total_tokens == 6
    assert result.usage.by_model[0]["model_id"] == "model"


def test_result_with_empty_artifact_selection_downloads_nothing(monkeypatch, tmp_path):
    client = _Client([{"JobStatus": "Completed", "JobArn": "arn:job-1", "DatasetArn": LABELED}])
    monkeypatch.setattr(api, "_job_client", lambda: client)
    job = LabelingJob.from_record(_record(), region="us-west-2", session="session")

    result = job.result(str(tmp_path), artifact_names=())

    assert client.reads[0]["names"] == ()
    assert result.local_artifacts == {}
    assert result.data_availability == "references_only"


def test_submit_returns_public_handle_and_preserves_existing_submission_options(monkeypatch):
    client = _Client()
    monkeypatch.setattr(api, "_job_client", lambda: client)

    job = submit_labeling(
        {"request": "document"}, region="us-west-2", wait=False, session="session"
    )

    assert isinstance(job, LabelingJob)
    assert job.job_name == "job-1" and job.job_status == "InProgress"
    assert client.submissions == [
        ({"request": "document"}, "us-west-2", {"wait": False, "session": "session"})
    ]


def test_from_record_requires_job_identity_and_region():
    with pytest.raises(ValueError, match="job_name"):
        LabelingJob.from_record({}, region="us-west-2")
    with pytest.raises(ValueError, match="region"):
        LabelingJob.from_record({"job_name": "job-1"}, region="")
