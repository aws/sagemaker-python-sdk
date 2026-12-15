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
"""Unit tests for batch_api_helper module"""

import json
from unittest.mock import Mock, patch

from sagemaker.train.aws_batch.batch_api_helper import (
    _submit_service_job,
    _describe_service_job,
    _terminate_service_job,
    _list_service_job,
    _update_service_job,
)
from .conftest import (
    JOB_NAME,
    JOB_QUEUE,
    JOB_ID,
    JOB_ARN,
    REASON,
    BATCH_TAGS,
    TRAINING_TAGS,
    DEFAULT_SAGEMAKER_TRAINING_RETRY_CONFIG,
    TIMEOUT_CONFIG,
    SCHEDULING_PRIORITY,
    SHARE_IDENTIFIER,
    SUBMIT_SERVICE_JOB_RESP,
    DESCRIBE_SERVICE_JOB_RESP_RUNNING,
    LIST_SERVICE_JOB_RESP_EMPTY,
    LIST_SERVICE_JOB_RESP_WITH_JOBS,
    LIST_SERVICE_JOB_RESP_WITH_NEXT_TOKEN,
    TRAINING_JOB_PAYLOAD,
    NEXT_TOKEN,
    JOB_STATUS_RUNNING,
    QUOTA_SHARE_NAME,
    PREEMPTION_CONFIG,
)


class TestSubmitServiceJob:
    """Tests for submit_service_job function"""

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_submit_service_job_basic(self, mock_get_client):
        """Test basic submit_service_job call"""
        mock_client = Mock()
        mock_client.submit_service_job.return_value = SUBMIT_SERVICE_JOB_RESP
        mock_get_client.return_value = mock_client

        result = _submit_service_job(
            TRAINING_JOB_PAYLOAD,
            JOB_NAME,
            JOB_QUEUE,
        )

        assert result["jobArn"] == SUBMIT_SERVICE_JOB_RESP["jobArn"]
        assert result["jobName"] == SUBMIT_SERVICE_JOB_RESP["jobName"]
        assert result["jobId"] == SUBMIT_SERVICE_JOB_RESP["jobId"]
        mock_client.submit_service_job.assert_called_once()

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_submit_service_job_with_all_params(self, mock_get_client):
        """Test submit_service_job with all optional parameters"""
        mock_client = Mock()
        mock_client.submit_service_job.return_value = SUBMIT_SERVICE_JOB_RESP
        mock_get_client.return_value = mock_client

        result = _submit_service_job(
            TRAINING_JOB_PAYLOAD,
            JOB_NAME,
            JOB_QUEUE,
            retry_config=DEFAULT_SAGEMAKER_TRAINING_RETRY_CONFIG,
            scheduling_priority=SCHEDULING_PRIORITY,
            timeout=TIMEOUT_CONFIG,
            share_identifier=SHARE_IDENTIFIER,
            tags=BATCH_TAGS,
        )

        assert result["jobArn"] == SUBMIT_SERVICE_JOB_RESP["jobArn"]
        call_kwargs = mock_client.submit_service_job.call_args[1]
        assert call_kwargs["jobName"] == JOB_NAME
        assert call_kwargs["jobQueue"] == JOB_QUEUE
        assert call_kwargs["schedulingPriority"] == SCHEDULING_PRIORITY
        assert call_kwargs["shareIdentifier"] == SHARE_IDENTIFIER
        assert call_kwargs["timeoutConfig"] == TIMEOUT_CONFIG

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_submit_service_job_with_quota_share_name(self, mock_get_client):
        """Test submit_service_job with quota_share_name parameter"""
        mock_client = Mock()
        mock_client.submit_service_job.return_value = SUBMIT_SERVICE_JOB_RESP
        mock_get_client.return_value = mock_client

        result = _submit_service_job(
            TRAINING_JOB_PAYLOAD,
            JOB_NAME,
            JOB_QUEUE,
            quota_share_name=QUOTA_SHARE_NAME,
        )

        assert result["jobArn"] == SUBMIT_SERVICE_JOB_RESP["jobArn"]
        call_kwargs = mock_client.submit_service_job.call_args[1]
        assert call_kwargs["quotaShareName"] == QUOTA_SHARE_NAME
        assert "shareIdentifier" not in call_kwargs

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_submit_service_job_with_tags(self, mock_get_client):
        """Test submit_service_job merges batch and training tags"""
        mock_client = Mock()
        mock_client.submit_service_job.return_value = SUBMIT_SERVICE_JOB_RESP
        mock_get_client.return_value = mock_client

        payload = TRAINING_JOB_PAYLOAD.copy()
        payload["Tags"] = TRAINING_TAGS

        result = _submit_service_job(
            payload,
            JOB_NAME,
            JOB_QUEUE,
            tags=BATCH_TAGS,
        )

        assert result["jobArn"] == SUBMIT_SERVICE_JOB_RESP["jobArn"]
        call_kwargs = mock_client.submit_service_job.call_args[1]
        assert "tags" in call_kwargs
        # Verify tags were merged
        merged = call_kwargs["tags"]
        assert merged["batch-key"] == "batch-value"
        assert merged["training-key"] == "training-value"

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_submit_service_job_payload_serialized(self, mock_get_client):
        """Test that training payload is JSON serialized"""
        mock_client = Mock()
        mock_client.submit_service_job.return_value = SUBMIT_SERVICE_JOB_RESP
        mock_get_client.return_value = mock_client

        _submit_service_job(
            TRAINING_JOB_PAYLOAD,
            JOB_NAME,
            JOB_QUEUE,
        )

        call_kwargs = mock_client.submit_service_job.call_args[1]
        payload_str = call_kwargs["serviceRequestPayload"]
        # Verify it's a JSON string
        parsed = json.loads(payload_str)
        assert parsed["TrainingJobName"] == TRAINING_JOB_PAYLOAD["TrainingJobName"]

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_submit_service_job_payload_keeps_detailed_observability_config(self, mock_get_client):
        """Test that DetailedObservabilityConfig reaches the service request payload unchanged"""
        mock_client = Mock()
        mock_client.submit_service_job.return_value = SUBMIT_SERVICE_JOB_RESP
        mock_get_client.return_value = mock_client
        detailed_observability_config = {"HostMetrics": {"MetricLevel": "BASIC"}}

        _submit_service_job(
            {**TRAINING_JOB_PAYLOAD, "DetailedObservabilityConfig": detailed_observability_config},
            JOB_NAME,
            JOB_QUEUE,
        )

        call_kwargs = mock_client.submit_service_job.call_args[1]
        parsed = json.loads(call_kwargs["serviceRequestPayload"])
        assert parsed["DetailedObservabilityConfig"] == detailed_observability_config


class TestDescribeServiceJob:
    """Tests for describe_service_job function"""

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_describe_service_job(self, mock_get_client):
        """Test describe_service_job returns job details"""
        mock_client = Mock()
        mock_client.describe_service_job.return_value = DESCRIBE_SERVICE_JOB_RESP_RUNNING
        mock_get_client.return_value = mock_client

        result = _describe_service_job(JOB_ID)

        assert result["jobId"] == JOB_ID
        assert result["status"] == "RUNNING"
        mock_client.describe_service_job.assert_called_once_with(jobId=JOB_ID)


class TestTerminateServiceJob:
    """Tests for terminate_service_job function"""

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_terminate_service_job(self, mock_get_client):
        """Test terminate_service_job calls terminate API"""
        mock_client = Mock()
        mock_client.terminate_service_job.return_value = {}
        mock_get_client.return_value = mock_client

        result = _terminate_service_job(JOB_ID, REASON)

        assert result == {}
        mock_client.terminate_service_job.assert_called_once_with(jobId=JOB_ID, reason=REASON)

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_terminate_service_job_default_reason(self, mock_get_client):
        """Test terminate_service_job with default reason"""
        mock_client = Mock()
        mock_client.terminate_service_job.return_value = {}
        mock_get_client.return_value = mock_client

        _terminate_service_job(JOB_ID)

        call_kwargs = mock_client.terminate_service_job.call_args[1]
        assert call_kwargs["jobId"] == JOB_ID
        assert "reason" in call_kwargs


class TestListServiceJob:
    """Tests for list_service_job function"""

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_list_service_job_empty(self, mock_get_client):
        """Test list_service_job with no jobs"""
        mock_client = Mock()
        mock_client.list_service_jobs.return_value = LIST_SERVICE_JOB_RESP_EMPTY
        mock_get_client.return_value = mock_client

        gen = _list_service_job(JOB_QUEUE)
        result = next(gen)

        assert result["jobSummaryList"] == []
        assert result["nextToken"] is None

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_list_service_job_with_jobs(self, mock_get_client):
        """Test list_service_job returns jobs"""
        mock_client = Mock()
        mock_client.list_service_jobs.return_value = LIST_SERVICE_JOB_RESP_WITH_JOBS
        mock_get_client.return_value = mock_client

        gen = _list_service_job(JOB_QUEUE)
        result = next(gen)

        assert len(result["jobSummaryList"]) == 2
        assert result["jobSummaryList"][0]["jobName"] == JOB_NAME

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_list_service_job_with_pagination(self, mock_get_client):
        """Test list_service_job handles pagination"""
        mock_client = Mock()
        mock_client.list_service_jobs.side_effect = [
            LIST_SERVICE_JOB_RESP_WITH_NEXT_TOKEN,
            LIST_SERVICE_JOB_RESP_EMPTY,
        ]
        mock_get_client.return_value = mock_client

        gen = _list_service_job(JOB_QUEUE)
        first_result = next(gen)
        assert first_result["nextToken"] == NEXT_TOKEN

        second_result = next(gen)
        assert second_result["jobSummaryList"] == []

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_list_service_job_with_filters(self, mock_get_client):
        """Test list_service_job with filters"""
        mock_client = Mock()
        mock_client.list_service_jobs.return_value = LIST_SERVICE_JOB_RESP_WITH_JOBS
        mock_get_client.return_value = mock_client

        filters = [{"name": "JOB_NAME", "values": [JOB_NAME]}]
        gen = _list_service_job(JOB_QUEUE, filters=filters)
        next(gen)

        call_kwargs = mock_client.list_service_jobs.call_args[1]
        assert call_kwargs["filters"] == filters

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_list_service_job_with_status(self, mock_get_client):
        """Test list_service_job with job status filter"""
        mock_client = Mock()
        mock_client.list_service_jobs.return_value = LIST_SERVICE_JOB_RESP_WITH_JOBS
        mock_get_client.return_value = mock_client

        gen = _list_service_job(JOB_QUEUE, job_status=JOB_STATUS_RUNNING)
        next(gen)

        call_kwargs = mock_client.list_service_jobs.call_args[1]
        assert call_kwargs["jobStatus"] == JOB_STATUS_RUNNING


class TestSubmitServiceJobWithQuotaManagement:
    """Tests for submit_service_job with quota management parameters"""

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_submit_service_job_with_quota_share_name_and_preemption_config(self, mock_get_client):
        """Test submit_service_job with quota_share_name and preemption_config"""
        mock_client = Mock()
        mock_client.submit_service_job.return_value = SUBMIT_SERVICE_JOB_RESP
        mock_get_client.return_value = mock_client

        result = _submit_service_job(
            TRAINING_JOB_PAYLOAD.copy(),
            JOB_NAME,
            JOB_QUEUE,
            DEFAULT_SAGEMAKER_TRAINING_RETRY_CONFIG,
            SCHEDULING_PRIORITY,
            TIMEOUT_CONFIG,
            None,
            BATCH_TAGS,
            QUOTA_SHARE_NAME,
            PREEMPTION_CONFIG,
        )

        assert result["jobName"] == JOB_NAME
        call_kwargs = mock_client.submit_service_job.call_args[1]
        assert call_kwargs["quotaShareName"] == QUOTA_SHARE_NAME
        assert call_kwargs["preemptionConfiguration"] == PREEMPTION_CONFIG


class TestUpdateServiceJob:
    """Tests for update_service_job function"""

    @patch("sagemaker.train.aws_batch.batch_api_helper.get_batch_boto_client")
    def test_update_service_job(self, mock_get_client):
        """Test update_service_job calls update API"""
        mock_client = Mock()
        mock_client.update_service_job.return_value = {
            "jobArn": JOB_ARN,
            "jobName": JOB_NAME,
            "jobId": JOB_ID,
        }
        mock_get_client.return_value = mock_client

        result = _update_service_job(JOB_ID, SCHEDULING_PRIORITY)

        assert result["jobArn"] == JOB_ARN
        assert result["jobName"] == JOB_NAME
        assert result["jobId"] == JOB_ID
        mock_client.update_service_job.assert_called_once_with(
            jobId=JOB_ID, schedulingPriority=SCHEDULING_PRIORITY
        )
