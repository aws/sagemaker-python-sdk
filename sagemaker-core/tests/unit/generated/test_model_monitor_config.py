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
"""Unit tests for the generated ModelMonitorConfig resource (the model monitoring API)."""

from __future__ import absolute_import

import datetime
from unittest.mock import MagicMock, patch

import boto3.session
import botocore.exceptions
import pytest

from sagemaker.core.resources import Base, ModelMonitorConfig
from sagemaker.core.shapes.shapes import (
    EvalCriteriaConfig,
    EvaluationConfig,
    GetModelMonitorExecutionResponse,
    ModelMonitorExecutionSummary,
    ModelMonitorSampling,
    ModelMonitorScheduleConfig,
    MonitoringSource,
    SageMakerEndpointSource,
    Tag,
)
from sagemaker.core.utils.exceptions import DeleteFailedStatusError, FailedStatusError
from sagemaker.core.utils.utils import Unassigned

NAME = "my-endpoint-quality"
ARN = f"arn:aws:sagemaker:us-west-2:123456789012:model-monitor-eval-config/{NAME}"
ROLE_ARN = "arn:aws:iam::123456789012:role/monitoring"
CRITERIA_ARN = (
    "arn:aws:sagemaker:us-west-2:123456789012:hub-content/my-hub/JsonDoc/quality-bar/1.0.0"
)
SCHEDULED_AT = datetime.datetime(2026, 10, 22, 18, 0, tzinfo=datetime.timezone.utc)


def get_response(status="Active", **overrides):
    """A GetModelMonitorConfig response as the service returns it."""
    response = {
        "ModelMonitorConfigArn": ARN,
        "ModelMonitorConfigName": NAME,
        "MonitoringSource": {"SageMakerEndpoint": {"EndpointName": "my-endpoint"}},
        "EvaluationConfig": {
            "EvalCriteria": {
                "EvalCriteriaArn": CRITERIA_ARN,
                "EvalCriteriaVersion": "1.0.0",
                "Sampling": {"SamplingPercentage": 10.0, "MaxRecords": 50},
            }
        },
        "ScheduleConfig": {"ScheduleExpression": "rate(1 hour)"},
        "Status": status,
        "RoleArn": ROLE_ARN,
        "CreatedAt": SCHEDULED_AT,
        "UpdatedAt": SCHEDULED_AT,
        "Version": 1,
    }
    response.update(overrides)
    return response


def evaluation_config(sampling_percentage=10.0, max_records=50):
    """The EvaluationConfig shape of the create examples."""
    return EvaluationConfig(
        eval_criteria=EvalCriteriaConfig(
            eval_criteria_arn=CRITERIA_ARN,
            eval_criteria_version="1.0.0",
            sampling=ModelMonitorSampling(
                sampling_percentage=sampling_percentage, max_records=max_records
            ),
        )
    )


@pytest.fixture
def client():
    """A mocked SageMaker client returned by every client lookup of the resource."""
    mock_client = MagicMock()
    mock_client.get_model_monitor_config.return_value = get_response()
    with patch.object(Base, "get_sagemaker_client", return_value=mock_client):
        yield mock_client


@pytest.fixture
def config():
    """A ModelMonitorConfig object as get() builds it."""
    return ModelMonitorConfig.model_construct(
        model_monitor_config_arn=ARN,
        model_monitor_config_name=NAME,
        status="Active",
        status_reason=Unassigned(),
    )


class TestCreate:
    """ModelMonitorConfig.create()."""

    def test_create_sends_the_request_and_returns_the_read_resource(self, client):
        """create() serializes the nested shapes, then reads the resource back by ARN."""
        client.create_model_monitor_config.return_value = {"ModelMonitorConfigArn": ARN}

        created = ModelMonitorConfig.create(
            model_monitor_config_name=NAME,
            monitoring_source=MonitoringSource(
                sage_maker_endpoint=SageMakerEndpointSource(endpoint_name="my-endpoint")
            ),
            evaluation_config=evaluation_config(),
            schedule_config=ModelMonitorScheduleConfig(schedule_expression="rate(1 hour)"),
            role_arn=ROLE_ARN,
            client_token="token-1",
        )

        client.create_model_monitor_config.assert_called_once_with(
            ModelMonitorConfigName=NAME,
            MonitoringSource={"SageMakerEndpoint": {"EndpointName": "my-endpoint"}},
            EvaluationConfig={
                "EvalCriteria": {
                    "EvalCriteriaArn": CRITERIA_ARN,
                    "EvalCriteriaVersion": "1.0.0",
                    "Sampling": {"SamplingPercentage": 10.0, "MaxRecords": 50},
                }
            },
            ScheduleConfig={"ScheduleExpression": "rate(1 hour)"},
            RoleArn=ROLE_ARN,
            ClientToken="token-1",
        )
        client.get_model_monitor_config.assert_called_once_with(ModelMonitorConfigNameOrArn=ARN)
        assert isinstance(created, ModelMonitorConfig)
        assert created.model_monitor_config_arn == ARN
        assert created.model_monitor_config_name == NAME
        assert created.status == "Active"
        assert created.evaluation_config.eval_criteria.sampling.max_records == 50
        assert created.monitoring_source.sage_maker_endpoint.endpoint_name == "my-endpoint"


class TestCreateOptions:
    """Optional create() inputs."""

    def test_tags_serialize_as_key_value_pairs(self, client):
        """Tag shapes become the API's Key/Value dictionaries; an omitted client token is left out."""
        client.create_model_monitor_config.return_value = {"ModelMonitorConfigArn": ARN}

        ModelMonitorConfig.create(
            model_monitor_config_name=NAME,
            monitoring_source=MonitoringSource(
                sage_maker_endpoint=SageMakerEndpointSource(endpoint_name="my-endpoint")
            ),
            evaluation_config=evaluation_config(),
            schedule_config=ModelMonitorScheduleConfig(schedule_expression="rate(1 hour)"),
            role_arn=ROLE_ARN,
            tags=[Tag(key="sagemaker:project-id", value="p-123"), Tag(key="team", value="mm")],
        )

        request = client.create_model_monitor_config.call_args.kwargs
        assert request["Tags"] == [
            {"Key": "sagemaker:project-id", "Value": "p-123"},
            {"Key": "team", "Value": "mm"},
        ]
        assert "ClientToken" not in request

    def test_session_and_region_bind_to_the_object(self):
        """The session and region of get() reach the client lookup and stay on the object."""
        session = boto3.session.Session(region_name="us-east-1")
        mock_client = MagicMock()
        mock_client.get_model_monitor_config.return_value = get_response()

        with patch.object(Base, "get_sagemaker_client", return_value=mock_client) as get_client:
            config = ModelMonitorConfig.get(
                model_monitor_config_name_or_arn=NAME, session=session, region="us-east-1"
            )

        get_client.assert_called_once_with(
            session=session, region_name="us-east-1", service_name="sagemaker"
        )
        assert config._session is session
        assert config._region == "us-east-1"


class TestGetAndRefresh:
    """ModelMonitorConfig.get() and refresh()."""

    def test_get_accepts_a_name(self, client):
        """get() passes the caller's identifier through as ModelMonitorConfigNameOrArn."""
        config = ModelMonitorConfig.get(model_monitor_config_name_or_arn=NAME)

        client.get_model_monitor_config.assert_called_once_with(ModelMonitorConfigNameOrArn=NAME)
        assert config.model_monitor_config_arn == ARN
        assert config.schedule_config.schedule_expression == "rate(1 hour)"
        assert config.role_arn == ROLE_ARN
        assert config.version == 1

    def test_refresh_reads_by_arn(self, client, config):
        """refresh() identifies the resource by its ARN attribute, not by a parameter."""
        client.get_model_monitor_config.return_value = get_response(
            status="Inactive", StatusReason="paused"
        )

        config.refresh()

        client.get_model_monitor_config.assert_called_once_with(ModelMonitorConfigNameOrArn=ARN)
        assert config.status == "Inactive"
        assert config.status_reason == "paused"


class TestUpdate:
    """ModelMonitorConfig.update()."""

    def test_pause_sends_enabled_false(self, client, config):
        """Enabled=False reaches the wire; unset members are omitted; the object refreshes."""
        client.update_model_monitor_config.return_value = {
            "ModelMonitorConfigArn": ARN,
            "Status": "Updating",
        }
        client.get_model_monitor_config.return_value = get_response(status="Inactive")

        config.update(enabled=False, client_token="token-2")

        client.update_model_monitor_config.assert_called_once_with(
            ModelMonitorConfigNameOrArn=ARN, Enabled=False, ClientToken="token-2"
        )
        client.get_model_monitor_config.assert_called_once_with(ModelMonitorConfigNameOrArn=ARN)
        assert config.status == "Inactive"

    def test_resume_sends_enabled_true(self, client, config):
        """Enabled=True resumes a paused config."""
        client.update_model_monitor_config.return_value = {"ModelMonitorConfigArn": ARN}

        config.update(enabled=True)

        client.update_model_monitor_config.assert_called_once_with(
            ModelMonitorConfigNameOrArn=ARN, Enabled=True
        )

    def test_partial_update_sends_only_the_changed_members(self, client, config):
        """A schedule change leaves the evaluation config and role out of the request."""
        client.update_model_monitor_config.return_value = {"ModelMonitorConfigArn": ARN}

        config.update(schedule_config=ModelMonitorScheduleConfig(schedule_expression="rate(1 day)"))

        client.update_model_monitor_config.assert_called_once_with(
            ModelMonitorConfigNameOrArn=ARN, ScheduleConfig={"ScheduleExpression": "rate(1 day)"}
        )

    def test_update_sampling(self, client, config):
        """A new evaluation config is serialized with its nested sampling."""
        client.update_model_monitor_config.return_value = {"ModelMonitorConfigArn": ARN}

        config.update(
            evaluation_config=evaluation_config(sampling_percentage=100.0, max_records=5000)
        )

        request = client.update_model_monitor_config.call_args.kwargs
        assert request["EvaluationConfig"]["EvalCriteria"]["Sampling"] == {
            "SamplingPercentage": 100.0,
            "MaxRecords": 5000,
        }
        assert "Enabled" not in request


class TestDelete:
    """ModelMonitorConfig.delete() and wait_for_delete()."""

    def test_delete_by_arn(self, client, config):
        """delete() identifies the resource by its ARN attribute."""
        config.delete()

        client.delete_model_monitor_config.assert_called_once_with(ModelMonitorConfigNameOrArn=ARN)

    def test_wait_for_delete_ends_on_resource_not_found(self, client, config):
        """The waiter polls until GetModelMonitorConfig says the resource is gone."""
        client.get_model_monitor_config.side_effect = [
            get_response(status="Deleting"),
            botocore.exceptions.ClientError(
                {"Error": {"Code": "ResourceNotFound", "Message": "gone"}},
                "GetModelMonitorConfig",
            ),
        ]

        config.wait_for_delete(poll=0)

        assert client.get_model_monitor_config.call_count == 2

    def test_wait_for_delete_raises_on_delete_failed(self, client, config):
        """A DeleteFailed status raises with the service's reason instead of polling forever."""
        client.get_model_monitor_config.return_value = get_response(
            status="DeleteFailed", StatusReason="role cannot be assumed"
        )

        with pytest.raises(DeleteFailedStatusError, match="role cannot be assumed"):
            config.wait_for_delete(poll=0)


class TestWaitForStatus:
    """ModelMonitorConfig.wait_for_status()."""

    def test_returns_when_the_target_status_is_reached(self, client, config):
        """Creating then Active: the waiter returns after the second read."""
        client.get_model_monitor_config.side_effect = [
            get_response(status="Creating"),
            get_response(status="Active"),
        ]

        config.wait_for_status("Active", poll=0)

        assert client.get_model_monitor_config.call_count == 2
        assert config.status == "Active"

    def test_failed_raises_with_the_status_reason(self, client, config):
        """A Failed config raises FailedStatusError carrying StatusReason."""
        client.get_model_monitor_config.return_value = get_response(
            status="Failed", StatusReason="criteria version not found"
        )

        with pytest.raises(FailedStatusError, match="criteria version not found"):
            config.wait_for_status("Active", poll=0)


class TestGetAll:
    """ModelMonitorConfig.get_all()."""

    def test_lists_the_target_and_reads_each_config(self, client):
        """get_all() requires the target, pages with NextToken and refreshes each summary by ARN."""
        other_arn = ARN + "-2"
        client.list_model_monitor_configs.side_effect = [
            {
                "ModelMonitorConfigSummaries": [
                    {
                        "ModelMonitorConfigArn": ARN,
                        "ModelMonitorConfigName": NAME,
                        "Status": "Active",
                        "Target": {"TargetType": "SageMakerEndpoint", "TargetName": "my-endpoint"},
                        "CreatedAt": SCHEDULED_AT,
                    }
                ],
                "NextToken": "page-2",
            },
            {
                "ModelMonitorConfigSummaries": [
                    {
                        "ModelMonitorConfigArn": other_arn,
                        "ModelMonitorConfigName": NAME + "-2",
                        "Status": "Inactive",
                        "Target": {"TargetType": "SageMakerEndpoint", "TargetName": "my-endpoint"},
                        "CreatedAt": SCHEDULED_AT,
                    }
                ]
            },
        ]
        client.get_model_monitor_config.side_effect = [
            get_response(),
            get_response(status="Inactive", ModelMonitorConfigArn=other_arn),
        ]

        configs = list(
            ModelMonitorConfig.get_all(target_type="SageMakerEndpoint", target_name="my-endpoint")
        )

        assert [call.kwargs for call in client.list_model_monitor_configs.call_args_list] == [
            {"TargetType": "SageMakerEndpoint", "TargetName": "my-endpoint"},
            {"TargetType": "SageMakerEndpoint", "TargetName": "my-endpoint", "NextToken": "page-2"},
        ]
        assert [call.kwargs for call in client.get_model_monitor_config.call_args_list] == [
            {"ModelMonitorConfigNameOrArn": ARN},
            {"ModelMonitorConfigNameOrArn": other_arn},
        ]
        assert [c.model_monitor_config_arn for c in configs] == [ARN, other_arn]
        assert [c.status for c in configs] == ["Active", "Inactive"]


class TestExecutions:
    """ModelMonitorConfig.get_execution() and get_all_executions()."""

    def test_get_execution(self, client, config):
        """get_execution() identifies the run by the config ARN and its scheduled time."""
        client.get_model_monitor_execution.return_value = {
            "ModelMonitorConfigArn": ARN,
            "ModelMonitorConfigName": NAME,
            "ScheduledAt": SCHEDULED_AT,
            "Status": "Completed",
            "TracesRead": 120,
            "TracesSampled": 12,
            "ScorerCount": 1,
            "PerScorer": [
                {
                    "EvaluatorArn": CRITERIA_ARN,
                    "ScorerInvocationsRun": 12,
                    "ScorerInvocationsSucceeded": 12,
                }
            ],
        }

        execution = config.get_execution(scheduled_at=SCHEDULED_AT)

        client.get_model_monitor_execution.assert_called_once_with(
            ModelMonitorConfigNameOrArn=ARN, ScheduledAt=SCHEDULED_AT
        )
        assert isinstance(execution, GetModelMonitorExecutionResponse)
        assert execution.status == "Completed"
        assert execution.traces_sampled == 12
        assert execution.per_scorer[0].evaluator_arn == CRITERIA_ARN
        assert execution.per_scorer[0].scorer_invocations_succeeded == 12

    def test_get_all_executions(self, client, config):
        """get_all_executions() lists by the config ARN and yields summaries without a re-read."""
        client.list_model_monitor_executions.return_value = {
            "ModelMonitorExecutionSummaries": [
                {"ScheduledAt": SCHEDULED_AT, "Status": "Completed", "TracesSampled": 12},
                {
                    "ScheduledAt": SCHEDULED_AT - datetime.timedelta(hours=1),
                    "Status": "Failed",
                },
            ]
        }

        executions = list(config.get_all_executions(status_equals=None))

        client.list_model_monitor_executions.assert_called_once_with(
            ModelMonitorConfigNameOrArn=ARN
        )
        assert all(isinstance(e, ModelMonitorExecutionSummary) for e in executions)
        assert [e.status for e in executions] == ["Completed", "Failed"]
        assert executions[0].traces_sampled == 12
        client.get_model_monitor_config.assert_not_called()
