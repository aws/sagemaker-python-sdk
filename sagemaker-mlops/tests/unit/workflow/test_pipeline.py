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
"""Unit tests for workflow pipeline."""

from __future__ import absolute_import

import pytest
from unittest.mock import Mock, patch

from sagemaker.mlops.workflow.pipeline import Pipeline, PipelineGraph, format_start_parameters
from sagemaker.mlops.workflow.steps import Step, StepTypeEnum


@pytest.fixture
def mock_session():
    session = Mock()
    session.boto_session.client.return_value = Mock()
    session.sagemaker_client = Mock()
    session.local_mode = False
    session.sagemaker_config = {}
    return session


@pytest.fixture
def mock_step():
    step = Mock(spec=Step)
    step.name = "test-step"
    step.step_type = StepTypeEnum.TRAINING
    step.to_request.return_value = {"Name": "test-step", "Type": "Training"}
    return step


def test_pipeline_init(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    assert pipeline.name == "test-pipeline"
    assert len(pipeline.steps) == 1
    assert pipeline.sagemaker_session == mock_session


def test_pipeline_create_without_role_auto_resolves(mock_session, mock_step):
    """When no role is provided, create() auto-resolves a pipeline role instead of raising."""
    mock_session.local_mode = True
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    auto_arn = "arn:aws:iam::123456789012:role/SageMaker-AutoRole-Pipeline"
    with patch("sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value=None):
        with patch(
            "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role", return_value=auto_arn
        ) as mock_resolve:
            pipeline.create()
            mock_resolve.assert_called_once_with(
                provided_role=None,
                role_type="pipeline",
                sagemaker_session=mock_session,
            )
            mock_session.sagemaker_client.create_pipeline.assert_called_once()


def test_format_start_parameters():
    params = {"param1": "value1", "param2": 123}
    result = format_start_parameters(params)
    assert result == [{"Name": "param1", "Value": "value1"}, {"Name": "param2", "Value": "123"}]


def test_format_start_parameters_none():
    assert format_start_parameters(None) is None


def test_pipeline_graph_detects_cycle():
    step1 = Mock(spec=Step)
    step1.name = "step1"
    step1._find_step_dependencies.return_value = ["step2"]

    step2 = Mock(spec=Step)
    step2.name = "step2"
    step2._find_step_dependencies.return_value = ["step1"]

    with pytest.raises(ValueError, match="Cycle detected"):
        PipelineGraph([step1, step2])


def test_pipeline_create_local_mode(mock_session, mock_step):
    mock_session.local_mode = True
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value="role-arn"
    ), patch(
        "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
        side_effect=lambda provided_role, **kw: provided_role,
    ):
        pipeline.create(
            role_arn="role-arn",
            description="test",
            parallelism_config={"MaxParallelExecutionSteps": 2},
        )
        mock_session.sagemaker_client.create_pipeline.assert_called_once()


def test_pipeline_create_large_definition(mock_session, mock_step):
    mock_session.local_mode = False
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    large_definition = "x" * (1024 * 101)
    with patch.object(pipeline, "definition", return_value=large_definition):
        with patch(
            "sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value="role-arn"
        ):
            with patch(
                "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
                side_effect=lambda provided_role, **kw: provided_role,
            ):
                with patch(
                    "sagemaker.mlops.workflow.pipeline.s3.determine_bucket_and_prefix",
                    return_value=("bucket", "key"),
                ):
                    with patch(
                        "sagemaker.mlops.workflow.pipeline.s3.S3Uploader.upload_string_as_file_body"
                    ):
                        pipeline.create(role_arn="role-arn")
                        mock_session.sagemaker_client.create_pipeline.assert_called_once()


def test_pipeline_update_without_role_auto_resolves(mock_session, mock_step):
    """When no role is provided, update() auto-resolves a pipeline role instead of raising."""
    mock_session.local_mode = True
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    auto_arn = "arn:aws:iam::123456789012:role/SageMaker-AutoRole-Pipeline"
    with patch("sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value=None):
        with patch(
            "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role", return_value=auto_arn
        ) as mock_resolve:
            pipeline.update()
            mock_resolve.assert_called_once_with(
                provided_role=None,
                role_type="pipeline",
                sagemaker_session=mock_session,
            )
            mock_session.sagemaker_client.update_pipeline.assert_called_once()


def test_pipeline_update_local_mode(mock_session, mock_step):
    mock_session.local_mode = True
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value="role-arn"
    ), patch(
        "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
        side_effect=lambda provided_role, **kw: provided_role,
    ):
        pipeline.update(
            role_arn="role-arn",
            description="test",
            parallelism_config={"MaxParallelExecutionSteps": 2},
        )
        mock_session.sagemaker_client.update_pipeline.assert_called_once()


def test_pipeline_upsert_without_role_auto_resolves(mock_session, mock_step):
    """When no role is provided, upsert() auto-resolves a pipeline role instead of raising."""
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    auto_arn = "arn:aws:iam::123456789012:role/SageMaker-AutoRole-Pipeline"
    with patch("sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value=None):
        with patch("sagemaker.mlops.workflow.pipeline.format_tags", return_value=None):
            with patch(
                "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
                return_value=auto_arn,
            ) as mock_resolve:
                with patch.object(
                    pipeline, "create", return_value={"PipelineArn": "arn"}
                ) as mock_create:
                    pipeline.upsert()
                    mock_resolve.assert_called_once_with(
                        provided_role=None,
                        role_type="pipeline",
                        sagemaker_session=mock_session,
                    )
                    # The auto-resolved role flows into create().
                    mock_create.assert_called_once()
                    assert mock_create.call_args.args[0] == auto_arn


def test_pipeline_upsert_existing_pipeline(mock_session, mock_step):
    from botocore.exceptions import ClientError

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    error = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "already exists"}}, "create_pipeline"
    )
    update_response = {"PipelineArn": "arn:aws:sagemaker:us-west-2:123456789012:pipeline/test"}
    mock_session.sagemaker_client.list_tags.return_value = {
        "Tags": [{"Key": "old", "Value": "tag"}]
    }

    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value="role-arn"
    ):
        with patch(
            "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
            side_effect=lambda provided_role, **kw: provided_role,
        ):
            with patch(
                "sagemaker.mlops.workflow.pipeline.format_tags",
                return_value=[{"Key": "new", "Value": "tag"}],
            ):
                with patch.object(pipeline, "create", side_effect=error):
                    with patch.object(pipeline, "update", return_value=update_response):
                        pipeline.upsert(role_arn="role-arn", tags=[{"Key": "new", "Value": "tag"}])
                        mock_session.sagemaker_client.add_tags.assert_called_once()


def test_pipeline_upsert_existing_pipeline_with_lowercase_tags(mock_session, mock_step):
    from botocore.exceptions import ClientError

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session._append_sagemaker_config_tags.side_effect = lambda tags, path: tags
    mock_session.sagemaker_client.create_pipeline.side_effect = ClientError(
        {
            "Error": {
                "Code": "ValidationException",
                "Message": "Pipeline test-pipeline already exists",
            }
        },
        "create_pipeline",
    )
    mock_session.sagemaker_client.update_pipeline.return_value = {"PipelineArn": "arn:pipeline"}
    mock_session.sagemaker_client.list_tags.return_value = {
        "Tags": [{"Key": "old", "Value": "tag"}]
    }

    # upsert() validates the role (STS/IAM); pass it through as the sibling tests do.
    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
        side_effect=lambda provided_role, **kw: provided_role,
    ), patch.object(pipeline, "definition", return_value="{}"):
        pipeline.upsert(role_arn="role-arn", tags=[{"key": "project-id", "value": "p-1"}])

    expected = [{"Key": "project-id", "Value": "p-1"}, {"Key": "old", "Value": "tag"}]
    assert mock_session.sagemaker_client.create_pipeline.call_args.kwargs["Tags"][0] == expected[0]
    mock_session.sagemaker_client.add_tags.assert_called_once_with(
        ResourceArn="arn:pipeline", Tags=expected
    )


def test_pipeline_upsert_existing_pipeline_skips_service_managed_tags(mock_session, mock_step):
    from botocore.exceptions import ClientError

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session._append_sagemaker_config_tags.side_effect = lambda tags, path: tags
    mock_session.sagemaker_client.create_pipeline.side_effect = ClientError(
        {
            "Error": {
                "Code": "ValidationException",
                "Message": "Pipeline test-pipeline already exists",
            }
        },
        "create_pipeline",
    )
    mock_session.sagemaker_client.update_pipeline.return_value = {"PipelineArn": "arn:pipeline"}
    mock_session.sagemaker_client.list_tags.return_value = {
        "Tags": [{"Key": "aws:tag:domain", "Value": "x"}, {"Key": "old", "Value": "tag"}]
    }
    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
        side_effect=lambda provided_role, **kw: provided_role,
    ), patch.object(pipeline, "definition", return_value="{}"):
        pipeline.upsert(role_arn="role-arn", tags=[{"key": "project-id", "value": "p-1"}])

    sent = mock_session.sagemaker_client.add_tags.call_args.kwargs["Tags"]
    assert {t["Key"] for t in sent} == {"project-id", "old"}


def test_pipeline_start_with_selective_execution(mock_session, mock_step):
    from sagemaker.mlops.workflow.selective_execution_config import SelectiveExecutionConfig

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    mock_session.sagemaker_client.start_pipeline_execution.return_value = {
        "PipelineExecutionArn": "arn"
    }
    mock_session.sagemaker_client.list_pipeline_executions.return_value = {
        "PipelineExecutionSummaries": [{"PipelineExecutionArn": "latest-arn"}]
    }

    config = SelectiveExecutionConfig(selected_steps=["step1"], reference_latest_execution=True)
    pipeline.start(selective_execution_config=config)
    mock_session.sagemaker_client.start_pipeline_execution.assert_called_once()


def test_pipeline_start_local_mode(mock_session, mock_step):
    mock_session.local_mode = True
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    pipeline.start(parameters={"param": "value"})
    mock_session.sagemaker_client.start_pipeline_execution.assert_called_once()


def test_create_args_converts_parallelism_config_to_dict(mock_session, mock_step):
    """Regression for #5354.

    ``_create_args`` (used by create/update/upsert) must convert a ParallelismConfiguration
    object to its request dict, because boto rejects the object with a ParamValidationError.
    """
    from sagemaker.mlops.workflow.parallelism_config import ParallelismConfiguration

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    with patch.object(pipeline, "definition", return_value="{}"):
        kwargs = pipeline._create_args(
            "role-arn", "desc", ParallelismConfiguration(max_parallel_execution_steps=5)
        )

    assert kwargs["ParallelismConfiguration"] == {"MaxParallelExecutionSteps": 5}
    assert isinstance(kwargs["ParallelismConfiguration"], dict)


def test_create_args_omits_parallelism_config_when_none(mock_session, mock_step):
    """A None parallelism_config must not add the key (and must not raise)."""
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    with patch.object(pipeline, "definition", return_value="{}"):
        kwargs = pipeline._create_args("role-arn", "desc", None)

    assert "ParallelismConfiguration" not in kwargs


def test_create_args_output_passes_real_boto_param_validation():
    """End-to-end proof for #5354 against the real SageMaker service model (offline).

    boto3's client-side ParamValidator (no network, no credentials) is exactly what raised the
    reported ParamValidationError. This asserts that the raw ParallelismConfiguration object is
    rejected by that validator, while the value produced by ``_resolve_parallelism_config`` is
    accepted -- reproducing the bug and proving the fix at the boto layer, not just via mocks.
    """
    import boto3
    from botocore import validate

    from sagemaker.mlops.workflow.parallelism_config import ParallelismConfiguration
    from sagemaker.mlops.workflow.pipeline import _resolve_parallelism_config

    shape = (
        boto3.client("sagemaker", region_name="us-west-2")
        .meta.service_model.operation_model("CreatePipeline")
        .input_shape
    )
    validator = validate.ParamValidator()
    base = {
        "PipelineName": "p",
        "RoleArn": "arn:aws:iam::111111111111:role/x",
        "PipelineDefinition": "{}",
        "ClientRequestToken": "x" * 32,
    }
    cfg = ParallelismConfiguration(max_parallel_execution_steps=5)

    # The raw object is what the old code passed -- boto rejects it.
    raw_report = validator.validate({**base, "ParallelismConfiguration": cfg}, shape)
    assert raw_report.has_errors()

    # The converted value the fix passes -- boto accepts it.
    fixed_report = validator.validate(
        {**base, "ParallelismConfiguration": _resolve_parallelism_config(cfg)}, shape
    )
    assert not fixed_report.has_errors()


def test_create_args_passes_through_dict_parallelism_config(mock_session, mock_step):
    """Backwards compat for #5354: a caller who used the pre-fix ``.to_request()`` workaround
    passes an already-converted dict; it must be forwarded unchanged, not re-converted."""
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    with patch.object(pipeline, "definition", return_value="{}"):
        kwargs = pipeline._create_args("role-arn", "desc", {"MaxParallelExecutionSteps": 3})

    assert kwargs["ParallelismConfiguration"] == {"MaxParallelExecutionSteps": 3}


def test_pipeline_start_converts_parallelism_config_to_dict(mock_session, mock_step):
    """Regression for #5354: start() must pass a dict to boto, not a ParallelismConfiguration."""
    from sagemaker.mlops.workflow.parallelism_config import ParallelismConfiguration

    mock_session.local_mode = False
    mock_session.sagemaker_client.start_pipeline_execution.return_value = {
        "PipelineExecutionArn": "arn"
    }
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    pipeline.start(parallelism_config=ParallelismConfiguration(max_parallel_execution_steps=7))

    call_kwargs = mock_session.sagemaker_client.start_pipeline_execution.call_args.kwargs
    assert call_kwargs["ParallelismConfiguration"] == {"MaxParallelExecutionSteps": 7}
    assert isinstance(call_kwargs["ParallelismConfiguration"], dict)


def test_pipeline_get_latest_execution_arn_none(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session.sagemaker_client.list_pipeline_executions.return_value = {
        "PipelineExecutionSummaries": []
    }

    result = pipeline._get_latest_execution_arn()
    assert result is None


def test_pipeline_build_parameters_from_execution(mock_session, mock_step):

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    mock_session.sagemaker_client.list_pipeline_parameters_for_execution.return_value = {
        "PipelineParameters": [{"Name": "param1", "Value": "value1"}]
    }

    result = pipeline.build_parameters_from_execution("arn", {"param1": "new_value"})
    assert result == {"param1": "new_value"}


def test_pipeline_validate_parameter_overrides_invalid():
    from sagemaker.mlops.workflow.pipeline import Pipeline

    with pytest.raises(ValueError, match="not present in the pipeline execution"):
        Pipeline._validate_parameter_overrides("arn", {"param1": "value1"}, {"param2": "value2"})


def test_pipeline_put_triggers_without_role_auto_resolves(mock_session, mock_step):
    """When no role is provided, put_triggers() auto-resolves a pipeline role instead of raising.

    With an empty trigger list it still reaches the (later) "no triggers" TypeError,
    which proves role resolution succeeded rather than raising the old ValueError.
    """
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    auto_arn = "arn:aws:iam::123456789012:role/SageMaker-AutoRole-Pipeline"
    with patch("sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value=None):
        with patch(
            "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role", return_value=auto_arn
        ) as mock_resolve:
            with pytest.raises(TypeError, match="No Triggers provided"):
                pipeline.put_triggers([])
            mock_resolve.assert_called_once_with(
                provided_role=None,
                role_type="pipeline",
                sagemaker_session=mock_session,
            )


def test_pipeline_put_triggers_empty_list_raises_error(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value="role-arn"
    ), patch(
        "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
        side_effect=lambda provided_role, **kw: provided_role,
    ):
        with pytest.raises(TypeError, match="No Triggers provided"):
            pipeline.put_triggers([])


def test_pipeline_put_triggers_pipeline_not_exists(mock_session, mock_step):
    from botocore.exceptions import ClientError
    from sagemaker.mlops.workflow.triggers import PipelineSchedule

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    error = ClientError({"Error": {"Code": "ResourceNotFound"}}, "describe_pipeline")
    mock_session.sagemaker_client.describe_pipeline.side_effect = error

    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value="role-arn"
    ), patch(
        "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
        side_effect=lambda provided_role, **kw: provided_role,
    ):
        with pytest.raises(RuntimeError, match="does not exist"):
            pipeline.put_triggers([PipelineSchedule(rate=(1, "hour"))], role_arn="role-arn")


def test_pipeline_put_triggers_unsupported_type(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session.sagemaker_client.describe_pipeline.return_value = {"PipelineArn": "arn"}

    with patch(
        "sagemaker.mlops.workflow.pipeline.resolve_value_from_config", return_value="role-arn"
    ), patch(
        "sagemaker.mlops.workflow.pipeline.resolve_and_validate_role",
        side_effect=lambda provided_role, **kw: provided_role,
    ):
        with patch("sagemaker.mlops.workflow.pipeline.validate_default_parameters_for_schedules"):
            with pytest.raises(TypeError, match="Unsupported TriggerType"):
                pipeline.put_triggers([Mock()], role_arn="role-arn")


def test_pipeline_describe_trigger_empty_name(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    with pytest.raises(TypeError, match="No trigger name provided"):
        pipeline.describe_trigger("")


def test_pipeline_describe_trigger_success(mock_session, mock_step):
    from datetime import datetime
    import pytz

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_schedule = {
        "Arn": "arn",
        "ScheduleExpression": "rate(1 hour)",
        "State": "ENABLED",
        "StartDate": datetime.now(tz=pytz.utc),
        "Target": {"RoleArn": "role-arn"},
    }
    pipeline._event_bridge_scheduler_helper.describe_schedule = Mock(return_value=mock_schedule)

    result = pipeline.describe_trigger("trigger-name")
    assert "Schedule_Arn" in result


def test_pipeline_delete_triggers_not_found(mock_session, mock_step):
    from botocore.exceptions import ClientError

    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    error = ClientError({"Error": {"Code": "ResourceNotFoundException"}}, "delete_schedule")
    pipeline._event_bridge_scheduler_helper.delete_schedule = Mock(side_effect=error)

    pipeline.delete_triggers(["trigger-name"])


def test_pipeline_execution_stop(mock_session):
    from sagemaker.mlops.workflow.pipeline import PipelineExecution

    execution = PipelineExecution(arn="arn", sagemaker_session=mock_session)
    execution.stop()
    mock_session.sagemaker_client.stop_pipeline_execution.assert_called_once()


def test_pipeline_execution_describe(mock_session):
    from sagemaker.mlops.workflow.pipeline import PipelineExecution

    execution = PipelineExecution(arn="arn", sagemaker_session=mock_session)
    execution.describe()
    mock_session.sagemaker_client.describe_pipeline_execution.assert_called_once()


def test_pipeline_execution_list_steps(mock_session):
    from sagemaker.mlops.workflow.pipeline import PipelineExecution

    mock_session.sagemaker_client.list_pipeline_execution_steps.return_value = {
        "PipelineExecutionSteps": []
    }
    execution = PipelineExecution(arn="arn", sagemaker_session=mock_session)
    result = execution.list_steps()
    assert result == []


def test_pipeline_execution_list_parameters(mock_session):
    from sagemaker.mlops.workflow.pipeline import PipelineExecution

    execution = PipelineExecution(arn="arn", sagemaker_session=mock_session)
    execution.list_parameters(max_results=10, next_token="token")
    mock_session.sagemaker_client.list_pipeline_parameters_for_execution.assert_called_once()


def test_pipeline_execution_wait(mock_session):
    from sagemaker.mlops.workflow.pipeline import PipelineExecution

    execution = PipelineExecution(arn="arn", sagemaker_session=mock_session)
    with patch("botocore.waiter.create_waiter_with_client") as mock_waiter:
        mock_waiter.return_value.wait = Mock()
        execution.wait(delay=10, max_attempts=5)
        mock_waiter.return_value.wait.assert_called_once()


@pytest.mark.parametrize("status", ["Failed", "Stopped"])
def test_pipeline_execution_wait_stops_on_terminal_failure(mock_session, status):
    import boto3
    from botocore.exceptions import WaiterError
    from botocore.stub import Stubber
    from sagemaker.mlops.workflow.pipeline import PipelineExecution

    client = boto3.client(
        "sagemaker",
        region_name="us-west-2",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )
    mock_session.sagemaker_client = client
    execution = PipelineExecution(arn="arn", sagemaker_session=mock_session)

    with Stubber(client) as stubber:
        stubber.add_response(
            "describe_pipeline_execution",
            {"PipelineExecutionStatus": status},
            {"PipelineExecutionArn": "arn"},
        )
        with pytest.raises(WaiterError, match="terminal failure state"):
            execution.wait(delay=0, max_attempts=3)
        stubber.assert_no_pending_responses()


def test_get_function_step_result_invalid_step(mock_session):
    from sagemaker.mlops.workflow.pipeline import get_function_step_result

    with pytest.raises(ValueError, match="Invalid step name"):
        get_function_step_result("invalid", [], "exec-id", mock_session)


def test_get_function_step_result_local_mode_no_metadata():
    from sagemaker.mlops.workflow.pipeline import get_function_step_result
    from sagemaker.core.local.local_session import LocalSession

    local_session = Mock(spec=LocalSession)
    step_list = [{"StepName": "step1"}]

    with pytest.raises(RuntimeError, match="not in Completed status"):
        get_function_step_result("step1", step_list, "exec-id", local_session)


def test_get_function_step_result_wrong_step_type(mock_session):
    from sagemaker.mlops.workflow.pipeline import get_function_step_result

    step_list = [{"StepName": "step1", "Metadata": {"Processing": {"Arn": "arn"}}}]

    with pytest.raises(ValueError, match="@step decorator"):
        get_function_step_result("step1", step_list, "exec-id", mock_session)


def test_get_function_step_result_wrong_container(mock_session):
    from sagemaker.mlops.workflow.pipeline import get_function_step_result

    step_list = [
        {
            "StepName": "step1",
            "Metadata": {
                "TrainingJob": {"Arn": "arn:aws:sagemaker:us-west-2:123456789012:training-job/job"}
            },
        }
    ]
    mock_session.sagemaker_client.describe_training_job.return_value = {
        "AlgorithmSpecification": {"ContainerEntrypoint": ["python"]},
        "OutputDataConfig": {"S3OutputPath": "s3://bucket/path"},
    }

    with pytest.raises(ValueError, match="@step decorator"):
        get_function_step_result("step1", step_list, "exec-id", mock_session)


def test_get_function_step_result_incomplete_job(mock_session):
    from sagemaker.mlops.workflow.pipeline import get_function_step_result
    from sagemaker.core.remote_function.job import JOBS_CONTAINER_ENTRYPOINT
    from sagemaker.core.remote_function.errors import RemoteFunctionError

    step_list = [
        {
            "StepName": "step1",
            "Metadata": {
                "TrainingJob": {"Arn": "arn:aws:sagemaker:us-west-2:123456789012:training-job/job"}
            },
        }
    ]
    mock_session.sagemaker_client.describe_training_job.return_value = {
        "AlgorithmSpecification": {"ContainerEntrypoint": JOBS_CONTAINER_ENTRYPOINT},
        "OutputDataConfig": {"S3OutputPath": "s3://bucket/path"},
        "TrainingJobStatus": "Failed",
        "Environment": {"REMOTE_FUNCTION_SECRET_KEY": "key"},
    }

    with pytest.raises(RemoteFunctionError, match="not in Completed status"):
        get_function_step_result("step1", step_list, "exec-id", mock_session)


def test_get_function_step_result_success(mock_session):
    from sagemaker.mlops.workflow.pipeline import get_function_step_result
    from sagemaker.core.remote_function.job import JOBS_CONTAINER_ENTRYPOINT

    step_list = [
        {
            "StepName": "step1",
            "Metadata": {
                "TrainingJob": {"Arn": "arn:aws:sagemaker:us-west-2:123456789012:training-job/job"}
            },
        }
    ]
    mock_session.sagemaker_client.describe_training_job.return_value = {
        "AlgorithmSpecification": {"ContainerEntrypoint": JOBS_CONTAINER_ENTRYPOINT},
        "OutputDataConfig": {"S3OutputPath": "s3://bucket/path/exec-id/step1/results"},
        "TrainingJobStatus": "Completed",
        "Environment": {"REMOTE_FUNCTION_SECRET_KEY": "key"},
    }

    with patch("sagemaker.mlops.workflow.pipeline.deserialize_obj_from_s3", return_value="result"):
        result = get_function_step_result("step1", step_list, "exec-id", mock_session)
        assert result == "result"


def test_pipeline_graph_from_pipeline(mock_session, mock_step):
    from sagemaker.mlops.workflow.pipeline import PipelineGraph

    mock_step._find_step_dependencies.return_value = []
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)

    with patch("sagemaker.mlops.workflow.pipeline.StepsCompiler") as mock_compiler:
        mock_compiler.return_value.build.return_value = [mock_step]
        graph = PipelineGraph.from_pipeline(pipeline)
        assert graph is not None


def test_pipeline_graph_get_steps_in_sub_dag_invalid_step(mock_step):
    from sagemaker.mlops.workflow.pipeline import PipelineGraph

    mock_step._find_step_dependencies.return_value = []
    graph = PipelineGraph([mock_step])

    invalid_step = Mock(spec=Step)
    invalid_step.name = "invalid"

    with pytest.raises(ValueError, match="does not exist"):
        graph.get_steps_in_sub_dag(invalid_step)


def test_pipeline_graph_iteration(mock_step):
    from sagemaker.mlops.workflow.pipeline import PipelineGraph

    mock_step._find_step_dependencies.return_value = []
    graph = PipelineGraph([mock_step])

    steps = list(graph)
    assert len(steps) == 1


def test_generate_step_map_duplicate_names():
    from sagemaker.mlops.workflow.pipeline import _generate_step_map

    step1 = Mock(spec=Step)
    step1.name = "duplicate"
    step2 = Mock(spec=Step)
    step2.name = "duplicate"

    step_map = {}
    with pytest.raises(ValueError, match="duplicate names"):
        _generate_step_map([step1, step2], step_map)


def test_pipeline_latest_version_id(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session.sagemaker_client.list_pipeline_versions.return_value = {
        "PipelineVersionSummaries": [{"PipelineVersionId": 123}]
    }
    assert pipeline.latest_pipeline_version_id == 123


def test_pipeline_latest_version_id_none(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session.sagemaker_client.list_pipeline_versions.return_value = {
        "PipelineVersionSummaries": []
    }
    assert pipeline.latest_pipeline_version_id is None


def test_pipeline_describe_with_version_id(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    pipeline.describe(pipeline_version_id=123)
    mock_session.sagemaker_client.describe_pipeline.assert_called_once_with(
        PipelineName="test-pipeline", PipelineVersionId=123
    )


def test_pipeline_start_with_version_id(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session.sagemaker_client.start_pipeline_execution.return_value = {
        "PipelineExecutionArn": "arn"
    }
    pipeline.start(pipeline_version_id=123)
    call_kwargs = mock_session.sagemaker_client.start_pipeline_execution.call_args[1]
    assert call_kwargs["PipelineVersionId"] == 123


MANAGED_PIPELINE_ARN = "arn:aws:sagemaker:us-west-2:aws:pipeline/aws-system-pipeline-example"
EXECUTION_ROLE_ARN = "arn:aws:iam::123456789012:role/ExecutionRole"


def test_pipeline_start_managed_pipeline_with_role_arn(mock_session):
    pipeline = Pipeline(name=MANAGED_PIPELINE_ARN, sagemaker_session=mock_session)
    mock_session.sagemaker_client.start_pipeline_execution.return_value = {
        "PipelineExecutionArn": "arn:aws:sagemaker:us-west-2:123456789012:pipeline/"
        "aws-system-pipeline-example/execution/abc123"
    }
    pipeline.start(role_arn=EXECUTION_ROLE_ARN, parameters={"InputPath": "s3://bucket/in"})
    mock_session.sagemaker_client.start_pipeline_execution.assert_called_once_with(
        PipelineName=MANAGED_PIPELINE_ARN,
        RoleArn=EXECUTION_ROLE_ARN,
        PipelineParameters=[{"Name": "InputPath", "Value": "s3://bucket/in"}],
    )


def test_pipeline_start_without_role_arn_omits_it(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    mock_session.sagemaker_client.start_pipeline_execution.return_value = {
        "PipelineExecutionArn": "arn"
    }
    pipeline.start()
    call_kwargs = mock_session.sagemaker_client.start_pipeline_execution.call_args[1]
    assert "RoleArn" not in call_kwargs


def test_pipeline_start_with_role_arn_does_not_retry_access_denied(mock_session):
    from botocore.exceptions import ClientError

    pipeline = Pipeline(name=MANAGED_PIPELINE_ARN, sagemaker_session=mock_session)
    mock_session.sagemaker_client.start_pipeline_execution.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}},
        "StartPipelineExecution",
    )
    with patch("sagemaker.mlops.workflow.pipeline.retry_with_backoff") as mock_retry:
        with pytest.raises(ClientError):
            pipeline.start(role_arn=EXECUTION_ROLE_ARN)
    mock_retry.assert_not_called()
    assert mock_session.sagemaker_client.start_pipeline_execution.call_count == 1


def test_pipeline_start_without_role_arn_retries_access_denied(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    with patch(
        "sagemaker.mlops.workflow.pipeline.retry_with_backoff",
        return_value={"PipelineExecutionArn": "arn"},
    ) as mock_retry:
        pipeline.start()
    mock_retry.assert_called_once()
    assert mock_retry.call_args[1]["botocore_client_error_code"] == "AccessDeniedException"


def test_pipeline_list_versions(mock_session, mock_step):
    pipeline = Pipeline(name="test-pipeline", steps=[mock_step], sagemaker_session=mock_session)
    pipeline.list_pipeline_versions(sort_order="Descending", max_results=10)
    mock_session.sagemaker_client.list_pipeline_versions.assert_called_once_with(
        PipelineName="test-pipeline", SortOrder="Descending", MaxResults=10
    )


def test_pipeline_execution_result_waiter_error(mock_session):
    from sagemaker.mlops.workflow.pipeline import PipelineExecution
    from botocore.exceptions import WaiterError

    execution = PipelineExecution(
        arn="arn:aws:sagemaker:us-west-2:123456789012:pipeline/test/execution/exec-id",
        sagemaker_session=mock_session,
    )

    with patch.object(execution, "wait", side_effect=WaiterError("name", "reason", {})):
        with pytest.raises(WaiterError):
            execution.result("step1")


def test_pipeline_execution_result_terminal_failure(mock_session):
    from sagemaker.mlops.workflow.pipeline import PipelineExecution
    from botocore.exceptions import WaiterError
    from sagemaker.core.remote_function.job import JOBS_CONTAINER_ENTRYPOINT

    execution = PipelineExecution(
        arn="arn:aws:sagemaker:us-west-2:123456789012:pipeline/test/execution/exec-id",
        sagemaker_session=mock_session,
    )
    mock_session.sagemaker_client.list_pipeline_execution_steps.return_value = {
        "PipelineExecutionSteps": [
            {
                "StepName": "step1",
                "Metadata": {
                    "TrainingJob": {
                        "Arn": "arn:aws:sagemaker:us-west-2:123456789012:training-job/job"
                    }
                },
            }
        ]
    }
    mock_session.sagemaker_client.describe_training_job.return_value = {
        "AlgorithmSpecification": {"ContainerEntrypoint": JOBS_CONTAINER_ENTRYPOINT},
        "OutputDataConfig": {"S3OutputPath": "s3://bucket/path/exec-id/step1/results"},
        "TrainingJobStatus": "Completed",
        "Environment": {"REMOTE_FUNCTION_SECRET_KEY": "key"},
    }

    with patch.object(
        execution,
        "wait",
        side_effect=WaiterError("name", "Waiter encountered a terminal failure state", {}),
    ):
        with patch(
            "sagemaker.mlops.workflow.pipeline.deserialize_obj_from_s3", return_value="result"
        ):
            result = execution.result("step1")
            assert result == "result"


def test_get_function_step_result_obsolete_s3_path(mock_session):
    from sagemaker.mlops.workflow.pipeline import get_function_step_result
    from sagemaker.core.remote_function.job import JOBS_CONTAINER_ENTRYPOINT

    step_list = [
        {
            "StepName": "step1",
            "Metadata": {
                "TrainingJob": {"Arn": "arn:aws:sagemaker:us-west-2:123456789012:training-job/job"}
            },
        }
    ]
    mock_session.sagemaker_client.describe_training_job.return_value = {
        "AlgorithmSpecification": {"ContainerEntrypoint": JOBS_CONTAINER_ENTRYPOINT},
        "OutputDataConfig": {"S3OutputPath": "s3://bucket/different/path"},
        "TrainingJobStatus": "Completed",
        "Environment": {"REMOTE_FUNCTION_SECRET_KEY": "key"},
    }

    with patch(
        "sagemaker.mlops.workflow.pipeline.deserialize_obj_from_s3", return_value="result"
    ) as mock_deserialize:
        result = get_function_step_result("step1", step_list, "exec-id", mock_session)
        assert result == "result"
        # Obsolete format: exec-id/step_name/results suffix must be appended
        mock_deserialize.assert_called_once_with(
            sagemaker_session=mock_session,
            s3_uri="s3://bucket/different/path/exec-id/step1/results",
            verification_key=None,
        )


def test_get_function_step_result_new_format_with_build_timestamp(mock_session):
    """New S3 path format includes a build timestamp segment between step name and exec-id.

    Format: s3://bucket/<step_name>/<build_timestamp>/<exec_id>/results
    The S3OutputPath already points directly to the results folder, so the function
    must use it as-is without appending any extra path segments.
    """
    from sagemaker.mlops.workflow.pipeline import get_function_step_result
    from sagemaker.core.remote_function.job import JOBS_CONTAINER_ENTRYPOINT

    new_format_path = "s3://bucket/step1/20240101T120000/exec-id/results"
    step_list = [
        {
            "StepName": "step1",
            "Metadata": {
                "TrainingJob": {"Arn": "arn:aws:sagemaker:us-west-2:123456789012:training-job/job"}
            },
        }
    ]
    mock_session.sagemaker_client.describe_training_job.return_value = {
        "AlgorithmSpecification": {"ContainerEntrypoint": JOBS_CONTAINER_ENTRYPOINT},
        "OutputDataConfig": {"S3OutputPath": new_format_path},
        "TrainingJobStatus": "Completed",
        "Environment": {"REMOTE_FUNCTION_SECRET_KEY": "key"},
    }

    with patch(
        "sagemaker.mlops.workflow.pipeline.deserialize_obj_from_s3", return_value="result"
    ) as mock_deserialize:
        result = get_function_step_result("step1", step_list, "exec-id", mock_session)
        assert result == "result"
        # New format: S3OutputPath already ends with /results, must be used verbatim
        mock_deserialize.assert_called_once_with(
            sagemaker_session=mock_session,
            s3_uri=new_format_path,
            verification_key=None,
        )
