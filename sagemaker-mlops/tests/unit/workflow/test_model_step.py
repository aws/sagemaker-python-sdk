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
"""Unit tests for workflow model_step."""

from __future__ import absolute_import

from unittest.mock import Mock, patch


def test_model_step_properties():
    """Test ModelStep has properties"""
    from sagemaker.mlops.workflow.model_step import ModelStep

    step_args = {"ModelName": "test-model"}

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        step = ModelStep(name="model-step", step_args=step_args)
        assert step.name == "model-step"
        assert hasattr(step, "properties")


def _pipeline_session():
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    ps = Mock(spec=PipelineSession)
    ps.context = Mock()
    ps.boto_region_name = "us-west-2"
    return ps


class _FakeModelStepArgs:
    """Mimics the _ModelStepArguments produced by ModelBuilder.register() under a
    PipelineSession (a register/create_model_package request that needs a repack)."""

    def __init__(self, model, need_runtime_repack):
        self.model = model
        self.need_runtime_repack = need_runtime_repack
        self.runtime_repack_output_prefix = "s3://bucket/prefix"
        self.create_model_request = None
        self.create_model_package_request = {
            "InferenceSpecification": {"Containers": [{"ModelDataUrl": "s3://orig/model.tar.gz"}]}
        }


def test_model_builder_register_appends_repack_step():
    """GH #5828/#5829: ModelBuilder.register() in a ModelStep must emit a repack step
    (v2 parity) and rewire the container ModelDataUrl to the repacked artifact."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "/code"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None

    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            step = ms.ModelStep(name="step", step_args=step_args)

    # A repack step was generated (the bug: none was on master).
    assert len(step.steps) == 1
    # ModelBuilder attributes were mapped to the repack step's parameters.
    _, kwargs = mock_repack.call_args
    assert kwargs["role"] == "arn:aws:iam::111122223333:role/R"
    assert kwargs["model_data"] == "s3://orig/model.tar.gz"
    assert kwargs["entry_point"] == "inference.py"
    assert kwargs["source_dir"] == "/code"
    assert kwargs["requirements"] == "requirements.txt"
    assert kwargs["sagemaker_session"] is ps
    # The container now points at the repacked artifact.
    container = step_args.create_model_package_request["InferenceSpecification"]["Containers"][0]
    assert container["ModelDataUrl"] == "s3://repacked/model.tar.gz"


def test_repack_step_gets_output_location_and_kms_key():
    """The repacked artifact must go to ModelBuilder's runtime_repack_output_prefix and be
    encrypted with the model's KMS key. Both reach ModelTrainer via _RepackModelStep's
    **kwargs; dropping them sends the artifact to ModelTrainer's default bucket with no CMK,
    which breaks accounts with a mandated bucket or an SSE-KMS bucket policy."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "/code"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None
    builder.model_kms_key = "arn:aws:kms:us-west-2:111122223333:key/abc"

    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            ms.ModelStep(name="step", step_args=step_args)

    _, kwargs = mock_repack.call_args
    odc = kwargs["output_data_config"]
    assert odc.s3_output_path == "s3://bucket/prefix"
    assert odc.kms_key_id == "arn:aws:kms:us-west-2:111122223333:key/abc"


def test_repack_step_output_config_respects_user_override():
    """An explicit output_data_config in repack_model_step_settings must win."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.core.shapes import OutputDataConfig
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "/code"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None
    builder.model_kms_key = "arn:aws:kms:us-west-2:111122223333:key/abc"

    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"
    mine = OutputDataConfig(s3_output_path="s3://mine/out", kms_key_id="my-key")

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            ms.ModelStep(
                name="step",
                step_args=step_args,
                repack_model_step_settings={"output_data_config": mine},
            )

    _, kwargs = mock_repack.call_args
    assert kwargs["output_data_config"] is mine


def test_repack_step_gets_volume_kms_key_from_model():
    """GH #6536: the repack job's compute volume must be encrypted with the model's KMS
    key. This reaches _RepackModelStep via volume_kms_key_id, which applies it to the
    job's Compute (ResourceConfig.VolumeKmsKeyId). Without it the runtime repack cannot
    use a configured CMK for its volume."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "/code"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None
    builder.model_kms_key = "arn:aws:kms:us-west-2:111122223333:key/abc"

    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            ms.ModelStep(name="step", step_args=step_args)

    _, kwargs = mock_repack.call_args
    assert kwargs["volume_kms_key_id"] == "arn:aws:kms:us-west-2:111122223333:key/abc"


def test_repack_step_omits_volume_kms_key_when_model_has_none():
    """With no model KMS key, volume_kms_key_id must not be sent, leaving the repack job's
    ResourceConfig.VolumeKmsKeyId unset (legacy behavior preserved)."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "/code"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None
    builder.model_kms_key = None

    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            ms.ModelStep(name="step", step_args=step_args)

    _, kwargs = mock_repack.call_args
    assert "volume_kms_key_id" not in kwargs


def test_repack_step_volume_kms_key_respects_user_override():
    """An explicit volume_kms_key_id in repack_model_step_settings must win over the model
    KMS key default."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "/code"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None
    builder.model_kms_key = "arn:aws:kms:us-west-2:111122223333:key/abc"

    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            ms.ModelStep(
                name="step",
                step_args=step_args,
                repack_model_step_settings={"volume_kms_key_id": "my-volume-key"},
            )

    _, kwargs = mock_repack.call_args
    assert kwargs["volume_kms_key_id"] == "my-volume-key"


def test_repack_step_volume_kms_key_accepts_pipeline_variable():
    """A pipeline variable supplied as volume_kms_key_id must be forwarded unchanged."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.core.workflow import ParameterString
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "/code"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None
    builder.model_kms_key = None

    volume_key = ParameterString(name="volume-kms")
    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            ms.ModelStep(
                name="step",
                step_args=step_args,
                repack_model_step_settings={"volume_kms_key_id": volume_key},
            )

    _, kwargs = mock_repack.call_args
    assert kwargs["volume_kms_key_id"] is volume_key


def _repack_kwargs_for(model_kms_key, repack_model_step_settings=None):
    """Build a ModelStep for an S3-source runtime repack and return the
    _RepackModelStep kwargs."""
    from sagemaker.serve.model_builder import ModelBuilder
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    builder = Mock(spec=ModelBuilder)
    builder.sagemaker_session = ps
    builder.model_name = "my-model"
    builder.role_arn = "arn:aws:iam::111122223333:role/R"
    builder.s3_model_data_url = "s3://orig/model.tar.gz"
    builder.entry_point = "inference.py"
    builder.source_dir = "s3://code-bucket/code/sourcedir.tar.gz"
    builder.source_code = Mock(requirements="requirements.txt")
    builder.vpc_config = None
    builder.model_kms_key = model_kms_key
    step_args = _FakeModelStepArgs(builder, {id(builder)})
    fake_repack = Mock()
    fake_repack.properties.ModelArtifacts.S3ModelArtifacts = "s3://repacked/model.tar.gz"
    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep", return_value=fake_repack) as mock_repack:
            ms.ModelStep(
                name="step",
                step_args=step_args,
                repack_model_step_settings=repack_model_step_settings,
            )
    _, kwargs = mock_repack.call_args
    return kwargs


def test_repack_step_gets_source_kms_key_from_model():
    """GH #6649: the staged copy of an s3:// source_dir must use the model's KMS key."""
    kwargs = _repack_kwargs_for("arn:aws:kms:us-west-2:111122223333:key/abc")
    assert kwargs["source_kms_key"] == "arn:aws:kms:us-west-2:111122223333:key/abc"


def test_repack_step_omits_source_kms_key_when_model_has_none():
    """With no model KMS key, source_kms_key is not sent (previous behavior)."""
    kwargs = _repack_kwargs_for(None)
    assert "source_kms_key" not in kwargs


def test_repack_step_source_kms_key_respects_user_override():
    """An explicit source_kms_key in repack_model_step_settings wins over the model key."""
    kwargs = _repack_kwargs_for(
        "arn:aws:kms:us-west-2:111122223333:key/abc",
        repack_model_step_settings={"source_kms_key": "my-source-key"},
    )
    assert kwargs["source_kms_key"] == "my-source-key"
    # the model key still reaches the volume and output settings
    assert kwargs["volume_kms_key_id"] == "arn:aws:kms:us-west-2:111122223333:key/abc"


def test_no_repack_step_for_unrecognized_model_type():
    """An object that is neither a core Model nor a ModelBuilder yields no repack step."""
    from sagemaker.mlops.workflow import model_step as ms

    ps = _pipeline_session()
    unknown = Mock()
    unknown.sagemaker_session = ps
    step_args = _FakeModelStepArgs(unknown, {id(unknown)})

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        with patch.object(ms, "_RepackModelStep") as mock_repack:
            step = ms.ModelStep(name="step", step_args=step_args)

    assert step.steps == []
    mock_repack.assert_not_called()


def test_register_base_model_in_model_step_with_training_output():
    """register(base_model=...) under a PipelineSession captures a logged, uncompressed-weights
    CreateModelPackage request linked to the training job whose output folder it registers."""
    import boto3

    from sagemaker.core.shapes.shapes import BaseModel
    from sagemaker.core.workflow.functions import Join
    from sagemaker.core.workflow.pipeline_context import PipelineSession
    from sagemaker.mlops.workflow.model_step import ModelStep
    from sagemaker.mlops.workflow.steps import TrainingStep
    from sagemaker.serve.model_builder import ModelBuilder

    role = "arn:aws:iam::111122223333:role/R"
    telemetry = "sagemaker.core.telemetry.telemetry_logging"
    train_step = TrainingStep(name="Train")
    model_artifacts = train_step.properties.ModelArtifacts.S3ModelArtifacts

    with (
        patch(f"{telemetry}.resolve_value_from_config", return_value=False),
        patch(f"{telemetry}._send_telemetry_request"),
        patch("sagemaker.serve.model_builder.resolve_and_validate_role", return_value=role),
        patch.object(PipelineSession, "default_bucket", return_value="test-bucket"),
    ):
        session = PipelineSession(
            boto_session=boto3.Session(
                region_name="us-west-2",
                aws_access_key_id="testing",
                aws_secret_access_key="testing",
            )
        )
        builder = ModelBuilder(
            s3_model_data_url=model_artifacts, role_arn=role, sagemaker_session=session
        )
        step_args = builder.register(
            model_package_group_name="my-group",
            base_model=BaseModel(
                hub_content_name="meta-textgeneration-llama-3-2-1b-instruct",
                hub_content_version="1.0.0",
            ),
        )
        step = ModelStep(name="Register", step_args=step_args)

    container = step.arguments["InferenceSpecification"]["Containers"][0]
    s3_data_source = container["ModelDataSource"]["S3DataSource"]

    assert step.arguments["ModelPackageGroupName"] == "my-group"
    assert set(container) == {"ModelDataSource", "BaseModel", "IsCheckpoint"}
    assert isinstance(s3_data_source["S3Uri"], Join)
    assert s3_data_source["S3Uri"].expr == {
        "Std:Join": {"On": "", "Values": [model_artifacts.expr, "/"]}
    }
    assert s3_data_source["S3DataType"] == "S3Prefix"
    assert s3_data_source["CompressionType"] == "None"
    assert container["BaseModel"] == {
        "HubContentName": "meta-textgeneration-llama-3-2-1b-instruct",
        "HubContentVersion": "1.0.0",
    }
    assert container["IsCheckpoint"] is False
    assert step.arguments["ModelPackageRegistrationType"] == "Logged"
    assert step.arguments["CustomerMetadataProperties"]["trainingJobArn"].expr == {
        "Get": "Steps.Train.TrainingJobArn"
    }


def _create_model_step(retry_policies):
    from sagemaker.mlops.workflow.model_step import ModelStep

    with patch("sagemaker.core.workflow.utilities.validate_step_args_input"):
        return ModelStep(
            name="model-step",
            step_args={"ModelName": "test-model"},
            retry_policies=retry_policies,
        )


def test_model_step_list_retry_policies():
    """A list of retry policies applies to the model step and the repack step."""
    from sagemaker.mlops.workflow.retry import StepRetryPolicy, StepExceptionTypeEnum

    policy = StepRetryPolicy(exception_types=[StepExceptionTypeEnum.THROTTLING], max_attempts=3)

    step = _create_model_step([policy])

    assert step.to_request()["RetryPolicies"] == [policy.to_request()]
    assert step._repack_model_retry_policies == [policy]


def test_model_step_dict_retry_policies():
    """A dict of retry policies is split between the model step and the repack step."""
    from sagemaker.mlops.workflow.retry import StepRetryPolicy, StepExceptionTypeEnum

    create_policy = StepRetryPolicy(
        exception_types=[StepExceptionTypeEnum.THROTTLING], max_attempts=3
    )
    repack_policy = StepRetryPolicy(
        exception_types=[StepExceptionTypeEnum.SERVICE_FAULT], max_attempts=5
    )

    step = _create_model_step(
        {
            "create_model_retry_policies": [create_policy],
            "repack_model_retry_policies": [repack_policy],
        }
    )

    assert step.to_request()["RetryPolicies"] == [create_policy.to_request()]
    assert step._repack_model_retry_policies == [repack_policy]


def test_model_step_dict_retry_policies_rejects_sagemaker_job_policy():
    """SageMakerJobStepRetryPolicy is rejected for the model step in dict form too."""
    import pytest
    from sagemaker.mlops.workflow.retry import (
        SageMakerJobStepRetryPolicy,
        SageMakerJobExceptionTypeEnum,
    )

    policy = SageMakerJobStepRetryPolicy(
        exception_types=[SageMakerJobExceptionTypeEnum.INTERNAL_ERROR], max_attempts=3
    )

    with pytest.raises(ValueError, match="SageMakerJobStepRetryPolicy is not allowed"):
        _create_model_step({"create_model_retry_policies": [policy]})
