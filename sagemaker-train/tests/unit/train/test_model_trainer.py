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
"""ModelTrainer Tests."""

from __future__ import absolute_import

import shutil
import tempfile
import json
import os
import yaml
import logging
import pytest
from botocore.exceptions import ConnectTimeoutError
from pydantic import ValidationError
from unittest.mock import patch, MagicMock, ANY, mock_open
from tempfile import NamedTemporaryFile

from sagemaker.core.resources import Base, TrainingJob
from sagemaker.core.shapes import (
    ResourceConfig,
    VpcConfig,
    AlgorithmSpecification,
)
from sagemaker.core.config.config_schema import (
    MODEL_TRAINER,
    _simple_path,
    TRAINING_JOB_RESOURCE_CONFIG_PATH,
    TRAINING_JOB_ENABLE_NETWORK_ISOLATION_PATH,
    TRAINING_JOB_VPC_CONFIG_PATH,
    TRAINING_JOB_SUBNETS_PATH,
    TRAINING_JOB_SECURITY_GROUP_IDS_PATH,
    SAGEMAKER,
    PYTHON_SDK,
    MODULES,
)
from sagemaker.core.config.config_manager import SageMakerConfig
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.train.model_trainer import ModelTrainer, Mode
from sagemaker.train.defaults import DEFAULT_INSTANCE_TYPE
from sagemaker.train.constants import (
    DISTRIBUTED_JSON,
    SOURCE_CODE_JSON,
    TRAIN_SCRIPT,
    SM_RECIPE_CONTAINER_PATH,
    SM_CODE,
    SM_DRIVERS,
)
from sagemaker.train.configs import (
    Compute,
    StoppingCondition,
    RetryStrategy,
    OutputDataConfig,
    SourceCode,
    RemoteDebugConfig,
    TensorBoardOutputConfig,
    InfraCheckConfig,
    SessionChainingConfig,
    DetailedObservabilityConfig,
    DcgmMetrics,
    HostMetrics,
    InputData,
    Networking,
    TrainingImageConfig,
    TrainingRepositoryAuthConfig,
    CheckpointConfig,
    Tag,
    S3DataSource,
    FileSystemDataSource,
    Channel,
    DataSource,
    MetricDefinition,
    InstanceGroup,
)
from sagemaker.train.distributed import Torchrun, SMP, MPI
from sagemaker.train.templates import EXEUCTE_DISTRIBUTED_DRIVER
from tests.unit import DATA_DIR

DEFAULT_BASE_NAME = "dummy-image-job"
DEFAULT_IMAGE = "000000000000.dkr.ecr.us-west-2.amazonaws.com/dummy-image:latest"
DEFAULT_BUCKET = "sagemaker-us-west-2-000000000000"
DEFAULT_ROLE = "arn:aws:iam::000000000000:role/test-role"
DEFAULT_BUCKET_PREFIX = "sample-prefix"
DEFAULT_REGION = "us-west-2"
DEFAULT_SOURCE_DIR = f"{DATA_DIR}/script_mode"
DEFAULT_COMPUTE_CONFIG = Compute(instance_type=DEFAULT_INSTANCE_TYPE, instance_count=1)
DEFAULT_OUTPUT_DATA_CONFIG = OutputDataConfig(
    s3_output_path=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/{DEFAULT_BASE_NAME}",
    compression_type="GZIP",
    kms_key_id=None,
)
DEFAULT_STOPPING_CONDITION = StoppingCondition(
    max_runtime_in_seconds=3600,
    max_pending_time_in_seconds=None,
    max_wait_time_in_seconds=None,
)
DEFAULT_SOURCE_CODE = SourceCode(
    source_dir=DEFAULT_SOURCE_DIR,
    entry_script="custom_script.py",
)
DEFAULT_ENTRYPOINT = ["/bin/bash"]
DEFAULT_ARGUMENTS = [
    "-c",
    (
        "chmod +x /opt/ml/input/data/sm_drivers/sm_train.sh "
        + "&& /opt/ml/input/data/sm_drivers/sm_train.sh"
    ),
]


@pytest.fixture(scope="module", autouse=True)
def modules_session():
    with (
        patch("sagemaker.train.Session", spec=Session) as session_mock,
        patch("sagemaker.train.defaults.resolve_and_validate_role", return_value=DEFAULT_ROLE),
    ):
        session_instance = session_mock.return_value
        session_instance.default_bucket.return_value = DEFAULT_BUCKET
        session_instance.get_caller_identity_arn.return_value = DEFAULT_ROLE
        session_instance.default_bucket_prefix = DEFAULT_BUCKET_PREFIX
        session_instance.boto_session = MagicMock(spec="boto3.session.Session")
        session_instance.boto_region_name = DEFAULT_REGION
        yield session_instance


@pytest.fixture
def model_trainer():
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
    )
    return trainer


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "init_params": {},
            "should_throw": True,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
            },
            "should_throw": False,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "algorithm_name": "dummy-arn",
            },
            "should_throw": True,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "source_code": SourceCode(
                    entry_script="train.py",
                ),
            },
            "should_throw": True,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "source_code": SourceCode(
                    source_dir="s3://bucket/requirements.txt",
                    entry_script="custom_script.py",
                ),
            },
            "should_throw": True,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "source_code": DEFAULT_SOURCE_CODE,
            },
            "should_throw": False,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "source_code": SourceCode(
                    source_dir=f"{DEFAULT_SOURCE_DIR}/code.tar.gz",
                    entry_script="custom_script.py",
                ),
            },
            "should_throw": False,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "source_code": SourceCode(
                    source_dir="s3://bucket/code/",
                    entry_script="custom_script.py",
                ),
            },
            "should_throw": False,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "source_code": SourceCode(
                    source_dir="s3://bucket/code/code.tar.gz",
                    entry_script="custom_script.py",
                ),
            },
            "should_throw": False,
        },
        {
            "init_params": {
                "training_image": DEFAULT_IMAGE,
                "source_code": SourceCode(
                    source_dir=DEFAULT_SOURCE_DIR,
                    command="python custom_script.py",
                    ignore_patterns=["data"],
                ),
            },
            "should_throw": False,
        },
    ],
    ids=[
        "no_params",
        "training_image_and_algorithm_name",
        "only_training_image",
        "unsupported_source_code_missing_source_dir",
        "unsupported_source_code_s3_other_file",
        "supported_source_code_local_dir",
        "supported_source_code_local_tar_file",
        "supported_source_code_s3_dir",
        "supported_source_code_s3_tar_file",
        "supported_source_code_ignore_patterns",
    ],
)
def test_model_trainer_param_validation(test_case, modules_session):
    if test_case["should_throw"]:
        with pytest.raises(ValueError):
            ModelTrainer(**test_case["init_params"], sagemaker_session=modules_session)
    else:
        trainer = ModelTrainer(**test_case["init_params"], sagemaker_session=modules_session)
        assert trainer is not None
        assert trainer.training_image == DEFAULT_IMAGE
        assert trainer.compute == DEFAULT_COMPUTE_CONFIG
        assert trainer.output_data_config == DEFAULT_OUTPUT_DATA_CONFIG
        assert trainer.stopping_condition == DEFAULT_STOPPING_CONDITION
        assert trainer.base_job_name == DEFAULT_BASE_NAME


def test_pipeline_session_request_keeps_training_job_name(modules_session):
    """Regression for #5776 / #6299.

    Under a PipelineSession the request must KEEP TrainingJobName. The TrainingStep strips it via
    trim_request_dict (dropped by default, prefix preserved when use_custom_job_prefix=True);
    popping it here left use_custom_job_prefix nothing to preserve.
    """
    from unittest.mock import Mock
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    session = Mock(spec=PipelineSession)
    session.default_bucket.return_value = DEFAULT_BUCKET
    session.default_bucket_prefix = DEFAULT_BUCKET_PREFIX
    session.boto_region_name = DEFAULT_REGION
    session.sagemaker_config = {}

    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
        base_job_name="my-prefix",
        sagemaker_session=session,
    )

    args = trainer._create_training_job_args(input_data_config=[])

    assert "TrainingJobName" in args, "TrainingJobName must survive into the pipeline request"
    assert args["TrainingJobName"].startswith("my-prefix")

    # The generated name must use a timestamp format base_from_name can strip, otherwise
    # trim_request_dict bakes a definition-time timestamp into the pipeline definition
    # instead of preserving the base prefix.
    from sagemaker.core.common_utils import base_from_name

    assert base_from_name(args["TrainingJobName"]) == "my-prefix"

    # End-to-end: with use_custom_job_prefix=True, trim_request_dict must leave exactly the base.
    from types import SimpleNamespace
    from sagemaker.core.workflow.utilities import trim_request_dict
    from sagemaker.core.workflow.pipeline_definition_config import PipelineDefinitionConfig

    custom_prefix_config = SimpleNamespace(
        pipeline_definition_config=PipelineDefinitionConfig(use_custom_job_prefix=True)
    )
    trimmed = trim_request_dict(dict(args), "TrainingJobName", custom_prefix_config)
    assert trimmed["TrainingJobName"] == "my-prefix"

    # And by default (no config) the key is dropped entirely.
    dropped = trim_request_dict(dict(args), "TrainingJobName", None)
    assert "TrainingJobName" not in dropped


@patch("sagemaker.train.model_trainer.TrainingJob")
@patch("sagemaker.train.model_trainer.ModelTrainer.create_input_data_channel")
def test_sm_drivers_channel_ignores_user_ignore_patterns(
    mock_create_input_data_channel, mock_training_job, modules_session
):
    """Regression for #5493.

    The user's ``ignore_patterns`` apply only to their own source_dir channel. They must NOT be
    forwarded to the SDK-owned ``sm_drivers`` driver channel -- patterns like ``"scripts"`` or
    ``"environment"`` would strip the driver's own ``scripts/environment.py`` and break the
    container bootstrap with "sm_drivers/scripts/environment.py: No such file or directory".
    """
    user_patterns = ["scripts", "environment", "data"]
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
        source_code=SourceCode(
            source_dir=DEFAULT_SOURCE_DIR,
            entry_script="custom_script.py",
            ignore_patterns=user_patterns,
        ),
        sagemaker_session=modules_session,
    )

    trainer.train()

    calls_by_channel = {
        call.kwargs.get("channel_name"): call.kwargs
        for call in mock_create_input_data_channel.call_args_list
    }
    assert SM_CODE in calls_by_channel, "source_dir channel was not created"
    assert SM_DRIVERS in calls_by_channel, "sm_drivers channel was not created"
    # User patterns still apply to the user's own source_dir channel.
    assert calls_by_channel[SM_CODE].get("ignore_patterns") == user_patterns
    # ...but must NOT be applied to the SDK-owned driver channel.
    assert calls_by_channel[SM_DRIVERS].get("ignore_patterns") is None


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_train_with_default_params(mock_training_job, model_trainer):
    model_trainer.train()

    mock_training_job.create.assert_called_once()

    training_job_instance = mock_training_job.create.return_value
    training_job_instance.wait.assert_called_once_with(logs=True)


@pytest.mark.parametrize(
    "default_config",
    [
        {
            "path_name": "sourceCode",
            "config_value": {"command": "echo 'Hello World' && env"},
        },
        {
            "path_name": "compute",
            "config_value": {"volume_size_in_gb": 45},
        },
        {
            "path_name": "networking",
            "config_value": {
                "enable_network_isolation": True,
                "security_group_ids": ["sg-1"],
                "subnets": ["subnet-1"],
            },
        },
        {
            "path_name": "stoppingCondition",
            "config_value": {"max_runtime_in_seconds": 15},
        },
        {
            "path_name": "trainingImageConfig",
            "config_value": {"training_repository_access_mode": "private"},
        },
        {
            "path_name": "outputDataConfig",
            "config_value": {"s3_output_path": "Sample S3 path"},
        },
        {
            "path_name": "checkpointConfig",
            "config_value": {"s3_uri": "sample uri"},
        },
    ],
)
@patch("sagemaker.train.model_trainer.TrainingJob")
@patch("sagemaker.train.model_trainer.SageMakerConfig")
@patch("sagemaker.train.model_trainer.ModelTrainer.create_input_data_channel")
def test_train_with_intelligent_defaults(
    mock_create_input_data_channel,
    mock_sagemaker_config,
    mock_training_job,
    default_config,
    model_trainer,
):
    mock_config_instance = MagicMock()
    mock_sagemaker_config.return_value = mock_config_instance
    mock_config_instance.mock_resolve_value_from_config.side_effect = lambda **kwargs: (
        default_config["config_value"]
        if kwargs["config_path"]
        == _simple_path(SAGEMAKER, PYTHON_SDK, MODULES, MODEL_TRAINER, default_config["path_name"])
        else None
    )

    model_trainer.train()

    mock_training_job.create.assert_called_once()

    training_job_instance = mock_training_job.create.return_value
    training_job_instance.wait.assert_called_once_with(logs=True)


@patch("sagemaker.train.model_trainer.TrainingJob")
@patch("sagemaker.train.model_trainer.SageMakerConfig")
def test_train_with_intelligent_defaults_training_job_space(
    mock_sagemaker_config, mock_training_job, model_trainer
):
    mock_config_instance = MagicMock()
    mock_sagemaker_config.return_value = mock_config_instance
    mock_config_instance.mock_resolve_value_from_config.side_effect = lambda **kwargs: (
        {
            "instanceType": DEFAULT_INSTANCE_TYPE,
            "instanceCount": 1,
            "volumeSizeInGB": 30,
        }
        if kwargs["config_path"] == TRAINING_JOB_RESOURCE_CONFIG_PATH
        else None
    )

    model_trainer.train()

    mock_training_job.create.assert_called_once_with(
        training_job_name=ANY,
        algorithm_specification=ANY,
        hyper_parameters={},
        input_data_config=None,
        resource_config=ResourceConfig(
            volume_size_in_gb=30,
            instance_type="ml.m5.xlarge",
            instance_count=1,
        ),
        vpc_config=None,
        session=ANY,
        role_arn="arn:aws:iam::000000000000:" "role/test-role",
        tags=None,
        stopping_condition=StoppingCondition(
            max_runtime_in_seconds=3600,
            max_wait_time_in_seconds=None,
            max_pending_time_in_seconds=None,
        ),
        output_data_config=OutputDataConfig(
            s3_output_path="s3://"
            "sagemaker-us-west-2"
            "-000000000000/"
            "sample-prefix/"
            "dummy-image-job",
            kms_key_id=None,
            compression_type="GZIP",
        ),
        checkpoint_config=None,
        environment=None,
        enable_managed_spot_training=None,
        enable_inter_container_traffic_encryption=None,
        enable_network_isolation=None,
        remote_debug_config=None,
        tensor_board_output_config=None,
        retry_strategy=None,
        infra_check_config=None,
        session_chaining_config=None,
    )

    training_job_instance = mock_training_job.create.return_value
    training_job_instance.wait.assert_called_once_with(logs=True)


@pytest.mark.parametrize(
    "train_kwargs",
    [{}, {"input_data_config": None}, {"input_data_config": []}],
    ids=["omitted", "none", "empty-list"],
)
@patch("sagemaker.train.local.local_container.check_for_studio", return_value=False)
@patch("sagemaker.train.model_trainer._LocalContainer.train", autospec=True)
def test_train_local_without_input_data(mock_train, mock_check_for_studio, train_kwargs, tmp_path):
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        training_mode=Mode.LOCAL_CONTAINER,
        compute=DEFAULT_COMPUTE_CONFIG,
        local_container_root=str(tmp_path),
    )

    trainer.train(**train_kwargs)

    mock_train.assert_called_once_with(ANY, True)
    local_container = mock_train.call_args.args[0]
    assert local_container.input_data_config == []
    assert local_container.input_from_s3 is False


@pytest.mark.parametrize(
    "train_kwargs",
    [{}, {"input_data_config": None}, {"input_data_config": []}],
    ids=["omitted", "none", "empty-list"],
)
@patch("sagemaker.train.model_trainer.TrainingJob")
def test_train_managed_without_input_data(mock_training_job, train_kwargs, model_trainer):
    model_trainer.train(**train_kwargs)

    mock_training_job.create.assert_called_once()
    assert mock_training_job.create.call_args.kwargs["input_data_config"] is None


@patch("sagemaker.train.local.local_container.check_for_studio", return_value=False)
@patch("sagemaker.train.model_trainer._LocalContainer.train", autospec=True)
def test_train_local_preserves_input_data(mock_train, mock_check_for_studio, tmp_path):
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        training_mode=Mode.LOCAL_CONTAINER,
        compute=DEFAULT_COMPUTE_CONFIG,
        local_container_root=str(tmp_path),
    )
    input_data = InputData(channel_name="train", data_source=str(tmp_path))

    trainer.train(input_data_config=[input_data])

    mock_train.assert_called_once_with(ANY, True)
    local_container = mock_train.call_args.args[0]
    assert len(local_container.input_data_config) == 1
    channel = local_container.input_data_config[0]
    assert channel.channel_name == "train"
    assert channel.data_source.file_system_data_source.directory_path == str(tmp_path)


@patch("sagemaker.train.local.local_container.check_for_studio", return_value=False)
@patch("sagemaker.train.model_trainer._LocalContainer.train", autospec=True)
def test_train_local_returns_and_stores_result(mock_train, mock_check_for_studio, tmp_path):
    """Local training exposes the artifact path and job state (issue #6556)."""
    mock_train.return_value = "file:///tmp/artifacts/model.tar.gz"
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        training_mode=Mode.LOCAL_CONTAINER,
        compute=DEFAULT_COMPUTE_CONFIG,
        local_container_root=str(tmp_path),
    )

    returned = trainer.train()

    assert returned == "file:///tmp/artifacts/model.tar.gz"
    result = trainer.latest_local_training_result
    assert result is not None
    assert result.training_job_name
    assert result.model_artifact_path == "file:///tmp/artifacts/model.tar.gz"
    assert result.output_artifact_path == "file:///tmp/artifacts/output.tar.gz"
    # Remote job state is left untouched for local runs.
    assert trainer._latest_training_job is None


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_train_managed_returns_job_and_no_local_result(mock_training_job, model_trainer):
    """Remote training returns the TrainingJob and sets no local result (issue #6556).

    The return value itself is covered in test_latest_training_job.py.
    """
    returned = model_trainer.train()

    assert returned is mock_training_job.create.return_value
    assert model_trainer.latest_local_training_result is None


@patch("sagemaker.train.model_trainer.TrainingJob")
@patch.object(ModelTrainer, "_get_input_data_config")
def test_train_with_input_data_channels(mock_get_input_config, mock_training_job, model_trainer):
    train_data = InputData(channel_name="train", data_source="train/dir")
    test_data = InputData(channel_name="test", data_source="test/dir")
    mock_input_data_config = [train_data, test_data]

    model_trainer.train(input_data_config=mock_input_data_config)

    mock_get_input_config.assert_called_once_with(mock_input_data_config, ANY)
    mock_training_job.create.assert_called_once()


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "channel_name": "test",
            "data_source": DATA_DIR,
            "valid": True,
        },
        {
            "channel_name": "test",
            "data_source": f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/test",
            "valid": True,
        },
        {
            "channel_name": "test",
            "data_source": S3DataSource(
                s3_data_type="S3Prefix",
                s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/test",
                s3_data_distribution_type="FullyReplicated",
            ),
            "valid": True,
        },
        {
            "channel_name": "test",
            "data_source": FileSystemDataSource(
                file_system_id="fs-000000000000",
                file_system_access_mode="ro",
                file_system_type="EFS",
                directory_path="/data/test",
            ),
            "valid": True,
        },
        {
            "channel_name": "test",
            "data_source": "fake/path",
            "valid": False,
        },
    ],
    ids=[
        "valid_local_path",
        "valid_s3_path",
        "valid_s3_data_source",
        "valid_file_system_data_source",
        "invalid_path",
    ],
)
@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_create_input_data_channel(mock_default_bucket, mock_upload_data, model_trainer, test_case):
    expected_s3_uri = f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/test"
    mock_upload_data.return_value = expected_s3_uri
    mock_default_bucket.return_value = DEFAULT_BUCKET
    if not test_case["valid"]:
        with pytest.raises(ValueError):
            model_trainer.create_input_data_channel(
                test_case["channel_name"], test_case["data_source"]
            )
    else:
        channel = model_trainer.create_input_data_channel(
            test_case["channel_name"], test_case["data_source"]
        )
        assert channel.channel_name == test_case["channel_name"]
        if isinstance(test_case["data_source"], S3DataSource):
            assert channel.data_source.s3_data_source == test_case["data_source"]
        elif isinstance(test_case["data_source"], FileSystemDataSource):
            assert channel.data_source.file_system_data_source == test_case["data_source"]
        else:
            assert channel.data_source.s3_data_source.s3_uri == expected_s3_uri


@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_create_input_data_channel_encrypts_uploads_with_output_kms_key(
    mock_default_bucket, mock_upload_data
):
    """GH #5956: local source uploads are encrypted with output_data_config.kms_key_id."""
    mock_default_bucket.return_value = DEFAULT_BUCKET
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/code"
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=OutputDataConfig(
            s3_output_path=f"s3://{DEFAULT_BUCKET}/out",
            kms_key_id="my-kms-key",
        ),
    )
    trainer.create_input_data_channel("code", DEFAULT_SOURCE_DIR)
    assert mock_upload_data.call_args.kwargs["extra_args"] == {
        "ServerSideEncryption": "aws:kms",
        "SSEKMSKeyId": "my-kms-key",
    }


@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_create_input_data_channel_explicit_kms_key_overrides(
    mock_default_bucket, mock_upload_data, model_trainer
):
    """An explicit kms_key argument takes precedence over output_data_config."""
    mock_default_bucket.return_value = DEFAULT_BUCKET
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/code"
    model_trainer.create_input_data_channel("code", DEFAULT_SOURCE_DIR, kms_key="explicit-key")
    assert mock_upload_data.call_args.kwargs["extra_args"] == {
        "ServerSideEncryption": "aws:kms",
        "SSEKMSKeyId": "explicit-key",
    }


@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_create_input_data_channel_no_kms_by_default(
    mock_default_bucket, mock_upload_data, model_trainer
):
    """Default (no kms_key_id) leaves uploads unencrypted -> extra_args None (unchanged)."""
    mock_default_bucket.return_value = DEFAULT_BUCKET
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/code"
    model_trainer.create_input_data_channel("code", DEFAULT_SOURCE_DIR)
    assert mock_upload_data.call_args.kwargs["extra_args"] is None


def test_create_input_data_channel_with_instance_group_names(model_trainer):
    """instance_group_names is propagated onto the channel's S3DataSource."""
    channel = model_trainer.create_input_data_channel(
        channel_name="code",
        data_source=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/code",
        instance_group_names=["head-instance-group", "worker-instance-group-1"],
    )
    assert channel.data_source.s3_data_source.instance_group_names == [
        "head-instance-group",
        "worker-instance-group-1",
    ]


@patch("sagemaker.train.model_trainer.ModelTrainer._resolve_staging_bucket")
@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_create_input_data_channel_default_prefix_uses_base_job_name(
    mock_default_bucket, mock_upload_data, mock_staging, model_trainer
):
    """Without input_s3_key_prefix, the upload key prefix is derived from base_job_name (unchanged)."""
    mock_default_bucket.return_value = DEFAULT_BUCKET
    mock_staging.return_value = (DEFAULT_BUCKET, None)
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/code"

    assert model_trainer.input_s3_key_prefix is None
    model_trainer.create_input_data_channel("code", DEFAULT_SOURCE_DIR)

    # Leading segment is derived from base_job_name when input_s3_key_prefix is unset.
    assert mock_upload_data.call_args.kwargs["key_prefix"] == f"{DEFAULT_BASE_NAME}/input/code"


@patch("sagemaker.train.model_trainer.ModelTrainer._resolve_staging_bucket")
@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_create_input_data_channel_custom_input_s3_key_prefix(
    mock_default_bucket, mock_upload_data, mock_staging
):
    """input_s3_key_prefix replaces base_job_name as the leading key prefix (issue #5638)."""
    mock_default_bucket.return_value = DEFAULT_BUCKET
    mock_staging.return_value = (DEFAULT_BUCKET, None)
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/code"

    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
        input_s3_key_prefix="my-pipeline/my-step",
    )
    trainer.create_input_data_channel("code", DEFAULT_SOURCE_DIR)

    # input_s3_key_prefix replaces base_job_name as the leading segment.
    assert mock_upload_data.call_args.kwargs["key_prefix"] == "my-pipeline/my-step/input/code"
    assert f"{DEFAULT_BASE_NAME}/input/code" not in mock_upload_data.call_args.kwargs["key_prefix"]


@patch("sagemaker.train.model_trainer.ModelTrainer._resolve_staging_bucket")
@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_create_training_job_args_input_s3_key_prefix(
    mock_default_bucket, mock_upload_data, mock_staging
):
    """Managed sm_drivers/code channels use input_s3_key_prefix in their S3 URIs (issue #5638)."""
    mock_default_bucket.return_value = DEFAULT_BUCKET
    mock_staging.return_value = (DEFAULT_BUCKET, None)

    def _echo(path, bucket, key_prefix, extra_args=None):
        return f"s3://{bucket}/{key_prefix}"

    mock_upload_data.side_effect = _echo

    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        source_code=DEFAULT_SOURCE_CODE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
        input_s3_key_prefix="my-pipeline",
    )
    args = trainer._create_training_job_args()
    uris = {
        channel.channel_name: channel.data_source.s3_data_source.s3_uri
        for channel in args["input_data_config"]
        if channel.data_source and channel.data_source.s3_data_source
    }

    # The SDK-managed sm_drivers channel is staged from a local temp dir, so its S3 URI
    # is built from the input key prefix -> it must lead with the custom pipeline prefix.
    assert "/my-pipeline/" in uris["sm_drivers"]
    assert f"/{DEFAULT_BASE_NAME}/input" not in uris["sm_drivers"]


HETEROGENEOUS_INSTANCE_GROUPS = [
    InstanceGroup(
        instance_type="ml.t3.large", instance_count=1, instance_group_name="head-instance-group"
    ),
    InstanceGroup(
        instance_type="ml.m5.2xlarge",
        instance_count=2,
        instance_group_name="worker-instance-group-1",
    ),
]


def _instance_group_names(channel):
    """Return the channel's assigned instance_group_names as a list (or None)."""
    s3_data_source = channel.data_source.s3_data_source if channel.data_source else None
    names = getattr(s3_data_source, "instance_group_names", None) if s3_data_source else None
    return names if isinstance(names, list) else None


def _managed_channel_names(input_data_config):
    return {channel.channel_name: _instance_group_names(channel) for channel in input_data_config}


@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_managed_channels_assigned_instance_groups_when_user_channel_assigns(
    mock_default_bucket, mock_upload_data
):
    """Regression test for issue #6089.

    On a heterogeneous cluster, when a user assigns instance_group_names to any of their
    channels, the SDK-managed ``code``/``sm_drivers`` channels must also be assigned to the
    full set of instance groups, otherwise CreateTrainingJob fails validation with
    "Some channels have assigned instance groups ... while others not".
    """
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/code"
    mock_default_bucket.return_value = DEFAULT_BUCKET
    expected_names = ["head-instance-group", "worker-instance-group-1"]

    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        source_code=DEFAULT_SOURCE_CODE,
        compute=Compute(instance_groups=HETEROGENEOUS_INSTANCE_GROUPS),
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
    )

    user_channel = InputData(
        channel_name="processing",
        data_source=S3DataSource(
            s3_data_type="S3Prefix",
            s3_uri=f"s3://{DEFAULT_BUCKET}/data/",
            s3_data_distribution_type="FullyReplicated",
            instance_group_names=expected_names,
        ),
    )

    args = trainer._create_training_job_args(input_data_config=[user_channel])
    channels = _managed_channel_names(args["input_data_config"])

    assert channels["processing"] == expected_names
    assert channels["code"] == expected_names
    assert channels["sm_drivers"] == expected_names


@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_managed_channels_not_assigned_when_user_channel_unassigned(
    mock_default_bucket, mock_upload_data
):
    """Managed channels stay unassigned when the user does not use instance groups.

    Even on a heterogeneous cluster, if no user channel assigns instance_group_names, the
    SDK must not assign them to managed channels (which would itself violate the
    all-or-nothing rule against the unassigned user channel).
    """
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/code"
    mock_default_bucket.return_value = DEFAULT_BUCKET

    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        source_code=DEFAULT_SOURCE_CODE,
        compute=Compute(instance_groups=HETEROGENEOUS_INSTANCE_GROUPS),
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
    )

    user_channel = InputData(
        channel_name="processing",
        data_source=S3DataSource(
            s3_data_type="S3Prefix",
            s3_uri=f"s3://{DEFAULT_BUCKET}/data/",
            s3_data_distribution_type="FullyReplicated",
        ),
    )

    args = trainer._create_training_job_args(input_data_config=[user_channel])
    channels = _managed_channel_names(args["input_data_config"])

    assert channels["code"] is None
    assert channels["sm_drivers"] is None


@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_managed_channels_not_assigned_on_homogeneous_cluster(
    mock_default_bucket, mock_upload_data
):
    """No instance groups configured -> managed channels are never assigned."""
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/code"
    mock_default_bucket.return_value = DEFAULT_BUCKET

    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        source_code=DEFAULT_SOURCE_CODE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
    )

    user_channel = InputData(channel_name="train", data_source=f"s3://{DEFAULT_BUCKET}/train/")

    args = trainer._create_training_job_args(input_data_config=[user_channel])
    channels = _managed_channel_names(args["input_data_config"])

    assert channels["code"] is None
    assert channels["sm_drivers"] is None


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "source_code": DEFAULT_SOURCE_CODE,
            "distributed": Torchrun(),
            "expected_template": EXEUCTE_DISTRIBUTED_DRIVER.format(
                driver_name="Torchrun", driver_script="torchrun_driver.py"
            ),
            "expected_hyperparameters": {},
        },
        {
            "source_code": DEFAULT_SOURCE_CODE,
            "distributed": Torchrun(
                smp=SMP(
                    hybrid_shard_degree=3,
                    sm_activation_offloading=True,
                    allow_empty_shards=True,
                    tensor_parallel_degree=5,
                )
            ),
            "expected_template": EXEUCTE_DISTRIBUTED_DRIVER.format(
                driver_name="Torchrun", driver_script="torchrun_driver.py"
            ),
            "expected_hyperparameters": {
                "mp_parameters": json.dumps(
                    {
                        "hybrid_shard_degree": 3,
                        "sm_activation_offloading": True,
                        "allow_empty_shards": True,
                        "tensor_parallel_degree": 5,
                    }
                ),
            },
        },
        {
            "source_code": DEFAULT_SOURCE_CODE,
            "distributed": MPI(
                mpi_additional_options=["-x", "VAR1", "-x", "VAR2"],
            ),
            "expected_template": EXEUCTE_DISTRIBUTED_DRIVER.format(
                driver_name="MPI", driver_script="mpi_driver.py"
            ),
            "expected_hyperparameters": {},
        },
    ],
    ids=[
        "torchrun",
        "torchrun_smp",
        "mpi",
    ],
)
@patch("sagemaker.train.model_trainer.TrainingJob")
@patch("sagemaker.train.model_trainer.TemporaryDirectory")
@patch("sagemaker.train.model_trainer.SageMakerConfig")
def test_train_with_distributed_config(
    mock_sagemaker_config,
    mock_tmp_dir,
    mock_training_job,
    test_case,
    request,
    modules_session,
):
    mock_config_instance = MagicMock()
    mock_sagemaker_config.return_value = mock_config_instance
    mock_config_instance.mock_resolve_value_from_config.return_value = None
    modules_session.upload_data.return_value = (
        f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/test"
    )

    tmp_dir = tempfile.TemporaryDirectory()
    tmp_dir._cleanup = False
    tmp_dir.cleanup = lambda: None
    mock_tmp_dir.return_value = tmp_dir

    expected_train_script_path = os.path.join(tmp_dir.name, TRAIN_SCRIPT)
    expected_runner_json_path = os.path.join(tmp_dir.name, DISTRIBUTED_JSON)
    expected_source_code_json_path = os.path.join(tmp_dir.name, SOURCE_CODE_JSON)

    try:
        model_trainer = ModelTrainer(
            sagemaker_session=modules_session,
            training_image=DEFAULT_IMAGE,
            source_code=test_case["source_code"],
            distributed=test_case["distributed"],
        )

        model_trainer.train()
        mock_training_job.create.assert_called_once()
        assert mock_training_job.create.call_args.kwargs["hyper_parameters"] == (
            test_case["expected_hyperparameters"]
        )

        assert os.path.exists(expected_train_script_path)
        with open(expected_train_script_path, "r") as f:
            train_script_content = f.read()
            assert test_case["expected_template"] in train_script_content

        assert os.path.exists(expected_runner_json_path)
        with open(expected_runner_json_path, "r") as f:
            runner_json_content = f.read()
            assert test_case["distributed"].model_dump() == (json.loads(runner_json_content))
        assert os.path.exists(expected_source_code_json_path)
        with open(expected_source_code_json_path, "r") as f:
            source_code_json_content = f.read()
            assert test_case["source_code"].model_dump() == (json.loads(source_code_json_content))
        assert os.path.exists(expected_source_code_json_path)
        with open(expected_source_code_json_path, "r") as f:
            source_code_json_content = f.read()
            assert test_case["source_code"].model_dump() == (json.loads(source_code_json_content))
    finally:
        shutil.rmtree(tmp_dir.name)
        assert not os.path.exists(tmp_dir.name)


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_train_stores_created_training_job(mock_training_job, model_trainer):
    mock_training_job.create.return_value = TrainingJob(training_job_name="Created-job")
    model_trainer.train(wait=False)
    assert model_trainer._latest_training_job is not None
    assert model_trainer._latest_training_job == TrainingJob(training_job_name="Created-job")


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_tensorboard_output_config(mock_training_job, modules_session):
    image_uri = DEFAULT_IMAGE
    role = DEFAULT_ROLE
    tensorboard_output_config = TensorBoardOutputConfig(
        s3_output_path=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}",
        local_path="/opt/ml/output/tensorboard",
    )

    model_trainer = ModelTrainer(
        training_image=image_uri,
        sagemaker_session=modules_session,
        role=role,
    ).with_tensorboard_output_config(tensorboard_output_config)

    assert model_trainer._tensorboard_output_config == tensorboard_output_config

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert (
            mock_training_job.create.call_args.kwargs["tensor_board_output_config"]
            == tensorboard_output_config
        )


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_retry_strategy(mock_training_job, modules_session):
    image_uri = DEFAULT_IMAGE
    role = DEFAULT_ROLE
    retry_strategy = RetryStrategy(
        maximum_retry_attempts=3,
    )

    model_trainer = ModelTrainer(
        training_image=image_uri,
        sagemaker_session=modules_session,
        role=role,
    ).with_retry_strategy(retry_strategy)

    assert model_trainer._retry_strategy == retry_strategy

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert mock_training_job.create.call_args.kwargs["retry_strategy"] == retry_strategy


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_infra_check_config(mock_training_job, modules_session):
    image_uri = DEFAULT_IMAGE
    role = DEFAULT_ROLE
    infra_check_config = InfraCheckConfig(
        enable_infra_check=True,
    )

    model_trainer = ModelTrainer(
        training_image=image_uri,
        sagemaker_session=modules_session,
        role=role,
    ).with_infra_check_config(infra_check_config)

    assert model_trainer._infra_check_config == infra_check_config

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert mock_training_job.create.call_args.kwargs["infra_check_config"] == infra_check_config


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_session_chaining_config(mock_training_job, modules_session):
    image_uri = DEFAULT_IMAGE
    role = DEFAULT_ROLE
    session_chaining_config = SessionChainingConfig(
        enable_session_tag_chaining=True,
    )

    model_trainer = ModelTrainer(
        training_image=image_uri,
        sagemaker_session=modules_session,
        role=role,
    ).with_session_chaining_config(session_chaining_config)

    assert model_trainer._session_chaining_config == session_chaining_config

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert (
            mock_training_job.create.call_args.kwargs["session_chaining_config"]
            == session_chaining_config
        )


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_remote_debug_config(mock_training_job, modules_session):
    image_uri = DEFAULT_IMAGE
    role = DEFAULT_ROLE
    remote_debug_config = RemoteDebugConfig(
        enable_remote_debug=True,
    )

    model_trainer = ModelTrainer(
        training_image=image_uri,
        sagemaker_session=modules_session,
        role=role,
    ).with_remote_debug_config(remote_debug_config)

    assert model_trainer._remote_debug_config == remote_debug_config

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert (
            mock_training_job.create.call_args.kwargs["remote_debug_config"] == remote_debug_config
        )


DETAILED_OBSERVABILITY_CONFIG = DetailedObservabilityConfig(
    dcgm_metrics=DcgmMetrics(metric_level="BASIC"),
    host_metrics=HostMetrics(metric_level="BASIC"),
)


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_detailed_observability_config(mock_training_job, modules_session):
    model_trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        sagemaker_session=modules_session,
        role=DEFAULT_ROLE,
    ).with_detailed_observability_config(DETAILED_OBSERVABILITY_CONFIG)

    assert model_trainer._detailed_observability_config == DETAILED_OBSERVABILITY_CONFIG

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert (
            mock_training_job.create.call_args.kwargs["detailed_observability_config"]
            == DETAILED_OBSERVABILITY_CONFIG
        )


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_detailed_observability_config_not_set(mock_training_job, modules_session):
    model_trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        sagemaker_session=modules_session,
        role=DEFAULT_ROLE,
    )

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert "detailed_observability_config" not in mock_training_job.create.call_args.kwargs


def test_detailed_observability_config_boto3_request(model_trainer):
    """The boto3 payload (used by TrainingQueue and Pipelines) carries the configuration."""
    model_trainer.with_detailed_observability_config(DETAILED_OBSERVABILITY_CONFIG)

    args = model_trainer._create_training_job_args(boto3=True)

    assert args["DetailedObservabilityConfig"] == {
        "DcgmMetrics": {"MetricLevel": "BASIC"},
        "HostMetrics": {"MetricLevel": "BASIC"},
    }


def test_detailed_observability_config_empty_boto3_request(model_trainer):
    model_trainer.with_detailed_observability_config(DetailedObservabilityConfig())

    args = model_trainer._create_training_job_args(boto3=True)

    assert args["DetailedObservabilityConfig"] == {}


@patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
@patch("sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config")
@patch("sagemaker.train.model_trainer.TrainingJob")
def test_detailed_observability_config_telemetry(
    mock_training_job, mock_resolve_config, mock_send_telemetry, modules_session
):
    mock_resolve_config.return_value = False
    model_trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        sagemaker_session=modules_session,
        role=DEFAULT_ROLE,
    ).with_detailed_observability_config(DETAILED_OBSERVABILITY_CONFIG)

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()

    mock_send_telemetry.assert_called_once()
    extra = mock_send_telemetry.call_args.args[5]
    assert "&x-hasDetailedObservabilityConfig=true" in extra


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_detailed_observability_config_from_recipe(mock_training_job, modules_session):
    modules_session.upload_data.return_value = "s3://dummy-bucket/dummy-prefix/recipe.yaml"
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "llm_finetuning_aws",
        },
        "trainer": {"num_nodes": "12"},
        "training_config": {"model_save_name": "xyz"},
    }
    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        model_trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
        ).with_detailed_observability_config(DETAILED_OBSERVABILITY_CONFIG)
        model_trainer.train()

        mock_training_job.create.assert_called_once()
        assert (
            mock_training_job.create.call_args.kwargs["detailed_observability_config"]
            == DETAILED_OBSERVABILITY_CONFIG
        )

        os.unlink(recipe.name)


@pytest.mark.parametrize("train_kwargs", [{}, {"dry_run": True}], ids=["train", "dry-run"])
@pytest.mark.parametrize(
    "detailed_observability_config",
    [DETAILED_OBSERVABILITY_CONFIG, DetailedObservabilityConfig()],
    ids=["metric-groups", "empty"],
)
@patch("sagemaker.train.local.local_container.check_for_studio", return_value=False)
@patch("sagemaker.train.model_trainer._LocalContainer.train", autospec=True)
def test_detailed_observability_config_local_mode_raises(
    mock_train, mock_check_for_studio, detailed_observability_config, train_kwargs, tmp_path
):
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        training_mode=Mode.LOCAL_CONTAINER,
        compute=DEFAULT_COMPUTE_CONFIG,
        local_container_root=str(tmp_path),
    ).with_detailed_observability_config(detailed_observability_config)

    with pytest.raises(
        ValueError, match="Local mode training does not support 'detailed_observability_config'"
    ):
        trainer.train(**train_kwargs)

    mock_train.assert_not_called()


@patch("sagemaker.train.model_trainer.name_from_base")
@patch("sagemaker.train.model_trainer.TrainingJob")
def test_model_trainer_full_init(mock_training_job, mock_unique_name, modules_session):
    def mock_upload_data(path, bucket, key_prefix, extra_args=None):
        return f"s3://{bucket}/{key_prefix}"

    modules_session.upload_data.side_effect = mock_upload_data

    training_mode = Mode.SAGEMAKER_TRAINING_JOB
    role = DEFAULT_ROLE
    source_code = DEFAULT_SOURCE_CODE
    distributed = Torchrun()
    compute = Compute(
        instance_type=DEFAULT_INSTANCE_TYPE,
        instance_count=1,
        volume_size_in_gb=30,
        volume_kms_key_id="key-id",
        keep_alive_period_in_seconds=3600,
        enable_managed_spot_training=True,
    )
    networking = Networking(
        security_group_ids=["sg-000000000000"],
        subnets=["subnet-000000000000"],
        enable_network_isolation=True,
        enable_inter_container_traffic_encryption=True,
    )
    stopping_condition = DEFAULT_STOPPING_CONDITION
    training_image = DEFAULT_IMAGE
    training_image_config = TrainingImageConfig(
        training_repository_access_mode="Platform",
        training_repository_auth_config=TrainingRepositoryAuthConfig(
            training_repository_credentials_provider_arn="arn:aws:lambda:us-west-2:000000000000:function:dummy-function"
        ),
    )
    output_data_config = DEFAULT_OUTPUT_DATA_CONFIG

    local_input_data = InputData(
        channel_name="train", data_source=f"{DEFAULT_SOURCE_DIR}/data/train"
    )
    s3_data_source_input = InputData(
        channel_name="test",
        data_source=S3DataSource(
            s3_data_type="S3Prefix",
            s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}/data/test",
            s3_data_distribution_type="FullyReplicated",
            attribute_names=["label"],
            instance_group_names=["instance-group"],
        ),
    )
    file_system_input = InputData(
        channel_name="validation",
        data_source=FileSystemDataSource(
            file_system_id="fs-000000000000",
            file_system_access_mode="ro",
            file_system_type="EFS",
            directory_path="/data/validation",
        ),
    )
    input_data_config = [local_input_data, s3_data_source_input, file_system_input]
    checkpoint_config = CheckpointConfig(
        local_path="/opt/ml/checkpoints",
        s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}/checkpoints",
    )
    training_input_mode = "File"
    environment = {"ENV_VAR": "value"}
    hyperparameters = {"key": "value"}
    tags = [Tag(key="key", value="value")]

    model_trainer = ModelTrainer(
        training_mode=training_mode,
        sagemaker_session=modules_session,
        role=role,
        source_code=source_code,
        distributed=distributed,
        compute=compute,
        networking=networking,
        stopping_condition=stopping_condition,
        training_image=training_image,
        training_image_config=training_image_config,
        output_data_config=output_data_config,
        input_data_config=input_data_config,
        checkpoint_config=checkpoint_config,
        training_input_mode=training_input_mode,
        environment=environment,
        hyperparameters=hyperparameters,
        tags=tags,
    )

    assert model_trainer.training_mode == training_mode
    assert model_trainer.sagemaker_session == modules_session
    assert model_trainer.role == role
    assert model_trainer.source_code == source_code
    assert model_trainer.distributed == distributed
    assert model_trainer.compute == compute
    assert model_trainer.networking == networking
    assert model_trainer.stopping_condition == stopping_condition
    assert model_trainer.training_image == training_image
    assert model_trainer.training_image_config == training_image_config
    assert model_trainer.output_data_config == output_data_config
    assert model_trainer.input_data_config == input_data_config
    assert model_trainer.checkpoint_config == checkpoint_config
    assert model_trainer.training_input_mode == training_input_mode
    assert model_trainer.environment == environment
    assert model_trainer.hyperparameters == hyperparameters
    assert model_trainer.tags == tags

    unique_name = "training-job"
    mock_unique_name.return_value = unique_name

    model_trainer.train()

    mock_training_job.create.assert_called_once_with(
        training_job_name=unique_name,
        algorithm_specification=AlgorithmSpecification(
            training_input_mode=training_input_mode,
            training_image=training_image,
            algorithm_name=None,
            metric_definitions=None,
            container_entrypoint=DEFAULT_ENTRYPOINT,
            container_arguments=DEFAULT_ARGUMENTS,
            training_image_config=training_image_config,
        ),
        hyper_parameters=hyperparameters,
        input_data_config=[
            Channel(
                channel_name=local_input_data.channel_name,
                data_source=DataSource(
                    s3_data_source=S3DataSource(
                        s3_data_type="S3Prefix",
                        s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/{DEFAULT_BASE_NAME}/{unique_name}/input/train",  # noqa: E501
                        s3_data_distribution_type="FullyReplicated",
                    )
                ),
                input_mode="File",
            ),
            Channel(
                channel_name=s3_data_source_input.channel_name,
                data_source=DataSource(s3_data_source=s3_data_source_input.data_source),
            ),
            Channel(
                channel_name=file_system_input.channel_name,
                data_source=DataSource(file_system_data_source=file_system_input.data_source),
            ),
            Channel(
                channel_name="code",
                data_source=DataSource(
                    s3_data_source=S3DataSource(
                        s3_data_type="S3Prefix",
                        s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/{DEFAULT_BASE_NAME}/{unique_name}/input/code",  # noqa: E501
                        s3_data_distribution_type="FullyReplicated",
                    )
                ),
                input_mode="File",
            ),
            Channel(
                channel_name="sm_drivers",
                data_source=DataSource(
                    s3_data_source=S3DataSource(
                        s3_data_type="S3Prefix",
                        s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/{DEFAULT_BASE_NAME}/{unique_name}/input/sm_drivers",  # noqa: E501
                        s3_data_distribution_type="FullyReplicated",
                    ),
                ),
                input_mode="File",
            ),
        ],
        resource_config=ResourceConfig(
            instance_type=compute.instance_type,
            instance_count=compute.instance_count,
            volume_size_in_gb=compute.volume_size_in_gb,
            volume_kms_key_id=compute.volume_kms_key_id,
            keep_alive_period_in_seconds=compute.keep_alive_period_in_seconds,
        ),
        vpc_config=VpcConfig(
            security_group_ids=networking.security_group_ids,
            subnets=networking.subnets,
        ),
        session=ANY,
        role_arn=role,
        tags=[{"key": "key", "value": "value"}],
        stopping_condition=stopping_condition,
        output_data_config=output_data_config,
        checkpoint_config=checkpoint_config,
        environment=environment,
        enable_managed_spot_training=compute.enable_managed_spot_training,
        enable_inter_container_traffic_encryption=(
            networking.enable_inter_container_traffic_encryption
        ),
        enable_network_isolation=networking.enable_network_isolation,
        remote_debug_config=None,
        tensor_board_output_config=None,
        retry_strategy=None,
        infra_check_config=None,
        session_chaining_config=None,
    )


# TODO: Re-Enable after updating recipes flow with ImageRetriever
# def test_model_trainer_gpu_recipe_full_init(modules_session):
#     training_recipe = "training/llama/p4_hf_llama3_70b_seq8k_gpu"
#     recipe_overrides = {"run": {"results_dir": "/opt/ml/model"}}
#     compute = Compute(instance_type="ml.p4d.24xlarge", instance_count="2")

#     gpu_image_cfg = _load_recipes_cfg().get("gpu_image")
#     if isinstance(gpu_image_cfg, str):
#         expected_training_image = gpu_image_cfg
#     else:
#         expected_training_image = image_uris.retrieve(
#             gpu_image_cfg.get("framework"),
#             region=modules_session.boto_region_name,
#             version=gpu_image_cfg.get("version"),
#             image_scope="training",
#             **gpu_image_cfg.get("additional_args"),
#         )

#     expected_distributed = Torchrun(smp=SMP(random_seed=123456))
#     expected_hyperparameters = {"config-path": ".", "config-name": "recipe.yaml"}

#     networking = Networking(
#         security_group_ids=["sg-000000000000"],
#         subnets=["subnet-000000000000"],
#         enable_network_isolation=True,
#         enable_inter_container_traffic_encryption=True,
#     )
#     stopping_condition = DEFAULT_STOPPING_CONDITION
#     output_data_config = DEFAULT_OUTPUT_DATA_CONFIG
#     local_input_data = InputData(
#         channel_name="train", data_source=f"{DEFAULT_SOURCE_DIR}/data/train"
#     )
#     input_data_config = [local_input_data]
#     checkpoint_config = CheckpointConfig(
#         local_path="/opt/ml/checkpoints",
#         s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}/checkpoints",
#     )
#     training_input_mode = "File"
#     environment = {"ENV_VAR": "value"}
#     tags = [Tag(key="key", value="value")]
#     requirements = f"{DEFAULT_SOURCE_DIR}/requirements.txt"

#     model_trainer = ModelTrainer.from_recipe(
#         training_recipe=training_recipe,
#         recipe_overrides=recipe_overrides,
#         compute=compute,
#         networking=networking,
#         stopping_condition=stopping_condition,
#         requirements=requirements,
#         output_data_config=output_data_config,
#         input_data_config=input_data_config,
#         checkpoint_config=checkpoint_config,
#         training_input_mode=training_input_mode,
#         environment=environment,
#         tags=tags,
#         sagemaker_session=modules_session,
#         role=DEFAULT_ROLE,
#         base_job_name=DEFAULT_BASE_NAME,
#     )

#     assert model_trainer.training_image == expected_training_image
#     assert model_trainer.distributed == expected_distributed
#     assert model_trainer.hyperparameters == expected_hyperparameters
#     assert model_trainer.source_code is not None
#     assert model_trainer.source_code.requirements == "requirements.txt"

#     assert model_trainer.compute == compute
#     assert model_trainer.networking == networking
#     assert model_trainer.stopping_condition == stopping_condition
#     assert model_trainer.output_data_config == output_data_config
#     assert model_trainer.input_data_config == input_data_config
#     assert model_trainer.checkpoint_config == checkpoint_config
#     assert model_trainer.training_input_mode == training_input_mode
#     assert model_trainer.environment == environment
#     assert model_trainer.tags == tags


# TODO: Re-Enable after local mode fully migrated to v3
# @patch("sagemaker.train.model_trainer._LocalContainer")
# @patch("sagemaker.train.model_trainer.name_from_base")
# @patch("sagemaker.train.local.local_container.download_folder")
# def test_model_trainer_local_full_init(
#     mock_download_folder, mock_unique_name, mock_local_container, modules_session
# ):
#     def mock_upload_data(path, bucket, key_prefix, extra_args=None):
#         return f"s3://{bucket}/{key_prefix}"

#     modules_session.upload_data.side_effect = mock_upload_data
#     mock_download_folder.return_value = f"{DEFAULT_SOURCE_DIR}/data/test"
#     mock_local_container.train.return_value = None

#     training_mode = Mode.LOCAL_CONTAINER
#     role = DEFAULT_ROLE
#     source_code = DEFAULT_SOURCE_CODE
#     distributed = Torchrun()
#     compute = Compute(
#         instance_type=DEFAULT_INSTANCE_TYPE,
#         instance_count=1,
#         volume_size_in_gb=30,
#         volume_kms_key_id="key-id",
#         keep_alive_period_in_seconds=3600,
#         enable_managed_spot_training=True,
#     )
#     networking = Networking(
#         security_group_ids=["sg-000000000000"],
#         subnets=["subnet-000000000000"],
#         enable_network_isolation=True,
#         enable_inter_container_traffic_encryption=True,
#     )
#     stopping_condition = DEFAULT_STOPPING_CONDITION
#     training_image = DEFAULT_IMAGE
#     training_image_config = TrainingImageConfig(
#         training_repository_access_mode="Platform",
#         training_repository_auth_config=TrainingRepositoryAuthConfig(
#             training_repository_credentials_provider_arn="arn:aws:lambda:us-west-2:000000000000:function:dummy-function"
#         ),
#     )
#     output_data_config = DEFAULT_OUTPUT_DATA_CONFIG

#     local_input_data = InputData(
#         channel_name="train", data_source=f"{DEFAULT_SOURCE_DIR}/data/train"
#     )
#     s3_data_source_input = InputData(
#         channel_name="test",
#         data_source=S3DataSource(
#             s3_data_type="S3Prefix",
#             s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}/data/test",
#             s3_data_distribution_type="FullyReplicated",
#             attribute_names=["label"],
#             instance_group_names=["instance-group"],
#         ),
#     )
#     file_system_input = InputData(
#         channel_name="validation",
#         data_source=FileSystemDataSource(
#             file_system_id="fs-000000000000",
#             file_system_access_mode="ro",
#             file_system_type="EFS",
#             directory_path="/data/validation",
#         ),
#     )
#     input_data_config = [local_input_data, s3_data_source_input, file_system_input]
#     checkpoint_config = CheckpointConfig(
#         local_path="/opt/ml/checkpoints",
#         s3_uri=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}/checkpoints",
#     )
#     training_input_mode = "File"
#     environment = {"ENV_VAR": "value"}
#     hyperparameters = {"key": "value"}
#     tags = [Tag(key="key", value="value")]

#     local_container_root = os.getcwd()

#     model_trainer = ModelTrainer(
#         training_mode=training_mode,
#         sagemaker_session=modules_session,
#         role=role,
#         source_code=source_code,
#         distributed=distributed,
#         compute=compute,
#         networking=networking,
#         stopping_condition=stopping_condition,
#         training_image=training_image,
#         training_image_config=training_image_config,
#         output_data_config=output_data_config,
#         input_data_config=input_data_config,
#         checkpoint_config=checkpoint_config,
#         training_input_mode=training_input_mode,
#         environment=environment,
#         hyperparameters=hyperparameters,
#         tags=tags,
#         local_container_root=local_container_root,
#     )

#     assert model_trainer.training_mode == training_mode
#     assert model_trainer.sagemaker_session == modules_session
#     assert model_trainer.role == role
#     assert model_trainer.source_code == source_code
#     assert model_trainer.distributed == distributed
#     assert model_trainer.compute == compute
#     assert model_trainer.networking == networking
#     assert model_trainer.stopping_condition == stopping_condition
#     assert model_trainer.training_image == training_image
#     assert model_trainer.training_image_config == training_image_config
#     assert model_trainer.output_data_config == output_data_config
#     assert model_trainer.input_data_config == input_data_config
#     assert model_trainer.checkpoint_config == checkpoint_config
#     assert model_trainer.training_input_mode == training_input_mode
#     assert model_trainer.environment == environment
#     assert model_trainer.hyperparameters == hyperparameters
#     assert model_trainer.tags == tags

#     unique_name = "training-job"
#     mock_unique_name.return_value = unique_name

#     model_trainer.train()

#     mock_local_container.assert_called_once_with(
#         training_job_name=unique_name,
#         instance_type=compute.instance_type,
#         instance_count=compute.instance_count,
#         image=training_image,
#         container_root=local_container_root,
#         sagemaker_session=modules_session,
#         container_entrypoint=DEFAULT_ENTRYPOINT,
#         container_arguments=DEFAULT_ARGUMENTS,
#         input_data_config=ANY,
#         hyper_parameters=hyperparameters,
#         environment=environment,
#     )


def test_safe_configs():
    # Test extra fails
    with pytest.raises(ValueError):
        SourceCode(entry_point="train.py")
    # Test invalid type fails
    with pytest.raises(ValueError):
        SourceCode(entry_script=1)


@patch("sagemaker.train.model_trainer.TemporaryDirectory")
def test_destructor_cleanup(mock_tmp_dir, modules_session):

    with pytest.raises(ValidationError):
        model_trainer = ModelTrainer(
            training_image=DEFAULT_IMAGE,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute="test",
        )
    mock_tmp_dir.cleanup.assert_not_called()

    model_trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        sagemaker_session=modules_session,
        compute=DEFAULT_COMPUTE_CONFIG,
    )
    model_trainer._temp_recipe_train_dir = mock_tmp_dir
    mock_tmp_dir.assert_not_called()
    del model_trainer
    mock_tmp_dir.cleanup.assert_called_once()


@patch("os.path.exists")
def test_hyperparameters_valid_json(mock_exists, modules_session):
    mock_exists.return_value = True
    expected_hyperparameters = {"param1": "value1", "param2": 2}
    mock_file_open = mock_open(read_data=json.dumps(expected_hyperparameters))

    with patch("builtins.open", mock_file_open):
        model_trainer = ModelTrainer(
            training_image=DEFAULT_IMAGE,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            hyperparameters="hyperparameters.json",
        )
        assert model_trainer.hyperparameters == expected_hyperparameters
        # assert_any_call (not assert_called_once_with): os.path.exists and open
        # are patched globally, so unrelated calls elsewhere in a full-suite run
        # would break an exact-count assertion. We only care that the
        # hyperparameters file itself was checked and opened for reading.
        mock_file_open.assert_any_call("hyperparameters.json", "r")
        mock_exists.assert_any_call("hyperparameters.json")


@patch("os.path.exists")
def test_hyperparameters_valid_yaml(mock_exists, modules_session):
    mock_exists.return_value = True
    expected_hyperparameters = {"param1": "value1", "param2": 2}
    mock_file_open = mock_open(read_data=yaml.dump(expected_hyperparameters))

    with patch("builtins.open", mock_file_open):
        model_trainer = ModelTrainer(
            training_image=DEFAULT_IMAGE,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            hyperparameters="hyperparameters.yaml",
        )
        assert model_trainer.hyperparameters == expected_hyperparameters
        # assert_any_call (not assert_called_once_with): os.path.exists and open
        # are patched globally, so unrelated calls elsewhere in a full-suite run
        # would break an exact-count assertion. We only care that the
        # hyperparameters file itself was checked and opened for reading.
        mock_file_open.assert_any_call("hyperparameters.yaml", "r")
        mock_exists.assert_any_call("hyperparameters.yaml")


def test_hyperparameters_not_exist(modules_session):
    with pytest.raises(ValueError):
        ModelTrainer(
            training_image=DEFAULT_IMAGE,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            hyperparameters="nonexistent.json",
        )


@patch("os.path.exists")
def test_hyperparameters_invalid(mock_exists, modules_session):
    mock_exists.return_value = True

    # YAML contents must be a valid mapping
    mock_file_open = mock_open(read_data="- item1\n- item2")
    with patch("builtins.open", mock_file_open):
        with pytest.raises(ValueError, match="Must be a valid JSON or YAML file."):
            ModelTrainer(
                training_image=DEFAULT_IMAGE,
                role=DEFAULT_ROLE,
                sagemaker_session=modules_session,
                compute=DEFAULT_COMPUTE_CONFIG,
                hyperparameters="hyperparameters.yaml",
            )

    # YAML contents must be a valid mapping
    mock_file_open = mock_open(read_data="invalid")
    with patch("builtins.open", mock_file_open):
        with pytest.raises(ValueError, match="Must be a valid JSON or YAML file."):
            ModelTrainer(
                training_image=DEFAULT_IMAGE,
                role=DEFAULT_ROLE,
                sagemaker_session=modules_session,
                compute=DEFAULT_COMPUTE_CONFIG,
                hyperparameters="hyperparameters.yaml",
            )

    # Must be valid YAML
    mock_file_open = mock_open(read_data="* invalid")
    with patch("builtins.open", mock_file_open):
        with pytest.raises(ValueError, match="Must be a valid JSON or YAML file."):
            ModelTrainer(
                training_image=DEFAULT_IMAGE,
                role=DEFAULT_ROLE,
                sagemaker_session=modules_session,
                compute=DEFAULT_COMPUTE_CONFIG,
                hyperparameters="hyperparameters.yaml",
            )


@patch("sagemaker.train.model_trainer.name_from_base")
@patch("sagemaker.train.model_trainer.TrainingJob")
def test_model_trainer_default_paths(mock_training_job, mock_unique_name, modules_session):
    def mock_upload_data(path, bucket, key_prefix, extra_args=None):
        return f"s3://{bucket}/{key_prefix}"

    unique_name = "base-job-0123456789"
    base_name = "base-job"

    modules_session.upload_data.side_effect = mock_upload_data
    mock_unique_name.return_value = unique_name

    model_trainer = (
        ModelTrainer(
            training_image=DEFAULT_IMAGE,
            sagemaker_session=modules_session,
            base_job_name=base_name,
        )
        .with_tensorboard_output_config()
        .with_checkpoint_config()
    )

    model_trainer.train()

    _, kwargs = mock_training_job.create.call_args

    default_base_path = f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/{base_name}"

    assert kwargs["output_data_config"].s3_output_path == default_base_path
    assert kwargs["output_data_config"].compression_type == "GZIP"

    assert kwargs["checkpoint_config"].s3_uri == f"{default_base_path}/{unique_name}/checkpoints"
    assert kwargs["checkpoint_config"].local_path == "/opt/ml/checkpoints"

    assert kwargs["tensor_board_output_config"].s3_output_path == default_base_path
    assert kwargs["tensor_board_output_config"].local_path == "/opt/ml/output/tensorboard"


@patch("sagemaker.train.model_trainer.TrainingJob")
@patch("sagemaker.train.model_trainer.TemporaryDirectory")
def test_prepare_train_script_uses_lf_line_endings(
    mock_tmp_dir, mock_training_job, modules_session
):
    """Test that _prepare_train_script generates sm_train.sh with LF line endings only."""
    modules_session.upload_data.return_value = (
        f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/test"
    )

    tmp_dir = tempfile.TemporaryDirectory()
    tmp_dir._cleanup = False
    tmp_dir.cleanup = lambda: None
    mock_tmp_dir.return_value = tmp_dir

    try:
        model_trainer = ModelTrainer(
            sagemaker_session=modules_session,
            training_image=DEFAULT_IMAGE,
            source_code=DEFAULT_SOURCE_CODE,
            role=DEFAULT_ROLE,
        )

        model_trainer.train()

        train_script_path = os.path.join(tmp_dir.name, TRAIN_SCRIPT)
        assert os.path.exists(train_script_path)

        with open(train_script_path, "rb") as f:
            content = f.read()

        # Verify no CRLF line endings exist
        assert b"\r\n" not in content, "sm_train.sh contains CRLF line endings; expected LF only"
        # Verify LF line endings are present
        assert b"\n" in content, "sm_train.sh does not contain any LF line endings"
    finally:
        shutil.rmtree(tmp_dir.name, ignore_errors=True)


@patch("sagemaker.train.model_trainer.TrainingJob")
@patch("sagemaker.train.model_trainer.TemporaryDirectory")
def test_prepare_train_script_opened_with_lf_newline(
    mock_tmp_dir, mock_training_job, modules_session
):
    """Regression for #5897: sm_train.sh must be opened with ``newline="\\n"``.

    On Windows, text-mode ``open(..., "w")`` translates ``\\n`` to ``\\r\\n``, which breaks
    the bash script inside the Linux training container. Byte-level assertions alone pass
    on POSIX hosts even without the fix, so this test inspects the ``open`` call itself and
    therefore holds independently of the test host OS.
    """
    modules_session.upload_data.return_value = (
        f"s3://{DEFAULT_BUCKET}/{DEFAULT_BASE_NAME}-job/input/test"
    )

    tmp_dir = tempfile.TemporaryDirectory()
    tmp_dir._cleanup = False
    tmp_dir.cleanup = lambda: None
    mock_tmp_dir.return_value = tmp_dir

    train_script_newlines = []
    real_open = open

    def tracking_open(file, mode="r", *args, **kwargs):
        if str(file).endswith(TRAIN_SCRIPT) and "w" in mode:
            train_script_newlines.append(kwargs.get("newline"))
        return real_open(file, mode, *args, **kwargs)

    try:
        model_trainer = ModelTrainer(
            sagemaker_session=modules_session,
            training_image=DEFAULT_IMAGE,
            source_code=DEFAULT_SOURCE_CODE,
            role=DEFAULT_ROLE,
        )

        with patch("builtins.open", side_effect=tracking_open):
            model_trainer.train()

        assert train_script_newlines == ["\n"], (
            "sm_train.sh must be opened with newline='\\n' to keep LF endings, "
            f"got {train_script_newlines}"
        )
    finally:
        shutil.rmtree(tmp_dir.name, ignore_errors=True)


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_input_merge(mock_training_job, modules_session):
    model_input = InputData(channel_name="model", data_source="s3://bucket/model/model.tar.gz")
    model_trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        sagemaker_session=modules_session,
        compute=DEFAULT_COMPUTE_CONFIG,
        input_data_config=[model_input],
    )

    train_input = InputData(channel_name="train", data_source="s3://bucket/data/train")
    model_trainer.train(input_data_config=[train_input])

    mock_training_job.create.assert_called_once()
    assert mock_training_job.create.call_args.kwargs["input_data_config"] == [
        Channel(
            channel_name="model",
            data_source=DataSource(
                s3_data_source=S3DataSource(
                    s3_data_type="S3Prefix",
                    s3_uri="s3://bucket/model/model.tar.gz",
                    s3_data_distribution_type="FullyReplicated",
                )
            ),
            input_mode="File",
        ),
        Channel(
            channel_name="train",
            data_source=DataSource(
                s3_data_source=S3DataSource(
                    s3_data_type="S3Prefix",
                    s3_uri="s3://bucket/data/train",
                    s3_data_distribution_type="FullyReplicated",
                )
            ),
            input_mode="File",
        ),
    ]


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_metric_definitions(mock_training_job, modules_session):
    image_uri = DEFAULT_IMAGE
    role = DEFAULT_ROLE
    metric_definitions = [
        MetricDefinition(
            name="loss",
            regex="Loss: (.*?);",
        )
    ]
    model_trainer = ModelTrainer(
        training_image=image_uri, sagemaker_session=modules_session, role=role
    ).with_metric_definitions(metric_definitions)

    with patch("sagemaker.train.model_trainer.Session.upload_data") as mock_upload_data:
        mock_upload_data.return_value = "s3://dummy-bucket/dummy-prefix"
        model_trainer.train()
        mock_training_job.create.assert_called_once()

        assert (
            mock_training_job.create.call_args.kwargs["algorithm_specification"].metric_definitions
            == metric_definitions
        )


@patch("sagemaker.train.model_trainer.name_from_base")
@patch("sagemaker.core.resources.TrainingJob")
def test_nova_recipe(mock_training_job, mock_unique_name, modules_session):
    def mock_upload_data(path, bucket, key_prefix, extra_args=None):
        if os.path.isfile(path):
            file_name = os.path.basename(path)
            return f"s3://{bucket}/{key_prefix}/{file_name}"
        else:
            return f"s3://{bucket}/{key_prefix}"

    unique_name = "base-job-0123456789"
    base_name = "base-job"

    modules_session.upload_data.side_effect = mock_upload_data
    mock_unique_name.return_value = unique_name

    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": "dummy-model",
        }
    }
    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        # Patch TrainingJob.create to avoid Pydantic validation on session
        with patch.object(TrainingJob, "create", return_value=mock_training_job) as mock_create:
            trainer = ModelTrainer.from_recipe(
                training_recipe=recipe.name,
                role=DEFAULT_ROLE,
                sagemaker_session=modules_session,
                compute=DEFAULT_COMPUTE_CONFIG,
                training_image=DEFAULT_IMAGE,
                base_job_name=base_name,
            )

            assert trainer._is_nova_recipe

            trainer.train()
            mock_create.assert_called_once()
            assert mock_create.call_args.kwargs["hyper_parameters"] == {
                "base_model": "dummy-model",
                "sagemaker_recipe_local_path": SM_RECIPE_CONTAINER_PATH,
            }

            default_base_path = f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/{base_name}"
            assert mock_create.call_args.kwargs["input_data_config"] == [
                Channel(
                    channel_name="recipe",
                    data_source=DataSource(
                        s3_data_source=S3DataSource(
                            s3_data_type="S3Prefix",
                            s3_uri=f"{default_base_path}/{unique_name}/input/recipe/recipe.yaml",
                            s3_data_distribution_type="FullyReplicated",
                        )
                    ),
                    input_mode="File",
                )
            ]


def test_nova_recipe_with_distillation(modules_session):
    recipe_data = {"training_config": {"distillation_data": "true", "kms_key": "alias/my-kms-key"}}

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        # Create ModelTrainer from recipe
        trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
        )

        # Verify that the hyperparameters were set correctly
        assert trainer.hyperparameters == {
            "distillation_data": "true",
            "role_arn": DEFAULT_ROLE,
            "kms_key": "alias/my-kms-key",
        }

        # Clean up the temporary file
        os.unlink(recipe.name)


@pytest.mark.parametrize(
    "suffix, dump",
    [(".json", json.dumps), (".yaml", yaml.dump)],
)
def test_nova_recipe_with_hyperparameters_file(suffix, dump, modules_session):
    """Hyperparameters passed as a file path are loaded and merged into the recipe's."""
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": "dummy-model",
        }
    }
    hyperparameters = {"param1": "value1", "param2": 2}

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        with NamedTemporaryFile(suffix=suffix, delete=False, mode="w") as hp_file:
            hp_file.write(dump(hyperparameters))

        try:
            trainer = ModelTrainer.from_recipe(
                training_recipe=recipe.name,
                role=DEFAULT_ROLE,
                sagemaker_session=modules_session,
                compute=DEFAULT_COMPUTE_CONFIG,
                training_image=DEFAULT_IMAGE,
                hyperparameters=hp_file.name,
            )

            assert trainer._is_nova_recipe
            assert trainer.hyperparameters == {
                "base_model": "dummy-model",
                "param1": "value1",
                "param2": 2,
            }
        finally:
            os.unlink(hp_file.name)
            os.unlink(recipe.name)


def test_nova_recipe_with_hyperparameters_dict(modules_session):
    """Hyperparameters passed as a dict are merged into the recipe's."""
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": "dummy-model",
        }
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        try:
            trainer = ModelTrainer.from_recipe(
                training_recipe=recipe.name,
                role=DEFAULT_ROLE,
                sagemaker_session=modules_session,
                compute=DEFAULT_COMPUTE_CONFIG,
                training_image=DEFAULT_IMAGE,
                hyperparameters={"param1": "value1"},
            )

            assert trainer.hyperparameters == {
                "base_model": "dummy-model",
                "param1": "value1",
            }
        finally:
            os.unlink(recipe.name)


def test_nova_recipe_with_missing_hyperparameters_file(modules_session):
    """A hyperparameters path that does not exist raises a ValueError."""
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": "dummy-model",
        }
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        try:
            with pytest.raises(ValueError, match="Hyperparameters file not found"):
                ModelTrainer.from_recipe(
                    training_recipe=recipe.name,
                    role=DEFAULT_ROLE,
                    sagemaker_session=modules_session,
                    compute=DEFAULT_COMPUTE_CONFIG,
                    training_image=DEFAULT_IMAGE,
                    hyperparameters="nonexistent.json",
                )
        finally:
            os.unlink(recipe.name)


def test_nova_recipe_with_model_package_arn(modules_session):
    """Test that MP ARN in model_name_or_path routes to ModelPackageConfig."""
    mp_arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package/my-mpg/1"
    mpg_arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/my-mpg"
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": mp_arn,
            "model_package_group": mpg_arn,
        }
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
        )

        from sagemaker.core.shapes import ModelPackageConfig

        assert isinstance(trainer.model_package_config, ModelPackageConfig)
        assert trainer.model_package_config.source_model_package_arn == mp_arn
        assert trainer.model_package_config.model_package_group_arn == mpg_arn
        assert "base_model" not in trainer.hyperparameters
        assert "base_model_location" not in trainer.hyperparameters

        os.unlink(recipe.name)


def test_nova_recipe_mp_arn_with_mpg_creates_model_package_config(modules_session):
    """Test that MP ARN with model_package_group creates ModelPackageConfig."""
    mp_arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package/my-mpg/1"
    mpg_arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/my-mpg"
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": mp_arn,
            "model_package_group": mpg_arn,
        }
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
        )

        from sagemaker.core.shapes import ModelPackageConfig

        assert isinstance(trainer.model_package_config, ModelPackageConfig)
        assert trainer.model_package_config.source_model_package_arn == mp_arn
        assert trainer.model_package_config.model_package_group_arn == mpg_arn
        assert "base_model" not in trainer.hyperparameters
        assert "base_model_location" not in trainer.hyperparameters

        os.unlink(recipe.name)


def test_nova_recipe_model_package_config_direct_overrides_recipe(modules_session):
    """Test that direct model_package_config param overrides recipe on conflict."""
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": "arn:aws:sagemaker:us-east-1:123456789012:model-package/recipe-mp/1",
            "model_package_group": "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/recipe-mpg",
        }
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        direct_mpg = "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/direct-mpg"
        from sagemaker.core.shapes import ModelPackageConfig

        trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
            model_package_config=ModelPackageConfig(
                model_package_group_arn=direct_mpg,
            ),
        )

        assert trainer.model_package_config.model_package_group_arn == direct_mpg
        assert (
            trainer.model_package_config.source_model_package_arn
            == "arn:aws:sagemaker:us-east-1:123456789012:model-package/recipe-mp/1"
        )

        os.unlink(recipe.name)


def test_nova_recipe_model_package_config_direct_source_mp_overrides_recipe(modules_session):
    """Test that direct source_model_package_arn overrides recipe MP ARN."""
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": "arn:aws:sagemaker:us-east-1:123456789012:model-package/recipe-mp/1",
            "model_package_group": "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/recipe-mpg",
        }
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        direct_source_mp = "arn:aws:sagemaker:us-east-1:123456789012:model-package/direct-mp/2"
        from sagemaker.core.shapes import ModelPackageConfig

        trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
            model_package_config=ModelPackageConfig(
                model_package_group_arn="arn:aws:sagemaker:us-east-1:123456789012:model-package-group/recipe-mpg",
                source_model_package_arn=direct_source_mp,
            ),
        )

        assert trainer.model_package_config.source_model_package_arn == direct_source_mp
        assert (
            trainer.model_package_config.model_package_group_arn
            == "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/recipe-mpg"
        )

        os.unlink(recipe.name)


def test_nova_recipe_model_package_config_only_mpg_from_recipe(modules_session):
    """Test recipe with base model name + MPG (no MP ARN)."""
    mpg_arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/my-mpg"
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "amazon.nova",
            "model_name_or_path": "nova-pro",
            "model_package_group": mpg_arn,
        }
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
        )

        assert trainer.hyperparameters["base_model"] == "nova-pro"
        from sagemaker.core.shapes import ModelPackageConfig

        assert isinstance(trainer.model_package_config, ModelPackageConfig)
        assert trainer.model_package_config.model_package_group_arn == mpg_arn

        os.unlink(recipe.name)


@patch("sagemaker.train.model_trainer.name_from_base")
@patch("sagemaker.train.model_trainer.TrainingJob")
def test_llmft_recipe(mock_training_job, mock_unique_name, modules_session):
    def mock_upload_data(path, bucket, key_prefix, extra_args=None):
        if os.path.isfile(path):
            file_name = os.path.basename(path)
            return f"s3://{bucket}/{key_prefix}/{file_name}"
        else:
            return f"s3://{bucket}/{key_prefix}"

    unique_name = "base-job-0123456789"
    base_name = "base-job"

    modules_session.upload_data.side_effect = mock_upload_data
    mock_unique_name.return_value = unique_name

    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "llm_finetuning_aws",
        },
        "trainer": {"num_nodes": "12"},
        "training_config": {"model_save_name": "xyz"},
    }
    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        trainer = ModelTrainer.from_recipe(
            training_recipe=recipe.name,
            role=DEFAULT_ROLE,
            sagemaker_session=modules_session,
            compute=DEFAULT_COMPUTE_CONFIG,
            training_image=DEFAULT_IMAGE,
            base_job_name=base_name,
        )

        assert trainer._is_llmft_recipe

        trainer.train()
        mock_training_job.create.assert_called_once()

        default_base_path = f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/{base_name}"
        assert mock_training_job.create.call_args.kwargs["input_data_config"] == [
            Channel(
                channel_name="recipe",
                data_source=DataSource(
                    s3_data_source=S3DataSource(
                        s3_data_type="S3Prefix",
                        s3_uri=f"{default_base_path}/{unique_name}/input/recipe/recipe.yaml",
                        s3_data_distribution_type="FullyReplicated",
                    )
                ),
                input_mode="File",
            )
        ]


def test_llmft_recipe_missing_training_image_error(modules_session):
    """Test that LLMFT recipe throws an error when training_image is not provided."""
    recipe_data = {
        "run": {
            "name": "dummy-model",
            "model_type": "llm_finetuning_aws",
        },
        "trainer": {"num_nodes": "12"},
        "training_config": {"model_save_name": "xyz"},
    }

    with NamedTemporaryFile(suffix=".yaml", delete=False) as recipe:
        with open(recipe.name, "w") as file:
            yaml.dump(recipe_data, file)

        # Test that ValueError is raised when training_image is not provided for LLMFT recipe
        with pytest.raises(
            ValueError, match="training_image must be provided when using recipe for Nova or LLMFT"
        ):
            ModelTrainer.from_recipe(
                training_recipe=recipe.name,
                role=DEFAULT_ROLE,
                sagemaker_session=modules_session,
                compute=DEFAULT_COMPUTE_CONFIG,
                # Note: training_image is intentionally not provided
                base_job_name="base-job",
            )

        # Clean up the temporary file
        os.unlink(recipe.name)


def test_resolve_staging_bucket_returns_default_when_allowed(model_trainer):
    """When training role has PutObject access to default bucket, use default bucket."""
    mock_iam = MagicMock()
    mock_iam.simulate_principal_policy.return_value = {
        "EvaluationResults": [{"EvalDecision": "allowed"}]
    }
    with patch.object(
        model_trainer.sagemaker_session, "default_bucket", return_value=DEFAULT_BUCKET
    ):
        with patch.object(model_trainer.sagemaker_session, "boto_session") as mock_boto:
            mock_boto.client.return_value = mock_iam
            bucket, prefix = model_trainer._resolve_staging_bucket()

    assert bucket == DEFAULT_BUCKET
    assert prefix is None


def test_resolve_staging_bucket_falls_back_when_denied(modules_session):
    """When training role is denied, fall back to output path bucket."""
    trainer = ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=OutputDataConfig(
            s3_output_path="s3://fallback-bucket/my/prefix/",
        ),
    )
    mock_iam = MagicMock()
    mock_iam.simulate_principal_policy.return_value = {
        "EvaluationResults": [{"EvalDecision": "implicitDeny"}]
    }
    with patch.object(trainer.sagemaker_session, "default_bucket", return_value=DEFAULT_BUCKET):
        with patch.object(trainer.sagemaker_session, "boto_session") as mock_boto:
            mock_boto.client.return_value = mock_iam
            bucket, prefix = trainer._resolve_staging_bucket()

    assert bucket == "fallback-bucket"
    assert prefix == "my/prefix"


def test_resolve_staging_bucket_checks_iam_once_per_trainer(model_trainer):
    """Repeated uploads reuse the first IAM answer instead of calling IAM again."""
    mock_iam = MagicMock()
    mock_iam.simulate_principal_policy.return_value = {
        "EvaluationResults": [{"EvalDecision": "allowed"}]
    }
    with patch.object(
        model_trainer.sagemaker_session, "default_bucket", return_value=DEFAULT_BUCKET
    ):
        with patch.object(model_trainer.sagemaker_session, "boto_session") as mock_boto:
            mock_boto.client.return_value = mock_iam
            first = model_trainer._resolve_staging_bucket()
            second = model_trainer._resolve_staging_bucket()

    assert first == second == (DEFAULT_BUCKET, None)
    assert mock_iam.simulate_principal_policy.call_count == 1


def test_resolve_staging_bucket_unreachable_iam_fails_fast_and_is_cached(model_trainer):
    """An unreachable IAM gets a short connect timeout and is tried once per trainer (#6618)."""
    mock_iam = MagicMock()
    mock_iam.simulate_principal_policy.side_effect = ConnectTimeoutError(
        endpoint_url="https://iam.amazonaws.com/"
    )
    with patch.object(
        model_trainer.sagemaker_session, "default_bucket", return_value=DEFAULT_BUCKET
    ):
        with patch.object(model_trainer.sagemaker_session, "boto_session") as mock_boto:
            mock_boto.client.return_value = mock_iam
            for _ in range(3):
                assert model_trainer._resolve_staging_bucket() == (DEFAULT_BUCKET, None)

    assert mock_iam.simulate_principal_policy.call_count == 1
    mock_boto.client.assert_called_once()
    assert mock_boto.client.call_args.kwargs["config"].connect_timeout == 5


def test_resolve_staging_bucket_returns_default_on_iam_error(model_trainer):
    """When IAM simulate call fails, gracefully returns default bucket."""
    mock_iam = MagicMock()
    mock_iam.simulate_principal_policy.side_effect = Exception("AccessDenied")
    with patch.object(
        model_trainer.sagemaker_session, "default_bucket", return_value=DEFAULT_BUCKET
    ):
        with patch.object(model_trainer.sagemaker_session, "boto_session") as mock_boto:
            mock_boto.client.return_value = mock_iam
            bucket, prefix = model_trainer._resolve_staging_bucket()

    assert bucket == DEFAULT_BUCKET
    assert prefix is None


# Networking intelligent defaults from the Training Job config space. These guard the two
# bugs fixed in _populate_intelligent_defaults_from_training_job_space: (1) the Networking
# constructor must be given `enable_network_isolation` (not the non-existent
# `default_enable_network_isolation`), and (2) an existing Networking object with an unset
# `security_group_ids` must be filled from the security-group-ids path, not the subnets path.

NETWORKING_DEFAULT_SUBNETS = ["subnet-000000000000"]
NETWORKING_DEFAULT_SECURITY_GROUP_IDS = ["sg-000000000000"]


def _make_config_mgr(values):
    """Return a real SageMakerConfig whose resolve_value_from_config is keyed by config_path.

    A real instance (rather than a bare MagicMock) is required because ModelTrainer validates
    that config_mgr is a SageMakerConfig on assignment.
    """
    config_mgr = SageMakerConfig()
    config_mgr.resolve_value_from_config = MagicMock(
        side_effect=lambda **kwargs: values.get(kwargs["config_path"])
    )
    return config_mgr


def test_networking_intelligent_defaults_creates_networking(model_trainer):
    """A VpcConfig in the config space builds a valid Networking with the correct fields.

    Regression for Bug 1: passing `default_enable_network_isolation` to Networking() raised
    a pydantic ValidationError because that field does not exist.
    """
    model_trainer.networking = None
    model_trainer.config_mgr = _make_config_mgr(
        {
            TRAINING_JOB_ENABLE_NETWORK_ISOLATION_PATH: True,
            TRAINING_JOB_VPC_CONFIG_PATH: {
                "subnets": NETWORKING_DEFAULT_SUBNETS,
                "security_group_ids": NETWORKING_DEFAULT_SECURITY_GROUP_IDS,
            },
            TRAINING_JOB_SUBNETS_PATH: NETWORKING_DEFAULT_SUBNETS,
            TRAINING_JOB_SECURITY_GROUP_IDS_PATH: NETWORKING_DEFAULT_SECURITY_GROUP_IDS,
        }
    )

    model_trainer._populate_intelligent_defaults_from_training_job_space()

    assert model_trainer.networking is not None
    assert model_trainer.networking.enable_network_isolation is True
    assert model_trainer.networking.subnets == NETWORKING_DEFAULT_SUBNETS
    assert model_trainer.networking.security_group_ids == NETWORKING_DEFAULT_SECURITY_GROUP_IDS


def test_networking_intelligent_defaults_no_vpc_config_leaves_networking_unset(model_trainer):
    """No network isolation and no VpcConfig means Networking is not created."""
    model_trainer.networking = None
    model_trainer.config_mgr = _make_config_mgr({})

    model_trainer._populate_intelligent_defaults_from_training_job_space()

    assert model_trainer.networking is None


def test_networking_intelligent_defaults_fills_security_group_ids_on_existing(model_trainer):
    """An existing Networking with unset security_group_ids is filled from the SG path.

    Regression for Bug 2: the missing security_group_ids branch mistakenly assigned to
    `subnets` using the subnets path, so security_group_ids was never populated.
    """
    model_trainer.networking = Networking(
        enable_network_isolation=False,
        subnets=["subnet-preexisting"],
        security_group_ids=None,
    )
    model_trainer.config_mgr = _make_config_mgr(
        {
            TRAINING_JOB_SUBNETS_PATH: NETWORKING_DEFAULT_SUBNETS,
            TRAINING_JOB_SECURITY_GROUP_IDS_PATH: NETWORKING_DEFAULT_SECURITY_GROUP_IDS,
        }
    )

    model_trainer._populate_intelligent_defaults_from_training_job_space()

    # security_group_ids is filled from the security-group-ids path...
    assert model_trainer.networking.security_group_ids == NETWORKING_DEFAULT_SECURITY_GROUP_IDS
    # ...and the pre-existing subnets are preserved (not overwritten).
    assert model_trainer.networking.subnets == ["subnet-preexisting"]
    model_trainer.config_mgr.resolve_value_from_config.assert_any_call(
        config_path=TRAINING_JOB_SECURITY_GROUP_IDS_PATH
    )


def test_networking_intelligent_defaults_fills_subnets_on_existing(model_trainer):
    """An existing Networking with unset subnets is filled from the subnets path."""
    model_trainer.networking = Networking(
        enable_network_isolation=False,
        subnets=None,
        security_group_ids=["sg-preexisting"],
    )
    model_trainer.config_mgr = _make_config_mgr(
        {
            TRAINING_JOB_SUBNETS_PATH: NETWORKING_DEFAULT_SUBNETS,
            TRAINING_JOB_SECURITY_GROUP_IDS_PATH: NETWORKING_DEFAULT_SECURITY_GROUP_IDS,
        }
    )

    model_trainer._populate_intelligent_defaults_from_training_job_space()

    assert model_trainer.networking.subnets == NETWORKING_DEFAULT_SUBNETS
    # pre-existing security_group_ids are preserved.
    assert model_trainer.networking.security_group_ids == ["sg-preexisting"]


# Actionable error guidance in train(). The original exception must always propagate
# unchanged; the SDK only adds remediation logging for common terminal failures
# (quota exhaustion, missing region/credentials) so users and automation stop
# blind-retrying errors that cannot succeed.

RLE_ERROR_RESPONSE = {
    "Error": {
        "Code": "ResourceLimitExceeded",
        "Message": (
            "The account-level service limit 'ml.g5.2xlarge for training job usage' is 0 "
            "Instances, with current utilization of 0 Instances and a request delta of 1 "
            "Instances. Please use AWS Service Quotas to request an increase for this quota."
        ),
    }
}


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_train_resource_limit_exceeded_reraises_and_logs_guidance(
    mock_training_job, model_trainer, caplog
):
    from botocore.exceptions import ClientError

    mock_training_job.create.side_effect = ClientError(RLE_ERROR_RESPONSE, "CreateTrainingJob")

    with caplog.at_level(logging.ERROR):
        with pytest.raises(ClientError) as raised:
            model_trainer.train()

    assert raised.value.response["Error"]["Code"] == "ResourceLimitExceeded"
    guidance = caplog.text
    assert "Service Quotas" in guidance
    assert "ml.g5.2xlarge for training job usage" in guidance
    assert "Retrying will keep failing" in guidance


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_train_no_region_error_reraises_and_logs_guidance(mock_training_job, model_trainer, caplog):
    from botocore.exceptions import NoRegionError

    mock_training_job.create.side_effect = NoRegionError()

    with caplog.at_level(logging.ERROR):
        with pytest.raises(NoRegionError):
            model_trainer.train()

    assert "AWS_DEFAULT_REGION" in caplog.text


@patch("sagemaker.train.model_trainer.TrainingJob")
def test_train_no_credentials_error_reraises_and_logs_guidance(
    mock_training_job, model_trainer, caplog
):
    from botocore.exceptions import NoCredentialsError

    mock_training_job.create.side_effect = NoCredentialsError()

    with caplog.at_level(logging.ERROR):
        with pytest.raises(NoCredentialsError):
            model_trainer.train()

    assert "aws configure" in caplog.text


def test_log_actionable_client_error_access_denied(caplog):
    from botocore.exceptions import ClientError
    from sagemaker.train.model_trainer import _log_actionable_client_error

    error = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "User is not authorized"}},
        "CreateTrainingJob",
    )
    with caplog.at_level(logging.ERROR):
        _log_actionable_client_error(error)

    assert "iam:PassRole" in caplog.text


def test_log_actionable_client_error_other_codes_stay_silent(caplog):
    from botocore.exceptions import ClientError
    from sagemaker.train.model_trainer import _log_actionable_client_error

    error = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "1 validation error detected"}},
        "CreateTrainingJob",
    )
    with caplog.at_level(logging.ERROR):
        _log_actionable_client_error(error)

    assert caplog.text == ""


def test_output_data_returns_output_tar_gz_uri(model_trainer):
    """output_data derives the output.tar.gz S3 URI from the completed job."""
    from sagemaker.core.shapes import OutputDataConfig as CoreOutputDataConfig

    model_trainer._latest_training_job = TrainingJob(
        training_job_name="my-training-job",
        output_data_config=CoreOutputDataConfig(
            s3_output_path=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}"
        ),
    )

    assert model_trainer.output_data == (
        f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}" "/my-training-job/output/output.tar.gz"
    )


def test_output_data_strips_trailing_slash(model_trainer):
    """A trailing slash on s3_output_path must not produce a double slash."""
    from sagemaker.core.shapes import OutputDataConfig as CoreOutputDataConfig

    model_trainer._latest_training_job = TrainingJob(
        training_job_name="my-training-job",
        output_data_config=CoreOutputDataConfig(
            s3_output_path=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/"
        ),
    )

    assert model_trainer.output_data == (
        f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}" "/my-training-job/output/output.tar.gz"
    )


def test_output_data_falls_back_to_trainer_output_config(model_trainer):
    """When the job resource has no output_data_config, fall back to the trainer's."""
    model_trainer._latest_training_job = TrainingJob(training_job_name="my-training-job")

    assert model_trainer.output_data == (
        f"{DEFAULT_OUTPUT_DATA_CONFIG.s3_output_path}" "/my-training-job/output/output.tar.gz"
    )


def test_output_data_raises_when_no_training_job(model_trainer):
    """Accessing output_data before training raises a clear error."""
    assert model_trainer._latest_training_job is None
    with pytest.raises(ValueError, match="No training job"):
        _ = model_trainer.output_data


def test_output_data_raises_when_no_output_path(model_trainer):
    """output_data raises if no S3 output path can be resolved."""
    model_trainer._latest_training_job = TrainingJob(training_job_name="my-training-job")
    model_trainer.output_data_config = None
    with pytest.raises(ValueError, match="output S3 path"):
        _ = model_trainer.output_data


def test_output_data_strips_trailing_slash_on_fallback(model_trainer):
    """The trailing slash is also normalized when using the trainer fallback."""
    model_trainer._latest_training_job = TrainingJob(training_job_name="my-training-job")
    model_trainer.output_data_config = OutputDataConfig(
        s3_output_path=f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}/"
    )

    assert model_trainer.output_data == (
        f"s3://{DEFAULT_BUCKET}/{DEFAULT_BUCKET_PREFIX}" "/my-training-job/output/output.tar.gz"
    )


# ---------------------------------------------------------------------------
# Tag serialization (issue #6474)
# ---------------------------------------------------------------------------

TAG = Tag(key="project", value="ml-project")
BOTO_TAG = {"Key": "project", "Value": "ml-project"}


def _pipeline_session():
    """A real PipelineSession with only its outbound edges stubbed."""
    session = PipelineSession.__new__(PipelineSession)
    session._context = None
    session.boto_session = MagicMock()
    session.boto_session.region_name = DEFAULT_REGION
    session.sagemaker_config = {}
    session.default_bucket = lambda: DEFAULT_BUCKET
    session.default_bucket_prefix = DEFAULT_BUCKET_PREFIX
    return session


def _pipeline_trainer(tags):
    """A trainer whose session makes ``_create_training_job_args`` serialize the request."""
    return ModelTrainer(
        training_image=DEFAULT_IMAGE,
        role=DEFAULT_ROLE,
        sagemaker_session=_pipeline_session(),
        compute=DEFAULT_COMPUTE_CONFIG,
        stopping_condition=DEFAULT_STOPPING_CONDITION,
        output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
        tags=tags,
    )


def _train_wire_tags(trainer):
    """The Tags CreateTrainingJob really receives, measured not derived."""
    mock_client = MagicMock()
    with patch.object(Base, "get_sagemaker_client", return_value=mock_client):
        try:
            trainer.train(wait=False)
        except ValidationError:
            # Building the TrainingJob resource out of a MagicMock response fails after
            # the call. The call itself is what is under test.
            pass
    assert (
        mock_client.create_training_job.call_args is not None
    ), "create_training_job was not reached"
    return mock_client.create_training_job.call_args.kwargs.get("Tags")


def test_pipeline_request_uses_boto_style_tag_keys():
    """Regression for #6474.

    The service requires Tags of the form {"Key": ..., "Value": ...}. ``serialize``
    renames the fields of Tag models but passes plain dicts through untouched, so
    dumping the tags to dicts first left lowercase keys in the pipeline definition
    and CreatePipeline rejected it with "Unknown Argument member 'key'".
    """
    args = _pipeline_trainer([TAG])._create_training_job_args()

    assert args["Tags"] == [BOTO_TAG]


def test_pipeline_request_omits_tags_when_unset():
    """An untagged trainer must not add an empty Tags member to the request."""
    args = _pipeline_trainer(None)._create_training_job_args()

    assert "Tags" not in args


def test_boto3_request_uses_boto_style_tag_keys(model_trainer):
    """The boto3 payload (used by TrainingQueue) needs the same boto-style tags."""
    model_trainer.tags = [TAG]

    args = model_trainer._create_training_job_args(boto3=True)

    assert args["Tags"] == [BOTO_TAG]


def test_interactive_request_keeps_tags_training_job_create_accepts(model_trainer):
    """The interactive request carries dicts, not Tag models.

    ``TrainingJob.create`` validates ``tags`` as ``sagemaker.core.shapes.Tag`` (it used
    to resolve to the shadowing ``sagemaker.core.resources.Tag``, see issue #6554). The
    dicts are revalidated into that model and come out boto-style on the wire.
    """
    model_trainer.tags = [TAG]

    args = model_trainer._create_training_job_args()

    assert args["tags"] == [{"key": "project", "value": "ml-project"}]
    assert _train_wire_tags(model_trainer) == [BOTO_TAG]


def test_pipeline_and_interactive_emit_identical_tags(model_trainer):
    """Both paths must put the same tags on the request."""
    model_trainer.tags = [TAG]

    pipeline_tags = _pipeline_trainer([TAG])._create_training_job_args()["Tags"]

    assert pipeline_tags == _train_wire_tags(model_trainer)


def _make_source_dir(root, entry_script="train.py"):
    """Create a minimal valid source_dir with an entry script."""
    with open(os.path.join(root, entry_script), "w") as f:
        f.write("print('hi')\n")
    return root


def test_source_dir_with_in_root_symlink_is_staged(modules_session):
    """A source_dir whose nested symlinks resolve inside it is staged normally."""
    # The trainer uploads through the session instance it is given, so stub that
    # instance; patching Session.upload_data on the class does not reach a mock.
    # modules_session is module-scoped, so clear state left by earlier tests.
    mock_upload_data = modules_session.upload_data
    mock_upload_data.reset_mock(return_value=True, side_effect=True)
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/code"
    with tempfile.TemporaryDirectory() as source_dir:
        _make_source_dir(source_dir)
        os.symlink(os.path.join(source_dir, "train.py"), os.path.join(source_dir, "entry_link.py"))
        trainer = ModelTrainer(
            training_image=DEFAULT_IMAGE,
            role=DEFAULT_ROLE,
            compute=DEFAULT_COMPUTE_CONFIG,
            stopping_condition=DEFAULT_STOPPING_CONDITION,
            output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
            source_code=SourceCode(source_dir=source_dir, entry_script="train.py"),
            sagemaker_session=modules_session,
        )
        # Should not raise; the code channel is staged.
        trainer._create_training_job_args(input_data_config=[])
    assert mock_upload_data.called


def test_source_dir_with_out_of_root_symlink_is_rejected(modules_session):
    """A source_dir nested symlink resolving outside it is rejected before staging."""
    mock_upload_data = modules_session.upload_data
    mock_upload_data.reset_mock(return_value=True, side_effect=True)
    with tempfile.TemporaryDirectory() as outside_dir, tempfile.TemporaryDirectory() as source_dir:
        _make_source_dir(source_dir)
        nested = os.path.join(source_dir, "configs")
        os.mkdir(nested)
        outside_file = os.path.join(outside_dir, "outside.txt")
        with open(outside_file, "w") as f:
            f.write("data\n")
        os.symlink(outside_file, os.path.join(nested, "linked.cfg"))
        trainer = ModelTrainer(
            training_image=DEFAULT_IMAGE,
            role=DEFAULT_ROLE,
            compute=DEFAULT_COMPUTE_CONFIG,
            stopping_condition=DEFAULT_STOPPING_CONDITION,
            output_data_config=DEFAULT_OUTPUT_DATA_CONFIG,
            source_code=SourceCode(source_dir=source_dir, entry_script="train.py"),
            sagemaker_session=modules_session,
        )
        with pytest.raises(ValueError, match="resolves outside"):
            trainer._create_training_job_args(input_data_config=[])
    mock_upload_data.assert_not_called()


@patch("sagemaker.train.model_trainer.Session.upload_data")
@patch("sagemaker.train.model_trainer.Session.default_bucket")
def test_data_channel_out_of_root_symlink_is_not_rejected(
    mock_default_bucket, mock_upload_data, model_trainer
):
    """The validation is scoped to source_dir; user data channels keep their symlinks.

    Shared-storage links (e.g. ``data/train.csv -> /mnt/datasets/train.csv``) and local
    Hugging Face snapshot layouts must still upload, matching #6545's handling.
    """
    mock_default_bucket.return_value = DEFAULT_BUCKET
    mock_upload_data.return_value = f"s3://{DEFAULT_BUCKET}/data"
    with tempfile.TemporaryDirectory() as outside_dir, tempfile.TemporaryDirectory() as data_dir:
        shared = os.path.join(outside_dir, "train.csv")
        with open(shared, "w") as f:
            f.write("a,b\n1,2\n")
        os.symlink(shared, os.path.join(data_dir, "train.csv"))
        channel = model_trainer.create_input_data_channel("train", data_dir)
    assert channel.channel_name == "train"
    mock_upload_data.assert_called_once()
