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
"""Serverless fine-tune trainers accept a ``PipelineVariable`` as a dataset.

Under a ``PipelineSession`` the training data can be a pipeline parameter or an
upstream step's property, whose value only exists at execution time. The data
channel builders run before the request is captured, so they must carry the
variable through to the captured ``InputDataConfig`` instead of validating it.
The channel builders are deliberately NOT mocked here.
"""

from __future__ import absolute_import

from unittest.mock import Mock, patch

import pytest

from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.core.workflow.properties import Properties
from sagemaker.train.common import TrainingType
from sagemaker.train.dpo_trainer import DPOTrainer
from sagemaker.train.rlaif_trainer import RLAIFTrainer
from sagemaker.train.rlvr_trainer import RLVRTrainer
from sagemaker.train.sft_trainer import SFTTrainer

TRAINERS = [
    pytest.param(SFTTrainer, "sagemaker.train.sft_trainer", id="sft"),
    pytest.param(DPOTrainer, "sagemaker.train.dpo_trainer", id="dpo"),
    pytest.param(RLVRTrainer, "sagemaker.train.rlvr_trainer", id="rlvr"),
    pytest.param(RLAIFTrainer, "sagemaker.train.rlaif_trainer", id="rlaif"),
]

# Everything train() resolves against AWS before the capture, except the data
# channel builders under test.
_AWS_EDGES = {
    "_resolve_model_and_name": ("test-model", "test-model"),
    "_get_fine_tuning_options_and_model_arn": None,
    "_validate_and_resolve_model_package_group": "test-group",
    "TrainDefaults.get_role": "arn:aws:iam::123456789012:role/Role",
    "_get_unique_name": "test-job-name",
    "_create_output_config": {"s3_output_path": "s3://bucket/out"},
    "_create_serverless_config": {"job_type": "fine-tuning"},
    "_create_mlflow_config": None,
    "_create_model_package_config": None,
    "_get_jumpstart_tags": [],
    "_validate_hyperparameter_values": None,
}


def _step_property():
    return Properties(step_name="prepare", path="JobConfigDocument.OutputDataConfig.S3OutputPath")


def _capture(trainer_cls, module, extra_patches=(), **trainer_kwargs):
    """Run train() under a PipelineSession and return the intercepted request."""
    session = Mock(spec=PipelineSession)
    session.boto_session = Mock()
    session.boto_session.region_name = "us-west-2"
    session._intercept_create_request = Mock(return_value=None)

    options = Mock()
    options.to_dict.return_value = {"learning_rate": "0.001"}
    returns = dict(_AWS_EDGES)
    returns["_get_fine_tuning_options_and_model_arn"] = (options, "model-arn", False)

    patches = [patch(f"{module}.{name}", return_value=value) for name, value in returns.items()]
    patches.append(patch(f"{module}.TrainDefaults.get_sagemaker_session", return_value=session))
    patches.extend(extra_patches)
    patches.append(patch("sagemaker.core.resources.TrainingJob.create"))
    started = [p.start() for p in patches]
    try:
        trainer = trainer_cls(
            model="test-model",
            training_type=TrainingType.LORA,
            model_package_group="test-group",
            sagemaker_session=session,
            **trainer_kwargs,
        )
        step_args = trainer.train(wait=False)
        step_args.func(*step_args.func_args, **step_args.func_kwargs)
    finally:
        for p in patches:
            p.stop()

    started[-1].assert_not_called()
    session._intercept_create_request.assert_called_once()
    request, _, func_name = session._intercept_create_request.call_args[0]
    assert func_name == "train"
    return trainer, request


def _channel(request, name):
    return next(c for c in request["InputDataConfig"] if c["ChannelName"] == name)


@pytest.mark.parametrize("trainer_cls,module", TRAINERS)
def test_step_property_training_dataset_reaches_the_train_channel(trainer_cls, module):
    dataset = _step_property()

    _, request = _capture(trainer_cls, module, training_dataset=dataset)

    source = _channel(request, "train")["DataSource"]
    assert "DatasetSource" not in source
    assert source["S3DataSource"]["S3Uri"] is dataset
    assert source["S3DataSource"]["S3Uri"].expr == {
        "Get": "Steps.prepare.JobConfigDocument.OutputDataConfig.S3OutputPath"
    }


@pytest.mark.parametrize("trainer_cls,module", TRAINERS)
def test_parameter_validation_dataset_reaches_the_validation_channel(trainer_cls, module):
    training = ParameterString(name="TrainData")
    validation = ParameterString(name="ValidationData")

    _, request = _capture(
        trainer_cls, module, training_dataset=training, validation_dataset=validation
    )

    assert _channel(request, "train")["DataSource"]["S3DataSource"]["S3Uri"] is training
    validation_uri = _channel(request, "validation")["DataSource"]["S3DataSource"]["S3Uri"]
    assert validation_uri.expr == {"Get": "Parameters.ValidationData"}


@pytest.mark.parametrize("trainer_cls,module", TRAINERS)
def test_pipeline_variable_dataset_is_not_scanned_for_multimodal(trainer_cls, module):
    with patch("sagemaker.train.common_utils.data_utils.load_file_content") as load:
        trainer, _ = _capture(trainer_cls, module, training_dataset=_step_property())

    load.assert_not_called()
    assert trainer.is_multimodal is False


@pytest.mark.parametrize("trainer_cls,module", TRAINERS)
def test_explicit_is_multimodal_is_kept_for_a_pipeline_variable(trainer_cls, module):
    trainer, _ = _capture(
        trainer_cls, module, training_dataset=_step_property(), is_multimodal=True
    )

    assert trainer.is_multimodal is True


def test_rlvr_skips_reward_verification_for_a_pipeline_variable_dataset():
    module = "sagemaker.train.rlvr_trainer"
    evaluator_arn = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/Hub/JsonDoc/reward/1.0.0"
    verify = patch.object(RLVRTrainer, "_verify_reward_function")
    extract = patch(f"{module}._extract_evaluator_arn", return_value=evaluator_arn)
    verify_mock = verify.start()
    try:
        _, request = _capture(
            RLVRTrainer,
            module,
            extra_patches=[extract],
            training_dataset=_step_property(),
            custom_reward_function=evaluator_arn,
        )
    finally:
        verify.stop()

    verify_mock.assert_not_called()
    assert "S3DataSource" in _channel(request, "train")["DataSource"]


# --- dataset ARN placeholders ------------------------------------------------


def _dataset_arn_property():
    return Properties(step_name="prepare", path="JobConfigDocument.DatasetArn")


@pytest.mark.parametrize("trainer_cls,module", TRAINERS)
def test_dataset_source_with_a_step_property_arn_reaches_a_dataset_channel(trainer_cls, module):
    from sagemaker.core.training.configs import DatasetSource

    arn = _dataset_arn_property()

    _, request = _capture(trainer_cls, module, training_dataset=DatasetSource(dataset_arn=arn))

    source = _channel(request, "train")["DataSource"]
    assert "S3DataSource" not in source
    assert source["DatasetSource"]["DatasetArn"] is arn


@pytest.mark.parametrize("trainer_cls,module", TRAINERS)
def test_dataset_source_with_a_parameter_arn_reaches_the_validation_channel(trainer_cls, module):
    from sagemaker.core.training.configs import DatasetSource

    validation = ParameterString(name="ValidationDatasetArn")

    _, request = _capture(
        trainer_cls,
        module,
        training_dataset=_step_property(),
        validation_dataset=DatasetSource(dataset_arn=validation),
    )

    assert "S3DataSource" in _channel(request, "train")["DataSource"]
    source = _channel(request, "validation")["DataSource"]
    assert "S3DataSource" not in source
    assert source["DatasetSource"]["DatasetArn"] is validation


@pytest.mark.parametrize("trainer_cls,module", TRAINERS)
def test_dataset_source_placeholder_is_not_scanned_for_multimodal(trainer_cls, module):
    from sagemaker.core.training.configs import DatasetSource

    dataset = DatasetSource(dataset_arn=_dataset_arn_property())
    with patch("sagemaker.train.common_utils.data_utils.load_file_content") as load:
        trainer, _ = _capture(trainer_cls, module, training_dataset=dataset)

    load.assert_not_called()
    assert trainer.is_multimodal is False


def test_rlvr_skips_reward_verification_for_a_dataset_source_placeholder():
    from sagemaker.core.training.configs import DatasetSource

    module = "sagemaker.train.rlvr_trainer"
    evaluator_arn = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/Hub/JsonDoc/reward/1.0.0"
    verify = patch.object(RLVRTrainer, "_verify_reward_function")
    extract = patch(f"{module}._extract_evaluator_arn", return_value=evaluator_arn)
    verify_mock = verify.start()
    try:
        _, request = _capture(
            RLVRTrainer,
            module,
            extra_patches=[extract],
            training_dataset=DatasetSource(dataset_arn=_dataset_arn_property()),
            custom_reward_function=evaluator_arn,
        )
    finally:
        verify.stop()

    verify_mock.assert_not_called()
    assert "DatasetSource" in _channel(request, "train")["DataSource"]
