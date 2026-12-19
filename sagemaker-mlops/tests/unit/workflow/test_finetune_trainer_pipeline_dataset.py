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
"""A serverless fine-tune `TrainingStep` reading its data from an upstream step.

The upstream step is a real `DataPreparer.generate()` captured into a `JobStep`,
and the trainer's dataset is a property reference into it, so the definition is
built through the same path a user's pipeline takes. Lives in the mlops tests for
the reason `test_job_step_producer_seam.py` gives: mlops tests already depend on
train, and the consumer step lives here.
"""

from __future__ import absolute_import

import json
from contextlib import ExitStack
from unittest.mock import Mock, patch

import pytest

from sagemaker.ai_registry.data_preparer.configs import DatasetJobConfig
from sagemaker.ai_registry.data_preparer.constants import JobCategory
from sagemaker.ai_registry.data_preparer.defaults import DataPreparerDefaults
from sagemaker.ai_registry.data_preparer.preparer import DataPreparer
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.core.workflow.properties import Properties
from sagemaker.mlops.workflow.pipeline import Pipeline, PipelineGraph
from sagemaker.mlops.workflow.steps import JobStep, TrainingStep
from sagemaker.core.training.configs import DatasetSource
from sagemaker.train.sft_trainer import SFTTrainer

ROLE = "arn:aws:iam::123456789012:role/test-role"
SDG_DOCUMENT = {
    "GenerationConfig": {"SpecS3Uri": "s3://bucket/spec.json", "NumSamples": 10},
    "OutputDataConfig": {"S3OutputPath": "s3://bucket/sdg-output/"},
}
TRAINER = "sagemaker.train.sft_trainer"


@pytest.fixture
def pipeline_session():
    session = PipelineSession(boto_session=Mock(region_name="us-west-2"))
    session.sagemaker_client = Mock()
    session.sagemaker_config = {}
    return session


@pytest.fixture
def definition_session():
    session = Mock()
    session.boto_session.client.return_value = Mock()
    session.boto_region_name = "us-west-2"
    session.sagemaker_client = Mock()
    session.local_mode = False
    session.sagemaker_config = {}
    return session


def _sdg_config():
    """A `DatasetJobConfig` in the state `_resolve_and_validate` leaves it in."""
    config = DatasetJobConfig(job_category=JobCategory.SYNTHETIC_DATA_GENERATION)
    config._validated_payload = dict(SDG_DOCUMENT)
    config._serialized_document = json.dumps(SDG_DOCUMENT)
    config._resolved_schema_version = "1.0"
    return config


def _definition_time_patches(stack, pipeline_session):
    """Pin every AWS lookup both producers make while the definition is built."""
    stack.enter_context(
        patch.object(DataPreparerDefaults, "get_sagemaker_session", side_effect=lambda s: s)
    )
    stack.enter_context(
        patch.object(DataPreparerDefaults, "get_customer_details", return_value={"AccountId": "1"})
    )
    stack.enter_context(
        patch.object(DataPreparerDefaults, "resolve_job_name", return_value="sdg-job")
    )
    stack.enter_context(patch.object(DatasetJobConfig, "_resolve_and_validate"))

    options = Mock()
    options.to_dict.return_value = {"learning_rate": "0.001"}
    for name, value in {
        "_resolve_model_and_name": ("test-model", "test-model"),
        "_get_fine_tuning_options_and_model_arn": (options, "model-arn", False),
        "_validate_and_resolve_model_package_group": "test-group",
        "TrainDefaults.get_role": ROLE,
        "TrainDefaults.get_sagemaker_session": pipeline_session,
        "_create_output_config": {"S3OutputPath": "s3://bucket/train-output"},
        "_create_serverless_config": {"BaseModelArn": "model-arn"},
        "_create_mlflow_config": None,
        "_create_model_package_config": None,
        "_get_jumpstart_tags": [],
        "_validate_hyperparameter_values": None,
    }.items():
        stack.enter_context(patch(f"{TRAINER}.{name}", return_value=value))


def _train_channels(pipeline_session, definition_session, dataset_for, parameters=()):
    channels, _ = _build(pipeline_session, definition_session, dataset_for, parameters)
    return channels


def _build(pipeline_session, definition_session, dataset_for, parameters=()):
    """Return the train step's channels and the pipeline's step adjacency list."""
    with ExitStack() as stack:
        _definition_time_patches(stack, pipeline_session)
        with pytest.warns(UserWarning, match="No Wait"):
            prepare = JobStep(
                name="prepare",
                step_args=DataPreparer(sagemaker_session=pipeline_session, role=ROLE).generate(
                    _sdg_config()
                ),
            )
        trainer = SFTTrainer(
            model="test-model",
            training_dataset=dataset_for(prepare),
            model_package_group="test-group",
            sagemaker_session=pipeline_session,
        )
        with pytest.warns(UserWarning, match="No Wait"):
            train = TrainingStep(name="train", step_args=trainer.train())
        pipeline = Pipeline(
            name="FinetuneFromStep",
            parameters=list(parameters),
            steps=[prepare, train],
            sagemaker_session=definition_session,
        )
        definition = json.loads(pipeline.definition())
        adjacency = PipelineGraph.from_pipeline(pipeline).adjacency_list
    steps = {step["Name"]: step for step in definition["Steps"]}
    return steps["train"]["Arguments"]["InputDataConfig"], adjacency


def test_step_property_dataset_reaches_the_train_channel(pipeline_session, definition_session):
    channels = _train_channels(
        pipeline_session,
        definition_session,
        lambda prepare: Properties(
            step_name=prepare.name,
            path="JobConfigDocument.OutputDataConfig.S3OutputPath",
            step=prepare,
        ),
    )

    assert channels == [
        {
            "ChannelName": "train",
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": {
                        "Get": "Steps.prepare.JobConfigDocument.OutputDataConfig.S3OutputPath"
                    },
                    "S3DataDistributionType": "FullyReplicated",
                }
            },
        }
    ]


def test_parameter_dataset_reaches_the_train_channel(pipeline_session, definition_session):
    train_data = ParameterString(name="TrainData", default_value="s3://bucket/train/")

    channels = _train_channels(
        pipeline_session, definition_session, lambda _: train_data, parameters=[train_data]
    )

    assert channels[0]["DataSource"]["S3DataSource"]["S3Uri"] == {"Get": "Parameters.TrainData"}


def test_generated_dataset_arn_reaches_a_dataset_channel(pipeline_session, definition_session):
    # The natural reference into the upstream job's document, wrapped so the
    # trainer builds a DatasetSource channel instead of an S3 one.
    channels, adjacency = _build(
        pipeline_session,
        definition_session,
        lambda prepare: DatasetSource(dataset_arn=prepare.properties.JobConfigDocument.DatasetArn),
    )

    assert channels == [
        {
            "ChannelName": "train",
            "DataSource": {
                "DatasetSource": {
                    "DatasetArn": {"Get": "Steps.prepare.JobConfigDocument.DatasetArn"}
                }
            },
        }
    ]
    # The reference alone orders the steps: no explicit depends_on was given.
    assert adjacency["prepare"] == ["train"]
    assert adjacency["train"] == []


def test_parameter_dataset_arn_reaches_a_dataset_channel(pipeline_session, definition_session):
    dataset_arn = ParameterString(name="TrainDatasetArn")

    channels = _train_channels(
        pipeline_session,
        definition_session,
        lambda _: DatasetSource(dataset_arn=dataset_arn),
        parameters=[dataset_arn],
    )

    assert channels[0]["DataSource"] == {
        "DatasetSource": {"DatasetArn": {"Get": "Parameters.TrainDatasetArn"}}
    }
