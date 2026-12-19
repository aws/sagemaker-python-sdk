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
"""A serverful SMTJ fine-tune chained into register and evaluate steps.

``SFTTrainer.train()`` under a ``PipelineSession`` on ``TrainingJobCompute`` yields a
``TrainingStep``; the model it writes is registered with ``ModelBuilder.register(base_model=)``
and a ``GenAIEvaluator`` runs after it as a ``JobStep``. The test builds the definition
the way a user's pipeline does and checks the three steps and their order. It lives in the
mlops tests for the reason ``test_finetune_trainer_pipeline_dataset.py`` gives: the consumer
steps live here and mlops tests already depend on train.
"""

from __future__ import absolute_import

import json
from contextlib import ExitStack
from unittest.mock import MagicMock, Mock, patch

import boto3
import pytest

from sagemaker.core.shapes.shapes import BaseModel
from sagemaker.core.training.configs import TrainingJobCompute
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.mlops.workflow.model_step import ModelStep
from sagemaker.mlops.workflow.pipeline import Pipeline, PipelineGraph
from sagemaker.mlops.workflow.steps import JobStep, TrainingStep
from sagemaker.serve.model_builder import ModelBuilder
from sagemaker.train.evaluate.genai_evaluator import GenAIEvaluator
from sagemaker.train.sft_trainer import SFTTrainer

ROLE = "arn:aws:iam::123456789012:role/test-role"
TRAINER = "sagemaker.train.sft_trainer"
BASE = "sagemaker.train.base_trainer"
FINETUNE = "sagemaker.train.common_utils.finetune_utils"
TELEMETRY = "sagemaker.core.telemetry.telemetry_logging"
RECIPE = (
    "run:\n  name: sft\n  model_type: verl\ntraining_config:\n  learning_rate: 0.0002\n"
    "trainer:\n  num_nodes: 1\n"
)


@pytest.fixture
def pipeline_session():
    session = PipelineSession(boto_session=Mock(region_name="us-west-2"))
    session.sagemaker_client = Mock()
    session.sagemaker_config = {}
    session._region_name = "us-west-2"

    def _download(bucket, key, path):
        with open(path, "w") as f:
            f.write(RECIPE)

    session.boto_session.client.return_value.download_file.side_effect = _download
    session.upload_data = Mock(return_value="s3://bucket/recipe")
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


def _patch_hub_and_defaults(stack, pipeline_session):
    """Pin every Hub and AWS lookup the serverful trainer makes while the step is built."""
    options = MagicMock()
    options.to_dict.return_value = {}
    options._specs = {}
    options._user_set = None
    for target, value in {
        f"{TRAINER}._resolve_model_and_name": ("test-model", "test-model"),
        f"{TRAINER}._get_fine_tuning_options_and_model_arn": (options, "model-arn", False),
        f"{TRAINER}._get_jumpstart_tags": [],
        "sagemaker.train.defaults.TrainDefaults.get_role": ROLE,
        f"{BASE}.TrainDefaults.get_sagemaker_session": pipeline_session,
        f"{BASE}.resolve_serverful_recipe": ({"Name": "verl-sft-test"}, "verl"),
        f"{BASE}.get_recipe_s3_uri": "s3://bucket/verl-sft-test.yaml",
        f"{BASE}.get_training_image": "123.dkr.ecr.us-west-2.amazonaws.com/verl:latest",
        f"{BASE}._get_smhp_instance_type_enum": None,
        f"{BASE}._get_smhp_replicas_enum": None,
        f"{BASE}.validate_data_path_exists": None,
        f"{BASE}._validate_hyperparameter_values": None,
        f"{FINETUNE}._get_smtj_override_spec": {},
    }.items():
        stack.enter_context(patch(target, return_value=value))


def _build_chain(pipeline_session, definition_session):
    """Train -> register -> evaluate; return (definition steps by name, adjacency)."""
    with ExitStack() as stack:
        _patch_hub_and_defaults(stack, pipeline_session)
        trainer = SFTTrainer(
            model="test-model",
            compute=TrainingJobCompute(instance_type="ml.g7.2xlarge", instance_count=1),
            training_dataset="s3://bucket/train/",
            sagemaker_session=pipeline_session,
        )
        trainer.hyperparameters = MagicMock(_specs={}, _user_set=None)
        trainer.hyperparameters.to_dict.return_value = {}

        with pytest.warns(UserWarning, match="No Wait"):
            train = TrainingStep(name="train", step_args=trainer.train())

        stack.enter_context(patch(f"{TELEMETRY}.resolve_value_from_config", return_value=False))
        stack.enter_context(patch(f"{TELEMETRY}._send_telemetry_request"))
        stack.enter_context(
            patch("sagemaker.serve.model_builder.resolve_and_validate_role", return_value=ROLE)
        )
        stack.enter_context(patch.object(PipelineSession, "default_bucket", return_value="b"))
        builder_session = PipelineSession(
            boto_session=boto3.Session(
                region_name="us-west-2",
                aws_access_key_id="testing",
                aws_secret_access_key="testing",
            )
        )
        builder = ModelBuilder(
            s3_model_data_url=train.properties.ModelArtifacts.S3ModelArtifacts,
            role_arn=ROLE,
            sagemaker_session=builder_session,
        )
        register = ModelStep(
            name="register",
            step_args=builder.register(
                model_package_group_name="proj-sft",
                base_model=BaseModel(hub_content_name="test-model", hub_content_version="1.0.0"),
            ),
        )

        evaluator = GenAIEvaluator(
            model="us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            evaluation_criteria=(
                "arn:aws:sagemaker:us-west-2:123456789012:hub-content/MyHub/JsonDoc/acc/1.0.0"
            ),
            dataset="s3://bucket/benchmarks/",
            s3_output_path="s3://bucket/eval-output/",
            accept_eula=True,
            job_name="serverful-eval",
            role=ROLE,
            region="us-west-2",
            sagemaker_session=pipeline_session,
        )
        with (
            patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()),
            pytest.warns(UserWarning, match="No Wait"),
        ):
            evaluate = JobStep(
                name="evaluate", step_args=evaluator.evaluate(), depends_on=[register]
            )

        pipeline = Pipeline(
            name="ServerfulFinetune",
            steps=[train, register, evaluate],
            sagemaker_session=definition_session,
        )
        with patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()):
            definition = json.loads(pipeline.definition())
        adjacency = PipelineGraph.from_pipeline(pipeline).adjacency_list
    return {step["Name"]: step for step in definition["Steps"]}, adjacency


def test_sdk7_train_register_evaluate_builds_three_steps_in_order(
    pipeline_session, definition_session
):
    """The chain builds without ``AttributeError`` and runs train, register, evaluate."""
    steps, adjacency = _build_chain(pipeline_session, definition_session)

    assert list(steps) == ["train", "register", "evaluate"]
    assert steps["train"]["Type"] == "Training"
    assert steps["evaluate"]["Type"] == "Job"
    assert adjacency["train"] == ["register"]
    assert adjacency["register"] == ["evaluate"]


def test_sdk7_the_training_step_carries_the_serverful_request(pipeline_session, definition_session):
    steps, _ = _build_chain(pipeline_session, definition_session)

    arguments = steps["train"]["Arguments"]
    assert arguments["ResourceConfig"]["InstanceType"] == "ml.g7.2xlarge"
    assert arguments["AlgorithmSpecification"]["TrainingImage"].endswith("verl:latest")
    assert "ServerlessJobConfig" not in arguments


def test_sdk7_register_links_the_training_job_and_keeps_the_base_model(
    pipeline_session, definition_session
):
    steps, _ = _build_chain(pipeline_session, definition_session)

    arguments = steps["register"]["Arguments"]
    container = arguments["InferenceSpecification"]["Containers"][0]
    assert arguments["ModelPackageGroupName"] == "proj-sft"
    assert arguments["ModelPackageRegistrationType"] == "Logged"
    assert container["BaseModel"]["HubContentName"] == "test-model"
    assert arguments["CustomerMetadataProperties"]["trainingJobArn"] == {
        "Get": "Steps.train.TrainingJobArn"
    }
