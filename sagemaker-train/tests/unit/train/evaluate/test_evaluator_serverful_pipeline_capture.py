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
"""Serverful (``Compute``) evaluators capture one training job under a PipelineSession.

``evaluate`` and ``ModelTrainer.train`` are both wrapped by ``runnable_by_pipeline``.
The inner call's step arguments must reach the outer replay, or no
CreateTrainingJob request is captured.
"""

from __future__ import absolute_import

from unittest.mock import MagicMock, Mock, PropertyMock, patch

import pytest

from sagemaker.core.training.configs import Compute
from sagemaker.core.workflow.pipeline_context import PipelineSession, _StepArguments
from sagemaker.core.workflow.utilities import execute_job_functions
from sagemaker.train.evaluate.benchmark_evaluator import BenchMarkEvaluator, _Benchmark
from sagemaker.train.evaluate.custom_scorer_evaluator import CustomScorerEvaluator
from sagemaker.train.model_trainer import ModelTrainer

REGION = "us-west-2"
ROLE = "arn:aws:iam::123456789012:role/test-role"
MODEL = "llama3-2-1b-instruct"
IMAGE = "123456789012.dkr.ecr.us-west-2.amazonaws.com/eval:latest"
DATASET = "s3://test-bucket/dataset.jsonl"
S3_OUTPUT = "s3://test-bucket/outputs/"
EVALUATOR_ARN = (
    "arn:aws:sagemaker:us-west-2:123456789012:hub-content/AIRegistry/Evaluator/my-evaluator/1"
)
BASE_MODEL_ARN = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/llama3/1.0.0"
RECIPE_METADATA = {
    "DisplayName": "General text benchmark custom scorer",
    "SmtjRecipeTemplateS3Uri": "s3://recipes/eval.yaml",
    "SmtjImageUri": IMAGE,
}


def _pipeline_session():
    session = PipelineSession.__new__(PipelineSession)
    session._context = None
    session.boto_session = MagicMock()
    session.boto_session.region_name = REGION
    session.sagemaker_config = {}
    session.default_bucket = lambda: "bucket"
    session.default_bucket_prefix = None
    return session


def _base_model_only():
    info = Mock()
    info.base_model_name = MODEL
    info.base_model_arn = BASE_MODEL_ARN
    info.source_model_package_arn = None
    info.s3_model_path = None
    info.model_type = None
    return info


@pytest.fixture(autouse=True)
def _stub_aws_seams(tmp_path):
    """Stub the Hub, S3, IAM and MLflow lookups; ModelTrainer itself is real."""
    recipe_path = str(tmp_path / "recipe.yaml")

    def _model_trainer(training_recipe, **kwargs):
        # The recipe parse is not under test; build the trainer it would return.
        return ModelTrainer(**kwargs)

    hyperparameters = Mock()
    hyperparameters.to_dict.return_value = {}
    with (
        patch(
            "sagemaker.train.common_utils.model_resolution._resolve_base_model",
            return_value=_base_model_only(),
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator._resolve_mlflow_resource_arn",
            return_value=None,
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator.resolve_and_validate_role", return_value=ROLE
        ),
        patch("sagemaker.train.defaults.resolve_and_validate_role", return_value=ROLE),
        patch(
            "sagemaker.train.evaluate.base_evaluator.verify_evaluation_caller_permissions",
            return_value=None,
        ),
        patch.object(
            CustomScorerEvaluator,
            "hyperparameters",
            new_callable=PropertyMock,
            return_value=hyperparameters,
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator.BaseEvaluator._get_smtj_eval_recipes",
            return_value=[RECIPE_METADATA],
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator.BaseEvaluator._download_and_load_recipe",
            side_effect=lambda uri, session: ({"run": {"name": "eval"}}, recipe_path),
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator.BaseEvaluator._download_eval_override_spec",
            return_value={},
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator.BaseEvaluator._resolve_eval_model_input",
            return_value=(None, None),
        ),
        patch("sagemaker.train.model_trainer.ModelTrainer.from_recipe", side_effect=_model_trainer),
    ):
        yield


def _capture(evaluator, session):
    step_args = evaluator.evaluate()
    assert isinstance(step_args, _StepArguments)
    execute_job_functions(step_args)
    return session.context.args


def test_benchmark_evaluator_captures_one_training_job():
    session = _pipeline_session()
    evaluator = BenchMarkEvaluator(
        benchmark=_Benchmark.MMLU,
        model=MODEL,
        s3_output_path=S3_OUTPUT,
        sagemaker_session=session,
        role=ROLE,
        compute=Compute(instance_type="ml.g5.12xlarge", instance_count=1),
    )

    request = _capture(evaluator, session)

    assert request["AlgorithmSpecification"]["TrainingImage"] == IMAGE
    assert request["ResourceConfig"]["InstanceType"] == "ml.g5.12xlarge"
    assert request["OutputDataConfig"]["S3OutputPath"] == S3_OUTPUT


def test_custom_scorer_evaluator_captures_one_training_job():
    session = _pipeline_session()
    evaluator = CustomScorerEvaluator(
        evaluator=EVALUATOR_ARN,
        dataset=DATASET,
        model=MODEL,
        s3_output_path=S3_OUTPUT,
        sagemaker_session=session,
        role=ROLE,
        compute=Compute(instance_type="ml.g5.12xlarge", instance_count=1),
    )

    request = _capture(evaluator, session)

    assert request["AlgorithmSpecification"]["TrainingImage"] == IMAGE
    assert request["ResourceConfig"]["InstanceType"] == "ml.g5.12xlarge"
    channels = {c["ChannelName"]: c for c in request["InputDataConfig"]}
    assert channels["train"]["DataSource"]["S3DataSource"]["S3Uri"] == DATASET
