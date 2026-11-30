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
"""Pipeline-backend evaluators capture their evaluation job under a PipelineSession."""

from __future__ import absolute_import

import pytest
from unittest.mock import Mock, PropertyMock, patch

from sagemaker.core.workflow.pipeline_context import PipelineSession, retrieve_caller_name
from sagemaker.train.evaluate.base_evaluator import _SOURCE_MODEL_PACKAGE_SENTINEL
from sagemaker.train.evaluate.custom_scorer_evaluator import CustomScorerEvaluator
from sagemaker.train.evaluate.llm_as_judge_evaluator import LLMAsJudgeEvaluator

REGION = "us-west-2"
ROLE = "arn:aws:iam::123456789012:role/test-role"
MODEL = "llama3-2-1b-instruct"
DATASET = "s3://test-bucket/dataset.jsonl"
S3_OUTPUT = "s3://test-bucket/outputs/"
MLFLOW_ARN = "arn:aws:sagemaker:us-west-2:123456789012:mlflow-tracking-server/test-server"
GROUP_ARN = "arn:aws:sagemaker:us-west-2:123456789012:model-package-group/test-group"
BASE_MODEL_ARN = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/llama3-2-1b-instruct/1.0.0"
EVALUATOR_ARN = (
    "arn:aws:sagemaker:us-west-2:123456789012:hub-content/AIRegistry/Evaluator/my-evaluator/1"
)
JUDGE = "anthropic.claude-3-5-sonnet-20240620-v1:0"
PROJECT_TAG = {"Key": "sagemaker:project-id", "Value": "p-abc123"}


def _pipeline_session():
    session = Mock(spec=PipelineSession)
    session.boto_region_name = REGION
    session.boto_session = Mock()
    session.boto_session.region_name = REGION
    session.get_caller_identity_arn.return_value = ROLE
    session._intercept_create_request = Mock(return_value=None)
    return session


def _base_model_only():
    info = Mock()
    info.base_model_name = MODEL
    info.base_model_arn = BASE_MODEL_ARN
    info.source_model_package_arn = None
    # Base-model evaluation: no checkpoint path, so platform-compatibility checks pass.
    info.s3_model_path = None
    info.model_type = None
    return info


@pytest.fixture(autouse=True)
def _no_hub_or_mlflow_lookups():
    """evaluate() reads hub override params and resolves MLflow via AWS; neither is under test."""
    hyperparameters = Mock()
    hyperparameters.to_dict.return_value = {"max_new_tokens": "512"}
    with (
        patch.object(
            CustomScorerEvaluator,
            "hyperparameters",
            new_callable=PropertyMock,
            return_value=hyperparameters,
        ),
        patch.object(
            LLMAsJudgeEvaluator,
            "hyperparameters",
            new_callable=PropertyMock,
            return_value=hyperparameters,
            create=True,
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator._resolve_mlflow_resource_arn",
            return_value=None,
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator.resolve_and_validate_role", return_value=ROLE
        ),
        patch(
            "sagemaker.train.evaluate.base_evaluator.verify_evaluation_caller_permissions",
            return_value=None,
        ),
    ):
        # Role resolution/validation and caller-permission checks call STS/IAM.
        yield


def _step_property(expr):
    prop = Mock()
    prop.expr = expr
    return prop


@patch("sagemaker.train.common_utils.model_resolution._resolve_base_model")
@patch("sagemaker.core.resources.Artifact")
def test_custom_scorer_captures_one_evaluation_training_job(mock_artifact, mock_resolve):
    mock_resolve.return_value = _base_model_only()
    session = _pipeline_session()

    evaluator = CustomScorerEvaluator(
        evaluator=EVALUATOR_ARN,
        dataset=DATASET,
        model=MODEL,
        s3_output_path=S3_OUTPUT,
        mlflow_resource_arn=MLFLOW_ARN,
        model_package_group=GROUP_ARN,
        sagemaker_session=session,
        tags=[PROJECT_TAG],
    )
    step_args = evaluator.evaluate()

    assert step_args.caller_name == "train"
    step_args.func(*step_args.func_args, **step_args.func_kwargs)

    (request, _create, func_name), _ = session._intercept_create_request.call_args
    assert func_name == "train"
    assert request["ServerlessJobConfig"]["JobType"] == "Evaluation"
    assert request["ServerlessJobConfig"]["EvaluationType"] == "CustomScorerEvaluation"
    assert request["ServerlessJobConfig"]["BaseModelArn"] == BASE_MODEL_ARN
    assert request["OutputDataConfig"]["S3OutputPath"] == S3_OUTPUT
    assert (
        "MlflowConfig" not in request
    )  # pipeline-level in the template; the enclosing pipeline supplies it
    assert request["HyperParameters"]["max_new_tokens"] == "512"
    assert {"Key": "sagemaker:project-id", "Value": "p-abc123"} in request["Tags"]
    mock_artifact.create.assert_not_called()


@patch("sagemaker.train.common_utils.model_resolution._resolve_base_model")
@patch("sagemaker.core.resources.Artifact")
def test_upstream_model_package_lands_as_a_step_property(mock_artifact, mock_resolve):
    mock_resolve.return_value = _base_model_only()
    session = _pipeline_session()
    expr = {"Get": "Steps.finetune.OutputModelPackageArn"}

    evaluator = CustomScorerEvaluator(
        evaluator=EVALUATOR_ARN,
        dataset=DATASET,
        model=MODEL,
        s3_output_path=S3_OUTPUT,
        model_package_group=GROUP_ARN,
        source_model_package_arn=_step_property(expr),
        sagemaker_session=session,
    )
    step_args = evaluator.evaluate()
    step_args.func(*step_args.func_args, **step_args.func_kwargs)

    (request, _create, _name), _ = session._intercept_create_request.call_args
    assert request["ModelPackageConfig"]["SourceModelPackageArn"] == expr
    assert request["ModelPackageConfig"]["ModelPackageGroupArn"] == GROUP_ARN
    assert _SOURCE_MODEL_PACKAGE_SENTINEL not in str(request)


@patch("sagemaker.train.common_utils.model_resolution._resolve_base_model")
@patch("sagemaker.core.resources.Artifact")
def test_two_job_evaluation_refuses_to_compose(mock_artifact, mock_resolve):
    mock_resolve.return_value = _base_model_only()
    session = _pipeline_session()

    evaluator = LLMAsJudgeEvaluator(
        evaluator_model=JUDGE,
        dataset=DATASET,
        model=MODEL,
        builtin_metrics=["Correctness"],
        s3_output_path=S3_OUTPUT,
        model_package_group=GROUP_ARN,
        sagemaker_session=session,
    )
    step_args = evaluator.evaluate()

    with pytest.raises(ValueError, match="runs 2 training jobs"):
        step_args.func(*step_args.func_args, **step_args.func_kwargs)
    session._intercept_create_request.assert_not_called()


@patch("sagemaker.train.common_utils.model_resolution._resolve_base_model")
@patch("sagemaker.core.resources.Artifact")
def test_outside_a_pipeline_session_evaluate_still_starts_an_execution(mock_artifact, mock_resolve):
    mock_resolve.return_value = _base_model_only()
    session = Mock()
    session.boto_region_name = REGION
    session.boto_session = Mock()
    session.get_caller_identity_arn.return_value = ROLE
    session.sagemaker_config = {"SchemaVersion": "1.0"}

    evaluator = CustomScorerEvaluator(
        evaluator=EVALUATOR_ARN,
        dataset=DATASET,
        model=MODEL,
        s3_output_path=S3_OUTPUT,
        model_package_group=GROUP_ARN,
        sagemaker_session=session,
    )
    with (
        patch.object(CustomScorerEvaluator, "_start_execution", return_value="started") as start,
        patch.object(
            CustomScorerEvaluator,
            "_get_or_create_artifact_arn",
            return_value="arn:aws:sagemaker:us-west-2:123456789012:artifact/a",
        ),
        patch.object(CustomScorerEvaluator, "_capture_evaluation_step") as capture,
    ):
        assert evaluator.evaluate() == "started"
    start.assert_called_once()
    capture.assert_not_called()


@patch("sagemaker.train.common_utils.model_resolution._resolve_base_model")
def test_evaluator_maps_to_the_training_step_caller(mock_resolve):
    mock_resolve.return_value = _base_model_only()
    evaluator = CustomScorerEvaluator(
        evaluator=EVALUATOR_ARN,
        dataset=DATASET,
        model=MODEL,
        s3_output_path=S3_OUTPUT,
        model_package_group=GROUP_ARN,
        sagemaker_session=_pipeline_session(),
    )
    assert retrieve_caller_name(evaluator) == "train"
