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
"""Shared stubs: a session, the config blocks, and the AWS-backed checks mocked."""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from sagemaker.train.hyperparameter_optimization import (
    HyperparameterOptimizationBudgetConfig,
    HyperparameterOptimizationEvalConfig,
    HyperparameterOptimizationSFTConfig,
    HyperparameterOptimizer,
)

REGION = "us-west-2"
ACCOUNT = "123456789012"
ROLE = f"arn:aws:iam::{ACCOUNT}:role/SageMakerExecutionRole"
MLFLOW_ARN = f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:mlflow-app/app-abc"
BUCKET = f"sagemaker-{REGION}-{ACCOUNT}"
CRITERIA = f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:hub-content/my-hub/JsonDoc/criteria/1.0.0"


def fake_session(endpoint_url=f"https://api.sagemaker.{REGION}.amazonaws.com"):
    """A session in REGION and ACCOUNT. No SageMaker config: telemetry reads it."""
    session = MagicMock(sagemaker_config=None, local_mode=False, endpoint_arn=None)
    session.boto_region_name = REGION
    session.account_id.return_value = ACCOUNT
    session.get_caller_identity_arn.return_value = ROLE
    session.default_bucket.return_value = BUCKET
    session.sagemaker_client.meta.endpoint_url = endpoint_url
    session.sagemaker_client.meta.region_name = REGION
    return session


def sft(**overrides):
    fields = dict(
        model="huggingface-llm-qwen2-5-7b-instruct",
        training_dataset="s3://my-sagemaker-bucket/datasets/train.jsonl",
        s3_output_path="s3://my-sagemaker-bucket/hpo-finetune/",
    )
    fields.update(overrides)
    return HyperparameterOptimizationSFTConfig(**fields)


def evaluation(**overrides):
    fields = dict(
        evaluation_criteria=CRITERIA,
        dataset="s3://my-sagemaker-bucket/datasets/eval.jsonl",
        s3_output_path="s3://my-sagemaker-bucket/hpo-eval/",
        objective_metric="accuracy",
        maximize=True,
    )
    fields.update(overrides)
    return HyperparameterOptimizationEvalConfig(**fields)


def optimizer(session=None, **overrides):
    """An optimizer with an evaluation, so the fine-tune accepts the EULA."""
    fields = dict(
        project_name="custsupport",
        base_job_name="custsupport-sft",
        finetune=sft(accept_eula=True),
        evaluation=evaluation(),
        budget=HyperparameterOptimizationBudgetConfig(
            n_trials=2, max_concurrent_trials=1, max_retries_per_trial=0
        ),
        sagemaker_session=session or fake_session(),
    )
    fields.update(overrides)
    return HyperparameterOptimizer(**fields)


@contextmanager
def aws_checks(mlflow_arn=MLFLOW_ARN, trainer_error=None):
    """Mock the MLflow lookup and the trainer build that validate() runs."""
    with (
        patch(
            "sagemaker.train.common_utils.finetune_utils._resolve_mlflow_resource_arn",
            return_value=mlflow_arn,
        ) as resolve,
        patch(
            "sagemaker.train.hyperparameter_optimization._trial_runner.TrialRunner._build_trainer",
            side_effect=trainer_error,
        ) as build,
    ):
        yield resolve, build
