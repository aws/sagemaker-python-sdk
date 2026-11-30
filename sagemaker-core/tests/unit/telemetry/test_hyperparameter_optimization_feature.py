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
"""HYPERPARAMETER_OPTIMIZATION feature code, resource ARN and redacted failures."""

from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.resource_creation import get_resource_arn
from sagemaker.core.telemetry.telemetry_logging import FEATURE_TO_CODE, _failure_reason


def test_hyperparameter_optimization_feature_code():
    assert Feature.HYPERPARAMETER_OPTIMIZATION.value == 25
    assert FEATURE_TO_CODE[str(Feature.HYPERPARAMETER_OPTIMIZATION)] == 25


def test_hyperparameter_optimization_run_resource_arn():
    # Matched by class name, so a stand-in class of the same name is enough.
    HyperparameterOptimizationRun = type("HyperparameterOptimizationRun", (), {})
    run = HyperparameterOptimizationRun()
    run.job_arn = "arn:aws:sagemaker:us-west-2:111122223333:processing-job/hpo-sweep-x"
    assert get_resource_arn(run) == run.job_arn


def test_hyperparameter_optimization_run_without_arn():
    HyperparameterOptimizationRun = type("HyperparameterOptimizationRun", (), {})
    run = HyperparameterOptimizationRun()
    run.job_arn = None
    assert get_resource_arn(run) is None


def test_hyperparameter_optimization_failures_send_the_class_name():
    exc = RuntimeError("a sweep already writes s3://my-bucket/project/tuning/hpo/")
    assert _failure_reason(Feature.HYPERPARAMETER_OPTIMIZATION, exc) == "RuntimeError"


def test_hyperparameter_optimization_failures_send_a_rule_id_when_set():
    exc = ValueError("account 123456789012")
    exc.telemetry_rule = "config.invalid"
    assert _failure_reason(Feature.HYPERPARAMETER_OPTIMIZATION, exc) == "config.invalid"
