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
"""Unknown keys raise ValueError naming the key and the allowed ones (gap 4)."""

import pytest

from sagemaker.train.prompt_optimization import (
    Grader,
    PromptOptimizationCandidate as C,
    PromptOptimizationEvalConfig,
    PromptOptimizationTask,
    PromptOptimizer,
)

HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/m-id/1.0.0"
PACKAGE = "arn:aws:sagemaker:us-west-2:111111111111:model-package/grp/3"
CRITERIA = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/hub/JsonDoc/criteria/1.0.0"
ROWS = [{"ticket": "t", "response": "billing"}]


def _task():
    return PromptOptimizationTask(prompt="T: {{ticket}}", dataset=ROWS, grader=Grader(rubric="r"))


CASES = [
    (
        lambda: C.from_hub_model(HUB, accept_eulas=True),
        "PromptOptimizationCandidate.from_hub_model",
        "'accept_eulas'",
        "hub_model_arn, accept_eula, instance_type, model_execution_role, cleanup_after_run, "
        "hosting_config_name",
    ),
    (
        lambda: C.from_model_package(PACKAGE, accept_eula=True),
        "from_model_package",
        "'accept_eula'",
        "model_package_arn, instance_type, model_execution_role, cleanup_after_run",
    ),
    (
        lambda: C.from_bedrock_model("us.amazon.nova-lite-v1:0", region="us-east-1"),
        "from_bedrock_model",
        "'region'",
        "allowed keys: model_id",
    ),
    (
        lambda: C.from_endpoint("ep", component="ic"),
        "from_endpoint",
        "'component'",
        "endpoint, inference_component",
    ),
    (
        lambda: PromptOptimizationTask(prompt="T: {{ticket}}", dataset=ROWS, steering="x"),
        "PromptOptimizationTask",
        "'steering'",
        "prompt, dataset, reference_field, grader",
    ),
    (
        lambda: Grader(rubric="r", judge="m"),
        "Grader",
        "'judge'",
        "evaluator, lambda_arn, rubric, evaluators, weights, metric_label",
    ),
    (
        lambda: PromptOptimizationEvalConfig(ROWS, CRITERIA, compare=True),
        "PromptOptimizationEvalConfig",
        "'compare'",
        "dataset, criteria, compare_with_initial_prompt, leaderboard_arn, judge_model",
    ),
    (
        lambda: PromptOptimizer(
            candidate=C.from_bedrock_model("us.amazon.nova-lite-v1:0"),
            task=_task(),
            top_p=0.9,
            seed=1,
        ),
        "PromptOptimizer",
        "unknown keys 'seed', 'top_p'",
        "candidate, task, evaluation, max_tokens, temperature, project_id, tags, role, "
        "sagemaker_session",
    ),
]


@pytest.mark.parametrize("build, owner, key, allowed", CASES)
def test_unknown_key_is_a_value_error_naming_key_and_allowed_keys(build, owner, key, allowed):
    with pytest.raises(ValueError) as err:
        build()
    message = str(err.value)
    assert owner in message and key in message and allowed in message
    assert not isinstance(err.value, TypeError)


def test_private_keys_are_not_advertised():
    with pytest.raises(ValueError) as err:
        PromptOptimizer(
            candidate=C.from_bedrock_model("us.amazon.nova-lite-v1:0"), task=_task(), x=1
        )
    assert "_offline" not in str(err.value)
