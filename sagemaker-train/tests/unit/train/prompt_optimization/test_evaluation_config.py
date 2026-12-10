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
"""PromptOptimizationEvalConfig (S6)."""

import pytest

from sagemaker.train.prompt_optimization.evaluation_config import (
    PromptOptimizationEvalConfig as E,
)

CRITERIA = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/hub/JsonDoc/criteria/1.0.0"
BOARD = "arn:aws:sagemaker:us-west-2:123456789012:leaderboard/support"
MLFLOW = "arn:aws:sagemaker:us-west-2:123456789012:mlflow-app/app-1"
ROLE = "arn:aws:iam::123456789012:role/eval"
ROWS = [{"ticket": "t", "response": "billing"}]


def test_defaults_and_run_fields():
    cfg = E(ROWS, CRITERIA, leaderboard_arn=BOARD)
    assert cfg.compare_with_initial_prompt is True
    cfg.check_buildable()
    assert cfg.run_fields(role=ROLE) == {
        "evaluation_criteria": CRITERIA,
        "eval_role_arn": ROLE,
        "mlflow_resource_arn": None,
        "leaderboard_arn": BOARD,
        "eval_judge_model": None,
        "eval_keys": ["initial", "optimized"],
    }
    own = E(
        ROWS,
        CRITERIA,
        leaderboard_arn=BOARD,
        role=ROLE.replace("eval", "mine"),
        mlflow_resource_arn=MLFLOW,
        judge_model="us.anthropic.claude-sonnet-4-6",
    )
    fields = own.run_fields(role=ROLE)
    assert fields["eval_role_arn"].endswith("/mine")
    assert fields["mlflow_resource_arn"] == MLFLOW
    assert fields["eval_judge_model"] == "us.anthropic.claude-sonnet-4-6"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"dataset": None}, "dataset is required"),
        ({"criteria": "criteria"}, "JsonDoc ARN"),
        ({"compare_with_initial_prompt": "yes"}, "literal bool"),
        ({"leaderboard_arn": "board"}, "leaderboard_arn must be"),
        ({"role": "eval"}, "IAM role ARN"),
        ({"mlflow_resource_arn": "app"}, "mlflow_resource_arn must be"),
        ({"judge_model": " "}, "judge_model must not be empty"),
    ],
)
def test_validation(kwargs, match):
    args = dict({"dataset": ROWS, "criteria": CRITERIA}, **kwargs)
    with pytest.raises(ValueError, match=match):
        E(**args)


def test_compare_false_evaluates_the_optimized_prompt_only():
    cfg = E(ROWS, CRITERIA, compare_with_initial_prompt=False, leaderboard_arn=BOARD)
    cfg.check_buildable()
    assert cfg.run_fields()["eval_keys"] == ["optimized"]


def test_omitted_leaderboard_takes_the_resolved_project_board():
    cfg = E(ROWS, CRITERIA)
    assert cfg.leaderboard_omitted and repr(cfg.leaderboard_arn) == "<project Leaderboard>"
    assert cfg.run_fields(leaderboard_arn=BOARD)["leaderboard_arn"] == BOARD
    with pytest.raises(ValueError, match="not resolved"):
        cfg.run_fields()


def test_explicit_none_means_no_leaderboard():
    cfg = E(ROWS, CRITERIA, leaderboard_arn=None)
    assert not cfg.leaderboard_omitted
    assert cfg.run_fields(leaderboard_arn=BOARD)["leaderboard_arn"] is None
