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
"""Tests for the explicit one-metric grader: GraderSpec -> APO grader fields.

Offline only: the lambda and judge kinds deploy nothing, so no AWS is touched.
"""

import pytest

from sagemaker.train.prompt_optimization.api import optimize_prompt
from sagemaker.train.prompt_optimization.grader_bridge import (
    GraderBridge,
    GraderSpec,
    check_judge_spec,
    is_apo_judge_model,
)

PROMPT = "Answer: {{query}}"
LAMBDA_ARN = "arn:aws:lambda:us-west-2:123456789012:function:demo-apo-grader"
RUBRIC = "Score 1 if the reasoning steps are correct and lead to the answer, else 0."


# --- judge model allowlist ------------------------------------------------------


@pytest.mark.parametrize(
    "model_id",
    [
        "anthropic.claude-sonnet-4-6",
        "us.anthropic.claude-sonnet-4-6",
        "eu.anthropic.claude-opus-4-6-v1",
        "apac.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "global.anthropic.claude-opus-5",
        "us-gov.anthropic.claude-sonnet-5-5",
        "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-opus-4-7",
        "arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-opus-4-8",
        "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123",
    ],
)
def test_apo_judge_allowlist_accepts(model_id):
    assert is_apo_judge_model(model_id)


@pytest.mark.parametrize(
    "model_id",
    [
        "us.amazon.nova-micro-v1:0",
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "anthropic.claude-sonnet-4-6-extra",
        "xx.yy.anthropic.claude-sonnet-4-6",
        "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-pro-v1:0",
        "",
    ],
)
def test_apo_judge_allowlist_rejects(model_id):
    assert not is_apo_judge_model(model_id)


# --- check_judge_spec -------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        None,
        GraderSpec(kind="default"),
        GraderSpec(kind="lambda", lambda_arn=LAMBDA_ARN, name="answer_correct"),
        GraderSpec(kind="judge", rubric=RUBRIC, name="reasoning_quality"),
        GraderSpec(
            kind="judge",
            rubric=RUBRIC,
            judge_model="us.anthropic.claude-sonnet-4-6",
            name="reasoning_quality",
        ),
    ],
)
def test_check_judge_spec_accepts(spec):
    check_judge_spec(spec)


def test_check_judge_spec_rejects_a_judge_apo_does_not_accept():
    spec = GraderSpec(kind="judge", rubric=RUBRIC, judge_model="us.amazon.nova-micro-v1:0")
    with pytest.raises(ValueError, match="nova-micro.*not a judge model APO accepts"):
        check_judge_spec(spec)


@pytest.mark.parametrize("rubric", [None, "", "   \n"])
def test_check_judge_spec_rejects_an_empty_rubric(rubric):
    with pytest.raises(ValueError, match="needs a rubric"):
        check_judge_spec(GraderSpec(kind="judge", rubric=rubric))


# --- optimize_prompt checks the explicit spec before start() ------------------------


def test_optimize_prompt_rejects_a_non_claude_judge_before_start():
    spec = GraderSpec(kind="judge", rubric=RUBRIC, judge_model="us.amazon.nova-micro-v1:0")
    with pytest.raises(ValueError, match="not a judge model APO accepts"):
        optimize_prompt("p", "m", prompt=PROMPT, offline=True, grader_spec=spec)


def test_optimize_prompt_keeps_a_valid_explicit_spec_as_given():
    spec = GraderSpec(kind="judge", rubric=RUBRIC, name="reasoning_quality")
    ctx = optimize_prompt("p", "m", prompt=PROMPT, offline=True, grader_spec=spec).context
    assert ctx.grader_spec is spec


@pytest.mark.parametrize(
    "kwarg",
    [
        {"grader_route": "auto"},
        {"judge_standins": {"m": "def score(q, a, r): return 1.0"}},
        {"code_metric_rubrics": {"m": "rule"}},
        {"grader_judge_model": "us.anthropic.claude-sonnet-4-6"},
        {"grader_role": "arn:aws:iam::123456789012:role/r"},
    ],
)
def test_optimize_prompt_has_no_multi_metric_grader_inputs(kwarg):
    with pytest.raises(TypeError):
        optimize_prompt("p", "m", prompt=PROMPT, offline=True, **kwarg)


def test_no_grader_spec_with_criteria_warns_that_apo_uses_its_default_judge(monkeypatch, caplog):
    from sagemaker.train.prompt_optimization import api

    monkeypatch.setattr(api, "_resolve_region_account", lambda region, *_: ("us-west-2", "1"))
    monkeypatch.setattr(api, "_build_real_backends", lambda **kw: {})
    with caplog.at_level("WARNING", logger=api.__name__):
        optimize_prompt(
            "p", "m", prompt=PROMPT, s3_base="s3://b/p", evaluation_criteria="arn:criteria"
        )
    assert "APO optimizes against its default judge" in caplog.text


def test_the_grader_spec_reaches_the_steps_unchanged():
    from sagemaker.train.prompt_optimization.job_mode import RunConfig

    spec = GraderSpec(kind="lambda", lambda_arn=LAMBDA_ARN, name="answer_correct")
    run = optimize_prompt("p", "m", prompt=PROMPT, offline=True, grader_spec=spec)
    config = RunConfig.from_json(RunConfig.from_ctx(run.context, "s3://b/m.json").to_json())
    assert config.grader_spec() == spec


# --- GraderBridge.build: the one metric reaches APO unchanged -----------------------


def test_lambda_spec_becomes_apo_lambda_fields_and_deploys_nothing():
    spec = GraderSpec(kind="lambda", lambda_arn=LAMBDA_ARN, name="answer_correct")
    config = GraderBridge().build(spec)
    assert config.fields == {
        "evaluationMetricLambdaArn": LAMBDA_ARN,
        "customEvaluationMetricLabel": "answer_correct",
    }
    assert config.lambda_owned is False


def test_judge_spec_becomes_custom_llmj_config():
    spec = GraderSpec(
        kind="judge", rubric=RUBRIC, judge_model="anthropic.claude-opus-4-6-v1", name="rq"
    )
    config = GraderBridge().build(spec)
    assert config.fields == {
        "customLLMJConfig": {
            "customLLMJPrompt": RUBRIC,
            "customLLMJModelId": "anthropic.claude-opus-4-6-v1",
        },
        "customEvaluationMetricLabel": "rq",
    }


def test_judge_spec_without_a_model_uses_the_default_claude_judge():
    config = GraderBridge().build(GraderSpec(kind="judge", rubric=RUBRIC))
    assert config.fields["customLLMJConfig"]["customLLMJModelId"] == (
        "us.anthropic.claude-sonnet-4-6"
    )


# --- per-hash grader deployed at submit -----------------------------------------


class _RecordingDeployer:
    owned = True

    def __init__(self):
        self.calls = []

    def deploy_wrapper(self, function_name, source, region=None, tags=None):
        self.calls.append(function_name)
        return "arn:aws:lambda:us-west-2:123456789012:function:%s" % function_name


_SCORER = "def score(pred, gold):\n    return 1.0 if pred == gold else 0.0\n"


def _hash_spec(**extra):
    from sagemaker.train.prompt_optimization import Grader

    class Code:
        type = "RewardFunction"
        name = "exact"
        source = _SCORER

    spec = Grader(evaluators=[Code()], weights=[1.0]).to_grader_spec(
        role="arn:aws:iam::123456789012:role/r"
    )
    for key, value in extra.items():
        setattr(spec, key, value)
    return spec


def test_a_hash_grader_deployed_at_submit_is_not_deployed_again_in_prepare():
    arn = "arn:aws:lambda:us-west-2:123456789012:function:apo-grader-abc"
    deployer = _RecordingDeployer()
    config = GraderBridge(deployer).build(_hash_spec(lambda_arn=arn))
    assert deployer.calls == []
    assert config.lambda_arn == arn
    assert config.lambda_owned is False
    assert config.fields["evaluationMetricLambdaArn"] == arn


def test_a_hash_grader_without_an_arn_is_still_deployed():
    deployer = _RecordingDeployer()
    spec = _hash_spec()
    config = GraderBridge(deployer).build(spec)
    assert deployer.calls == [spec.function_name]
    assert config.lambda_owned is False


def test_optimizer_deploys_the_hash_grader_at_submit(monkeypatch):
    from sagemaker.train.prompt_optimization import grader_bridge
    from sagemaker.train.prompt_optimization.optimizer import PromptOptimizer

    made = []

    class FakeDeployer(_RecordingDeployer):
        def __init__(self, role_arn, region=None):
            super().__init__()
            made.append((role_arn, region, self))

    monkeypatch.setattr(grader_bridge, "BedrockLambdaDeployer", FakeDeployer)
    spec = _hash_spec()
    optimizer = PromptOptimizer.__new__(PromptOptimizer)
    optimizer._offline = False
    optimizer.role = "arn:aws:iam::123456789012:role/r"
    optimizer._deploy_shared_grader(spec, "us-west-2")
    assert made and made[0][2].calls == [spec.function_name]
    assert spec.lambda_arn.endswith(":function:" + spec.function_name)


def test_offline_optimizer_deploys_nothing_at_submit():
    from sagemaker.train.prompt_optimization.optimizer import PromptOptimizer

    spec = _hash_spec()
    optimizer = PromptOptimizer.__new__(PromptOptimizer)
    optimizer._offline = True
    optimizer._deploy_shared_grader(spec, "us-west-2")
    assert spec.lambda_arn is None
