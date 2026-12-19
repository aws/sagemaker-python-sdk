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
"""Each held-out eval job carries the leaderboard's technique and base-model tags."""

from __future__ import absolute_import

from types import SimpleNamespace

import pytest

from sagemaker.train.prompt_optimization.pipeline_graph import eval_prompt_key, eval_tags
from sagemaker.train.prompt_optimization.tags import (
    base_model_id,
    base_model_label,
    leaderboard_label_tags,
)

HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/huggingface-reasoning-qwen3-4b/1.45.0"
ENDPOINT = "arn:aws:sagemaker:us-west-2:111122223333:endpoint/my-ep"
PACKAGE = "arn:aws:sagemaker:us-west-2:111122223333:model-package/pkg/3"


def _ctx(model, tags=None, **extra):
    fields = dict(
        model=model,
        tags=tags or [],
        project_id="p-1",
        leaderboard_arn="arn:aws:sagemaker:us-west-2:111122223333:leaderboard/lb",
    )
    fields.update(extra)
    return SimpleNamespace(**fields)


def _as_map(tags):
    return {t["Key"]: t["Value"] for t in tags}


@pytest.mark.parametrize(
    "model, expected",
    [
        (HUB, "huggingface-reasoning-qwen3-4b"),
        ("us.amazon.nova-micro-v1:0", "us.amazon.nova-micro-v1:0"),
        (ENDPOINT, None),
        (PACKAGE, None),
        ("", None),
    ],
)
def test_base_model_id(model, expected):
    assert base_model_id(_ctx(model)) == expected


def test_pipeline_eval_jobs_carry_both_labels():
    tags = _as_map(eval_tags(_ctx(HUB), "arn:prompt"))
    assert tags["sagemaker:augmentation-technique"] == "PROMPT_OPTIMIZATION"
    assert tags["sagemaker:base-model-id"] == "huggingface-reasoning-qwen3-4b"
    assert tags["sagemaker:prompt-template-arn"] == "arn:prompt"


def test_an_endpoint_only_target_sends_the_technique_but_no_base_model():
    tags = _as_map(eval_tags(_ctx(ENDPOINT, endpoint_name="my-ep"), "arn:prompt"))
    assert tags["sagemaker:augmentation-technique"] == "PROMPT_OPTIMIZATION"
    assert "sagemaker:base-model-id" not in tags


def test_the_callers_own_value_is_the_base_and_is_sent_once():
    own = [{"Key": "sagemaker:base-model-id", "Value": "qwen3-4b-custom"}]
    tags = eval_tags(_ctx(ENDPOINT, tags=own), "arn:prompt")
    values = [t["Value"] for t in tags if t["Key"] == "sagemaker:base-model-id"]
    assert values == ["qwen3-4b-custom"]
    assert leaderboard_label_tags(_ctx(ENDPOINT, tags=own)) == [
        {"Key": "sagemaker:augmentation-technique", "Value": "PROMPT_OPTIMIZATION"},
        {"Key": "sagemaker:base-model-id", "Value": "qwen3-4b-custom"},
    ]


def test_a_callers_technique_still_wins():
    own = [{"Key": "sagemaker:augmentation-technique", "Value": "OTHER"}]
    tags = eval_tags(_ctx(HUB, tags=own), "arn:prompt", "initial")
    values = [t["Value"] for t in tags if t["Key"] == "sagemaker:augmentation-technique"]
    assert values == ["OTHER"]


@pytest.mark.parametrize("prompt", ["initial", "optimized"])
def test_each_eval_row_names_its_prompt_in_the_base_model(prompt):
    tags = _as_map(eval_tags(_ctx(HUB), "arn:prompt", prompt))
    assert tags["sagemaker:base-model-id"] == "huggingface-reasoning-qwen3-4b - %s prompt" % prompt


def test_the_two_rows_of_a_run_get_different_base_model_labels():
    initial = _as_map(eval_tags(_ctx(HUB), "arn:p1", "initial"))
    optimized = _as_map(eval_tags(_ctx(HUB), "arn:p2", "optimized"))
    assert initial["sagemaker:base-model-id"] != optimized["sagemaker:base-model-id"]


def test_a_callers_base_model_is_suffixed_and_sent_once():
    own = [{"Key": "sagemaker:base-model-id", "Value": "qwen3-4b-custom"}]
    tags = eval_tags(_ctx(ENDPOINT, tags=own), "arn:prompt", "optimized")
    values = [t["Value"] for t in tags if t["Key"] == "sagemaker:base-model-id"]
    assert values == ["qwen3-4b-custom - optimized prompt"]


def test_an_endpoint_only_target_still_sends_no_base_model():
    tags = _as_map(eval_tags(_ctx(ENDPOINT, endpoint_name="my-ep"), "arn:prompt", "initial"))
    assert "sagemaker:base-model-id" not in tags


def test_a_long_base_is_cut_to_the_tag_limit_and_keeps_the_suffix():
    label = base_model_label("m" * 300, "optimized")
    assert len(label) == 256
    assert label.endswith(" - optimized prompt")


@pytest.mark.parametrize(
    "step, expected",
    [("EvaluateInitial", "initial"), ("EvaluateOptimized", "optimized"), ("Finalize", None)],
)
def test_eval_prompt_key(step, expected):
    assert eval_prompt_key(step) == expected
