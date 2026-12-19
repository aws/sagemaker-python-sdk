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
"""The typed config blocks, the optimizer's own checks and JSON input. No AWS calls."""

import json

import pytest

from sagemaker.core.experimental import is_experimental
from sagemaker.train import hyperparameter_optimization as hpo_module
from sagemaker.train.hyperparameter_optimization import (
    ConfigError,
    ConfigInvalid,
    HyperparameterOptimizationBudgetConfig,
    HyperparameterOptimizationDPOConfig,
    HyperparameterOptimizationEvalConfig,
    HyperparameterOptimizationRLAIFBuiltinConfig,
    HyperparameterOptimizationRLAIFCustomPromptConfig,
    HyperparameterOptimizationRLVRConfig,
    HyperparameterOptimizationSFTConfig,
    HyperparameterOptimizer,
)
from sagemaker.train.hyperparameter_optimization.configs import _FinetuneConfigBase

from .helpers import ACCOUNT, CRITERIA, optimizer, sft

COMMON = dict(
    model="huggingface-llm-qwen2-5-7b-instruct",
    training_dataset="s3://my-sagemaker-bucket/datasets/train.jsonl",
    s3_output_path="s3://my-sagemaker-bucket/hpo-finetune/",
)
REWARD_ARN = f"arn:aws:sagemaker:us-west-2:{ACCOUNT}:hub-content/my-hub/Evaluator/reward/1"


def _eval(**overrides):
    fields = dict(
        evaluation_criteria=CRITERIA,
        dataset="s3://my-sagemaker-bucket/datasets/eval.jsonl",
        s3_output_path="s3://my-sagemaker-bucket/hpo-eval/",
        objective_metric="accuracy",
        maximize=True,
    )
    fields.update(overrides)
    return HyperparameterOptimizationEvalConfig(**fields)


def _rules(caught):
    return sorted(problem.rule for problem in caught.value.problems)


def _paths(caught):
    return sorted(problem.path for problem in caught.value.problems)


# The blocks


def test_every_public_class_is_experimental():
    for name in hpo_module.__all__:
        obj = getattr(hpo_module, name)
        if name.startswith("Hyperparameter"):
            assert is_experimental(obj), name


def test_a_block_refuses_unknown_fields_and_wrong_types_all_at_once():
    with pytest.raises(ConfigInvalid) as caught:
        HyperparameterOptimizationSFTConfig(**{**COMMON, "model": 7}, n_trials=3)
    assert _paths(caught) == [
        "HyperparameterOptimizationSFTConfig.model",
        "HyperparameterOptimizationSFTConfig.n_trials",
    ]


def test_config_invalid_is_a_value_error():
    with pytest.raises(ValueError):
        HyperparameterOptimizationBudgetConfig(n_trials="10")
    assert issubclass(ConfigInvalid, RuntimeError)


def test_the_shared_base_cannot_be_used_on_its_own():
    with pytest.raises(TypeError, match="HyperparameterOptimizationSFTConfig"):
        _FinetuneConfigBase(**COMMON)


@pytest.mark.parametrize(
    "block, extra",
    [
        (HyperparameterOptimizationSFTConfig(**COMMON), {}),
        (HyperparameterOptimizationDPOConfig(**COMMON), {}),
        (
            HyperparameterOptimizationRLVRConfig(**COMMON, custom_reward_function=REWARD_ARN),
            {"custom_reward_function": REWARD_ARN},
        ),
        (
            HyperparameterOptimizationRLAIFBuiltinConfig(
                **COMMON, reward_model_id="judge", reward_prompt="summarize"
            ),
            {"reward_model_id": "judge", "reward_prompt": "summarize"},
        ),
        (
            HyperparameterOptimizationRLAIFCustomPromptConfig(
                **COMMON, reward_model_id="judge", reward_prompt=REWARD_ARN
            ),
            {"reward_model_id": "judge", "reward_prompt": REWARD_ARN},
        ),
    ],
)
def test_each_technique_maps_to_the_job_config(block, extra):
    fields = block._job_fields()
    assert fields == {
        "technique": block.technique,
        "base_model": COMMON["model"],
        "training_dataset": COMMON["training_dataset"],
        "s3_output_path": COMMON["s3_output_path"],
        **extra,
    }
    # And each is accepted by the optimizer's own checks; the evaluation needs the EULA.
    optimizer(finetune=block.model_copy(update={"accept_eula": True}))


def test_reward_fields_belong_only_to_their_technique():
    with pytest.raises(ConfigInvalid) as caught:
        HyperparameterOptimizationSFTConfig(**COMMON, custom_reward_function=REWARD_ARN)
    assert _paths(caught) == ["HyperparameterOptimizationSFTConfig.custom_reward_function"]
    with pytest.raises(ConfigInvalid) as caught:
        HyperparameterOptimizationRLVRConfig(**COMMON)
    assert _paths(caught) == ["HyperparameterOptimizationRLVRConfig.custom_reward_function"]


def test_accept_eula_and_group_reach_the_job_only_when_set():
    assert "accept_eula" not in sft()._job_fields()
    fields = sft(accept_eula=True, model_package_group="my-group")._job_fields()
    assert fields["accept_eula"] is True
    assert fields["model_package_group_name"] == "my-group"


def test_the_eval_role_keeps_its_name_in_the_job_config():
    assert (
        _eval(role="arn:aws:iam::123456789012:role/Eval")
        ._job_fields()["role"]
        .endswith("role/Eval")
    )


def test_the_budget_has_no_attempt_cap_setting():
    assert HyperparameterOptimizationBudgetConfig()._job_fields() == {
        "n_trials": 15,
        "max_concurrent_trials": 3,
        "max_retries_per_trial": 2,
    }
    with pytest.raises(ConfigInvalid):
        HyperparameterOptimizationBudgetConfig(max_trials=40)


# The optimizer's own checks


def test_formats_and_ranges_are_checked_with_the_argument_names():
    with pytest.raises(ConfigInvalid) as caught:
        optimizer(
            project_name="a/b",
            role="not-a-role",
            finetune=sft(s3_output_path="not-s3", accept_eula=True),
            budget=HyperparameterOptimizationBudgetConfig(max_concurrent_trials=99),
        )
    assert _paths(caught) == [
        "budget.max_concurrent_trials",
        "finetune.s3_output_path",
        "project_name",
        "role",
    ]


def test_evaluation_needs_accept_eula():
    with pytest.raises(ConfigInvalid) as caught:
        optimizer(evaluation=_eval(), finetune=sft())
    assert _rules(caught) == ["eval_needs_accept_eula"]
    assert "evaluation" in str(caught.value) and "objective" not in str(caught.value)
    optimizer(evaluation=_eval(), finetune=sft(accept_eula=True))


def test_the_criteria_account_is_checked_only_when_the_account_is_known():
    other = CRITERIA.replace(ACCOUNT, "999999999999")
    optimizer(evaluation=_eval(evaluation_criteria=other), finetune=sft(accept_eula=True))
    with pytest.raises(ConfigInvalid) as caught:
        optimizer(
            evaluation=_eval(evaluation_criteria=other),
            finetune=sft(accept_eula=True),
            account_id=ACCOUNT,
        )
    assert _rules(caught) == ["criteria_in_other_account"]


def test_a_meta_model_needs_accept_eula():
    with pytest.raises(ConfigInvalid) as caught:
        optimizer(finetune=sft(model="meta-textgeneration-llama-3-2-1b-instruct"))
    # The evaluation every sweep has needs the EULA too.
    assert _rules(caught) == ["eval_needs_accept_eula", "meta_needs_accept_eula"]


def test_reserved_tag_keys_are_refused():
    with pytest.raises(ConfigInvalid) as caught:
        optimizer(tags=[{"Key": "hpo:sweep-id", "Value": "x"}])
    assert _paths(caught) == ["tags"]
    optimizer(tags=[{"Key": "team", "Value": "support"}])


def test_evaluation_is_required():
    with pytest.raises(TypeError, match="evaluation"):
        HyperparameterOptimizer(project_name="custsupport", finetune=sft(accept_eula=True))


def test_finetune_must_be_a_technique_config():
    with pytest.raises(ConfigInvalid) as caught:
        optimizer(finetune=dict(COMMON))
    assert _paths(caught) == ["HyperparameterOptimizer.finetune"]


# JSON input


def test_config_round_trips_through_a_file(tmp_path):
    original = optimizer(
        finetune=HyperparameterOptimizationRLVRConfig(
            **COMMON, custom_reward_function=REWARD_ARN, accept_eula=True
        ),
        evaluation=_eval(sampling_config={"MaxRecords": 10}),
        tags=[{"Key": "team", "Value": "support"}],
    )
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(original.config))
    loaded = HyperparameterOptimizer.from_config_file(str(path))
    assert loaded.config == original.config
    assert isinstance(loaded._arguments.finetune, HyperparameterOptimizationRLVRConfig)
    assert loaded.config["finetune"]["technique"] == "rlvr"


def test_the_from_config_file_example_loads(tmp_path):
    # The docstring example is what users copy, so it must pass the checks.
    doc = HyperparameterOptimizer.from_config_file.__doc__
    example = doc[doc.index("{") : doc.rindex("}") + 1]
    example = example.replace("<the criteria's Hub ARN>", CRITERIA)
    path = tmp_path / "sweep.json"
    path.write_text(example)
    loaded = HyperparameterOptimizer.from_config_file(str(path))
    assert loaded.config["evaluation"]["objective_metric"] == "exact_match"


def test_a_file_lists_every_problem_named_as_in_the_file(tmp_path):
    path = tmp_path / "sweep.json"
    path.write_text(
        json.dumps(
            {
                "project_name": "x",
                "finetune": {**COMMON, "technique": "sft", "reward_prompt": "summarize"},
                "budget": {"n_trial": 3},
                "job": {"instance_type": "ml.m5.xlarge"},
            }
        )
    )
    with pytest.raises(ConfigInvalid) as caught:
        HyperparameterOptimizer.from_config_file(str(path))
    # A file with no evaluation block reports it with the other problems.
    assert _paths(caught) == ["budget.n_trial", "evaluation", "finetune.reward_prompt", "job"]


def test_a_file_with_an_unknown_technique(tmp_path):
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps({"project_name": "x", "finetune": {**COMMON, "technique": "ppo"}}))
    with pytest.raises(ConfigInvalid) as caught:
        HyperparameterOptimizer.from_config_file(str(path))
    assert _paths(caught) == ["evaluation", "finetune.technique"]


def test_a_file_that_is_not_json(tmp_path):
    path = tmp_path / "sweep.json"
    path.write_text('{"project_name": "x", "project_name": "y"}')
    with pytest.raises(ConfigError, match="duplicate key"):
        HyperparameterOptimizer.from_config_file(str(path))
