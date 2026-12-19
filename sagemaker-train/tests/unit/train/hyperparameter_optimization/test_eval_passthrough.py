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
"""The evaluation's fields reach each trial's GenAIEvaluator under their own names."""

import json

import pytest

from sagemaker.train.evaluate import GenAIEvaluator
from sagemaker.train.hyperparameter_optimization import (
    ConfigInvalid,
    HyperparameterOptimizationEvalConfig,
    _config,
    _manifest,
)
from sagemaker.train.hyperparameter_optimization._trial_runner import EvaluationSpec, TrialRunner

from .helpers import ACCOUNT, MLFLOW_ARN, REGION, ROLE, aws_checks, evaluation, optimizer

#: HPO's own fields: which score ranks trials, and in which direction.
HPO_ONLY = {"objective_metric", "maximize"}
#: GenAIEvaluator fields the sweep sets for each trial, so an evaluation may not.
SWEEP_OWNED = {
    "model",
    "inference_provider",
    "input_model_package_arn",
    "endpoint_arn",
    "inference_component_name",
    "accept_eula",
    "job_name",
    "region",
    "endpoint_url",
    "sagemaker_session",
    "tags",
}
PACKAGE = f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:model-package/hpo-test/1"
OTHER_MLFLOW = f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:mlflow-app/app-other"


def _resolved(**eval_fields):
    hpo = optimizer(evaluation=evaluation(**eval_fields))
    data = hpo._arguments.job_config(  # pylint: disable=protected-access
        region=REGION,
        endpoint_url="",
        account_id=ACCOUNT,
        role=ROLE,
        mlflow_resource_arn=MLFLOW_ARN,
    )
    return data, _config.resolved(data)


def _document(**eval_fields):
    _, resolved = _resolved(**eval_fields)
    spec = EvaluationSpec.from_resolved(resolved, REGION)
    evaluator = spec.evaluator(
        base_model="huggingface-llm-qwen2-5-7b-instruct",
        model_package_arn=PACKAGE,
        job_name="hpo-test-t01",
        accept_eula=True,
        sagemaker_session=None,
        tags=[{"Key": "hpo:sweep-id", "Value": "test"}],
        mlflow_resource_arn=MLFLOW_ARN,
    )
    return evaluator.build_config()


# Parity with GenAIEvaluator


def test_every_genai_evaluator_field_is_passed_on_or_set_by_the_sweep():
    # A field GenAIEvaluator gains fails here until HPO sorts it as one or the other.
    evaluator_fields = set(GenAIEvaluator.model_fields)
    hpo_fields = set(HyperparameterOptimizationEvalConfig.model_fields) - HPO_ONLY
    assert hpo_fields | SWEEP_OWNED == evaluator_fields
    assert not hpo_fields & SWEEP_OWNED


def test_the_eval_fields_have_genai_evaluator_names_in_the_job_config():
    named = {"evaluation_criteria", "dataset", "s3_output_path"}
    named |= {"judge_model", "role"}
    hpo_fields = set(HyperparameterOptimizationEvalConfig.model_fields) - HPO_ONLY
    assert hpo_fields == named | set(_config.EVAL_OPTION_KEYS)
    assert all(f"objective.eval.{name}" in _config.SCHEMA for name in hpo_fields | HPO_ONLY)
    role = "arn:aws:iam::123456789012:role/Eval"
    assert evaluation(role=role)._job_fields()["role"] == role


@pytest.mark.parametrize("field", sorted(SWEEP_OWNED))
def test_a_field_the_sweep_sets_is_refused(field):
    with pytest.raises(ConfigInvalid, match=field):
        evaluation(**{field: "anything"})


# Passed on to each trial


def test_the_options_reach_the_evaluation_job():
    document = _document(
        inference_params={"max_tokens": "4096"},
        sampling_config={"MaxRecords": 50},
        mlflow_experiment_name="hpo-evals",
        mlflow_run_name_prefix="trial",
    )
    assert document["EvaluationCandidate"]["Models"][0]["InferenceParams"] == {"max_tokens": "4096"}
    assert document["SamplingConfig"] == {"MaxRecords": 50}
    output = document["OutputDataConfig"]
    assert output["MlflowConfig"] == {
        "MlflowResourceArn": MLFLOW_ARN,
        "MlflowExperimentName": "hpo-evals",
        "MlflowRunNamePrefix": "trial",
    }


def test_rag_configuration_reaches_the_evaluation_candidate():
    rag = {
        "Type": "BEDROCK",
        "KnowledgeBaseId": "KB12345678",
        "RetrievalConfiguration": {"VectorSearchConfiguration": {"NumberOfResults": 5}},
    }
    document = _document(rag_configuration=rag)
    assert document["EvaluationCandidate"]["RagConfiguration"] == rag


def test_the_evaluation_logs_to_the_sweeps_mlflow_app_unless_it_names_one():
    assert _document()["OutputDataConfig"]["MlflowConfig"] == {"MlflowResourceArn": MLFLOW_ARN}
    own = _document(mlflow_resource_arn=OTHER_MLFLOW)["OutputDataConfig"]["MlflowConfig"]
    assert own == {"MlflowResourceArn": OTHER_MLFLOW}


def test_each_evaluation_job_carries_the_trials_tags_once():
    tags = [{"Key": "hpo:sweep-id", "Value": "test"}, {"Key": "team", "Value": "ml"}]
    _, resolved = _resolved()
    evaluator = EvaluationSpec.from_resolved(resolved, REGION).evaluator(
        base_model="huggingface-llm-qwen2-5-7b-instruct",
        model_package_arn=PACKAGE,
        job_name="hpo-test-t01",
        accept_eula=True,
        sagemaker_session=None,
        tags=tags,
    )
    assert evaluator.tags == tags


def _trial_evaluator(project_id):
    _, resolved = _resolved()
    runner = TrialRunner(
        sweep_id="test",
        technique="sft",
        base_model="huggingface-llm-qwen2-5-7b-instruct",
        model_package_group="hpo-test",
        training_dataset=resolved["training_dataset"],
        s3_output_path=resolved["s3_output_path"],
        role=ROLE,
        sagemaker_session=None,
        evaluation=EvaluationSpec.from_resolved(resolved, REGION),
        accept_eula=True,
        mlflow_app_arn=MLFLOW_ARN,
        project_id=project_id,
        tags=[{"Key": "team", "Value": "ml"}],
    )
    return runner._evaluator(PACKAGE, trial_index=1)  # pylint: disable=protected-access


def test_each_evaluation_job_carries_the_sweeps_project_tag():
    tags = _trial_evaluator(project_id="p-abc123").tags
    assert tags == [
        {"Key": "hpo:sweep-id", "Value": "test"},
        {"Key": "hpo:trial-index", "Value": "1"},
        {"Key": "sagemaker:project-id", "Value": "p-abc123"},
        {"Key": "team", "Value": "ml"},
    ]


def test_an_evaluation_job_has_no_project_tag_without_a_project():
    tags = _trial_evaluator(project_id=None).tags
    assert all(tag["Key"] != "sagemaker:project-id" for tag in tags)
    assert {"Key": "team", "Value": "ml"} in tags


def test_an_evaluation_with_no_options_resolves_as_before():
    _, resolved = _resolved()
    assert resolved["eval_options"] is None


# Checked before anything bills


def test_validate_runs_genai_evaluators_own_checks():
    # GenAIEvaluator refuses an InferenceParams key outside the service's grammar.
    hpo = optimizer(evaluation=evaluation(inference_params={"max tokens!": "4096"}))
    with aws_checks():
        with pytest.raises(ConfigInvalid, match="GenAIEvaluator refused") as caught:
            hpo.validate()
    assert caught.value.problems[0].rule == "evaluator"


def test_validate_passes_valid_options():
    hpo = optimizer(evaluation=evaluation(inference_params={"max_tokens": "4096"}))
    with aws_checks():
        hpo.validate()


# Frozen for resume


def _frozen(**eval_fields):
    data, resolved = _resolved(**eval_fields)
    resolved = dict(
        resolved, sweep_id="test-1234", maximize=True, search_space={}, recipe_family="verl"
    )
    return _manifest.frozen_config(data, resolved)


@pytest.mark.parametrize(
    "change",
    [
        {"inference_params": {"max_tokens": "8192"}},
        {"s3_output_path": "s3://my-sagemaker-bucket/other-eval/"},
        {"role": "arn:aws:iam::123456789012:role/Other"},
        {"mlflow_experiment_name": "other"},
    ],
)
def test_a_resume_refuses_any_changed_evaluation_field(tmp_path, change):
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(_frozen(inference_params={"max_tokens": "4096"})))
    changed = {"inference_params": {"max_tokens": "4096"}, **change}
    with pytest.raises(_manifest.SweepConfigChanged):
        _manifest._refuse_a_changed_sweep(  # pylint: disable=protected-access
            str(path), _frozen(**changed)
        )


def test_a_resume_with_the_same_evaluation_passes(tmp_path):
    path = tmp_path / "frozen.json"
    fields = {"inference_params": {"max_tokens": "4096"}}
    path.write_text(json.dumps(_frozen(**fields)))
    _manifest._refuse_a_changed_sweep(
        str(path), _frozen(**fields)
    )  # pylint: disable=protected-access
