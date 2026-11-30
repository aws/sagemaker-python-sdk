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
"""RLAIFTrainer on serverful (SageMaker Training Job) compute.

Same path as SFT, DPO and RLVR: ``compute=TrainingJobCompute(...)`` routes ``train()`` to
``_train_serverful_smtj``. The judge (Bedrock model and preset prompt) reaches the recipe
through its ``judge_model_id`` and ``judge_prompt_template`` placeholders.
"""

from __future__ import absolute_import

from unittest.mock import MagicMock, patch

import pytest

from sagemaker.core.shapes.shapes import InstancePreference
from sagemaker.core.training.configs import HyperPodCompute, TrainingJobCompute
from sagemaker.core.workflow.utilities import execute_job_functions
from sagemaker.train.common import FineTuningOptions
from sagemaker.train.common_utils import finetune_utils
from sagemaker.train.rlaif_trainer import RLAIFTrainer

from .test_serverful_recipe_and_compute import (
    LLMFT,
    LLMFT_TYPES,
    MLFLOW_APP,
    ROLE,
    VERL,
    _fake_hub,
    _pipeline_session,
    _recipe,
    _recipe_yaml,
)

MODEL = "deepseek-llm-r1-distill-qwen-1-5b"
JUDGE_DEFAULT = "bedrock/openai.gpt-oss-120b-1:0"
SUMMARIZE = "/opt/ml/code/verl/summarize.jinja"
COT = "/opt/ml/code/verl/cot.jinja"


def _rl_recipe(name, instance_types=None):
    recipe = _recipe(name, instance_types)
    recipe["CustomizationTechnique"] = "RLAIF"
    return recipe


RL_RECIPE_FAMILIES = [_rl_recipe(VERL, ["ml.p4d.24xlarge", "ml.p5.48xlarge"])]


def _plain_session():
    """A non-pipeline session, so train() runs instead of returning step arguments."""
    session = MagicMock()
    session.boto_region_name = "us-west-2"
    session.sagemaker_config = {}
    return session


def _options():
    return FineTuningOptions(
        {
            "judge_model_id": {"type": "string", "default": JUDGE_DEFAULT},
            "judge_prompt_template": {
                "type": "string",
                "default": SUMMARIZE,
                "enum": [SUMMARIZE, COT],
            },
            "max_prompt_length": {"type": "integer", "default": 1024, "min": 1, "max": 4096},
            "max_response_length": {"type": "integer", "default": 1024, "min": 1, "max": 4096},
            "data_path": {"type": "string", "default": None},
            "output_path": {"type": "string", "default": "/opt/ml/model"},
        },
        sequence_length=4096,
    )


def _compute(instance_type="ml.p4d.24xlarge"):
    return TrainingJobCompute(instance_type=instance_type, instance_count=1)


def _trainer(compute=None, session=None, **kwargs):
    session = session or _pipeline_session()
    defaults = dict(
        model=MODEL,
        compute=compute,
        reward_model_id="openai.gpt-oss-120b-1:0",
        reward_prompt="summarize",
        training_dataset="s3://my-bucket/data/train/",
        sagemaker_session=session,
        role=ROLE,
    )
    if compute is None:
        defaults["model_package_group"] = "grp"
    defaults.update(kwargs)
    with (
        patch("sagemaker.train.rlaif_trainer._resolve_model_and_name", return_value=(MODEL, MODEL)),
        patch(
            "sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn",
            return_value=(_options(), "model-arn", False),
        ) as options_call,
        patch("sagemaker.train.rlaif_trainer._validate_eula_for_gated_model", return_value=False),
        patch(
            "sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group",
            return_value="grp",
        ),
    ):
        trainer = RLAIFTrainer(**defaults)
    trainer._options_call = options_call
    return trainer


def _run(trainer, hub_recipes=RL_RECIPE_FAMILIES):
    """Run train() under the trainer's PipelineSession; return (request, rendered spec, lookups)."""
    session = trainer.sagemaker_session
    seen = {"lookups": {}}

    def _download(bucket, key, path):
        with open(path, "w") as f:
            f.write(_recipe_yaml("verl"))

    session.boto_session.client.return_value.download_file.side_effect = _download

    def _recipe_uri(**kwargs):
        seen["lookups"]["recipe_name"] = kwargs.get("recipe_name")
        return "s3://bucket/recipe.yaml"

    def _render(content, spec):
        seen["spec"] = dict(spec)
        return content

    with (
        _fake_hub(*hub_recipes),
        patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
        patch("sagemaker.train.defaults.resolve_and_validate_role", return_value=ROLE),
        patch("sagemaker.train.base_trainer.get_recipe_s3_uri", side_effect=_recipe_uri),
        patch(
            "sagemaker.train.base_trainer.get_training_image",
            return_value="123.dkr.ecr.us-west-2.amazonaws.com/image:latest",
        ),
        patch(
            "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec",
            return_value={},
        ),
        patch(
            "sagemaker.train.common_utils.finetune_utils._render_recipe_placeholders",
            side_effect=_render,
        ),
        patch("sagemaker.train.base_trainer._validate_hyperparameter_values"),
        patch("sagemaker.train.base_trainer._get_smhp_instance_type_enum", return_value=None),
        patch("sagemaker.train.base_trainer._get_smhp_replicas_enum", return_value=None),
        patch("sagemaker.train.base_trainer.validate_data_path_exists"),
    ):
        execute_job_functions(trainer.train())
    return session.context.args, seen["spec"], seen["lookups"]


class TestRlaifServerfulConstruction:
    def test_compute_is_accepted_without_a_model_package_group(self):
        trainer = _trainer(_compute())

        assert isinstance(trainer.compute, TrainingJobCompute)
        assert trainer.model_package_group is None

    def test_the_recipe_options_are_read_for_the_serverful_platform(self):
        compute = _compute()
        trainer = _trainer(compute)

        assert trainer._options_call.call_args.kwargs["compute"] is compute

    def test_serverless_is_unchanged_without_compute(self):
        trainer = _trainer(None)

        assert trainer.compute is None
        assert trainer.model_package_group == "grp"
        assert trainer._options_call.call_args.kwargs["compute"] is None

    def test_only_training_job_compute_is_accepted(self):
        with pytest.raises(TypeError, match="TrainingJobCompute"):
            _trainer(HyperPodCompute(cluster_name="c", instance_type="ml.p5.48xlarge"))

    @pytest.mark.parametrize(
        "name, default",
        [("recipe_name", None), ("mlflow_run_id", None), ("mlflow_experiment_id", None)],
    )
    def test_new_parameters_default_to_none(self, name, default):
        assert getattr(_trainer(_compute()), name) is default

    def test_enforce_sequence_length_defaults_off(self):
        assert _trainer(_compute()).enforce_sequence_length is False


class TestRlaifServerfulTrain:
    def test_train_with_compute_takes_the_serverful_path_and_never_the_serverless_one(self):
        trainer = _trainer(_compute(), session=_plain_session())
        with (
            patch.object(trainer, "_train_serverful_smtj", return_value="job") as serverful,
            patch("sagemaker.train.rlaif_trainer.TrainingJob") as serverless,
        ):
            assert trainer.train(wait=False) == "job"

        serverful.assert_called_once()
        serverless.create.assert_not_called()

    def test_train_without_compute_never_takes_the_serverful_path(self):
        trainer = _trainer(None, session=_plain_session())
        with (
            patch.object(trainer, "_train_serverful_smtj") as serverful,
            patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role", return_value=ROLE),
            patch(
                "sagemaker.train.rlaif_trainer._create_input_data_config",
                side_effect=RuntimeError("serverless path reached"),
            ),
        ):
            with pytest.raises(RuntimeError, match="serverless path reached"):
                trainer.train(wait=False)

        serverful.assert_not_called()

    def test_the_judge_reaches_the_recipe_placeholders(self):
        _, spec, _ = _run(_trainer(_compute(), reward_prompt="cot"))

        assert spec["judge_model_id"]["default"] == "bedrock/openai.gpt-oss-120b-1:0"
        assert spec["judge_prompt_template"]["default"] == COT

    def test_a_different_judge_model_reaches_the_recipe(self):
        _, spec, _ = _run(_trainer(_compute(), reward_model_id="qwen.qwen3-32b-v1:0"))

        assert spec["judge_model_id"]["default"] == "bedrock/qwen.qwen3-32b-v1:0"

    def test_the_request_carries_the_named_instance_and_the_recipe_lookup(self):
        request, _, lookups = _run(_trainer(_compute("ml.p5.48xlarge"), recipe_name=VERL))

        assert request["ResourceConfig"]["InstanceType"] == "ml.p5.48xlarge"
        assert lookups["recipe_name"] == VERL

    def test_instance_preferences_reach_the_request_in_order(self):
        compute = TrainingJobCompute(
            instance_preferences=[
                InstancePreference(instance_type="ml.p5.48xlarge", instance_count=1),
                InstancePreference(instance_type="ml.p4d.24xlarge", instance_count=1),
            ]
        )

        request, _, _ = _run(_trainer(compute))

        assert [p["InstanceType"] for p in request["ResourceConfig"]["InstancePreferences"]] == [
            "ml.p5.48xlarge",
            "ml.p4d.24xlarge",
        ]

    def test_a_named_instance_outside_an_llmft_recipe_is_refused(self):
        trainer = _trainer(_compute("ml.g5.12xlarge"))

        with pytest.raises(ValueError, match="recipe_name"):
            _run(trainer, hub_recipes=[_rl_recipe(LLMFT, LLMFT_TYPES)])

    def test_the_mlflow_link_sends_the_five_keys(self):
        trainer = _trainer(
            _compute(),
            mlflow_resource_arn=MLFLOW_APP,
            mlflow_experiment_name="exp",
            mlflow_run_name="run-1",
            mlflow_experiment_id="12",
            mlflow_run_id="abc123",
        )

        request, spec, _ = _run(trainer)

        keys = {k for k in request["HyperParameters"] if k.startswith("SageMaker.")}
        assert keys == {
            "SageMaker.MlflowResourceArn",
            "SageMaker.MlflowExperimentId",
            "SageMaker.MlflowExperimentName",
            "SageMaker.MlflowRunId",
            "SageMaker.MlflowRunName",
        }
        assert request["HyperParameters"]["SageMaker.MlflowRunId"] == "abc123"
        assert spec["mlflow_run_id"]["default"] == "abc123"

    def test_tags_reach_the_request(self):
        from sagemaker.core.shapes import Tag

        tags = [Tag(key="sagemaker:project-id", value="p-abc")]

        request, _, _ = _run(_trainer(_compute(), tags=tags))

        assert request["Tags"] == [{"Key": "sagemaker:project-id", "Value": "p-abc"}]

    @pytest.mark.parametrize(
        "reward_prompt",
        [
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/H/JsonDoc/my-judge/1.0.0",
        ],
    )
    def test_a_custom_evaluator_prompt_is_refused_before_any_job(self, reward_prompt):
        with patch(
            "sagemaker.train.rlaif_trainer._extract_evaluator_arn", return_value=reward_prompt
        ):
            trainer = _trainer(_compute(), session=_plain_session(), reward_prompt=reward_prompt)
        with patch.object(trainer, "_train_serverful_smtj") as serverful:
            with pytest.raises(ValueError, match="not available with serverful compute"):
                trainer.train(wait=False)

        serverful.assert_not_called()

    def test_a_preset_prompt_name_is_not_a_custom_evaluator(self):
        trainer = _trainer(_compute(), reward_prompt="summarize")

        assert getattr(trainer, "_evaluator_arn", None) is None


class TestRlaifServerfulSequenceLength:
    def test_serverful_does_not_cap_lengths_at_the_recipe_length(self):
        trainer = _trainer(_compute())

        trainer.hyperparameters.max_prompt_length = 20000
        trainer.hyperparameters.max_response_length = 20000
        trainer.hyperparameters.validate_length_constraints()

        assert trainer.hyperparameters.max_prompt_length == 20000

    def test_enforce_sequence_length_keeps_the_ceiling(self):
        trainer = _trainer(_compute(), enforce_sequence_length=True)

        with pytest.raises(ValueError, match="must be <= 4096"):
            trainer.hyperparameters.max_prompt_length = 20000

    def test_serverless_keeps_the_ceiling(self):
        trainer = _trainer(None)

        with pytest.raises(ValueError, match="must be <= 4096"):
            trainer.hyperparameters.max_prompt_length = 20000


class TestRlaifServerfulSignature:
    def test_list_serverful_recipes_reads_the_rlaif_recipes(self):
        rlaif_recipe = _rl_recipe(VERL, ["ml.p5.48xlarge"])
        with (
            _fake_hub(rlaif_recipe),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
            patch(
                "sagemaker.train.base_trainer.TrainDefaults.get_sagemaker_session",
                return_value=MagicMock(),
            ),
        ):
            listed = RLAIFTrainer.list_serverful_recipes(MODEL)

        assert [r["name"] for r in listed] == [VERL]
