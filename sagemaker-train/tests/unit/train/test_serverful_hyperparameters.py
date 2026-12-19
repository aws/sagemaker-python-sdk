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
"""Serverful hyperparameters before launch, and the richer ``list_serverful_recipes``.

* ``<Trainer>.get_serverful_hyperparameters(model, recipe_name, training_type)`` returns the
  options of the serverful recipe (defaults, ``min``/``max``/``enum``, sequence length) with no
  trainer and no job.
* A trainer given ``recipe_name`` holds those same options, so values the customer sets are
  checked against the recipe the job runs, and reach the launched job.
* ``list_serverful_recipes`` adds ``technique``, ``training_type``, ``sequence_length_tokens``
  and ``instance_count`` from the Hub entry.
"""

from __future__ import absolute_import

import io
import json
from unittest.mock import MagicMock, patch

import pytest

from sagemaker.core.training.configs import TrainingJobCompute
from sagemaker.core.workflow.utilities import execute_job_functions
from sagemaker.train.common_utils import finetune_utils
from sagemaker.train.dpo_trainer import DPOTrainer
from sagemaker.train.rlaif_trainer import RLAIFTrainer
from sagemaker.train.rlvr_trainer import RLVRTrainer
from sagemaker.train.sft_trainer import SFTTrainer

from .test_serverful_recipe_and_compute import (
    ROLE,
    _fake_hub,
    _pipeline_session,
    _recipe_yaml,
)

MODEL = "deepseek-llm-r1-distill-qwen-1-5b"
FIRST = "llmft_deepseek_seq4k_sft_lora"
SECOND = "verl-sft-deepseek-12k-lora"
FULL = "verl-sft-deepseek-16k-fft"

# Two recipes for one model and technique with different limits, as on the Hub.
SPECS = {
    FIRST: {
        "global_batch_size": {"type": "integer", "default": 16, "min": 8, "max": 32},
        "max_epochs": {"type": "integer", "default": 3, "min": 1, "max": 10},
        "learning_rate": {"type": "float", "default": 0.0001, "min": 0.0, "max": 1.0},
    },
    SECOND: {
        "global_batch_size": {"type": "integer", "default": 64, "enum": [32, 64, 128]},
        "max_epochs": {"type": "integer", "default": 1, "min": 1, "max": 4},
        "lora_rank": {"type": "integer", "default": 32, "min": 4, "max": 256},
    },
    FULL: {
        "global_batch_size": {"type": "integer", "default": 8, "min": 8, "max": 8},
    },
}


def _hub_recipe(name, technique="SFT", peft="LORA", sequence_length="4K", instance_count=None):
    entry = {
        "CustomizationTechnique": technique,
        "Type": "FineTuning",
        "Name": name,
        "IsSubscriptionModel": False,
        "SmtjRecipeTemplateS3Uri": f"s3://bucket/{name}.yaml",
        "SmtjOverrideParamsS3Uri": f"s3://bucket/{name}_override.json",
        "SmtjImageUri": f"123.dkr.ecr.us-west-2.amazonaws.com/{name}:latest",
        "SupportedInstanceTypes": ["ml.p4d.24xlarge", "ml.p5.48xlarge"],
    }
    if peft:
        entry["Peft"] = peft
    if sequence_length is not None:
        entry["SequenceLength"] = sequence_length
    if instance_count is not None:
        entry["InstanceCount"] = instance_count
    return entry


HUB_RECIPES = [
    _hub_recipe(FIRST, sequence_length="4K"),
    _hub_recipe(SECOND, sequence_length="12K", instance_count=2),
    _hub_recipe(FULL, peft=None, sequence_length="16K"),
]


def _session():
    session = _pipeline_session()

    def _get_object(Bucket, Key):  # noqa: N803 - boto3 keyword names
        name = Key.replace("_override.json", "")
        return {"Body": io.BytesIO(json.dumps(SPECS[name]).encode())}

    session.boto_session.client.return_value.get_object.side_effect = _get_object
    return session


def _hub(recipes=HUB_RECIPES, technique_documents=None):
    return _fake_hub(*recipes)


class TestGetServerfulHyperparameters:
    def _options(self, trainer_cls=SFTTrainer, **kwargs):
        with (
            _hub(),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
            patch(
                "sagemaker.train.base_trainer.TrainDefaults.get_sagemaker_session",
                return_value=_session(),
            ),
        ):
            return trainer_cls.get_serverful_hyperparameters(MODEL, **kwargs)

    def test_without_a_recipe_name_the_trainers_default_recipe_is_read(self):
        options = self._options()

        assert options.to_spec_dict() == SPECS[FIRST]
        assert options.sequence_length == 4096

    def test_a_named_recipe_gives_that_recipes_values_and_limits(self):
        options = self._options(recipe_name=SECOND)

        specs = options.to_spec_dict()
        assert specs == SPECS[SECOND]
        assert specs["global_batch_size"]["enum"] == [32, 64, 128]
        assert specs["max_epochs"]["max"] == 4
        assert options.sequence_length == 12 * 1024
        assert options.max_epochs == 1 and options.global_batch_size == 64

    def test_the_sequence_length_follows_the_named_recipe(self):
        assert self._options(recipe_name=FIRST).sequence_length == 4096
        assert self._options(recipe_name=SECOND).sequence_length == 12288

    def test_values_are_checked_against_the_named_recipes_limits(self):
        options = self._options(recipe_name=SECOND)

        options.global_batch_size = 128
        with pytest.raises(ValueError, match="must be one of"):
            options.global_batch_size = 16
        with pytest.raises(ValueError, match="must be <= 4"):
            options.max_epochs = 5

    def test_the_same_values_are_checked_against_the_other_recipe_by_default(self):
        options = self._options()

        options.max_epochs = 5
        with pytest.raises(ValueError, match="must be <= 32"):
            options.global_batch_size = 64

    def test_full_fine_tuning_reads_the_full_recipe(self):
        options = self._options(recipe_name=FULL, training_type="FULL")

        assert options.to_spec_dict() == SPECS[FULL]
        assert options.sequence_length == 16384

    def test_an_unknown_recipe_name_lists_the_available_recipes(self):
        with pytest.raises(ValueError, match="Available recipes") as error:
            self._options(recipe_name="nope")

        assert FIRST in str(error.value) and SECOND in str(error.value)

    def test_the_spec_dict_is_a_copy(self):
        options = self._options(recipe_name=SECOND)

        options.to_spec_dict()["max_epochs"]["max"] = 999

        assert options.to_spec_dict()["max_epochs"]["max"] == 4

    @pytest.mark.parametrize("trainer_cls", [SFTTrainer, DPOTrainer, RLVRTrainer, RLAIFTrainer])
    def test_every_fine_tuning_trainer_has_it(self, trainer_cls):
        assert callable(trainer_cls.get_serverful_hyperparameters)

    @pytest.mark.parametrize(
        "trainer_cls, technique",
        [(SFTTrainer, "SFT"), (DPOTrainer, "DPO"), (RLVRTrainer, "RLVR"), (RLAIFTrainer, "RLAIF")],
    )
    def test_the_trainers_own_technique_is_read(self, trainer_cls, technique):
        recipes = [_hub_recipe(FIRST, technique=technique), _hub_recipe(SECOND, technique="SFT")]
        seen = {}

        def _options_call(**kwargs):
            seen.update(kwargs)
            return MagicMock(), "arn", False

        with (
            _fake_hub(*recipes),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
            patch(
                "sagemaker.train.base_trainer.TrainDefaults.get_sagemaker_session",
                return_value=_session(),
            ),
            patch(
                "sagemaker.train.base_trainer._get_fine_tuning_options_and_model_arn",
                side_effect=_options_call,
            ),
        ):
            trainer_cls.get_serverful_hyperparameters(MODEL, recipe_name=FIRST)

        assert seen["customization_technique"] == technique
        assert seen["recipe_name"] == FIRST


class TestListServerfulRecipesFields:
    def _list(self, recipes, training_type="LORA", trainer_cls=SFTTrainer):
        with (
            _fake_hub(*recipes),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
            patch(
                "sagemaker.train.base_trainer.TrainDefaults.get_sagemaker_session",
                return_value=_session(),
            ),
        ):
            return trainer_cls.list_serverful_recipes(MODEL, training_type)

    def test_each_entry_carries_the_new_fields(self):
        listed = self._list(HUB_RECIPES)

        assert listed == [
            {
                "name": FIRST,
                "family": "llmft",
                "technique": "SFT",
                "training_type": "LORA",
                "sequence_length_tokens": 4096,
                "supported_instance_types": ["ml.p4d.24xlarge", "ml.p5.48xlarge"],
                "instance_count": 1,
            },
            {
                "name": SECOND,
                "family": "verl",
                "technique": "SFT",
                "training_type": "LORA",
                "sequence_length_tokens": 12288,
                "supported_instance_types": ["ml.p4d.24xlarge", "ml.p5.48xlarge"],
                "instance_count": 2,
            },
        ]

    def test_the_family_of_an_llmft_recipe_is_read_from_its_name(self):
        listed = self._list([_hub_recipe("llmft_qwen3_4b_seq4k_gpu_sft_lora")])

        assert listed[0]["family"] == "llmft"

    def test_full_fine_tuning_recipes_are_fft(self):
        listed = self._list(HUB_RECIPES, training_type="FULL")

        assert [(r["name"], r["training_type"], r["sequence_length_tokens"]) for r in listed] == [
            (FULL, "FFT", 16384)
        ]

    def test_a_recipe_without_a_sequence_length_returns_none_for_it(self):
        listed = self._list([_hub_recipe(FIRST, sequence_length=None)])

        assert listed[0]["sequence_length_tokens"] is None

    def test_a_recipe_without_an_instance_count_was_tested_on_one_node(self):
        listed = self._list([_hub_recipe(FIRST, instance_count=None)])

        assert listed[0]["instance_count"] == 1

    @pytest.mark.parametrize("bad", [0, -1, "2", True])
    def test_an_unusable_instance_count_falls_back_to_one(self, bad):
        listed = self._list([_hub_recipe(FIRST, instance_count=bad)])

        assert listed[0]["instance_count"] == 1

    @pytest.mark.parametrize(
        "value, tokens", [("4K", 4096), ("16k", 16384), (8192, 8192), ("8192", 8192), ("x", None)]
    )
    def test_sequence_length_forms(self, value, tokens):
        listed = self._list([_hub_recipe(FIRST, sequence_length=value)])

        assert listed[0]["sequence_length_tokens"] == tokens

    @pytest.mark.parametrize(
        "trainer_cls, technique",
        [(SFTTrainer, "SFT"), (DPOTrainer, "DPO"), (RLVRTrainer, "RLVR"), (RLAIFTrainer, "RLAIF")],
    )
    def test_the_technique_is_the_trainers(self, trainer_cls, technique):
        listed = self._list([_hub_recipe(FIRST, technique=technique)], trainer_cls=trainer_cls)

        assert [(r["name"], r["technique"]) for r in listed] == [(FIRST, technique)]


def _sft_trainer(session, recipe_name=None, hyperparameters=None):
    with (
        _fake_hub(*HUB_RECIPES),
        patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
        patch("sagemaker.train.sft_trainer._resolve_model_and_name", return_value=(MODEL, MODEL)),
        patch("sagemaker.train.sft_trainer._validate_eula_for_gated_model", return_value=False),
    ):
        return SFTTrainer(
            model=MODEL,
            compute=TrainingJobCompute(instance_type="ml.p4d.24xlarge", instance_count=1),
            recipe_name=recipe_name,
            hyperparameters=hyperparameters,
            training_dataset="s3://my-bucket/data/train/",
            s3_output_path="s3://my-bucket/out",
            sagemaker_session=session,
            role=ROLE,
        )


def _launch(trainer, session):
    """Run train() under the pipeline session; return the rendered override spec."""
    seen = {}

    def _download(bucket, key, path):
        with open(path, "w") as f:
            f.write(_recipe_yaml("verl"))

    session.boto_session.client.return_value.download_file.side_effect = _download

    def _render(content, spec):
        seen["spec"] = dict(spec)
        return content

    with (
        _fake_hub(*HUB_RECIPES),
        patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
        patch("sagemaker.train.defaults.resolve_and_validate_role", return_value=ROLE),
        patch("sagemaker.train.base_trainer.get_recipe_s3_uri", return_value="s3://b/r.yaml"),
        patch("sagemaker.train.base_trainer.get_training_image", return_value="img"),
        patch(
            "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec", return_value={}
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
    return seen["spec"]


class TestTrainerHoldsTheServerfulRecipesOptions:
    def test_a_pinned_recipe_gives_the_trainer_that_recipes_options(self):
        trainer = _sft_trainer(_session(), recipe_name=SECOND)

        assert trainer.hyperparameters.to_spec_dict() == SPECS[SECOND]
        assert trainer.hyperparameters._sequence_length == 12288

    def test_without_a_pinned_recipe_the_trainer_holds_the_default_recipes_options(self):
        trainer = _sft_trainer(_session())

        assert trainer.hyperparameters.to_spec_dict() == SPECS[FIRST]

    def test_the_pre_launch_values_are_the_ones_the_trainer_holds(self):
        session = _session()
        trainer = _sft_trainer(session, recipe_name=SECOND)
        with (
            _hub(),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
            patch(
                "sagemaker.train.base_trainer.TrainDefaults.get_sagemaker_session",
                return_value=session,
            ),
        ):
            before = SFTTrainer.get_serverful_hyperparameters(MODEL, recipe_name=SECOND)

        assert before.to_dict() == trainer.hyperparameters.to_dict()

    def test_customer_overrides_in_the_constructor_reach_the_launched_job(self):
        session = _session()
        trainer = _sft_trainer(
            session,
            recipe_name=SECOND,
            hyperparameters={"max_epochs": 3, "global_batch_size": 128},
        )

        spec = _launch(trainer, session)

        # The job gets option values as strings (the trainer's to_dict form).
        assert spec["max_epochs"]["default"] == "3"
        assert spec["global_batch_size"]["default"] == "128"

    def test_untouched_options_carry_the_pinned_recipes_defaults_to_the_job(self):
        session = _session()
        trainer = _sft_trainer(session, recipe_name=SECOND, hyperparameters={"max_epochs": 3})

        spec = _launch(trainer, session)

        # The pinned recipe's own defaults, not the first recipe's (16, 0.0001).
        assert spec["global_batch_size"]["default"] == "64"
        assert spec["lora_rank"]["default"] == "32"
        assert spec["global_batch_size"]["default"] != "16"

    def test_an_override_outside_the_pinned_recipes_limits_is_refused_at_construction(self):
        with pytest.raises(ValueError, match="must be <= 4"):
            _sft_trainer(_session(), recipe_name=SECOND, hyperparameters={"max_epochs": 5})

    def test_an_option_only_the_other_recipe_has_is_refused(self):
        with pytest.raises(AttributeError):
            _sft_trainer(_session(), recipe_name=SECOND, hyperparameters={"learning_rate": 0.1})

    def test_assignment_after_construction_reaches_the_job(self):
        session = _session()
        trainer = _sft_trainer(session, recipe_name=SECOND)

        trainer.hyperparameters.max_epochs = 2
        spec = _launch(trainer, session)

        assert spec["max_epochs"]["default"] == "2"

    def test_serverless_ignores_recipe_name_for_its_options(self):
        session = _session()
        with (
            _fake_hub(*HUB_RECIPES),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
            patch(
                "sagemaker.train.sft_trainer._resolve_model_and_name", return_value=(MODEL, MODEL)
            ),
            patch("sagemaker.train.sft_trainer._validate_eula_for_gated_model", return_value=False),
            patch(
                "sagemaker.train.sft_trainer._validate_and_resolve_model_package_group",
                return_value="grp",
            ),
        ):
            trainer = SFTTrainer(
                model=MODEL,
                model_package_group="grp",
                recipe_name=SECOND,
                sagemaker_session=session,
                role=ROLE,
            )

        assert trainer.hyperparameters.to_spec_dict() == SPECS[FIRST]
