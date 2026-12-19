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
"""Serverful review fixes: per-entry instance counts, the SMHP enums of a pinned recipe,
the ``mlflow_run_id`` placeholder, and the pipeline-definition warning."""

from __future__ import absolute_import

import io
import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from sagemaker.core.shapes.shapes import InstancePreference
from sagemaker.core.training.configs import TrainingJobCompute
from sagemaker.train.common_utils import finetune_utils

from .test_serverful_recipe_and_compute import (
    LLMFT,
    LLMFT_TYPES,
    MLFLOW_APP,
    VERL,
    _capture,
    _fake_hub,
    _g7,
    _recipe,
    _Trainer,
)

LLMFT_PINNED = "llmft_deepseek_pinned_seq8k_gpu_sft_lora"
PINNED_TYPES = ["ml.g5.12xlarge", "ml.g5.48xlarge"]
PLACEHOLDER = "mlflow:\n  run_id: '{{mlflow_run_id}}'\n"


def _recipe_with_spec(name=VERL):
    recipe = _recipe(name)
    recipe["SmtjOverrideParamsS3Uri"] = f"s3://bucket/{name}_override.json"
    return recipe


def _prefs(*entries):
    return TrainingJobCompute(
        instance_preferences=[
            InstancePreference(instance_type=t, instance_count=c) for t, c in entries
        ]
    )


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


class TestPerEntryInstanceCounts:
    """Comment 4624632276: counts come from the entries, not the unset job-level count."""

    MIXED = (("ml.p4d.24xlarge", 1), ("ml.g5.12xlarge", 2), ("ml.g5.2xlarge", 8))

    def test_no_misleading_none_warning_when_every_entry_has_a_count(self, caplog):
        with caplog.at_level(logging.WARNING):
            _capture(_prefs(*self.MIXED), hub_recipes=[_recipe(VERL)], smhp_replicas=[1, 2, 8])

        assert not [w for w in _warnings(caplog) if "Instance count" in w]

    def test_each_entrys_count_is_validated_and_named(self, caplog):
        with caplog.at_level(logging.WARNING):
            _capture(_prefs(*self.MIXED), hub_recipes=[_recipe(VERL)], smhp_replicas=[1, 2])

        counts = [w for w in _warnings(caplog) if "Instance count" in w]
        assert len(counts) == 1 and "'8'" in counts[0]

    def test_a_repeated_count_is_checked_once(self, caplog):
        entries = (("ml.p4d.24xlarge", 4), ("ml.g5.12xlarge", 4), ("ml.g5.2xlarge", 4))
        with caplog.at_level(logging.WARNING):
            _capture(_prefs(*entries), hub_recipes=[_recipe(VERL)], smhp_replicas=[1])

        assert len([w for w in _warnings(caplog) if "Instance count" in w]) == 1

    def test_a_shared_job_level_count_is_used_for_entries_without_one(self, caplog):
        compute = TrainingJobCompute(
            instance_count=2,
            instance_preferences=[
                InstancePreference(instance_type="ml.p4d.24xlarge"),
                InstancePreference(instance_type="ml.g5.12xlarge"),
            ],
        )
        with caplog.at_level(logging.WARNING):
            _capture(compute, hub_recipes=[_recipe(VERL)], smhp_replicas=[1])

        counts = [w for w in _warnings(caplog) if "Instance count" in w]
        assert len(counts) == 1 and "'2'" in counts[0]

    def test_replicas_follow_the_entry_the_recipe_is_rendered_from(self):
        trainer_replicas = {}
        original = _Trainer._validate_instance_counts

        def _spy(self, counts, session, compute):
            result = original(self, counts, session, compute)
            trainer_replicas["counts"] = list(counts)
            return result

        with patch.object(_Trainer, "_validate_instance_counts", _spy):
            _capture(_prefs(*self.MIXED), hub_recipes=[_recipe(VERL)], smhp_replicas=[1, 2, 8])

        assert trainer_replicas["counts"] == [1, 2, 8]

    def test_the_request_carries_every_entry_with_its_own_count(self):
        request, _ = _capture(_prefs(*self.MIXED), hub_recipes=[_recipe(VERL)])

        assert [
            (p["InstanceType"], p["InstanceCount"])
            for p in request["ResourceConfig"]["InstancePreferences"]
        ] == list(self.MIXED)

    def test_the_single_instance_form_still_checks_its_count(self, caplog):
        with caplog.at_level(logging.WARNING):
            _capture(_g7(count=3), hub_recipes=[_recipe(VERL)], smhp_replicas=[1, 2])

        counts = [w for w in _warnings(caplog) if "Instance count" in w]
        assert len(counts) == 1 and "'3'" in counts[0]


class TestSmhpEnumsFollowTheRecipe:
    """Comment 4624632284: the SMHP enums describe the default recipe, not a pinned one."""

    HUB = [_recipe(LLMFT, LLMFT_TYPES), _recipe(LLMFT_PINNED, PINNED_TYPES)]

    def _spy_instance_check(self):
        calls = []
        original = _Trainer._validate_instance_type

        def _spy(trainer, instance_type, session):
            calls.append(instance_type)
            return original(trainer, instance_type, session)

        return calls, patch.object(_Trainer, "_validate_instance_type", _spy)

    def test_a_pinned_recipe_is_not_checked_against_the_default_recipes_enum(self):
        compute = TrainingJobCompute(instance_type="ml.g5.12xlarge", instance_count=1)
        calls, spy = self._spy_instance_check()

        with spy:
            request, lookups = _capture(
                compute,
                hub_recipes=self.HUB,
                smhp_instance_types=LLMFT_TYPES,
                recipe_name=LLMFT_PINNED,
            )

        assert calls == []
        assert lookups["recipe_name"] == LLMFT_PINNED
        assert request["ResourceConfig"]["InstanceType"] == "ml.g5.12xlarge"

    def test_a_pinned_recipe_is_still_checked_against_its_own_hub_list(self):
        compute = TrainingJobCompute(instance_type="ml.p5.48xlarge", instance_count=1)

        with pytest.raises(ValueError, match="does not support instance types"):
            _capture(
                compute,
                hub_recipes=self.HUB,
                smhp_instance_types=LLMFT_TYPES,
                recipe_name=LLMFT_PINNED,
            )

    def test_the_default_recipe_keeps_the_smhp_enum_check(self):
        compute = TrainingJobCompute(instance_type="ml.p5.48xlarge", instance_count=1)
        calls, spy = self._spy_instance_check()

        with spy:
            _capture(compute, hub_recipes=self.HUB, smhp_instance_types=LLMFT_TYPES)

        assert calls == ["ml.p5.48xlarge"]

    def test_the_default_recipe_still_refuses_an_instance_outside_the_enum(self):
        only = [_recipe(LLMFT, ["ml.g5.12xlarge"])]

        with pytest.raises(ValueError, match="not supported"):
            _capture(
                TrainingJobCompute(instance_type="ml.g5.12xlarge", instance_count=1),
                hub_recipes=only,
                smhp_instance_types=LLMFT_TYPES,
            )

    def test_a_pinned_recipe_does_not_take_the_default_recipes_replicas_enum(self, caplog):
        compute = TrainingJobCompute(instance_type="ml.g5.12xlarge", instance_count=4)

        with caplog.at_level(logging.WARNING):
            _capture(
                compute,
                hub_recipes=self.HUB,
                smhp_replicas=[1, 2],
                recipe_name=LLMFT_PINNED,
            )

        assert not [w for w in _warnings(caplog) if "Instance count" in w]

    def test_a_pinned_recipe_logs_no_missing_enum_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            _capture(
                TrainingJobCompute(instance_type="ml.g5.12xlarge", instance_count=1),
                hub_recipes=self.HUB,
                recipe_name=LLMFT_PINNED,
            )

        assert not [w for w in _warnings(caplog) if "enum" in w]


class TestMlflowRunIdPlaceholder:
    """Comment 4624632289: the run id reaches a recipe that has the placeholder, and a recipe
    without it says so."""

    def _run(self, caplog, recipe_extra="", **kwargs):
        with caplog.at_level(logging.WARNING):
            return _capture(
                _g7(),
                hub_recipes=[_recipe(VERL)],
                recipe_extra=recipe_extra,
                mlflow_resource_arn=MLFLOW_APP,
                mlflow_experiment_name="exp",
                mlflow_run_name="run-1",
                **kwargs,
            )

    def test_a_template_without_the_placeholder_warns_that_the_run_id_is_lost(self, caplog):
        self._run(caplog, mlflow_experiment_id="12", mlflow_run_id="abc")

        assert [w for w in _warnings(caplog) if "no {{mlflow_run_id}} placeholder" in w]

    def test_a_template_with_the_placeholder_does_not_warn(self, caplog):
        self._run(caplog, recipe_extra=PLACEHOLDER, mlflow_experiment_id="12", mlflow_run_id="abc")

        assert not [w for w in _warnings(caplog) if "placeholder" in w]

    def test_without_a_run_id_there_is_nothing_to_warn_about(self, caplog):
        self._run(caplog)

        assert not [w for w in _warnings(caplog) if "placeholder" in w]

    def test_the_override_spec_always_declares_mlflow_run_id(self):
        spec_without = {"learning_rate": {"type": "float", "default": 0.001}}
        session = MagicMock()
        session.boto_session.region_name = "us-west-2"
        session.boto_session.client.return_value.get_object.return_value = {
            "Body": io.BytesIO(json.dumps(spec_without).encode())
        }
        with (
            _fake_hub(_recipe_with_spec()),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
        ):
            _, spec = finetune_utils._get_recipe_entry_and_override_spec(
                model_name="deepseek-llm-r1-distill-qwen-1-5b",
                customization_technique="SFT",
                training_type="LORA",
                sagemaker_session=session,
            )
        # A recipe whose template has the placeholder but whose spec omits it would otherwise
        # fail with "unresolved placeholders" for a job that has no pre-created run.
        assert spec["mlflow_run_id"] == {"default": "", "type": "string"}

    def test_a_declared_mlflow_run_id_keeps_its_own_spec(self):
        declared = {"mlflow_run_id": {"type": "string", "default": "", "description": "x"}}
        session = MagicMock()
        session.boto_session.region_name = "us-west-2"
        session.boto_session.client.return_value.get_object.return_value = {
            "Body": io.BytesIO(json.dumps(declared).encode())
        }
        with (
            _fake_hub(_recipe_with_spec()),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
        ):
            _, spec = finetune_utils._get_recipe_entry_and_override_spec(
                model_name="deepseek-llm-r1-distill-qwen-1-5b",
                customization_technique="SFT",
                training_type="LORA",
                sagemaker_session=session,
            )

        assert spec["mlflow_run_id"]["description"] == "x"


class TestPipelineRunIdWarning:
    """Comment 4624632292: a pre-created run id is fixed into the pipeline definition."""

    def test_a_run_id_under_a_pipeline_session_warns(self, caplog):
        with caplog.at_level(logging.WARNING):
            _capture(
                _g7(),
                hub_recipes=[_recipe(VERL)],
                mlflow_resource_arn=MLFLOW_APP,
                mlflow_experiment_name="exp",
                mlflow_run_name="run-1",
                mlflow_experiment_id="12",
                mlflow_run_id="abc123",
            )

        warned = [w for w in _warnings(caplog) if "pipeline definition" in w]
        assert len(warned) == 1 and "abc123" in warned[0]

    def test_no_run_id_means_no_pipeline_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            _capture(
                _g7(),
                hub_recipes=[_recipe(VERL)],
                mlflow_resource_arn=MLFLOW_APP,
                mlflow_experiment_name="exp",
                mlflow_run_name="run-1",
            )

        assert not [w for w in _warnings(caplog) if "pipeline definition" in w]

    def test_the_trainers_document_the_pipeline_behavior(self):
        from sagemaker.train.dpo_trainer import DPOTrainer
        from sagemaker.train.rlaif_trainer import RLAIFTrainer
        from sagemaker.train.rlvr_trainer import RLVRTrainer
        from sagemaker.train.sft_trainer import SFTTrainer

        for trainer_cls in (SFTTrainer, DPOTrainer, RLVRTrainer, RLAIFTrainer):
            assert "pipeline definition" in trainer_cls.__doc__


class TestNamesOnlyMlflow:
    """Comment 4624632297: an MLflow app and names without a run id do not link the job."""

    def _run(self, caplog, model_name=None, **kwargs):
        with caplog.at_level(logging.WARNING):
            return _capture(
                _g7(),
                hub_recipes=[_recipe(VERL)],
                mlflow_resource_arn=MLFLOW_APP,
                mlflow_experiment_name="exp",
                mlflow_run_name="run-1",
                **kwargs,
            )

    def test_names_without_a_run_id_warn_that_the_job_is_not_linked(self, caplog):
        self._run(caplog)

        warned = [w for w in _warnings(caplog) if "without mlflow_run_id" in w]
        assert len(warned) == 1 and "'run-1'" in warned[0] and "nothing ties" in warned[0]

    def test_a_run_id_does_not_warn(self, caplog):
        self._run(caplog, mlflow_experiment_id="12", mlflow_run_id="abc")

        assert not [w for w in _warnings(caplog) if "without mlflow_run_id" in w]

    def test_no_app_does_not_warn(self, caplog):
        with caplog.at_level(logging.WARNING):
            _capture(_g7(), hub_recipes=[_recipe(VERL)])

        assert not [w for w in _warnings(caplog) if "without mlflow_run_id" in w]

    def test_the_trainers_document_that_a_run_is_needed_for_the_link(self):
        from sagemaker.train.dpo_trainer import DPOTrainer
        from sagemaker.train.rlaif_trainer import RLAIFTrainer
        from sagemaker.train.rlvr_trainer import RLVRTrainer
        from sagemaker.train.sft_trainer import SFTTrainer

        for trainer_cls in (SFTTrainer, DPOTrainer, RLVRTrainer, RLAIFTrainer):
            assert "created in advance in" in trainer_cls.__doc__


class TestInstancePreferencesRecipeRendering:
    """Comment 4624632264: the recipe is rendered once, from the first entry, and a mixed list
    of shapes still goes to the service whole."""

    MIXED = (("ml.p4d.24xlarge", 1), ("ml.g5.12xlarge", 2), ("ml.g5.2xlarge", 8))

    def test_a_mixed_list_reaches_the_request_whole_and_in_order(self):
        request, _ = _capture(_prefs(*self.MIXED), hub_recipes=[_recipe(VERL)])

        assert [
            (p["InstanceType"], p["InstanceCount"])
            for p in request["ResourceConfig"]["InstancePreferences"]
        ] == list(self.MIXED)
        assert "InstanceType" not in request["ResourceConfig"]

    def test_the_rendered_recipe_does_not_depend_on_which_entry_comes_first(self):
        rendered = []

        def _render(content, spec):
            rendered.append({k: v.get("default") for k, v in spec.items() if isinstance(v, dict)})
            return content

        reordered = tuple(reversed(self.MIXED))
        for entries in (self.MIXED, reordered):
            with patch(
                "sagemaker.train.common_utils.finetune_utils._render_recipe_placeholders",
                side_effect=_render,
            ):
                _capture(_prefs(*entries), hub_recipes=[_recipe(VERL)])

        assert rendered[0] == rendered[1]

    def test_the_trainers_document_how_a_mixed_list_is_rendered(self):
        from sagemaker.train.dpo_trainer import DPOTrainer
        from sagemaker.train.rlaif_trainer import RLAIFTrainer
        from sagemaker.train.rlvr_trainer import RLVRTrainer
        from sagemaker.train.sft_trainer import SFTTrainer

        for trainer_cls in (SFTTrainer, DPOTrainer, RLVRTrainer, RLAIFTrainer):
            assert "rendered once, from the first entry" in trainer_cls.__doc__
