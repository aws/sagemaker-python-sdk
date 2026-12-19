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
"""Serverful (SMTJ) trainers: recipe selection, instance preferences, MLflow link, tags.

Each test names the behavior it covers (SDK1-SDK10 in the serverful PySDK brief). The Hub
document is faked, so recipe selection runs for real; the captured ``CreateTrainingJob``
request is what the service would receive.
"""

from __future__ import absolute_import

from unittest.mock import MagicMock, patch

import pytest

from sagemaker.core.shapes import shapes
from sagemaker.core.shapes.shapes import InstancePreference
from sagemaker.core.training.configs import TrainingJobCompute
from sagemaker.core.workflow.pipeline_context import PipelineSession, runnable_by_pipeline
from sagemaker.core.workflow.utilities import execute_job_functions
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.common_utils import finetune_utils
from sagemaker.train.common_utils.finetune_utils import (
    resolve_serverful_recipe,
    _select_smtj_recipe,
)
from sagemaker.train.dpo_trainer import DPOTrainer
from sagemaker.train.rlvr_trainer import RLVRTrainer
from sagemaker.train.sft_trainer import SFTTrainer

ROLE = "arn:aws:iam::123456789012:role/Role"
MLFLOW_APP = "arn:aws:sagemaker:us-west-2:123456789012:mlflow-app/app-ABC"
LLMFT = "llmft_deepseek_r1_distilled_qwen_1_5b_seq4k_gpu_sft_lora"
VERL = "verl-sft-deepseek-r1-distilled-qwen-1-5b-g6-48xl-4k-tt-lora"
LLMFT_TYPES = ["ml.p4d.24xlarge", "ml.p4de.24xlarge", "ml.p5.48xlarge"]


def _recipe(name, instance_types=None, peft="LORA", subscription=False):
    entry = {
        "CustomizationTechnique": "SFT",
        "Name": name,
        "Peft": peft,
        "IsSubscriptionModel": subscription,
        "SmtjRecipeTemplateS3Uri": f"s3://bucket/{name}.yaml",
        "SmtjImageUri": f"123.dkr.ecr.us-west-2.amazonaws.com/{name}:latest",
    }
    if instance_types is not None:
        entry["SupportedInstanceTypes"] = instance_types
    return entry


def _hub_document(*recipes):
    return {"hub_content_document": {"RecipeCollection": list(recipes)}}


# Hub order matters: the LLMFT recipe comes first, as on the prod hub (3.9.0). The recipe is
# chosen from the model and technique, so the first match wins unless ``recipe_name`` is given.
BOTH_FAMILIES = [_recipe(LLMFT, LLMFT_TYPES), _recipe(VERL, ["ml.g5.48xlarge", "ml.g6.48xlarge"])]


def _fake_hub(*recipes):
    return patch.object(
        finetune_utils, "_get_hub_content_metadata", return_value=_hub_document(*recipes)
    )


def _resolve(instance_types, recipe_name=None, recipes=BOTH_FAMILIES):
    with (
        _fake_hub(*recipes),
        patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
    ):
        return resolve_serverful_recipe(
            model_name="deepseek-llm-r1-distill-qwen-1-5b",
            customization_technique="SFT",
            training_type="LORA",
            sagemaker_session=MagicMock(),
            instance_types=instance_types,
            recipe_name=recipe_name,
        )


class TestRecipeSelection:
    """SDK1, SDK2: the recipe comes from model and technique, never from the instance."""

    @pytest.mark.parametrize(
        "instance_type", ["ml.p4d.24xlarge", "ml.p5.48xlarge", "ml.p4de.24xlarge"]
    )
    def test_sdk1_the_same_recipe_is_chosen_whatever_the_named_instance(self, instance_type):
        recipe, family = _resolve([instance_type])

        assert (recipe["Name"], family) == (LLMFT, "llmft")

    def test_sdk1_the_choice_follows_hub_order_not_the_instance(self):
        reordered = list(reversed(BOTH_FAMILIES))

        recipe, family = _resolve(["ml.g5.48xlarge"], recipes=reordered)

        assert (recipe["Name"], family) == (VERL, "verl")

    def test_sdk1_no_instance_gives_the_same_recipe_as_a_named_one(self):
        without_instance, _ = _resolve([])
        with_instance, _ = _resolve(["ml.p4d.24xlarge"])

        assert without_instance["Name"] == with_instance["Name"] == LLMFT

    def test_sdk1_an_explicit_recipe_wins_over_hub_order(self):
        recipe, family = _resolve(["ml.g5.48xlarge"], recipe_name=VERL)

        assert (recipe["Name"], family) == (VERL, "verl")

    def test_sdk1_an_explicit_recipe_is_still_checked_against_the_named_instance(self):
        with pytest.raises(ValueError, match="does not support instance types"):
            _resolve(["ml.g7.2xlarge"], recipe_name=LLMFT)

    def test_sdk1_the_default_selection_is_the_first_match(self):
        picked = _select_smtj_recipe(BOTH_FAMILIES, "LORA")

        assert picked["Name"] == LLMFT

    def test_sdk2_a_named_instance_outside_the_recipe_lists_the_recipes_instances(self):
        with pytest.raises(ValueError) as error:
            _resolve(["ml.g7.2xlarge"], recipes=[_recipe(LLMFT, LLMFT_TYPES)])

        message = str(error.value)
        assert "ml.g7.2xlarge" in message and LLMFT in message
        assert all(instance in message for instance in LLMFT_TYPES)
        assert "recipe_name" in message

    def test_sdk2_a_named_recipe_that_does_not_exist_lists_the_available_ones(self):
        with pytest.raises(ValueError, match="Available recipes") as error:
            _resolve(["ml.p4d.24xlarge"], recipe_name="nope")

        assert LLMFT in str(error.value) and VERL in str(error.value)

    def test_the_chosen_recipe_must_support_every_preference(self):
        # The recipe is LLMFT whatever the first entry; the second entry is outside its list.
        with pytest.raises(ValueError, match="ml.g7.2xlarge"):
            _resolve(["ml.p4d.24xlarge", "ml.g7.2xlarge"])

    def test_a_verl_recipes_hub_list_is_a_tested_set_not_a_limit(self):
        recipe, _ = _resolve(["ml.g7.2xlarge"], recipes=[_recipe(VERL, ["ml.g5.48xlarge"])])

        assert recipe["Name"] == VERL

    def test_supported_types_given_as_a_string_are_parsed(self):
        recipe, _ = _resolve(["ml.p5.48xlarge"], recipes=[_recipe(LLMFT, str(LLMFT_TYPES))])

        assert recipe["Name"] == LLMFT

    def test_the_family_comes_from_the_recipe_name_prefix(self):
        assert finetune_utils._recipe_family({"Name": "verl-grpo-x"}) == "verl"
        assert finetune_utils._recipe_family({"Name": "llmft_x"}) == "llmft"
        assert finetune_utils._recipe_family({"Name": "x", "SmtjImageUri": "r:verl-v1"}) == "verl"
        assert finetune_utils._recipe_family({"Name": "nova-lite-sft"}) is None

    def test_list_serverful_recipes_reports_family_and_instances(self):
        with (
            _fake_hub(*BOTH_FAMILIES, _recipe("verl-full", peft=None)),
            patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
        ):
            listed = finetune_utils.list_serverful_recipes(
                "deepseek-llm-r1-distill-qwen-1-5b", "SFT", "LORA", MagicMock()
            )

        assert [(r["name"], r["family"], r["supported_instance_types"]) for r in listed] == [
            (LLMFT, "llmft", LLMFT_TYPES),
            (VERL, "verl", ["ml.g5.48xlarge", "ml.g6.48xlarge"]),
        ]
        assert all(r["technique"] == "SFT" and r["training_type"] == "LORA" for r in listed)


class _Trainer(BaseTrainer):
    """A serverful trainer that builds a pipeline step, so the request can be inspected."""

    _customization_technique = "SFT"

    def __init__(
        self,
        compute,
        session,
        mlflow_resource_arn=None,
        mlflow_experiment_name=None,
        mlflow_run_name=None,
        **kwargs,
    ):
        super().__init__(sagemaker_session=session, **kwargs)
        self._model_name = "deepseek-llm-r1-distill-qwen-1-5b"
        self.training_type = "LORA"
        self.role = ROLE
        self.compute = compute
        self.training_dataset = "s3://my-bucket/data/train/"
        self.validation_dataset = None
        self.networking = None
        self.stopping_condition = None
        self.base_job_name = "sft"
        self.s3_output_path = None
        self.mlflow_resource_arn = mlflow_resource_arn
        self.mlflow_experiment_name = mlflow_experiment_name
        self.mlflow_run_name = mlflow_run_name
        self.hyperparameters = MagicMock()
        self.hyperparameters._specs = {}
        self.hyperparameters._user_set = None
        self.hyperparameters.to_dict.return_value = {}

    @runnable_by_pipeline
    def train(self, **kwargs):
        return self._train_serverful_smtj(**kwargs)


def _pipeline_session():
    session = PipelineSession.__new__(PipelineSession)
    session._context = None
    session.boto_session = MagicMock()
    session.boto_session.region_name = "us-west-2"
    session._region_name = "us-west-2"
    session.sagemaker_config = {}
    session.default_bucket = lambda: "bucket"
    session.default_bucket_prefix = None
    session.upload_data = MagicMock(return_value="s3://bucket/recipe")
    return session


def _recipe_yaml(model_type):
    return (
        "run:\n"
        "  name: sft\n"
        f"  model_type: {model_type}\n"
        "training_config:\n"
        "  learning_rate: 0.0002\n"
        "trainer:\n"
        "  num_nodes: 1\n"
    )


def _capture(
    compute,
    hub_recipes=BOTH_FAMILIES,
    smhp_instance_types=None,
    smhp_replicas=None,
    recipe_extra="",
    **trainer_kwargs,
):
    """Run the serverful path under a PipelineSession; return (request, recipe lookups)."""
    session = _pipeline_session()
    trainer = _Trainer(compute, session, **trainer_kwargs)
    lookups = {}

    def _download(bucket, key, path):
        with open(path, "w") as f:
            f.write(
                _recipe_yaml("verl" if key.startswith("verl") else "llm_finetuning_aws")
                + recipe_extra
            )

    session.boto_session.client.return_value.download_file.side_effect = _download

    def _recipe_uri(**kwargs):
        lookups["recipe_name"] = kwargs.get("recipe_name")
        return f"s3://bucket/{kwargs.get('recipe_name')}.yaml"

    def _override_spec(**kwargs):
        lookups["override_recipe_name"] = kwargs.get("recipe_name")
        return lookups.setdefault("spec", {})

    def _image(**kwargs):
        lookups["image_recipe_name"] = kwargs.get("recipe_name")
        return "123.dkr.ecr.us-west-2.amazonaws.com/image:latest"

    with (
        _fake_hub(*hub_recipes),
        patch.object(finetune_utils, "get_sagemaker_hub_name", return_value="hub"),
        patch(
            "sagemaker.train.defaults.resolve_and_validate_role",
            return_value=ROLE,
        ),
        patch("sagemaker.train.base_trainer.get_recipe_s3_uri", side_effect=_recipe_uri),
        patch("sagemaker.train.base_trainer.get_training_image", side_effect=_image),
        patch(
            "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec",
            side_effect=_override_spec,
        ),
        patch("sagemaker.train.base_trainer._validate_hyperparameter_values"),
        patch(
            "sagemaker.train.base_trainer._get_smhp_instance_type_enum",
            return_value=smhp_instance_types,
        ),
        patch("sagemaker.train.base_trainer._get_smhp_replicas_enum", return_value=smhp_replicas),
        patch("sagemaker.train.base_trainer.validate_data_path_exists"),
    ):
        execute_job_functions(trainer.train())
    return session.context.args, lookups


def _g7(count=1):
    return TrainingJobCompute(instance_type="ml.g7.2xlarge", instance_count=count)


def _recipe_names(lookups):
    return {k: v for k, v in lookups.items() if k != "spec"}


class TestRecipeInTheJob:
    """SDK1 at the trainer level: one recipe drives the template, spec, image and request."""

    def test_the_default_recipe_is_used_everywhere_whatever_the_instance(self):
        compute = TrainingJobCompute(instance_type="ml.p4d.24xlarge", instance_count=1)

        request, lookups = _capture(compute, smhp_instance_types=LLMFT_TYPES)

        assert _recipe_names(lookups) == {
            "recipe_name": LLMFT,
            "override_recipe_name": LLMFT,
            "image_recipe_name": LLMFT,
        }
        assert request["ResourceConfig"]["InstanceType"] == "ml.p4d.24xlarge"

    def test_a_pinned_recipe_decides_and_the_named_instance_follows(self):
        request, lookups = _capture(_g7(), recipe_name=VERL, smhp_instance_types=LLMFT_TYPES)

        assert set(_recipe_names(lookups).values()) == {VERL}
        assert request["ResourceConfig"]["InstanceType"] == "ml.g7.2xlarge"

    def test_a_named_instance_outside_the_default_recipe_is_refused_with_the_way_out(self):
        with pytest.raises(ValueError, match="recipe_name"):
            _capture(_g7(), smhp_instance_types=LLMFT_TYPES)

    def test_the_llmft_enum_check_still_applies_to_llmft_recipes(self):
        compute = TrainingJobCompute(instance_type="ml.p5.48xlarge", instance_count=1)
        _, lookups = _capture(compute, smhp_instance_types=LLMFT_TYPES)

        assert lookups["recipe_name"] == LLMFT

        only_llmft = [_recipe(LLMFT, ["ml.g5.12xlarge"])]
        with pytest.raises(ValueError, match="not supported"):
            _capture(
                TrainingJobCompute(instance_type="ml.g5.12xlarge", instance_count=1),
                hub_recipes=only_llmft,
                smhp_instance_types=LLMFT_TYPES,
            )

    def test_an_explicit_recipe_name_reaches_every_lookup(self):
        compute = TrainingJobCompute(instance_type="ml.p4d.24xlarge", instance_count=1)

        _, lookups = _capture(compute, recipe_name=VERL)

        assert set(_recipe_names(lookups).values()) == {VERL}


def _preferences():
    return [
        InstancePreference(
            instance_type="ml.p4d.24xlarge",
            instance_count=2,
            training_plan_arns=["arn:aws:sagemaker:us-west-2:123456789012:training-plan/plan"],
        ),
        InstancePreference(instance_type="ml.g5.48xlarge", instance_count=1),
        InstancePreference(instance_type="ml.g7.2xlarge", instance_count=1),
    ]


class TestInstancePreferences:
    """SDK3, SDK4."""

    def test_sdk3_preferences_reach_the_request_in_order_with_their_own_counts(self):
        compute = TrainingJobCompute(instance_preferences=_preferences())

        request, lookups = _capture(compute, hub_recipes=[_recipe(VERL)])

        resource = request["ResourceConfig"]
        assert "InstanceType" not in resource
        assert [
            (p["InstanceType"], p["InstanceCount"]) for p in resource["InstancePreferences"]
        ] == [("ml.p4d.24xlarge", 2), ("ml.g5.48xlarge", 1), ("ml.g7.2xlarge", 1)]
        assert resource["InstancePreferences"][0]["TrainingPlanArns"] == [
            "arn:aws:sagemaker:us-west-2:123456789012:training-plan/plan"
        ]
        assert "TrainingPlanArns" not in resource["InstancePreferences"][1]
        assert lookups["recipe_name"] == VERL

    def test_sdk3_a_shared_count_is_kept_at_the_top_level(self):
        compute = TrainingJobCompute(
            instance_count=1,
            instance_preferences=[
                InstancePreference(instance_type="ml.g5.48xlarge"),
                InstancePreference(instance_type="ml.g7.2xlarge"),
            ],
        )

        request, _ = _capture(compute, hub_recipes=[_recipe(VERL)])

        assert request["ResourceConfig"]["InstanceCount"] == 1
        assert len(request["ResourceConfig"]["InstancePreferences"]) == 2

    def test_sdk3_six_preferences_are_rejected_before_any_lookup(self):
        types = [f"ml.g7.{size}" for size in ("2xlarge", "4xlarge", "8xlarge", "12xlarge")]
        types += ["ml.g7e.2xlarge", "ml.g7e.4xlarge"]
        compute = TrainingJobCompute(
            instance_preferences=[
                InstancePreference(instance_type=t, instance_count=1) for t in types
            ]
        )

        with pytest.raises(ValueError, match="at most 5"):
            _capture(compute)

    def test_sdk3_five_preferences_are_accepted(self):
        types = ["ml.g7.2xlarge", "ml.g7.4xlarge", "ml.g7.8xlarge", "ml.g7e.2xlarge"]
        types += ["ml.g7e.4xlarge"]
        compute = TrainingJobCompute(
            instance_preferences=[
                InstancePreference(instance_type=t, instance_count=1) for t in types
            ]
        )

        request, _ = _capture(compute, hub_recipes=[_recipe(VERL)])

        assert len(request["ResourceConfig"]["InstancePreferences"]) == 5

    def test_sdk3_llmft_recipe_that_misses_a_preference_is_refused(self):
        compute = TrainingJobCompute(
            instance_preferences=[
                InstancePreference(instance_type="ml.p4d.24xlarge", instance_count=1),
                InstancePreference(instance_type="ml.g7.2xlarge", instance_count=1),
            ]
        )

        with pytest.raises(ValueError, match="ml.g7.2xlarge"):
            _capture(compute, hub_recipes=[_recipe(LLMFT, LLMFT_TYPES)])

    def test_sdk4_instance_type_together_with_preferences_is_rejected(self):
        with pytest.raises(ValueError, match="mutually exclusive with instance_type"):
            TrainingJobCompute(
                instance_type="ml.g7.2xlarge",
                instance_preferences=[
                    InstancePreference(instance_type="ml.g7.2xlarge", instance_count=1)
                ],
            )

    def test_sdk4_preferences_without_a_count_anywhere_are_rejected(self):
        with pytest.raises(ValueError):
            TrainingJobCompute(
                instance_preferences=[InstancePreference(instance_type="ml.g7.2xlarge")]
            )


MLFLOW_KEYS = {
    "SageMaker.MlflowResourceArn",
    "SageMaker.MlflowExperimentId",
    "SageMaker.MlflowExperimentName",
    "SageMaker.MlflowRunId",
    "SageMaker.MlflowRunName",
}


def _mlflow_keys(request):
    return {k for k in request["HyperParameters"] if k.startswith("SageMaker.")}


class TestMlflowLink:
    """SDK5: the ``SageMaker.Mlflow*`` hyperparameters, original names, all five keys."""

    def test_sdk5_all_five_keys_reach_the_request_unchanged(self):
        request, _ = _capture(
            _g7(),
            hub_recipes=[_recipe(VERL)],
            mlflow_resource_arn=MLFLOW_APP,
            mlflow_experiment_name="exp",
            mlflow_run_name="run-1",
            mlflow_experiment_id="12",
            mlflow_run_id="abc123",
        )

        assert _mlflow_keys(request) == MLFLOW_KEYS
        assert request["HyperParameters"]["SageMaker.MlflowRunId"] == "abc123"
        assert request["HyperParameters"]["SageMaker.MlflowExperimentId"] == "12"
        assert request["HyperParameters"]["SageMaker.MlflowResourceArn"] == MLFLOW_APP
        assert request["HyperParameters"]["SageMaker.MlflowExperimentName"] == "exp"
        assert request["HyperParameters"]["SageMaker.MlflowRunName"] == "run-1"

    def test_sdk5_the_run_id_is_rendered_into_the_recipe_placeholder(self):
        _, lookups = _capture(
            _g7(),
            hub_recipes=[_recipe(VERL)],
            mlflow_resource_arn=MLFLOW_APP,
            mlflow_experiment_name="exp",
            mlflow_run_name="run-1",
            mlflow_experiment_id="12",
            mlflow_run_id="abc123",
        )

        # Without this the verl recipe's ``mlflow.run_id`` stays empty and the trainer opens
        # its own run instead of the pre-created one.
        assert lookups["spec"]["mlflow_run_id"]["default"] == "abc123"
        assert lookups["spec"]["mlflow_tracking_uri"]["default"] == MLFLOW_APP

    def test_sdk5_without_a_run_id_the_placeholder_is_left_alone(self):
        _, lookups = _capture(_g7(), hub_recipes=[_recipe(VERL)], mlflow_resource_arn=MLFLOW_APP)

        assert "mlflow_run_id" not in lookups["spec"]

    def test_sdk5_without_an_app_no_mlflow_key_is_sent(self):
        request, _ = _capture(_g7(), hub_recipes=[_recipe(VERL)])

        assert not any(k.startswith("SageMaker.") for k in request.get("HyperParameters", {}))

    def test_sdk5_an_app_without_a_run_sends_the_names_only(self):
        request, _ = _capture(
            _g7(),
            hub_recipes=[_recipe(VERL)],
            mlflow_resource_arn=MLFLOW_APP,
            mlflow_experiment_name="exp",
            mlflow_run_name="run-1",
        )

        assert _mlflow_keys(request) == MLFLOW_KEYS - {
            "SageMaker.MlflowExperimentId",
            "SageMaker.MlflowRunId",
        }

    def test_sdk5_job_level_mlflow_config_is_not_sent(self):
        request, _ = _capture(
            _g7(),
            hub_recipes=[_recipe(VERL)],
            mlflow_resource_arn=MLFLOW_APP,
            mlflow_experiment_name="exp",
            mlflow_run_name="run-1",
        )

        assert "MlflowConfig" not in request

    def test_sdk5_a_nova_model_sends_no_mlflow_hyperparameters(self):
        """Nova jobs never carried the ``SageMaker.Mlflow*`` keys; they must not start to."""
        seen = {}

        def _from_recipe(**kwargs):
            seen.update(kwargs)
            return MagicMock()

        session = MagicMock()
        trainer = _Trainer(
            TrainingJobCompute(instance_type="ml.p4d.24xlarge", instance_count=1),
            session,
            mlflow_resource_arn=MLFLOW_APP,
            mlflow_experiment_name="exp",
            mlflow_run_name="run-1",
        )
        trainer._model_name = "amazon.nova-micro-v1"
        with (
            patch(
                "sagemaker.train.defaults.TrainDefaults.get_sagemaker_session", return_value=session
            ),
            patch("sagemaker.train.base_trainer.get_recipe_s3_uri", return_value="s3://b/r.yaml"),
            patch("sagemaker.train.base_trainer.get_training_image", return_value="img"),
            patch(
                "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec",
                return_value={},
            ),
            patch("sagemaker.train.base_trainer._validate_hyperparameter_values"),
            patch("sagemaker.train.base_trainer._get_smhp_instance_type_enum", return_value=None),
            patch("sagemaker.train.base_trainer._get_smhp_replicas_enum", return_value=None),
            patch("sagemaker.train.base_trainer.validate_data_path_exists"),
            patch(
                "sagemaker.train.model_trainer.ModelTrainer.from_recipe", side_effect=_from_recipe
            ),
        ):
            trainer._train_serverful_smtj(wait=False)

        assert not any(k.startswith("SageMaker.") for k in seen["hyperparameters"])

    def test_sdk5_a_run_without_an_app_is_rejected(self):
        with pytest.raises(ValueError, match="mlflow_resource_arn"):
            _capture(
                _g7(), hub_recipes=[_recipe(VERL)], mlflow_experiment_id="12", mlflow_run_id="abc"
            )

    def test_sdk5_a_run_without_its_experiment_is_rejected(self):
        with pytest.raises(ValueError, match="together"):
            _capture(
                _g7(),
                hub_recipes=[_recipe(VERL)],
                mlflow_resource_arn=MLFLOW_APP,
                mlflow_run_id="abc",
            )


class TestTags:
    """SDK9: project, domain and user-profile tags given to the trainer reach the job."""

    def test_sdk9_tags_reach_the_training_job_request(self):
        tags = [
            shapes.Tag(key="sagemaker:project-id", value="p-abc"),
            shapes.Tag(
                key="sagemaker:domain-arn", value="arn:aws:sagemaker:us-west-2:1:domain/d-x"
            ),
            shapes.Tag(
                key="sagemaker:user-profile-arn",
                value="arn:aws:sagemaker:us-west-2:1:user-profile/d-x/me",
            ),
        ]

        request, _ = _capture(_g7(), hub_recipes=[_recipe(VERL)], tags=tags)

        assert {t["Key"]: t["Value"] for t in request["Tags"]} == {
            "sagemaker:project-id": "p-abc",
            "sagemaker:domain-arn": "arn:aws:sagemaker:us-west-2:1:domain/d-x",
            "sagemaker:user-profile-arn": "arn:aws:sagemaker:us-west-2:1:user-profile/d-x/me",
        }


class TestSignatures:
    """The new parameters exist on every serverful fine-tuning trainer (SDK10 neighbors)."""

    @pytest.mark.parametrize("trainer_cls", [SFTTrainer, DPOTrainer, RLVRTrainer])
    def test_new_parameters_are_declared(self, trainer_cls):
        import inspect

        parameters = inspect.signature(trainer_cls.__init__).parameters

        for name in ("recipe_name", "mlflow_run_id", "mlflow_experiment_id"):
            assert name in parameters and parameters[name].default is None

    @pytest.mark.parametrize("trainer_cls", [SFTTrainer, DPOTrainer, RLVRTrainer])
    def test_serverless_compute_needs_none_of_them(self, trainer_cls):
        """SDK10: serverless construction and its defaults are untouched."""
        with (
            patch(
                f"{trainer_cls.__module__}._resolve_model_and_name",
                return_value=("test-model", "test-model"),
            ),
            patch(f"{trainer_cls.__module__}._get_fine_tuning_options_and_model_arn") as options,
            patch(
                f"{trainer_cls.__module__}._validate_and_resolve_model_package_group",
                return_value="grp",
            ),
            patch("sagemaker.train.defaults.TrainDefaults.get_sagemaker_session"),
        ):
            options.return_value = (MagicMock(), "arn", False)
            trainer = trainer_cls(model="test-model", model_package_group="grp")

        assert trainer.compute is None
        assert trainer.recipe_name is None
        assert trainer.mlflow_run_id is None
        assert trainer.mlflow_experiment_id is None


class TestSequenceLengthPolicy:
    """Serverful does not cap length options at the recipe's sequence length (scope #c3).

    The recipe length stays the ceiling when the caller asks (``enforce_sequence_length``)
    and always on serverless.
    """

    SPECS = {
        "dataset_max_len": {"type": "integer", "default": 4096, "min": 1024, "max": 12288},
        "max_prompt_length": {"type": "integer", "default": 2048, "min": 1, "max": 12288},
        "max_response_length": {"type": "integer", "default": 2048, "min": 1, "max": 12288},
        "learning_rate": {"type": "float", "default": 0.001, "min": 0.0, "max": 1.0},
    }

    @staticmethod
    def _trainer(compute, **kwargs):
        from sagemaker.train.common import FineTuningOptions

        trainer = _Trainer(compute, MagicMock(), **kwargs)
        trainer.hyperparameters = FineTuningOptions(
            TestSequenceLengthPolicy.SPECS, sequence_length=12288
        )
        trainer._apply_user_hyperparameters(None)
        return trainer

    def test_serverful_accepts_a_length_above_the_recipe_default(self):
        trainer = self._trainer(_g7())

        trainer.hyperparameters.dataset_max_len = 32768
        trainer.hyperparameters.max_prompt_length = 20000
        trainer.hyperparameters.max_response_length = 20000
        trainer.hyperparameters.validate_length_constraints()

        assert trainer.hyperparameters.dataset_max_len == 32768
        assert trainer.hyperparameters.to_dict()["dataset_max_len"] == "32768"

    def test_serverful_still_validates_other_options(self):
        trainer = self._trainer(_g7())

        with pytest.raises(ValueError, match="learning_rate must be <="):
            trainer.hyperparameters.learning_rate = 5.0
        with pytest.raises(ValueError, match="dataset_max_len must be an integer"):
            trainer.hyperparameters.dataset_max_len = "long"

    def test_serverful_with_enforce_keeps_the_recipe_ceiling(self):
        trainer = self._trainer(_g7(), enforce_sequence_length=True)

        with pytest.raises(ValueError, match="must be <= 12288"):
            trainer.hyperparameters.dataset_max_len = 32768
        trainer.hyperparameters.max_prompt_length = 12000
        trainer.hyperparameters.max_response_length = 12000
        with pytest.raises(ValueError, match="exceeds the recipe's supported sequence length"):
            trainer.hyperparameters.validate_length_constraints()

    def test_serverless_keeps_the_ceiling(self):
        trainer = self._trainer(None)

        with pytest.raises(ValueError, match="must be <= 12288"):
            trainer.hyperparameters.dataset_max_len = 32768

    def test_a_longer_length_reaches_the_job_request(self):
        """The value goes to the rendered recipe untouched (no clamp to the recipe default)."""
        from sagemaker.train.common import FineTuningOptions

        options = FineTuningOptions(self.SPECS, sequence_length=12288)
        trainer = _Trainer(_g7(), MagicMock())
        trainer.hyperparameters = options
        trainer._apply_user_hyperparameters(None)
        options.dataset_max_len = 32768

        assert "dataset_max_len" in options._user_set
        assert options.to_user_dict()["dataset_max_len"] == "32768"
