# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License.
"""Unit tests for BaseTrainer._train_serverful_smtj dataset channel injection.

These cover the fix that injects the resolved dataset channel mount paths into
the recipe override spec (so the rendered recipe's ``train_files`` /
``val_files`` are non-empty) and forwards the trainer ``environment`` to
``ModelTrainer.from_recipe``.
"""

import os
from unittest.mock import patch, MagicMock

import pytest
from omegaconf import OmegaConf

from sagemaker.core.training.configs import TrainingJobCompute
from sagemaker.core.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.core.workflow.pipeline_context import (
    PipelineSession,
    _StepArguments,
    runnable_by_pipeline,
)
from sagemaker.core.workflow.utilities import execute_job_functions
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.model_trainer import ModelTrainer


class _ConcreteTrainer(BaseTrainer):
    """Minimal concrete BaseTrainer for exercising _train_serverful_smtj."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = "nova-lite"
        self._customization_technique = "sft"
        self.training_type = "lora"
        self.training_dataset = None
        self.validation_dataset = None
        self.compute = MagicMock(
            instance_type="ml.p4d.24xlarge",
            instance_count=1,
            volume_size_in_gb=100,
            keep_alive_period_in_seconds=None,
            training_plan_arn=None,
        )
        self.networking = None
        self.stopping_condition = None
        self.training_image = "123.dkr.ecr.us-east-1.amazonaws.com/nova:latest"
        self.base_job_name = "nova-lite-sft"
        self.s3_output_path = None

    def train(self, *args, **kwargs):  # pragma: no cover - abstract impl
        return self._train_serverful_smtj(*args, **kwargs)


def _run_serverful(trainer, base_hyperparameters=None):
    """Invoke _train_serverful_smtj with all external boundaries mocked.

    Returns a tuple of (override_spec captured at render time, from_recipe kwargs).
    """
    captured = {}

    def _capture_render(recipe_content, override_spec):
        captured["override_spec"] = override_spec
        return recipe_content

    mock_model_trainer = MagicMock()
    mock_model_trainer._latest_training_job = MagicMock()

    mock_session = MagicMock()
    # s3 download_file is a no-op; the temp recipe file stays empty.
    mock_session.boto_session.client.return_value.download_file.return_value = None

    with (
        patch(
            "sagemaker.train.defaults.TrainDefaults.get_sagemaker_session",
            return_value=mock_session,
        ),
        patch(
            "sagemaker.train.defaults.TrainDefaults.get_role", return_value="arn:aws:iam::1:role/x"
        ),
        patch(
            "sagemaker.train.common_utils.finetune_utils.get_recipe_s3_uri",
            return_value="s3://bucket/recipe.yaml",
        ),
        patch(
            "sagemaker.train.base_trainer.get_recipe_s3_uri",
            return_value="s3://bucket/recipe.yaml",
        ),
        patch(
            "sagemaker.train.common_utils.finetune_utils.get_training_image",
            return_value="image:latest",
        ),
        patch(
            "sagemaker.train.base_trainer.get_training_image",
            return_value="image:latest",
        ),
        patch("sagemaker.train.common_utils.finetune_utils._validate_hyperparameter_values"),
        patch("sagemaker.train.base_trainer._validate_hyperparameter_values"),
        patch(
            "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec",
            return_value={},
        ),
        patch(
            "sagemaker.train.base_trainer._get_smhp_instance_type_enum",
            return_value=None,
        ),
        patch(
            "sagemaker.train.base_trainer._get_smhp_replicas_enum",
            return_value=None,
        ),
        patch(
            "sagemaker.train.common_utils.finetune_utils._render_recipe_placeholders",
            side_effect=_capture_render,
        ),
        patch(
            "sagemaker.train.model_trainer.ModelTrainer.from_recipe",
            return_value=mock_model_trainer,
        ) as mock_from_recipe,
    ):
        trainer.hyperparameters = MagicMock()
        trainer.hyperparameters._specs = {}
        trainer.hyperparameters._user_set = None
        trainer.hyperparameters.to_dict.return_value = base_hyperparameters or {}
        trainer.train(wait=False)

    return captured.get("override_spec"), mock_from_recipe.call_args.kwargs


class TestChannelMountInjection:
    """The resolved dataset paths must be injected into the recipe override spec."""

    def test_s3_prefix_maps_to_channel_directory(self):
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer.validation_dataset = "s3://my-bucket/data/val/"

        override_spec, _ = _run_serverful(trainer)

        assert override_spec["data_path"]["default"] == "/opt/ml/input/data/train"
        assert override_spec["validation_data_path"]["default"] == "/opt/ml/input/data/validation"

    def test_s3_object_key_maps_to_mounted_file(self):
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train.jsonl"
        trainer.validation_dataset = "s3://my-bucket/data/val.jsonl"

        override_spec, _ = _run_serverful(trainer)

        assert override_spec["data_path"]["default"] == "/opt/ml/input/data/train/train.jsonl"
        assert (
            override_spec["validation_data_path"]["default"]
            == "/opt/ml/input/data/validation/val.jsonl"
        )

    def test_no_validation_dataset_leaves_validation_path_unset(self):
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"

        override_spec, _ = _run_serverful(trainer)

        assert override_spec["data_path"]["default"] == "/opt/ml/input/data/train"
        assert "validation_data_path" not in override_spec

    def test_existing_spec_entry_is_updated_in_place(self):
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"

        def _capture_render(recipe_content, override_spec):
            _capture_render.spec = override_spec
            return recipe_content

        # Pre-seed the override spec with an existing data_path entry so we can
        # assert the fix mutates it (preserving type) rather than replacing it.
        with (
            patch(
                "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec",
                return_value={"data_path": {"default": "", "type": "string"}},
            ),
            patch(
                "sagemaker.train.defaults.TrainDefaults.get_sagemaker_session",
                return_value=MagicMock(),
            ),
            patch("sagemaker.train.defaults.TrainDefaults.get_role", return_value="role"),
            patch(
                "sagemaker.train.common_utils.finetune_utils.get_recipe_s3_uri",
                return_value="s3://bucket/recipe.yaml",
            ),
            patch(
                "sagemaker.train.base_trainer.get_recipe_s3_uri",
                return_value="s3://bucket/recipe.yaml",
            ),
            patch(
                "sagemaker.train.common_utils.finetune_utils.get_training_image",
                return_value="image:latest",
            ),
            patch(
                "sagemaker.train.base_trainer.get_training_image",
                return_value="image:latest",
            ),
            patch("sagemaker.train.common_utils.finetune_utils._validate_hyperparameter_values"),
            patch("sagemaker.train.base_trainer._validate_hyperparameter_values"),
            patch(
                "sagemaker.train.base_trainer._get_smhp_instance_type_enum",
                return_value=None,
            ),
            patch(
                "sagemaker.train.base_trainer._get_smhp_replicas_enum",
                return_value=None,
            ),
            patch(
                "sagemaker.train.common_utils.finetune_utils._render_recipe_placeholders",
                side_effect=_capture_render,
            ),
            patch(
                "sagemaker.train.model_trainer.ModelTrainer.from_recipe",
                return_value=MagicMock(),
            ),
        ):
            trainer.hyperparameters = MagicMock()
            trainer.hyperparameters._specs = {}
            trainer.hyperparameters._user_set = None
            trainer.hyperparameters.to_dict.return_value = {}
            trainer.train(wait=False)

        entry = _capture_render.spec["data_path"]
        assert entry == {"default": "/opt/ml/input/data/train", "type": "string"}


class TestEnvironmentForwarding:
    """The trainer environment must be forwarded to ModelTrainer.from_recipe."""

    def test_environment_passed_through(self):
        trainer = _ConcreteTrainer(environment={"FI_PROVIDER": "efa"})
        trainer.training_dataset = "s3://my-bucket/data/train/"

        _, from_recipe_kwargs = _run_serverful(trainer)

        assert from_recipe_kwargs["environment"] == {"FI_PROVIDER": "efa"}

    def test_empty_environment_forwarded_as_none(self):
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"

        _, from_recipe_kwargs = _run_serverful(trainer)

        # self.environment defaults to {} -> ``or None`` collapses to None.
        assert from_recipe_kwargs["environment"] is None


class TestOverridesAppliedToHyperparameters:
    def test_overrides_merged_into_hyperparameters(self):
        """User overrides take precedence over base hyperparameters."""
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer._overrides = {"max_epochs": 1, "name": "my-run"}
        trainer._recipe_path = "s3://bucket/recipe.yaml"

        with (
            patch.object(
                trainer,
                "get_resolved_recipe",
                return_value={"max_epochs": 1, "name": "my-run", "lr": 0.001},
            ),
            patch(
                "sagemaker.train.base_trainer.flatten_resolved_recipe",
                return_value={"max_epochs": "1", "name": "my-run", "lr": "0.001"},
            ),
        ):
            _, from_recipe_kwargs = _run_serverful(
                trainer, base_hyperparameters={"max_epochs": "10"}
            )

        hp = from_recipe_kwargs["hyperparameters"]
        assert hp["max_epochs"] == "1"  # overridden from 10 -> 1
        assert hp["name"] == "my-run"
        assert hp["lr"] == "0.001"

    def test_no_overrides_leaves_hyperparameters_unchanged(self):
        """Without overrides or recipe_path, hyperparameters stay as-is."""
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        # No _overrides or _recipe_path set

        _, from_recipe_kwargs = _run_serverful(trainer)

        # hyperparameters.to_dict() returns {} in _run_serverful, nothing merged
        assert from_recipe_kwargs["hyperparameters"] == {}

    def test_overrides_do_not_clobber_extra_hyperparameters(self):
        """Subclass extra HP should persist alongside overrides."""
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer._overrides = {"max_epochs": 5}
        trainer._recipe_path = "s3://bucket/recipe.yaml"

        # Simulate subclass injecting extra HP
        trainer._get_extra_smtj_hyperparameters = lambda: {"custom_key": "custom_val"}

        fake_resolved = {"max_epochs": 5}

        with (
            patch.object(trainer, "get_resolved_recipe", return_value=fake_resolved),
            patch(
                "sagemaker.train.base_trainer.flatten_resolved_recipe",
                return_value={"max_epochs": "5"},
            ),
        ):
            _, from_recipe_kwargs = _run_serverful(trainer)

        hp = from_recipe_kwargs["hyperparameters"]
        assert hp["max_epochs"] == "5"
        assert hp["custom_key"] == "custom_val"


class TestMlflowInjection:
    """MLflow fields must be injected into the recipe override spec for serverful SMTJ."""

    def test_mlflow_fields_injected_when_tracking_uri_set(self):
        """When mlflow_resource_arn is set, all three fields are injected into override_spec."""
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer.mlflow_resource_arn = "arn:aws:sagemaker:us-west-2:123:mlflow-tracking-server/srv"
        trainer.mlflow_experiment_name = "my-exp"
        trainer.mlflow_run_name = "my-run"

        override_spec, _ = _run_serverful(trainer)

        assert override_spec["mlflow_tracking_uri"]["default"] == (
            "arn:aws:sagemaker:us-west-2:123:mlflow-tracking-server/srv"
        )
        assert override_spec["mlflow_experiment_name"]["default"] == "my-exp"
        assert override_spec["mlflow_run_name"]["default"] == "my-run"

    def test_mlflow_names_default_to_base_job_name_when_empty(self):
        """Empty experiment/run names default to base_job_name when URI is set."""
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer.mlflow_resource_arn = "arn:aws:sagemaker:us-west-2:123:mlflow-tracking-server/srv"
        trainer.mlflow_experiment_name = None
        trainer.mlflow_run_name = None
        trainer.base_job_name = "nova-lite-sft"

        override_spec, _ = _run_serverful(trainer)

        assert override_spec["mlflow_tracking_uri"]["default"] == (
            "arn:aws:sagemaker:us-west-2:123:mlflow-tracking-server/srv"
        )
        assert override_spec["mlflow_experiment_name"]["default"] == "nova-lite-sft"
        assert override_spec["mlflow_run_name"]["default"] == "nova-lite-sft"

    def test_mlflow_not_injected_when_tracking_uri_not_set(self):
        """When no mlflow_resource_arn is set, MLflow fields are not injected."""
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer.mlflow_resource_arn = None
        trainer.mlflow_experiment_name = None
        trainer.mlflow_run_name = None

        override_spec, _ = _run_serverful(trainer)

        assert "mlflow_tracking_uri" not in override_spec
        assert "mlflow_experiment_name" not in override_spec
        assert "mlflow_run_name" not in override_spec

    def test_mlflow_partial_names_defaulted(self):
        """Only the missing name is defaulted; the provided one is preserved."""
        trainer = _ConcreteTrainer()
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer.mlflow_resource_arn = "arn:aws:sagemaker:us-west-2:123:mlflow-tracking-server/srv"
        trainer.mlflow_experiment_name = "user-experiment"
        trainer.mlflow_run_name = None
        trainer.base_job_name = "nova-lite-sft"

        override_spec, _ = _run_serverful(trainer)

        assert override_spec["mlflow_experiment_name"]["default"] == "user-experiment"
        assert override_spec["mlflow_run_name"]["default"] == "nova-lite-sft"


class TestValidateInstanceType:
    """Unit tests for BaseTrainer._validate_instance_type.

    Validates instance types against the SMHP override-spec enum, and skips
    validation (returning None) when the enum is unavailable.
    """

    def _trainer(self):
        trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
        trainer._model_name = "nova-lite"
        trainer._customization_technique = "sft"
        trainer.training_type = "lora"
        return trainer

    @patch("sagemaker.train.base_trainer._get_smhp_instance_type_enum")
    def test_allowed_instance_type_returns_enum(self, mock_enum):
        mock_enum.return_value = ["ml.p4d.24xlarge", "ml.p5.48xlarge"]
        trainer = self._trainer()

        result = trainer._validate_instance_type("ml.p4d.24xlarge", MagicMock())

        assert result == ["ml.p4d.24xlarge", "ml.p5.48xlarge"]

    @patch("sagemaker.train.base_trainer._get_smhp_instance_type_enum")
    def test_disallowed_instance_type_raises(self, mock_enum):
        mock_enum.return_value = ["ml.p4d.24xlarge", "ml.p5.48xlarge"]
        trainer = self._trainer()

        with pytest.raises(ValueError, match="is not supported"):
            trainer._validate_instance_type("ml.g5.xlarge", MagicMock())

    @patch("sagemaker.train.base_trainer._get_smhp_instance_type_enum")
    def test_skips_validation_when_enum_unavailable(self, mock_enum):
        """When the enum can't be fetched, validation is skipped (returns None)."""
        mock_enum.return_value = None
        trainer = self._trainer()

        # Any instance type is accepted; the method returns None to signal skip.
        assert trainer._validate_instance_type("ml.g5.xlarge", MagicMock()) is None


class TestPipelineCapture:
    """In a PipelineSession the serverful path composes one TrainingStep.

    The finetune trainer's ``train`` and ``ModelTrainer.train`` are both wrapped by
    ``runnable_by_pipeline``. The inner call's step arguments must reach the outer
    replay, or no CreateTrainingJob request is captured.
    """

    class _PipelineTrainer(_ConcreteTrainer):
        @runnable_by_pipeline
        def train(self, training_dataset=None, validation_dataset=None, wait=True, **kwargs):
            return self._train_serverful_smtj(
                training_dataset=training_dataset,
                validation_dataset=validation_dataset,
                wait=wait,
                **kwargs,
            )

    @staticmethod
    def _pipeline_session():
        session = PipelineSession.__new__(PipelineSession)
        session._context = None
        session.boto_session = MagicMock()
        session.boto_session.region_name = "us-west-2"
        session.sagemaker_config = {}
        session.default_bucket = lambda: "bucket"
        session.default_bucket_prefix = None
        return session

    @pytest.mark.parametrize(
        "dataset", ["s3://my-bucket/data/train/", ParameterString(name="TrainData")]
    )
    def test_replay_captures_inner_training_job_request(self, dataset):
        session = self._pipeline_session()
        trainer = self._PipelineTrainer(sagemaker_session=session)
        trainer.role = "arn:aws:iam::123456789012:role/Role"
        trainer.training_dataset = dataset
        rendered = {}

        def _capture_render(content, spec):
            rendered.update(spec)
            return content

        trainer.compute = TrainingJobCompute(instance_type="ml.g5.12xlarge", instance_count=1)
        trainer.hyperparameters = MagicMock()
        trainer.hyperparameters._specs = {}
        trainer.hyperparameters._user_set = None
        trainer.hyperparameters.to_dict.return_value = {}

        def _model_trainer(training_recipe, **kwargs):
            # The recipe parse is not under test; build the trainer it would return.
            return ModelTrainer(**kwargs)

        with (
            patch(
                "sagemaker.train.defaults.resolve_and_validate_role",
                return_value="arn:aws:iam::123456789012:role/Role",
            ),
            patch(
                "sagemaker.train.base_trainer.resolve_serverful_recipe",
                return_value=({"Name": "llmft-recipe"}, "llmft"),
            ),
            patch("sagemaker.train.base_trainer.get_recipe_s3_uri", return_value="s3://b/r.yaml"),
            patch("sagemaker.train.base_trainer._validate_hyperparameter_values"),
            patch("sagemaker.train.base_trainer._get_smhp_instance_type_enum", return_value=None),
            patch("sagemaker.train.base_trainer._get_smhp_replicas_enum", return_value=None),
            patch(
                "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec",
                return_value={},
            ),
            patch(
                "sagemaker.train.common_utils.finetune_utils._render_recipe_placeholders",
                side_effect=_capture_render,
            ),
            patch(
                "sagemaker.train.model_trainer.ModelTrainer.from_recipe",
                side_effect=_model_trainer,
            ),
            patch("sagemaker.train.base_trainer.validate_data_path_exists") as mock_validate,
        ):
            step_args = trainer.train()
            assert isinstance(step_args, _StepArguments)
            execute_job_functions(step_args)

        request = session.context.args
        assert request["AlgorithmSpecification"]["TrainingImage"] == trainer.training_image
        assert request["ResourceConfig"]["InstanceType"] == "ml.g5.12xlarge"
        assert request["InputDataConfig"][0]["ChannelName"] == "train"
        assert request["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"] is dataset
        assert rendered["data_path"]["default"] == "/opt/ml/input/data/train"
        # The dataset may be a pipeline parameter, so it is not checked at capture time.
        mock_validate.assert_not_called()


class TestPipelineVariableHyperparameters:
    """Serverful compute refuses a pipeline variable hyperparameter by name."""

    LLMFT_RECIPE = (
        "run:\n"
        "  name: sft\n"
        "  model_type: llm_finetuning_aws\n"
        "training_config:\n"
        "  learning_rate: {{learning_rate}}\n"
    )

    def _capture(self, recipe_template, hyperparameters):
        session = TestPipelineCapture._pipeline_session()
        session._region_name = "us-west-2"
        session.upload_data = MagicMock(return_value="s3://bucket/recipe")
        trainer = TestPipelineCapture._PipelineTrainer(sagemaker_session=session)
        trainer._model_name = "llama-3-8b"
        trainer.role = "arn:aws:iam::123456789012:role/Role"
        trainer.training_dataset = "s3://my-bucket/data/train/"
        trainer.compute = TrainingJobCompute(instance_type="ml.g5.12xlarge", instance_count=1)
        trainer.hyperparameters = MagicMock()
        trainer.hyperparameters._specs = {}
        trainer.hyperparameters._user_set = None
        trainer.hyperparameters.to_dict.return_value = hyperparameters

        def _download(bucket, key, path):
            with open(path, "w") as f:
                f.write(recipe_template)

        session.boto_session.client.return_value.download_file.side_effect = _download
        built = {}
        from_recipe = ModelTrainer.from_recipe

        def _from_recipe(**kwargs):
            built["trainer"] = from_recipe(**kwargs)
            return built["trainer"]

        with (
            patch(
                "sagemaker.train.defaults.resolve_and_validate_role",
                return_value="arn:aws:iam::123456789012:role/Role",
            ),
            patch(
                "sagemaker.train.base_trainer.resolve_serverful_recipe",
                return_value=({"Name": "llmft-recipe"}, "llmft"),
            ),
            patch("sagemaker.train.base_trainer.get_recipe_s3_uri", return_value="s3://b/r.yaml"),
            patch("sagemaker.train.base_trainer._validate_hyperparameter_values"),
            patch("sagemaker.train.base_trainer._get_smhp_instance_type_enum", return_value=None),
            patch("sagemaker.train.base_trainer._get_smhp_replicas_enum", return_value=None),
            patch(
                "sagemaker.train.common_utils.finetune_utils._get_smtj_override_spec",
                return_value={},
            ),
            patch(
                "sagemaker.train.model_trainer.ModelTrainer.from_recipe",
                side_effect=_from_recipe,
            ),
        ):
            execute_job_functions(trainer.train())
        recipe_dir = built["trainer"]._temp_recipe_train_dir.name
        return session.context.args, os.path.join(recipe_dir, "recipe.yaml")

    def test_pipeline_variable_is_refused_with_its_key(self):
        with pytest.raises(ValueError, match=r"Hyperparameters \['learning_rate'\] are pipeline"):
            self._capture(self.LLMFT_RECIPE, {"learning_rate": ParameterFloat(name="LearningRate")})

    def test_every_pipeline_variable_is_named(self):
        recipe = self.LLMFT_RECIPE + "  max_epochs: {{max_epochs}}\n"

        with pytest.raises(ValueError, match=r"\['learning_rate', 'max_epochs'\]"):
            self._capture(
                recipe,
                {
                    "learning_rate": ParameterFloat(name="LearningRate"),
                    "max_epochs": ParameterFloat(name="Epochs"),
                },
            )

    def test_literal_value_is_rendered_into_the_recipe(self):
        request, recipe_path = self._capture(self.LLMFT_RECIPE, {"learning_rate": 0.0002})

        assert not request.get("Environment")
        assert OmegaConf.load(recipe_path).training_config.learning_rate == 0.0002
