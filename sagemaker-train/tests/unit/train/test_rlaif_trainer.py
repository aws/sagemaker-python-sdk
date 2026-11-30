import pytest
from unittest.mock import Mock, patch
from sagemaker.train.rlaif_trainer import RLAIFTrainer
from sagemaker.train.common import TrainingType
from sagemaker.core.resources import ModelPackage
from sagemaker.core.workflow.pipeline_context import PipelineSession


class TestRLAIFTrainer:

    @pytest.fixture
    def mock_session(self):
        session = Mock()
        session.region_name = "us-east-1"
        return session

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_init_with_defaults(self, mock_finetuning_options, mock_validate_group, mock_session):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(model="test-model", model_package_group="test-group")
        assert trainer.training_type == TrainingType.LORA
        assert trainer.model == "test-model"

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_init_applies_constructor_hyperparameters(
        self, mock_finetuning_options, mock_validate_group, mock_session
    ):
        """Constructor hyperparameters are applied onto the resolved FineTuningOptions (wiring guard)."""
        from sagemaker.train.common import FineTuningOptions

        mock_validate_group.return_value = "test-group"
        options = FineTuningOptions(
            {"learning_rate": {"type": "float", "default": 0.0001, "min": 0.0, "max": 1.0}}
        )
        mock_finetuning_options.return_value = (options, "model-arn", False)
        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            hyperparameters={"learning_rate": 0.001},
        )
        assert trainer.hyperparameters.learning_rate == 0.001
        assert "learning_rate" in trainer.hyperparameters._user_set

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_init_with_full_training_type(
        self, mock_finetuning_options, mock_validate_group, mock_session
    ):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(
            model="test-model", training_type=TrainingType.FULL, model_package_group="test-group"
        )
        assert trainer.training_type == TrainingType.FULL

    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_peft_value_for_lora_training(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
        mock_get_session,
    ):
        # Mock all utility functions
        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_session.return_value = Mock()
        mock_get_sagemaker_session.return_value = Mock(sagemaker_config={})

        mock_fine_tuning_options = Mock()
        mock_fine_tuning_options.to_dict.return_value = {"learning_rate": "0.001"}
        mock_get_options.return_value = (mock_fine_tuning_options, "model-arn", False)

        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"

        mock_input_config.return_value = [Mock()]
        mock_convert_channels.return_value = [Mock()]
        mock_output_config.return_value = Mock()
        mock_mlflow_config.return_value = Mock()
        mock_model_package_config.return_value = Mock()

        mock_training_job = Mock()
        mock_training_job.arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/test-job"
        mock_training_job.wait = Mock()
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            training_type=TrainingType.LORA,
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
        )
        trainer.train(wait=False)

        assert mock_training_job_create.called

    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_peft_value_for_full_training(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
        mock_get_session,
    ):
        # Mock all utility functions
        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_session.return_value = Mock()
        mock_get_sagemaker_session.return_value = Mock(sagemaker_config={})

        mock_fine_tuning_options = Mock()
        mock_fine_tuning_options.to_dict.return_value = {"learning_rate": "0.001"}
        mock_get_options.return_value = (mock_fine_tuning_options, "model-arn", False)

        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"

        mock_input_config.return_value = [Mock()]
        mock_convert_channels.return_value = [Mock()]
        mock_output_config.return_value = Mock()
        mock_mlflow_config.return_value = Mock()
        mock_model_package_config.return_value = Mock()

        mock_training_job = Mock()
        mock_training_job.arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/test-job"
        mock_training_job.wait = Mock()
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            training_type=TrainingType.FULL,
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
        )
        trainer.train(wait=False)

        assert mock_training_job_create.called

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_training_type_string_value(
        self, mock_finetuning_options, mock_validate_group, mock_session
    ):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(
            model="test-model", training_type="CUSTOM", model_package_group="test-group"
        )
        assert trainer.training_type == "CUSTOM"

    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_model_package_input(
        self, mock_finetuning_options, mock_validate_group, mock_resolve_model, mock_get_session
    ):
        mock_validate_group.return_value = "test-group"
        mock_get_session.return_value = Mock()
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)

        model_package = Mock(spec=ModelPackage)
        model_package.inference_specification = Mock()

        # Make _resolve_model_and_name return the same model_package object
        mock_resolve_model.return_value = (model_package, "test-model")

        trainer = RLAIFTrainer(model=model_package)
        assert trainer.model == model_package

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_init_with_datasets(self, mock_finetuning_options, mock_validate_group, mock_session):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
            validation_dataset="s3://bucket/val",
        )
        assert trainer.training_dataset == "s3://bucket/train"
        assert trainer.validation_dataset == "s3://bucket/val"

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_init_with_mlflow_config(
        self, mock_finetuning_options, mock_validate_group, mock_session
    ):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            mlflow_resource_arn="arn:aws:mlflow:us-east-1:123456789012:tracking-server/test",
            mlflow_experiment_name="test-experiment",
            mlflow_run_name="test-run",
        )
        assert (
            trainer.mlflow_resource_arn
            == "arn:aws:mlflow:us-east-1:123456789012:tracking-server/test"
        )
        assert trainer.mlflow_experiment_name == "test-experiment"
        assert trainer.mlflow_run_name == "test-run"

    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_train_without_datasets_raises_error(
        self, mock_finetuning_options, mock_validate_group, mock_get_session
    ):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        mock_get_session.return_value = Mock()
        trainer = RLAIFTrainer(model="test-model", model_package_group="test-group")

        with pytest.raises(Exception):
            trainer.train(wait=False)

    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.common_utils.finetune_utils._resolve_model_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    def test_model_package_group_handling(
        self, mock_validate_group, mock_get_options, mock_resolve_model, mock_get_session
    ):
        mock_validate_group.return_value = "test-group"
        mock_get_session.return_value = Mock()
        mock_resolve_model.return_value = "resolved-model"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_get_options.return_value = (mock_hyperparams, "model-arn", False)

        trainer = RLAIFTrainer(model="test-model", model_package_group="test-group")
        assert trainer.model_package_group == "test-group"

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_s3_output_path_configuration(
        self, mock_finetuning_options, mock_validate_group, mock_session
    ):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            s3_output_path="s3://bucket/output",
        )
        assert trainer.s3_output_path == "s3://bucket/output"

    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_with_tags(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
        mock_get_session,
    ):
        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_session.return_value = Mock()
        mock_get_sagemaker_session.return_value = Mock(sagemaker_config={})
        mock_fine_tuning_options = Mock()
        mock_fine_tuning_options.to_dict.return_value = {"learning_rate": "0.001"}
        mock_get_options.return_value = (mock_fine_tuning_options, "model-arn", False)
        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"
        mock_input_config.return_value = [Mock()]
        mock_convert_channels.return_value = [Mock()]
        mock_output_config.return_value = Mock()
        mock_mlflow_config.return_value = Mock()
        mock_model_package_config.return_value = Mock()
        mock_training_job = Mock()
        mock_training_job.arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/test-job"
        mock_training_job.wait = Mock()
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
        )
        trainer.train(wait=False)

        mock_training_job_create.assert_called_once()
        call_kwargs = mock_training_job_create.call_args[1]
        assert call_kwargs["tags"] == [
            {"key": "sagemaker-sdk:jumpstart-model-id", "value": "test-model"},
            {"key": "sagemaker-sdk:jumpstart-hub-name", "value": "SageMakerPublicHub"},
        ]

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_gated_model_eula_validation(
        self, mock_finetuning_options, mock_validate_group, mock_session
    ):
        """Test EULA validation for gated models"""
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning_options.return_value = (
            mock_hyperparams,
            "model-arn",
            True,
        )  # is_gated_model=True

        # Should raise error when accept_eula=False for gated model
        with pytest.raises(ValueError, match="gated model and requires EULA acceptance"):
            RLAIFTrainer(model="gated-model", model_package_group="test-group", accept_eula=False)

        # Should work when accept_eula=True for gated model
        trainer = RLAIFTrainer(
            model="gated-model", model_package_group="test-group", accept_eula=True
        )
        assert trainer.accept_eula is True

    def test_process_hyperparameters_removes_constructor_handled_keys(self):
        """Test that _process_hyperparameters removes keys handled by constructor inputs."""
        # Create mock hyperparameters with all possible keys
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {
            "output_path": "test_output_path",
            "data_path": "test_data_path",
            "validation_data_path": "test_validation_data_path",
            "other_param": "should_remain",
        }

        # Add attributes to mock
        mock_hyperparams.output_path = "test_output_path"
        mock_hyperparams.data_path = "test_data_path"
        mock_hyperparams.validation_data_path = "test_validation_data_path"

        # Create trainer instance with mock hyperparameters
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams
        trainer.reward_model_id = "test-reward-model"

        # Call the method
        trainer._process_hyperparameters()

        # Verify attributes were removed
        assert not hasattr(mock_hyperparams, "output_path")
        assert not hasattr(mock_hyperparams, "data_path")
        assert not hasattr(mock_hyperparams, "validation_data_path")

        # Verify _specs were updated
        assert "output_path" not in mock_hyperparams._specs
        assert "data_path" not in mock_hyperparams._specs
        assert "validation_data_path" not in mock_hyperparams._specs
        assert "other_param" in mock_hyperparams._specs

        # Verify judge_model_id was set
        assert mock_hyperparams.judge_model_id == "bedrock/test-reward-model"

    def test_process_hyperparameters_updates_judge_model_id(self):
        """Test that _process_hyperparameters updates judge_model_id when reward_model_id is provided."""

        # Use a simple object instead of Mock to allow proper attribute assignment
        class MockHyperparams:
            def __init__(self):
                self._specs = {"some_param": "value"}  # Non-empty specs

        mock_hyperparams = MockHyperparams()

        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams
        trainer.reward_model_id = "my-reward-model"

        trainer._process_hyperparameters()

        assert hasattr(mock_hyperparams, "judge_model_id")
        assert mock_hyperparams.judge_model_id == "bedrock/my-reward-model"

    def test_process_hyperparameters_handles_missing_attributes(self):
        """Test that _process_hyperparameters handles missing attributes gracefully."""
        # Create mock hyperparameters with only some keys
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {"data_path": "test_data_path", "other_param": "should_remain"}
        mock_hyperparams.data_path = "test_data_path"

        # Create trainer instance
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams
        trainer.reward_model_id = None

        # Call the method
        trainer._process_hyperparameters()

        # Verify only existing attributes were processed
        assert not hasattr(mock_hyperparams, "data_path")
        assert "data_path" not in mock_hyperparams._specs
        assert "other_param" in mock_hyperparams._specs

    def test_process_hyperparameters_with_none_hyperparameters(self):
        """Test that _process_hyperparameters handles None hyperparameters."""
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = None

        # Should not raise an exception
        trainer._process_hyperparameters()

    def test_process_hyperparameters_early_return_on_none(self):
        """Test that _process_hyperparameters returns early when hyperparameters is None."""
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = None
        trainer.reward_model_id = "test-model"

        # Should return early and not attempt to set judge_model_id
        trainer._process_hyperparameters()

        # No exception should be raised

    def test_update_judge_prompt_template_direct_with_matching_template(self):
        """Test _update_judge_prompt_template_direct resolves Builtin, plain, and .jinja names."""
        for reward_prompt in (
            "Builtin.summarize",
            "summarize",
            "summarize.jinja",
            "Builtin.Summarize",
        ):
            mock_hyperparams = Mock()
            mock_hyperparams._specs = {
                "judge_prompt_template": {
                    "enum": ["templates/summarize.jinja", "templates/helpfulness.jinja"]
                }
            }

            trainer = RLAIFTrainer.__new__(RLAIFTrainer)
            trainer.hyperparameters = mock_hyperparams

            trainer._update_judge_prompt_template_direct(reward_prompt)

            assert (
                mock_hyperparams.judge_prompt_template == "templates/summarize.jinja"
            ), f"failed for input {reward_prompt!r}"

    def test_update_judge_prompt_template_direct_with_no_enum(self):
        """Test _update_judge_prompt_template_direct when no enum is available."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {"judge_prompt_template": {}}
        mock_hyperparams.judge_prompt_template = "current_template.jinja"

        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams

        trainer._update_judge_prompt_template_direct("Builtin.current_template")

        assert mock_hyperparams.judge_prompt_template == "current_template.jinja"

    def test_update_judge_prompt_template_direct_no_matching_template(self):
        """Test _update_judge_prompt_template_direct raises error for non-matching template."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {
            "judge_prompt_template": {
                "enum": ["templates/summarize.jinja", "templates/helpfulness.jinja"]
            }
        }

        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams

        with pytest.raises(
            ValueError,
            match="Selected reward prompt 'Builtin.nonexistent' is not an available preset",
        ):
            trainer._update_judge_prompt_template_direct("Builtin.nonexistent")

    def test_update_judge_prompt_template_direct_early_return(self):
        """Test _update_judge_prompt_template_direct returns early when no templates available."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {"judge_prompt_template": {}}
        mock_hyperparams.judge_prompt_template = None

        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams

        # Should return early without error
        trainer._update_judge_prompt_template_direct("Builtin.anything")

    def test_normalize_template_name(self):
        """Normalization strips Builtin. prefix, path, and optional .jinja; lowercases."""
        cases = {
            "summarize": "summarize",
            "summarize.jinja": "summarize",
            "Builtin.Summarize": "summarize",
            "Builtin.summarize.jinja": "summarize",
            "/opt/ml/code/verl/summarize.jinja": "summarize",
            "bedrock/RLAIF/PandaLM/prompts/grader.jinja": "grader",
            "  Summarize  ": "summarize",
        }
        for raw, expected in cases.items():
            assert RLAIFTrainer._normalize_template_name(raw) == expected, f"failed for {raw!r}"

    def test_is_preset_reward_prompt_matches_enum_without_prefix(self):
        """Plain names that match the enum are presets (no API call)."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {
            "judge_prompt_template": {
                "enum": [
                    "/opt/ml/code/verl/summarize.jinja",
                    "bedrock/RLAIF/PandaLM/prompts/grader.jinja",
                ]
            }
        }
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams

        assert trainer._is_preset_reward_prompt("summarize") is True
        assert trainer._is_preset_reward_prompt("summarize.jinja") is True
        assert trainer._is_preset_reward_prompt("Builtin.Summarize") is True
        assert trainer._is_preset_reward_prompt("grader") is True
        # Builtin.* always routes to preset resolution (for a clear error later)
        assert trainer._is_preset_reward_prompt("Builtin.anything") is True
        # A raw prompt / unknown name is not a preset -> falls through to ARN/Hub
        assert trainer._is_preset_reward_prompt("Rate the helpfulness 1-10") is False
        assert (
            trainer._is_preset_reward_prompt("arn:aws:sagemaker:us-east-1:1:evaluator/x") is False
        )

    def test_process_hyperparameters_routes_plain_preset_to_template(self):
        """A plain preset name sets judge_prompt_template and never calls Hub."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {
            "judge_prompt_template": {"enum": ["/opt/ml/code/verl/summarize.jinja"]}
        }
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams
        trainer.reward_prompt = "summarize"
        trainer.reward_model_id = None

        with patch("sagemaker.train.rlaif_trainer._get_hub_content_metadata") as mock_hub:
            trainer._process_hyperparameters()

        mock_hub.assert_not_called()
        assert mock_hyperparams.judge_prompt_template == "/opt/ml/code/verl/summarize.jinja"

    def test_process_non_builtin_reward_prompt_removes_judge_template(self):
        """Test _process_non_builtin_reward_prompt removes judge_prompt_template."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {"judge_prompt_template": "template.jinja"}
        mock_hyperparams.judge_prompt_template = "template.jinja"

        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams
        trainer.reward_prompt = "arn:aws:sagemaker:us-east-1:123456789012:evaluator/test"

        with patch("sagemaker.train.rlaif_trainer._extract_evaluator_arn") as mock_extract:
            mock_extract.return_value = "test-arn"
            trainer._process_non_builtin_reward_prompt()

        assert not hasattr(mock_hyperparams, "judge_prompt_template")
        assert "judge_prompt_template" not in mock_hyperparams._specs
        assert trainer._evaluator_arn == "test-arn"

    def test_process_non_builtin_reward_prompt_with_hub_content(self):
        """Test _process_non_builtin_reward_prompt with hub content name."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {}

        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams
        trainer.reward_prompt = "custom-prompt-name"
        trainer.sagemaker_session = None

        with (
            patch(
                "sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session"
            ) as mock_session,
            patch("sagemaker.train.rlaif_trainer._get_hub_content_metadata") as mock_hub,
        ):
            mock_session.return_value = Mock(boto_session=Mock(region_name="us-west-2"))
            mock_hub.return_value = Mock(hub_content_arn="hub-content-arn")

            trainer._process_non_builtin_reward_prompt()

        assert trainer._evaluator_arn == "hub-content-arn"

    def test_process_non_builtin_reward_prompt_hub_content_error(self):
        """Test _process_non_builtin_reward_prompt raises error for invalid hub content."""
        mock_hyperparams = Mock()
        mock_hyperparams._specs = {}

        trainer = RLAIFTrainer.__new__(RLAIFTrainer)
        trainer.hyperparameters = mock_hyperparams
        trainer.reward_prompt = "invalid-prompt"
        trainer.sagemaker_session = None

        with (
            patch(
                "sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session"
            ) as mock_session,
            patch("sagemaker.train.rlaif_trainer._get_hub_content_metadata") as mock_hub,
        ):
            mock_session.return_value = Mock(boto_session=Mock(region_name="us-west-2"))
            mock_hub.side_effect = Exception("Not found")

            with pytest.raises(
                ValueError, match="Custom prompt 'invalid-prompt' not found in HubContent"
            ):
                trainer._process_non_builtin_reward_prompt()

    def test_validate_reward_model_id_valid_models(self):
        """Test _validate_reward_model_id with valid model IDs."""
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)

        valid_models = [
            "openai.gpt-oss-120b-1:0",
            "openai.gpt-oss-20b-1:0",
            "qwen.qwen3-32b-v1:0",
            "qwen.qwen3-coder-30b-a3b-v1:0",
        ]

        for model_id in valid_models:
            result = trainer._validate_reward_model_id(model_id)
            assert result == model_id

    def test_validate_reward_model_id_invalid_model(self):
        """Test _validate_reward_model_id raises error for invalid model ID."""
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)

        with pytest.raises(ValueError, match="Invalid reward_model_id 'invalid-model-id'"):
            trainer._validate_reward_model_id("invalid-model-id")

    def test_validate_reward_model_id_none_model(self):
        """Test _validate_reward_model_id handles None model ID."""
        trainer = RLAIFTrainer.__new__(RLAIFTrainer)

        result = trainer._validate_reward_model_id(None)
        assert result is None

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_accepts_stopping_condition(self, mock_finetuning, mock_validate):
        """Test RLAIFTrainer accepts stopping_condition parameter."""
        from sagemaker.train.configs import StoppingCondition

        mock_validate.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_finetuning.return_value = (mock_hyperparams, "model-arn", False)

        stopping_condition = StoppingCondition(max_runtime_in_seconds=86400)
        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            reward_model_id="openai.gpt-oss-120b-1:0",
            stopping_condition=stopping_condition,
        )

        assert trainer.stopping_condition == stopping_condition
        assert trainer.stopping_condition.max_runtime_in_seconds == 86400

    @patch("sagemaker.train.common_utils.trainer_wait.wait")
    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_passes_wait_timeout(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
        mock_get_session,
        mock_wait,
    ):
        """Test that wait_timeout is passed to _wait as timeout kwarg."""
        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_session.return_value = Mock()
        mock_get_sagemaker_session.return_value = Mock(sagemaker_config={})
        mock_fine_tuning_options = Mock()
        mock_fine_tuning_options.to_dict.return_value = {"learning_rate": "0.001"}
        mock_get_options.return_value = (mock_fine_tuning_options, "model-arn", False)
        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"
        mock_input_config.return_value = [Mock()]
        mock_convert_channels.return_value = [Mock()]
        mock_output_config.return_value = Mock()
        mock_mlflow_config.return_value = Mock()
        mock_model_package_config.return_value = Mock()
        mock_training_job = Mock()
        mock_training_job.arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/test-job"
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
        )
        trainer.train(wait=True, wait_timeout=600)

        mock_wait.assert_called_once_with(mock_training_job, timeout=600, poll=5)

    @patch("sagemaker.train.common_utils.trainer_wait.wait")
    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_without_wait_timeout_uses_default(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
        mock_get_session,
        mock_wait,
    ):
        """Test that _wait is called without timeout kwarg when wait_timeout is None."""
        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_session.return_value = Mock()
        mock_get_sagemaker_session.return_value = Mock(sagemaker_config={})
        mock_fine_tuning_options = Mock()
        mock_fine_tuning_options.to_dict.return_value = {"learning_rate": "0.001"}
        mock_get_options.return_value = (mock_fine_tuning_options, "model-arn", False)
        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"
        mock_input_config.return_value = [Mock()]
        mock_convert_channels.return_value = [Mock()]
        mock_output_config.return_value = Mock()
        mock_mlflow_config.return_value = Mock()
        mock_model_package_config.return_value = Mock()
        mock_training_job = Mock()
        mock_training_job.arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/test-job"
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
        )
        trainer.train(wait=True)

        mock_wait.assert_called_once_with(mock_training_job, poll=5)

    @patch("sagemaker.train.common_utils.trainer_wait.wait")
    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_wait_false_skips_wait(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
        mock_get_session,
        mock_wait,
    ):
        """Test that _wait is not called when wait=False."""
        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_session.return_value = Mock()
        mock_get_sagemaker_session.return_value = Mock(sagemaker_config={})
        mock_fine_tuning_options = Mock()
        mock_fine_tuning_options.to_dict.return_value = {"learning_rate": "0.001"}
        mock_get_options.return_value = (mock_fine_tuning_options, "model-arn", False)
        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"
        mock_input_config.return_value = [Mock()]
        mock_convert_channels.return_value = [Mock()]
        mock_output_config.return_value = Mock()
        mock_mlflow_config.return_value = Mock()
        mock_model_package_config.return_value = Mock()
        mock_training_job = Mock()
        mock_training_job.arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/test-job"
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
        )
        trainer.train(wait=False, wait_timeout=600)

        mock_wait.assert_not_called()


class TestRLAIFTrainerDryRun:
    """Tests for RLAIFTrainer.train(dry_run=True)."""

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_init_sequence_length_default_none(self, mock_finetuning_options, mock_validate_group):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_hyperparams._specs = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(model="test-model", model_package_group="test-group")
        assert trainer.sequence_length is None

    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    def test_init_with_sequence_length(self, mock_finetuning_options, mock_validate_group):
        mock_validate_group.return_value = "test-group"
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {}
        mock_hyperparams._specs = {}
        mock_finetuning_options.return_value = (mock_hyperparams, "model-arn", False)
        trainer = RLAIFTrainer(
            model="test-model", model_package_group="test-group", sequence_length="128K"
        )
        assert trainer.sequence_length == "128K"

    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_serverless_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.train.rlaif_trainer._validate_hyperparameter_values")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_dry_run_returns_none_without_submitting(
        self,
        mock_create,
        mock_validate_hp,
        mock_model_pkg,
        mock_mlflow,
        mock_serverless,
        mock_output,
        mock_channels,
        mock_input,
        mock_group,
        mock_name,
        mock_session,
        mock_role,
        mock_options,
        mock_resolve_model,
    ):
        mock_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model-name")
        mock_hp = Mock()
        mock_hp.to_dict.return_value = {}
        mock_hp._specs = {}
        mock_options.return_value = (mock_hp, "model-arn", False)

        sess = Mock()
        sess.boto_session.region_name = "us-east-1"
        sess.boto_region_name = "us-east-1"
        sess.sagemaker_config = {}
        mock_session.return_value = sess
        mock_role.return_value = "test-role"
        mock_name.return_value = "job-name"
        mock_input.return_value = [Mock()]
        mock_channels.return_value = [Mock()]
        mock_output.return_value = Mock()
        mock_serverless.return_value = Mock()
        mock_mlflow.return_value = Mock()
        mock_model_pkg.return_value = Mock()

        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            training_dataset="s3://bucket/train.jsonl",
        )
        trainer.train(dry_run=True)

        mock_create.assert_not_called()
        mock_role.assert_called_once()
        mock_validate_hp.assert_called_once()

    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_serverless_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.train.rlaif_trainer._validate_hyperparameter_values")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_passes_sequence_length_to_serverless_config(
        self,
        mock_training_job_create,
        mock_validate_hp,
        mock_model_package_config,
        mock_mlflow_config,
        mock_serverless_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
    ):
        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_sagemaker_session.return_value = Mock(sagemaker_config={})
        mock_fine_tuning_options = Mock()
        mock_fine_tuning_options.to_dict.return_value = {}
        mock_fine_tuning_options._specs = {}
        mock_get_options.return_value = (mock_fine_tuning_options, "model-arn", False)
        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"
        mock_input_config.return_value = [Mock()]
        mock_convert_channels.return_value = [Mock()]
        mock_output_config.return_value = Mock()
        mock_serverless_config.return_value = Mock()
        mock_mlflow_config.return_value = Mock()
        mock_model_package_config.return_value = Mock()
        mock_training_job = Mock()
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
            sequence_length="64K",
        )
        trainer.train(wait=False)

        mock_serverless_config.assert_called_once()
        call_kwargs = mock_serverless_config.call_args[1]
        assert call_kwargs["sequence_length"] == "64K"


class TestRLAIFTrainerListSupportedModels:

    @patch("sagemaker.train.common_utils.recipe_utils._list_hub_models_by_recipe")
    def test_list_supported_models(self, mock_list):
        mock_list.return_value = ["meta-llama/Llama-3"]
        result = RLAIFTrainer.list_supported_models()
        assert result == ["meta-llama/Llama-3"]
        mock_list.assert_called_once_with(recipe_type="FineTuning", technique="RLAIF", session=None)


class TestRLAIFTrainerPipelineSession:
    """Test RLAIFTrainer behavior when PipelineSession is used.

    Ref: https://github.com/aws/sagemaker-python-sdk/issues/6163
    """

    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_serverless_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_with_pipeline_session_does_not_launch_job(
        self,
        mock_training_job_create,
        mock_beta_session,
        mock_resolve_model,
        mock_finetuning_options,
        mock_validate_group,
        mock_get_session,
        mock_get_role,
        mock_unique_name,
        mock_input_config,
        mock_convert_channels,
        mock_serverless_config,
        mock_output_config,
        mock_mlflow_config,
        mock_model_package_config,
    ):
        """When PipelineSession is passed, _intercept_create_request traps the args."""
        from sagemaker.train.rlaif_trainer import RLAIFTrainer
        from sagemaker.core.workflow.pipeline_context import PipelineSession, _JobStepArguments

        pipeline_session = Mock(spec=PipelineSession)
        pipeline_session.boto_session = Mock()
        pipeline_session.boto_session.region_name = "us-west-2"

        step_args = _JobStepArguments("train", {"training_job_name": "test-rlaif-job-001"})
        pipeline_session._intercept_create_request.return_value = None
        pipeline_session.context = step_args
        mock_get_session.return_value = pipeline_session

        mock_resolve_model.return_value = ("test-model", "resolved-model-name")
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {"param1": "value1"}
        mock_hyperparams._specs = {"param1": {"type": "string"}}
        mock_hyperparams._user_set = set()
        mock_finetuning_options.return_value = (
            mock_hyperparams,
            "arn:aws:sagemaker:us-west-2:123456789012:model/test",
            False,
        )
        mock_validate_group.return_value = "test-group"
        mock_get_role.return_value = "arn:aws:iam::123456789012:role/Role"
        mock_unique_name.return_value = "test-rlaif-job-001"
        mock_input_config.return_value = {"train": "s3://bucket/data"}
        mock_convert_channels.return_value = [{"ChannelName": "train"}]
        mock_serverless_config.return_value = {"BaseModelArn": "arn:model"}
        mock_output_config.return_value = {"S3OutputPath": "s3://bucket/output"}
        mock_mlflow_config.return_value = None
        mock_model_package_config.return_value = None
        mock_beta_session.return_value = pipeline_session

        trainer = RLAIFTrainer(
            model="test-model",
            training_dataset="s3://bucket/data",
            model_package_group="test-group",
            sagemaker_session=pipeline_session,
        )
        trainer._model_arn = "arn:aws:sagemaker:us-west-2:123456789012:model/test"
        trainer._model_name = "test-model"
        trainer.accept_eula = True
        trainer.hyperparameters = mock_hyperparams

        result = trainer.train()

        from sagemaker.core.workflow.pipeline_context import _StepArguments

        # @runnable_by_pipeline intercepts and returns _StepArguments
        assert isinstance(result, _StepArguments)
        assert result.caller_name == "train"
        assert result.func is not None
        assert result.func_args[0] is trainer
        mock_training_job_create.assert_not_called()

    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_serverless_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_pipeline_session_produces_valid_step_arguments(
        self,
        mock_training_job_create,
        mock_beta_session,
        mock_resolve_model,
        mock_finetuning_options,
        mock_validate_group,
        mock_get_session,
        mock_get_role,
        mock_unique_name,
        mock_input_config,
        mock_convert_channels,
        mock_serverless_config,
        mock_output_config,
        mock_mlflow_config,
        mock_model_package_config,
    ):
        """TrainingStep.arguments produces valid PascalCase dict."""
        from sagemaker.train.rlaif_trainer import RLAIFTrainer
        from sagemaker.core.workflow.pipeline_context import PipelineSession

        # Avoid depending on sagemaker-mlops (the dependency direction is
        # sagemaker-mlops -> sagemaker-train). TrainingStep.arguments internally
        # calls execute_job_functions and reads pipeline_session.context.args.
        from sagemaker.core.workflow.utilities import execute_job_functions

        pipeline_session = PipelineSession.__new__(PipelineSession)
        pipeline_session._context = None
        pipeline_session.boto_session = Mock()
        pipeline_session.boto_session.region_name = "us-west-2"
        mock_get_session.return_value = pipeline_session

        mock_resolve_model.return_value = ("test-model", "test")
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {"lr": "0.001"}
        mock_hyperparams._specs = {"lr": {"type": "string"}}
        mock_hyperparams._user_set = set()
        mock_finetuning_options.return_value = (mock_hyperparams, "arn:model", False)
        mock_validate_group.return_value = "grp"
        mock_get_role.return_value = "arn:aws:iam::123:role/Role"
        mock_unique_name.return_value = "test-job"
        mock_input_config.return_value = [{"DataSource": {"S3DataSource": {"S3Uri": "s3://data"}}}]
        mock_convert_channels.return_value = [{"ChannelName": "train"}]
        mock_serverless_config.return_value = {"BaseModelArn": "arn:model", "JobType": "FineTuning"}
        mock_output_config.return_value = {"S3OutputPath": "s3://output"}
        mock_mlflow_config.return_value = None
        mock_model_package_config.return_value = None
        mock_beta_session.return_value = pipeline_session

        trainer = RLAIFTrainer(
            model="test-model",
            training_dataset="s3://bucket/data",
            model_package_group="grp",
            sagemaker_session=pipeline_session,
        )
        trainer._model_arn = "arn:model"
        trainer._model_name = "test-model"
        trainer.accept_eula = True
        trainer.hyperparameters = mock_hyperparams

        result = trainer.train()
        execute_job_functions(result)
        arguments = pipeline_session.context.args

        assert isinstance(arguments, dict)
        assert "session" not in arguments
        assert "region" not in arguments

    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_serverless_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.common_utils.finetune_utils._get_beta_session")
    @patch("sagemaker.train.common_utils.data_utils.validate_data_path_exists")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_without_pipeline_session_launches_job(
        self,
        mock_training_job_create,
        mock_validate_path,
        mock_beta_session,
        mock_resolve_model,
        mock_finetuning_options,
        mock_validate_group,
        mock_get_session,
        mock_get_role,
        mock_unique_name,
        mock_input_config,
        mock_convert_channels,
        mock_serverless_config,
        mock_output_config,
        mock_mlflow_config,
        mock_model_package_config,
    ):
        """Regular Session launches job normally."""
        from sagemaker.train.rlaif_trainer import RLAIFTrainer

        regular_session = Mock()
        regular_session.boto_session = Mock()
        regular_session.boto_session.region_name = "us-west-2"
        regular_session.sagemaker_config = {}
        mock_get_session.return_value = regular_session

        mock_resolve_model.return_value = ("test-model", "test")
        mock_hyperparams = Mock()
        mock_hyperparams.to_dict.return_value = {"lr": "0.001"}
        mock_hyperparams._specs = {"lr": {"type": "string"}}
        mock_hyperparams._user_set = set()
        mock_finetuning_options.return_value = (mock_hyperparams, "arn:model", False)
        mock_validate_group.return_value = "grp"
        mock_get_role.return_value = "arn:aws:iam::123:role/Role"
        mock_unique_name.return_value = "test-job"
        mock_input_config.return_value = {}
        mock_convert_channels.return_value = []
        mock_serverless_config.return_value = {"BaseModelArn": "arn:model"}
        mock_output_config.return_value = {"S3OutputPath": "s3://output"}
        mock_mlflow_config.return_value = None
        mock_model_package_config.return_value = None
        mock_beta_session.return_value = regular_session
        mock_training_job = Mock()
        mock_training_job_create.return_value = mock_training_job

        trainer = RLAIFTrainer(
            model="test-model",
            training_dataset="s3://bucket/data",
            model_package_group="grp",
            sagemaker_session=regular_session,
        )
        trainer._model_arn = "arn:model"
        trainer._model_name = "test-model"
        trainer.accept_eula = True
        trainer.hyperparameters = mock_hyperparams

        result = trainer.train(wait=False)
        mock_training_job_create.assert_called_once()
        assert result == mock_training_job


class TestRLAIFTrainerPipelineSessionCapture:
    """Capture behaviour under a PipelineSession. See test_sft_trainer for the rationale.

    `caller_name` resolves via `train` + `input_data_config`; RLAIFTrainer carries no
    `training_image`, so before the train branch was widened this was None and
    `TrainingStep` rejected the step_args at construction.
    """

    @staticmethod
    def _wire(
        mock_model_package_config,
        mock_mlflow_config,
        mock_serverless_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
    ):
        pipeline_session = Mock(spec=PipelineSession)
        pipeline_session.boto_session = Mock()
        pipeline_session.boto_session.region_name = "us-west-2"
        pipeline_session._intercept_create_request = Mock(return_value=None)

        mock_validate_group.return_value = "test-group"
        mock_resolve_model.return_value = ("test-model", "test-model")
        mock_get_sagemaker_session.return_value = pipeline_session
        opts = Mock()
        opts.to_dict.return_value = {"learning_rate": "0.001"}
        mock_get_options.return_value = (opts, "model-arn", False)
        mock_get_role.return_value = "test-role"
        mock_unique_name.return_value = "test-job-name"
        # Plain dicts, not bare Mocks: `serialize` walks nested values and a Mock
        # auto-creates attributes on access, so it recurses until RecursionError.
        mock_input_config.return_value = [{"channel_name": "train"}]
        mock_convert_channels.return_value = [{"channel_name": "train"}]
        mock_output_config.return_value = {"s3_output_path": "s3://bucket/out"}
        mock_serverless_config.return_value = {"job_type": "fine-tuning"}
        mock_mlflow_config.return_value = {"tracking_server_name": "t"}
        mock_model_package_config.return_value = {"model_package_group_name": "test-group"}
        return pipeline_session

    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_serverless_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_train_under_pipeline_session_returns_step_arguments(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_serverless_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
    ):
        from sagemaker.core.workflow.pipeline_context import _StepArguments

        pipeline_session = self._wire(
            mock_model_package_config,
            mock_mlflow_config,
            mock_serverless_config,
            mock_output_config,
            mock_convert_channels,
            mock_input_config,
            mock_validate_group,
            mock_unique_name,
            mock_get_sagemaker_session,
            mock_get_role,
            mock_get_options,
            mock_resolve_model,
        )

        trainer = RLAIFTrainer(
            model="test-model",
            training_type=TrainingType.FULL,
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
            sagemaker_session=pipeline_session,
        )
        result = trainer.train(wait=False)

        assert isinstance(result, _StepArguments)
        assert result.caller_name == "train"
        assert result.func is not None
        assert result.func_args[0] is trainer
        mock_training_job_create.assert_not_called()
        pipeline_session._intercept_create_request.assert_not_called()

    @patch("sagemaker.train.rlaif_trainer._resolve_model_and_name")
    @patch("sagemaker.train.rlaif_trainer._get_fine_tuning_options_and_model_arn")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_role")
    @patch("sagemaker.train.rlaif_trainer.TrainDefaults.get_sagemaker_session")
    @patch("sagemaker.train.rlaif_trainer._get_unique_name")
    @patch("sagemaker.train.rlaif_trainer._validate_and_resolve_model_package_group")
    @patch("sagemaker.train.rlaif_trainer._create_input_data_config")
    @patch("sagemaker.train.rlaif_trainer._convert_input_data_to_channels")
    @patch("sagemaker.train.rlaif_trainer._create_output_config")
    @patch("sagemaker.train.rlaif_trainer._create_serverless_config")
    @patch("sagemaker.train.rlaif_trainer._create_mlflow_config")
    @patch("sagemaker.train.rlaif_trainer._create_model_package_config")
    @patch("sagemaker.core.resources.TrainingJob.create")
    def test_re_executing_the_captured_func_intercepts_a_normalised_request(
        self,
        mock_training_job_create,
        mock_model_package_config,
        mock_mlflow_config,
        mock_serverless_config,
        mock_output_config,
        mock_convert_channels,
        mock_input_config,
        mock_validate_group,
        mock_unique_name,
        mock_get_sagemaker_session,
        mock_get_role,
        mock_get_options,
        mock_resolve_model,
    ):
        """Drives the path TrainingStep.arguments takes, which is what fires the block."""
        pipeline_session = self._wire(
            mock_model_package_config,
            mock_mlflow_config,
            mock_serverless_config,
            mock_output_config,
            mock_convert_channels,
            mock_input_config,
            mock_validate_group,
            mock_unique_name,
            mock_get_sagemaker_session,
            mock_get_role,
            mock_get_options,
            mock_resolve_model,
        )

        trainer = RLAIFTrainer(
            model="test-model",
            training_type=TrainingType.FULL,
            model_package_group="test-group",
            training_dataset="s3://bucket/train",
            sagemaker_session=pipeline_session,
        )
        step_args = trainer.train(wait=False)
        step_args.func(*step_args.func_args, **step_args.func_kwargs)

        pipeline_session._intercept_create_request.assert_called_once()
        request, _second, func_name = pipeline_session._intercept_create_request.call_args[0]

        assert func_name == "train"
        assert "InputDataConfig" in request
        assert "input_data_config" not in request
        assert "Session" not in request and "Region" not in request
        assert "TrainingJobName" not in request
        assert request["Tags"] and all(
            set(t) == {"Key", "Value"} for t in request["Tags"]
        ), request["Tags"]
        mock_training_job_create.assert_not_called()
