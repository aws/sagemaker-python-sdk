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
"""Tests for tuner module."""

from __future__ import absolute_import

import typing

import pytest
from unittest.mock import MagicMock, patch

from sagemaker.train.tuner import (
    HyperparameterTuner,
    WarmStartTypes,
    GRID_SEARCH,
    _to_boto_tag,
)
from sagemaker.core.parameter import (
    CategoricalParameter,
    ContinuousParameter,
    IntegerParameter,
    ParameterRange,
)
from sagemaker.core.helper.pipeline_variable import PipelineVariable
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.shapes import (
    DetailedObservabilityConfig,
    HostMetrics,
    CheckpointConfig,
    HyperParameterTuningJobWarmStartConfig,
    Channel,
    DataSource,
    RetryStrategy,
    S3DataSource,
    Tag,
)

# ---------------------------------------------------------------------------
# Factory functions for creating test objects (reduces fixture duplication)
# ---------------------------------------------------------------------------


def _create_mock_model_trainer(with_internal_channels=False, with_spot_training=False):
    """Create a mock ModelTrainer with common attributes.

    Args:
        with_internal_channels: If True, adds internal channels (code, sm_drivers)
            to input_data_config for testing channel inclusion in tuning jobs.
        with_spot_training: If True, sets spot parameters (enable_managed_spot_training,
            max_wait_time_in_seconds)
    """
    trainer = MagicMock()
    trainer.sagemaker_session = MagicMock()
    trainer.hyperparameters = {"learning_rate": 0.1, "batch_size": 32, "optimizer": "adam"}
    trainer.training_image = "test-image:latest"
    trainer.training_input_mode = "File"
    trainer.role = "arn:aws:iam::123456789012:role/SageMakerRole"
    from sagemaker.core.shapes import OutputDataConfig

    trainer.output_data_config = OutputDataConfig(s3_output_path="s3://bucket/output")
    trainer.compute = MagicMock()
    trainer.compute.instance_type = "ml.m5.xlarge"
    trainer.compute.instance_count = 1
    trainer.compute.volume_size_in_gb = 30
    trainer.compute.volume_kms_key_id = None
    trainer.stopping_condition = MagicMock()
    trainer.stopping_condition.max_runtime_in_seconds = 3600
    trainer.input_data_config = None
    trainer._detailed_observability_config = None

    if with_internal_channels:
        trainer.input_data_config = [
            _create_channel("code", "s3://bucket/code"),
            _create_channel("sm_drivers", "s3://bucket/drivers"),
        ]
    if with_spot_training:
        trainer.compute.enable_managed_spot_training = True
        trainer.stopping_condition.max_wait_time_in_seconds = 3600
    return trainer


def _create_hyperparameter_ranges():
    """Create sample hyperparameter ranges."""
    return {
        "learning_rate": ContinuousParameter(0.001, 0.1),
        "batch_size": IntegerParameter(32, 256),
        "optimizer": CategoricalParameter(["sgd", "adam"]),
    }


def _create_single_hp_range():
    """Create a single hyperparameter range for simple tests."""
    return {"learning_rate": ContinuousParameter(0.001, 0.1)}


def _create_channel(name: str, uri: str) -> Channel:
    """Create a Channel with S3 data source."""
    return Channel(
        channel_name=name,
        data_source=DataSource(
            s3_data_source=S3DataSource(
                s3_data_type="S3Prefix", s3_uri=uri, s3_data_distribution_type="FullyReplicated"
            )
        ),
    )


# ---------------------------------------------------------------------------
# Test Classes
# ---------------------------------------------------------------------------


class TestWarmStartTypes:
    """Test WarmStartTypes enum."""

    def test_identical_data_and_algorithm(self):
        """Test IDENTICAL_DATA_AND_ALGORITHM enum value."""
        assert WarmStartTypes.IDENTICAL_DATA_AND_ALGORITHM.value == "IdenticalDataAndAlgorithm"

    def test_transfer_learning(self):
        """Test TRANSFER_LEARNING enum value."""
        assert WarmStartTypes.TRANSFER_LEARNING.value == "TransferLearning"


class TestHyperparameterTunerInit:
    """Test HyperparameterTuner initialization."""

    @pytest.fixture
    def mock_model_trainer(self):
        """Create a mock ModelTrainer."""
        return _create_mock_model_trainer()

    @pytest.fixture
    def hyperparameter_ranges(self):
        """Create sample hyperparameter ranges."""
        return _create_hyperparameter_ranges()

    def test_init_with_basic_params(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with basic parameters."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
        )

        assert tuner.model_trainer == mock_model_trainer
        assert tuner.objective_metric_name == "accuracy"
        assert tuner._hyperparameter_ranges == hyperparameter_ranges
        assert tuner.strategy == "Bayesian"
        assert tuner.objective_type == "Maximize"
        assert tuner.max_jobs == 1
        assert tuner.max_parallel_jobs == 1

    def test_hyperparameter_ranges_annotation_allows_pipeline_variable_keys(self):
        """Regression for #5243.

        The ``hyperparameter_ranges`` key type must allow PipelineVariable (e.g. a pipeline
        ParameterString), not only ``str``, since the tuner accepts pipeline variables as
        hyperparameter names. This asserts the resolved annotation, so it fails if the type
        is narrowed back to ``Dict[str, ParameterRange]``.
        """
        # Read the raw annotation object directly: get_type_hints would fail resolving the
        # TYPE_CHECKING-only "ModelTrainer" forward ref, and this module does not use
        # ``from __future__ import annotations``, so this is a real typing object.
        annotation = HyperparameterTuner.__init__.__annotations__["hyperparameter_ranges"]

        key_type, value_type = typing.get_args(annotation)
        key_options = typing.get_args(key_type)  # (str, PipelineVariable)

        assert str in key_options, f"str must remain a valid key type, got {key_options}"
        assert (
            PipelineVariable in key_options
        ), f"PipelineVariable must be an allowed key type, got {key_options}"
        assert value_type is ParameterRange

    def test_init_with_pipeline_variable_hyperparameter_key(self, mock_model_trainer):
        """A pipeline ParameterString used as a hyperparameter-range key is accepted (#5243).

        NOTE: this is a runtime sanity check, not the regression guard -- annotations are not
        enforced at runtime, so this passes with or without the fix. The guard against
        re-narrowing the type is test_hyperparameter_ranges_annotation_allows_pipeline_variable_keys.
        """
        hparam_name = ParameterString(name="HParamName", default_value="hparam")

        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="valid:loss",
            objective_type="Minimize",
            hyperparameter_ranges={hparam_name: CategoricalParameter([1, 2])},
            strategy=GRID_SEARCH,
            max_jobs=2,
            max_parallel_jobs=1,
        )

        assert hparam_name in tuner._hyperparameter_ranges

    def test_init_with_custom_strategy(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with custom strategy."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="loss",
            hyperparameter_ranges=hyperparameter_ranges,
            strategy="Random",
            objective_type="Minimize",
        )

        assert tuner.strategy == "Random"
        assert tuner.objective_type == "Minimize"

    def test_init_with_grid_search_strategy(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with Grid search strategy."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            strategy=GRID_SEARCH,
        )

        assert tuner.strategy == GRID_SEARCH
        assert tuner.max_jobs is None  # Grid search doesn't set default max_jobs

    def test_init_with_max_jobs(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with max_jobs specified."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            max_jobs=10,
            max_parallel_jobs=2,
        )

        assert tuner.max_jobs == 10
        assert tuner.max_parallel_jobs == 2

    def test_init_with_metric_definitions(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with metric definitions."""
        metric_definitions = [
            {"Name": "train:loss", "Regex": "loss: ([0-9\\.]+)"},
            {"Name": "validation:accuracy", "Regex": "accuracy: ([0-9\\.]+)"},
        ]

        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="validation:accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            metric_definitions=metric_definitions,
        )

        assert tuner.metric_definitions == metric_definitions

    def test_init_with_tags(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with tags."""
        tags = [{"Key": "project", "Value": "ml-project"}]

        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            tags=tags,
        )

        assert tuner.tags == tags

    def test_init_with_base_tuning_job_name(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with base tuning job name."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            base_tuning_job_name="my-tuning-job",
        )

        assert tuner.base_tuning_job_name == "my-tuning-job"

    def test_init_with_warm_start_config(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with warm start config."""
        warm_start_config = MagicMock(spec=HyperParameterTuningJobWarmStartConfig)

        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            warm_start_config=warm_start_config,
        )

        assert tuner.warm_start_config == warm_start_config

    def test_init_with_early_stopping(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with early stopping."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            early_stopping_type="Auto",
        )

        assert tuner.early_stopping_type == "Auto"

    def test_init_with_random_seed(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with random seed."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            random_seed=42,
        )

        assert tuner.random_seed == 42

    def test_random_seed_accepts_pipeline_variable(self, mock_model_trainer, hyperparameter_ranges):
        """Regression for #5614 / #6171.

        ``random_seed`` must accept a pipeline variable (e.g. a ParameterInteger). Building the
        tuning job config assigns it to ``HyperParameterTuningJobConfig.random_seed`` under
        ``validate_assignment=True``; when that field was typed ``Optional[int]`` this raised
        ``ValidationError: 1 validation error for HyperParameterTuningJobConfig``.
        """
        from sagemaker.core.workflow.parameters import ParameterInteger

        seed = ParameterInteger(name="RandomState", default_value=42)
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            max_jobs=2,
            max_parallel_jobs=1,
            random_seed=seed,
        )

        assert tuner.random_seed is seed
        config = tuner._build_tuning_job_config()
        assert config.random_seed is seed

    def test_init_with_autotune(self, mock_model_trainer):
        """Test initialization with autotune enabled."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges={},
            autotune=True,
        )

        assert tuner.autotune is True

    def test_init_without_ranges_raises_error(self, mock_model_trainer):
        """Test initialization without hyperparameter ranges raises error."""
        with pytest.raises(ValueError, match="Need to specify hyperparameter ranges"):
            HyperparameterTuner(
                model_trainer=mock_model_trainer,
                objective_metric_name="accuracy",
                hyperparameter_ranges={},
            )

    def test_init_with_empty_ranges_raises_error(self, mock_model_trainer):
        """Test initialization with empty ranges raises error."""
        with pytest.raises(ValueError, match="Need to specify hyperparameter ranges"):
            HyperparameterTuner(
                model_trainer=mock_model_trainer,
                objective_metric_name="accuracy",
                hyperparameter_ranges=None,
            )

    def test_init_with_static_hyperparameters_without_autotune_raises_error(
        self, mock_model_trainer, hyperparameter_ranges
    ):
        """Test initialization with static hyperparameters without autotune raises error."""
        with pytest.raises(ValueError, match="hyperparameters_to_keep_static parameter is set"):
            HyperparameterTuner(
                model_trainer=mock_model_trainer,
                objective_metric_name="accuracy",
                hyperparameter_ranges=hyperparameter_ranges,
                hyperparameters_to_keep_static=["learning_rate"],
                autotune=False,
            )

    def test_init_with_duplicate_static_hyperparameters_raises_error(
        self, mock_model_trainer, hyperparameter_ranges
    ):
        """Test initialization with duplicate static hyperparameters raises error."""
        with pytest.raises(ValueError, match="Please remove duplicate names"):
            HyperparameterTuner(
                model_trainer=mock_model_trainer,
                objective_metric_name="accuracy",
                hyperparameter_ranges=hyperparameter_ranges,
                hyperparameters_to_keep_static=["learning_rate", "learning_rate"],
                autotune=True,
            )

    def test_init_with_model_trainer_name(self, mock_model_trainer, hyperparameter_ranges):
        """Test initialization with model_trainer_name."""
        tuner = HyperparameterTuner(
            model_trainer=mock_model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=hyperparameter_ranges,
            model_trainer_name="trainer1",
        )

        assert tuner.model_trainer is None
        assert tuner.model_trainer_dict == {"trainer1": mock_model_trainer}
        assert tuner.objective_metric_name_dict == {"trainer1": "accuracy"}
        assert tuner._hyperparameter_ranges_dict == {"trainer1": hyperparameter_ranges}


class TestHyperparameterTunerProperties:
    """Test HyperparameterTuner properties."""

    @pytest.fixture
    def tuner(self):
        """Create a basic tuner instance."""
        return HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(),
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

    def test_sagemaker_session_property(self, tuner):
        """Test sagemaker_session property."""
        assert tuner.sagemaker_session == tuner.model_trainer.sagemaker_session

    def test_hyperparameter_ranges_property(self, tuner):
        """Test hyperparameter_ranges property."""
        ranges = tuner.hyperparameter_ranges()
        assert "ContinuousParameterRanges" in ranges
        assert len(ranges["ContinuousParameterRanges"]) == 1
        assert ranges["ContinuousParameterRanges"][0]["name"] == "learning_rate"

    def test_hyperparameter_ranges_dict_property_returns_none(self, tuner):
        """Test hyperparameter_ranges_dict property when dict is None."""
        assert tuner.hyperparameter_ranges_dict() is None

    def test_hyperparameter_ranges_dict_property_with_dict(self):
        """Test hyperparameter_ranges_dict property with model_trainer_dict."""
        tuner = HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(),
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
            model_trainer_name="trainer1",
        )

        ranges_dict = tuner.hyperparameter_ranges_dict()
        assert "trainer1" in ranges_dict
        assert "ContinuousParameterRanges" in ranges_dict["trainer1"]


class TestHyperparameterTunerMethods:
    """Test HyperparameterTuner methods."""

    @pytest.fixture
    def tuner_with_job(self):
        """Create a tuner with a latest_tuning_job."""
        tuner = HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(),
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )
        tuner.latest_tuning_job = MagicMock()
        tuner._current_job_name = "test-tuning-job"
        return tuner

    def test_ensure_last_tuning_job_raises_error_when_none(self):
        """Test _ensure_last_tuning_job raises error when no job exists."""
        tuner = HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(),
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        with pytest.raises(ValueError):
            tuner._ensure_last_tuning_job()

    def test_stop_tuning_job(self, tuner_with_job):
        """Test stop_tuning_job method."""
        tuner_with_job.stop_tuning_job()
        tuner_with_job.latest_tuning_job.stop.assert_called_once()

    def test_describe(self, tuner_with_job):
        """Test describe method."""
        tuner_with_job.describe()
        tuner_with_job.latest_tuning_job.refresh.assert_called_once()

    def test_wait(self, tuner_with_job):
        """Test wait method."""
        tuner_with_job.wait()
        tuner_with_job.latest_tuning_job.wait.assert_called_once()

    def test_best_training_job(self, tuner_with_job):
        """Test best_training_job method."""
        mock_best_job = MagicMock()
        mock_best_job.training_job_name = "best-job-123"
        mock_best_job.training_job_definition_name = "training-def"

        mock_tuning_job = MagicMock()
        mock_tuning_job.best_training_job = mock_best_job
        tuner_with_job.latest_tuning_job.refresh.return_value = mock_tuning_job

        best_job = tuner_with_job.best_training_job()
        assert best_job == "best-job-123"

    def test_analytics(self, tuner_with_job):
        """Test analytics method."""
        with patch("sagemaker.train.tuner.HyperparameterTuningJobAnalytics") as mock_analytics:
            tuner_with_job.analytics()
            # Analytics is called with positional args
            assert mock_analytics.called
            call_args = mock_analytics.call_args
            assert (
                call_args[0][0] == tuner_with_job.latest_tuning_job.hyper_parameter_tuning_job_name
            )


class TestHyperparameterTunerValidation:
    """Test HyperparameterTuner validation methods."""

    def test_validate_model_trainer_dict_with_none(self):
        """Test _validate_model_trainer_dict with None."""
        with pytest.raises(ValueError, match="At least one model_trainer should be provided"):
            HyperparameterTuner._validate_model_trainer_dict(None)

    def test_validate_model_trainer_dict_with_empty_dict(self):
        """Test _validate_model_trainer_dict with empty dict."""
        with pytest.raises(ValueError, match="At least one model_trainer should be provided"):
            HyperparameterTuner._validate_model_trainer_dict({})

    def test_validate_dict_argument_with_none(self):
        """Test _validate_dict_argument with None returns without error."""
        # None is allowed and returns without raising
        HyperparameterTuner._validate_dict_argument("test_arg", None, ["key1", "key2"])

    def test_validate_dict_argument_with_invalid_keys(self):
        """Test _validate_dict_argument with invalid keys."""
        with pytest.raises(ValueError):
            HyperparameterTuner._validate_dict_argument(
                "test_arg",
                {"key1": "value1", "invalid_key": "value2"},
                ["key1", "key2"],
            )

    def test_validate_dict_argument_with_require_same_keys(self):
        """Test _validate_dict_argument with require_same_keys."""
        with pytest.raises(ValueError):
            HyperparameterTuner._validate_dict_argument(
                "test_arg",
                {"key1": "value1"},
                ["key1", "key2"],
                require_same_keys=True,
            )

    def test_tune_with_detailed_observability_config_raises_error(self):
        """Test tune rejects a ModelTrainer that sets a detailed observability configuration."""
        model_trainer = _create_mock_model_trainer()
        model_trainer._detailed_observability_config = DetailedObservabilityConfig(
            host_metrics=HostMetrics(metric_level="BASIC")
        )
        tuner = HyperparameterTuner(
            model_trainer=model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_hyperparameter_ranges(),
        )

        with patch.object(tuner, "_train_with_model_trainer") as mock_train:
            with pytest.raises(
                ValueError, match="does not support 'detailed_observability_config'"
            ):
                tuner.tune()
        mock_train.assert_not_called()

    def test_tune_with_detailed_observability_config_in_dict_raises_error(self):
        """Test tune rejects a detailed observability configuration on any dict ModelTrainer."""
        model_trainer = _create_mock_model_trainer()
        model_trainer._detailed_observability_config = DetailedObservabilityConfig(
            host_metrics=HostMetrics(metric_level="BASIC")
        )
        tuner = HyperparameterTuner.create(
            model_trainer_dict={
                "trainer1": _create_mock_model_trainer(),
                "trainer2": model_trainer,
            },
            objective_metric_name_dict={"trainer1": "accuracy", "trainer2": "accuracy"},
            hyperparameter_ranges_dict={
                "trainer1": _create_hyperparameter_ranges(),
                "trainer2": _create_hyperparameter_ranges(),
            },
        )

        with patch.object(tuner, "_train_with_model_trainer_dict") as mock_train:
            with pytest.raises(
                ValueError, match="does not support 'detailed_observability_config'"
            ):
                tuner.tune()
        mock_train.assert_not_called()

    def test_tune_with_empty_detailed_observability_config_raises_error(self):
        """Test tune rejects an empty detailed observability configuration too."""
        model_trainer = _create_mock_model_trainer()
        model_trainer._detailed_observability_config = DetailedObservabilityConfig()
        tuner = HyperparameterTuner(
            model_trainer=model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_hyperparameter_ranges(),
        )

        with patch.object(tuner, "_train_with_model_trainer") as mock_train:
            with pytest.raises(
                ValueError, match="does not support 'detailed_observability_config'"
            ):
                tuner.tune()
        mock_train.assert_not_called()

    def test_tune_without_detailed_observability_config_starts_tuning(self):
        """Test tune proceeds when the ModelTrainer sets no detailed observability configuration."""
        tuner = HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(),
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_hyperparameter_ranges(),
        )

        with patch.object(tuner, "_train_with_model_trainer") as mock_train:
            tuner.tune(wait=False)
        mock_train.assert_called_once()


class TestHyperparameterTunerStaticMethods:
    """Test HyperparameterTuner static methods."""

    def test_prepare_static_hyperparameters(self):
        """Test _prepare_static_hyperparameters method."""
        mock_trainer = _create_mock_model_trainer()
        hyperparameter_ranges = _create_single_hp_range()

        static_hps = HyperparameterTuner._prepare_static_hyperparameters(
            mock_trainer, hyperparameter_ranges
        )

        assert "batch_size" in static_hps
        assert "optimizer" in static_hps
        assert "learning_rate" not in static_hps

    def test_prepare_parameter_ranges_from_job_description(self):
        """Test _prepare_parameter_ranges_from_job_description method."""
        parameter_ranges = {
            "ContinuousParameterRanges": [
                {"Name": "learning_rate", "MinValue": "0.001", "MaxValue": "0.1"}
            ],
            "IntegerParameterRanges": [{"Name": "batch_size", "MinValue": "32", "MaxValue": "256"}],
            "CategoricalParameterRanges": [
                {"Name": "optimizer", "Values": ["sgd", "adam", "rmsprop"]}
            ],
        }

        ranges = HyperparameterTuner._prepare_parameter_ranges_from_job_description(
            parameter_ranges
        )

        assert "learning_rate" in ranges
        assert isinstance(ranges["learning_rate"], ContinuousParameter)
        assert "batch_size" in ranges
        assert isinstance(ranges["batch_size"], IntegerParameter)
        assert "optimizer" in ranges
        assert isinstance(ranges["optimizer"], CategoricalParameter)

    def test_extract_hyperparameters_from_parameter_ranges(self):
        """Test _extract_hyperparameters_from_parameter_ranges method."""
        parameter_ranges = {
            "ContinuousParameterRanges": [
                {"Name": "learning_rate", "MinValue": "0.001", "MaxValue": "0.1"}
            ],
            "IntegerParameterRanges": [{"Name": "batch_size", "MinValue": "32", "MaxValue": "256"}],
            "CategoricalParameterRanges": [],
        }

        hyperparameters = HyperparameterTuner._extract_hyperparameters_from_parameter_ranges(
            parameter_ranges
        )

        assert "learning_rate" in hyperparameters
        assert "batch_size" in hyperparameters

    def test_prepare_parameter_ranges_for_tuning(self):
        """Test _prepare_parameter_ranges_for_tuning method."""
        parameter_ranges = _create_hyperparameter_ranges()

        processed_ranges = HyperparameterTuner._prepare_parameter_ranges_for_tuning(
            parameter_ranges
        )

        assert "ContinuousParameterRanges" in processed_ranges
        assert "IntegerParameterRanges" in processed_ranges
        assert "CategoricalParameterRanges" in processed_ranges
        assert len(processed_ranges["ContinuousParameterRanges"]) == 1
        assert len(processed_ranges["IntegerParameterRanges"]) == 1
        assert len(processed_ranges["CategoricalParameterRanges"]) == 1

    def test_build_training_job_definition_includes_internal_channels(self):
        """Test that _build_training_job_definition includes ModelTrainer's internal channels.

        This test verifies the fix for GitHub issue #5508 where tuning jobs were missing
        internal channels (code, sm_drivers) that ModelTrainer creates for custom training.
        """
        from sagemaker.core.training.configs import InputData

        # Create mock ModelTrainer with internal channels (code, sm_drivers)
        mock_trainer = _create_mock_model_trainer(with_internal_channels=True)

        # User-provided inputs
        user_inputs = [
            InputData(channel_name="train", data_source="s3://bucket/train"),
            InputData(channel_name="validation", data_source="s3://bucket/val"),
        ]

        tuner = HyperparameterTuner(
            model_trainer=mock_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        # Build training job definition
        definition = tuner._build_training_job_definition(user_inputs)

        # Verify all channels are included
        channel_names = [ch.channel_name for ch in definition.input_data_config]
        assert "code" in channel_names, "Internal 'code' channel should be included"
        assert "sm_drivers" in channel_names, "Internal 'sm_drivers' channel should be included"
        assert "train" in channel_names, "User 'train' channel should be included"
        assert "validation" in channel_names, "User 'validation' channel should be included"
        assert len(channel_names) == 4, "Should have exactly 4 channels"

    def test_build_training_job_definition_preserves_content_type(self):
        """Regression for #5632.

        Converting an InputData to a Channel must carry over content_type, otherwise built-in
        algorithms fail because the container doesn't know the data format.
        """
        from sagemaker.core.training.configs import InputData

        tuner = HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(),
            objective_metric_name="validation:auc",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        definition = tuner._build_training_job_definition(
            [
                InputData(
                    channel_name="train",
                    data_source="s3://bucket/train/train.csv",
                    content_type="csv",
                )
            ]
        )

        train_channel = next(
            ch for ch in definition.input_data_config if ch.channel_name == "train"
        )
        assert train_channel.content_type == "csv"

    def test_build_training_job_definition_includes_spot_params(self):
        """Test that _build_training_job_definition includes spot parameters."""
        tuner = HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(with_spot_training=True),
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        # Build training job definition
        definition = tuner._build_training_job_definition(None)

        # Verify managed spot training enabled
        assert definition.enable_managed_spot_training is True, "Spot should be enabled"
        assert isinstance(
            definition.stopping_condition.max_wait_time_in_seconds, int
        ), "Max wait time should be set"

    def test_pipeline_session_request_keeps_tuning_job_name(self):
        """Regression for #6299 / #5776.

        Under a PipelineSession the tuning request must KEEP HyperParameterTuningJobName. The
        TuningStep strips it via trim_request_dict (dropped by default, prefix preserved when
        use_custom_job_prefix=True); popping it here left use_custom_job_prefix nothing to preserve.
        """
        from unittest.mock import Mock
        from sagemaker.core.workflow.pipeline_context import PipelineSession

        pipeline_session = Mock(spec=PipelineSession)
        mock_trainer = _create_mock_model_trainer()
        mock_trainer.sagemaker_session = pipeline_session

        tuner = HyperparameterTuner(
            model_trainer=mock_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )
        tuner._current_job_name = "my-prefix-2026-01-01-00-00-00-000"

        tuner._start_tuning_job(inputs=None)

        pipeline_session._intercept_create_request.assert_called_once()
        serialized_request = pipeline_session._intercept_create_request.call_args.args[0]
        assert "HyperParameterTuningJobName" in serialized_request
        assert serialized_request["HyperParameterTuningJobName"].startswith("my-prefix")

        # The name must be strippable back to the base, or trim_request_dict would preserve a
        # definition-time timestamp instead of the prefix when use_custom_job_prefix=True.
        from sagemaker.core.common_utils import base_from_name

        assert base_from_name(serialized_request["HyperParameterTuningJobName"]) == "my-prefix"

    def test_build_training_job_definition_includes_environment_variables(self):
        """Test that _build_training_job_definition includes environment variables.

        This test verifies the fix for GitHub issue #5613 where tuning jobs were
        missing environment variables that were set on the ModelTrainer.
        """
        mock_trainer = _create_mock_model_trainer()
        mock_trainer.environment = {
            "FOO": "bar",
            "RANDOM_STATE": "42",
        }

        tuner = HyperparameterTuner(
            model_trainer=mock_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        definition = tuner._build_training_job_definition(None)

        assert definition.environment is not None, "Environment should not be None"
        assert definition.environment == {
            "FOO": "bar",
            "RANDOM_STATE": "42",
        }, "Environment variables should match those set on ModelTrainer"

    def test_build_training_job_definition_with_none_environment(self):
        """Test that _build_training_job_definition handles None environment gracefully.

        When environment is None, it should not be passed to the Pydantic constructor,
        so the field stays as Unassigned (excluded from serialization).
        """
        from sagemaker.core.utils.utils import Unassigned

        mock_trainer = _create_mock_model_trainer()
        mock_trainer.environment = None

        tuner = HyperparameterTuner(
            model_trainer=mock_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        definition = tuner._build_training_job_definition(None)

        assert isinstance(
            definition.environment, Unassigned
        ), "Environment should be Unassigned when model_trainer.environment is None"

    def test_build_training_job_definition_with_empty_environment(self):
        """Test that _build_training_job_definition passes through empty environment.

        An empty dict is valid for the SageMaker API, so we pass it through as-is
        rather than silently converting it to None.
        """
        mock_trainer = _create_mock_model_trainer()
        mock_trainer.environment = {}

        tuner = HyperparameterTuner(
            model_trainer=mock_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        definition = tuner._build_training_job_definition(None)

        assert definition.environment == {}, "Empty dict environment should be passed through as-is"

    def test_build_training_job_definition_passes_through_output_data_config(self):
        """Test that _build_training_job_definition passes through the full OutputDataConfig.

        This verifies that fields like kms_key_id and compression_type from
        ModelTrainer.output_data_config are preserved in the tuning job definition,
        rather than only copying s3_output_path.
        """
        from sagemaker.core.shapes import OutputDataConfig

        mock_trainer = _create_mock_model_trainer()
        mock_trainer.output_data_config = OutputDataConfig(
            s3_output_path="s3://bucket/output",
            kms_key_id="arn:aws:kms:us-west-2:123456789012:key/abc123",
            compression_type="NONE",
        )

        tuner = HyperparameterTuner(
            model_trainer=mock_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

        definition = tuner._build_training_job_definition(None)

        assert (
            definition.output_data_config is mock_trainer.output_data_config
        ), "output_data_config should be the same object from ModelTrainer"
        assert definition.output_data_config.kms_key_id == (
            "arn:aws:kms:us-west-2:123456789012:key/abc123"
        ), "kms_key_id should be preserved"
        assert (
            definition.output_data_config.compression_type == "NONE"
        ), "compression_type should be preserved"
        assert (
            definition.output_data_config.s3_output_path == "s3://bucket/output"
        ), "s3_output_path should be preserved"


class TestBuildTrainingJobDefinitionCheckpointAndRetry:
    """Regression for #6500.

    ``_build_training_job_definition`` dropped ``checkpoint_config`` and
    ``retry_strategy``, so a tuned job could not resume from its configured
    checkpoint and ignored the configured retry count.
    """

    @staticmethod
    def _tuner(trainer):
        return HyperparameterTuner(
            model_trainer=trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

    def test_checkpoint_config_is_propagated(self):
        trainer = _create_mock_model_trainer()
        trainer.checkpoint_config = CheckpointConfig(
            s3_uri="s3://bucket/checkpoints/", local_path="/opt/ml/checkpoints"
        )

        definition = self._tuner(trainer)._build_training_job_definition(None)

        assert definition.checkpoint_config == trainer.checkpoint_config

    def test_retry_strategy_is_propagated(self):
        trainer = _create_mock_model_trainer()
        trainer._retry_strategy = RetryStrategy(maximum_retry_attempts=10)

        definition = self._tuner(trainer)._build_training_job_definition(None)

        assert definition.retry_strategy == trainer._retry_strategy

    def test_managed_spot_trainer_keeps_both(self):
        trainer = _create_mock_model_trainer(with_spot_training=True)
        trainer.checkpoint_config = CheckpointConfig(s3_uri="s3://bucket/checkpoints/")
        trainer._retry_strategy = RetryStrategy(maximum_retry_attempts=3)

        definition = self._tuner(trainer)._build_training_job_definition(None)

        assert definition.enable_managed_spot_training is True
        assert definition.checkpoint_config.s3_uri == "s3://bucket/checkpoints/"
        assert definition.retry_strategy.maximum_retry_attempts == 3

    def test_omitted_values_stay_unassigned(self):
        trainer = _create_mock_model_trainer()
        trainer.checkpoint_config = None
        trainer._retry_strategy = None

        definition = self._tuner(trainer)._build_training_job_definition(None)

        assert not isinstance(definition.checkpoint_config, CheckpointConfig)
        assert not isinstance(definition.retry_strategy, RetryStrategy)


class TestBuildTrainingJobDefinitionVolumeKmsKey:
    """Regression for #6521.

    ``_build_training_job_definition`` dropped ``volume_kms_key_id`` from
    ``ModelTrainer.compute``, so HPO child training jobs silently failed to
    encrypt their storage volumes with the configured customer-managed KMS key.
    """

    @staticmethod
    def _tuner(trainer):
        return HyperparameterTuner(
            model_trainer=trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
        )

    def test_explicit_key_is_propagated(self):
        trainer = _create_mock_model_trainer()
        trainer.compute.volume_kms_key_id = (
            "arn:aws:kms:us-east-2:123456789012:key/00000000-0000-0000-0000-000000000000"
        )

        definition = self._tuner(trainer)._build_training_job_definition(None)

        assert definition.resource_config.volume_kms_key_id == (
            "arn:aws:kms:us-east-2:123456789012:key/00000000-0000-0000-0000-000000000000"
        )

    def test_plain_string_key_is_propagated(self):
        trainer = _create_mock_model_trainer()
        trainer.compute.volume_kms_key_id = "1234abcd-12ab-34cd-56ef-1234567890ab"

        definition = self._tuner(trainer)._build_training_job_definition(None)

        assert (
            definition.resource_config.volume_kms_key_id == "1234abcd-12ab-34cd-56ef-1234567890ab"
        )

    def test_pipeline_variable_key_is_propagated(self):
        trainer = _create_mock_model_trainer()
        kms_param = ParameterString(name="VolumeKmsKeyId")
        trainer.compute.volume_kms_key_id = kms_param

        definition = self._tuner(trainer)._build_training_job_definition(None)

        assert definition.resource_config.volume_kms_key_id is kms_param

    def test_omitted_key_stays_unassigned(self):
        from sagemaker.core.utils.utils import Unassigned

        trainer = _create_mock_model_trainer()
        trainer.compute.volume_kms_key_id = None

        definition = self._tuner(trainer)._build_training_job_definition(None)

        # Leaving the field Unassigned keeps VolumeKmsKeyId out of the
        # serialized CreateHyperParameterTuningJob request.
        assert isinstance(definition.resource_config.volume_kms_key_id, Unassigned)


class TestHyperparameterTunerTagInheritance:
    """Test tag inheritance from ModelTrainer (issue #6472)."""

    @pytest.fixture
    def trainer_with_tag_objects(self):
        """Create a mock ModelTrainer whose tags are v3 ``Tag`` objects."""
        trainer = _create_mock_model_trainer()
        trainer.tags = [Tag(key="project", value="ml-project")]
        return trainer

    @staticmethod
    def _create_tuner(model_trainer, tags=None, include_jumpstart_tags=False):
        """Create a tuner with JumpStart tagging disabled by default."""
        tuner = HyperparameterTuner(
            model_trainer=model_trainer,
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
            tags=tags,
        )
        tuner.sagemaker_session.settings.include_jumpstart_tags = include_jumpstart_tags
        return tuner

    def test_inherits_tag_objects_from_model_trainer(self, trainer_with_tag_objects):
        """Test v3 ``Tag`` objects are normalized to boto-style dicts when inherited."""
        tuner = self._create_tuner(trainer_with_tag_objects)

        tuner._prepare_tags_for_tuning()

        assert tuner.tags == [{"Key": "project", "Value": "ml-project"}]

    def test_merges_tag_objects_with_boto_style_tuner_tags(self, trainer_with_tag_objects):
        """Test inherited ``Tag`` objects merge with the tuner's own boto-style tags."""
        tuner = self._create_tuner(
            trainer_with_tag_objects, tags=[{"Key": "owner", "Value": "team"}]
        )

        tuner._prepare_tags_for_tuning()

        assert tuner.tags == [
            {"Key": "owner", "Value": "team"},
            {"Key": "project", "Value": "ml-project"},
        ]

    def test_does_not_duplicate_equivalent_tags(self, trainer_with_tag_objects):
        """Test a tuner tag equal to an inherited ``Tag`` object is not added twice."""
        tuner = self._create_tuner(
            trainer_with_tag_objects, tags=[{"Key": "project", "Value": "ml-project"}]
        )

        tuner._prepare_tags_for_tuning()

        assert tuner.tags == [{"Key": "project", "Value": "ml-project"}]

    def test_tags_stay_none_when_no_tags_are_set(self):
        """Test tags remain None when neither the tuner nor the trainer has tags."""
        trainer = _create_mock_model_trainer()
        trainer.tags = None
        tuner = self._create_tuner(trainer)

        tuner._prepare_tags_for_tuning()

        assert tuner.tags is None

    def test_jumpstart_tag_helper_receives_boto_style_tags(self, trainer_with_tag_objects):
        """Test tags are normalized before being passed to the JumpStart tag helper.

        ``add_jumpstart_uri_tags`` subscripts each tag with ``tag["Key"]``, so it fails
        on ``Tag`` objects too.
        """
        tuner = self._create_tuner(trainer_with_tag_objects, include_jumpstart_tags=True)

        with patch("sagemaker.train.tuner.add_jumpstart_uri_tags") as mock_add_tags:
            mock_add_tags.side_effect = lambda tags, **kwargs: tags
            tuner._prepare_tags_for_tuning()

        passed_tags = mock_add_tags.call_args[1]["tags"]
        assert passed_tags == [{"Key": "project", "Value": "ml-project"}]

    def test_start_tuning_job_converts_tag_objects(self, trainer_with_tag_objects):
        """Test ``_start_tuning_job`` accepts ``Tag`` objects left on ``tuner.tags``."""
        tuner = self._create_tuner(trainer_with_tag_objects)
        tuner._current_job_name = "test-tuning-job"
        tuner.tags = [Tag(key="project", value="ml-project")]

        with patch("sagemaker.train.tuner.HyperParameterTuningJob") as mock_tuning_job:
            tuner._start_tuning_job(None)

        tags = mock_tuning_job.create.call_args[1]["tags"]
        assert tags == [Tag(key="project", value="ml-project")]

    def test_to_boto_tag_normalizes_lowercase_dicts(self):
        """Test lowercase tag dicts are normalized to boto-style dicts."""
        assert _to_boto_tag({"key": "project", "value": "ml-project"}) == {
            "Key": "project",
            "Value": "ml-project",
        }

    def test_to_boto_tag_passes_through_unknown_tags(self):
        """Test tags that are neither ``Tag`` objects nor dicts are left untouched."""
        parameter = ParameterString(name="TagValue")

        assert _to_boto_tag(parameter) is parameter


class TestTransferLearningTunerWarmStartConfig:
    """Test the warm start config that ``transfer_learning_tuner`` builds."""

    @staticmethod
    def _parent_names(tuner):
        parents = tuner.warm_start_config.parent_hyper_parameter_tuning_jobs
        return [parent.hyper_parameter_tuning_job_name for parent in parents]

    def test_parents_and_metric_definitions_are_carried_over(self):
        """Test the new tuner names its parents and keeps the metric definitions."""
        metric_definitions = [{"Name": "accuracy", "Regex": "accuracy=([0-9.]+)"}]
        tuner = HyperparameterTuner(
            model_trainer=_create_mock_model_trainer(),
            objective_metric_name="accuracy",
            hyperparameter_ranges=_create_single_hp_range(),
            metric_definitions=metric_definitions,
        )
        tuner.latest_tuning_job = MagicMock(hyper_parameter_tuning_job_name="parent-job")

        pipeline_parent = ParameterString(name="ParentJob")

        new_tuner = tuner.transfer_learning_tuner(additional_parents={"other-job", pipeline_parent})

        assert new_tuner.warm_start_config.warm_start_type == "TransferLearning"
        assert self._parent_names(new_tuner) == ["other-job", "parent-job", pipeline_parent]
        assert new_tuner.metric_definitions == metric_definitions

    def test_tuner_created_from_model_trainer_dict(self):
        """Test a tuner built with ``create`` can also be warm started."""
        tuner = HyperparameterTuner.create(
            model_trainer_dict={"trainer": _create_mock_model_trainer()},
            objective_metric_name_dict={"trainer": "accuracy"},
            hyperparameter_ranges_dict={"trainer": _create_single_hp_range()},
        )
        tuner.latest_tuning_job = MagicMock(hyper_parameter_tuning_job_name="parent-job")

        new_tuner = tuner.transfer_learning_tuner()

        assert new_tuner.warm_start_config.warm_start_type == "TransferLearning"
        assert self._parent_names(new_tuner) == ["parent-job"]
