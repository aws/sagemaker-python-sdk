"""A fine-tune hyperparameter can be a pipeline parameter.

Under a PipelineSession the value is not known until the pipeline runs, so it cannot be
type- or range-checked at definition time. It must reach the training request as a runtime
string, and recipe resolution must leave it alone.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sagemaker.core.helper.pipeline_variable import PipelineVariable
from sagemaker.core.workflow.parameters import ParameterFloat, ParameterInteger
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.common import FineTuningOptions
from sagemaker.train.common_utils import recipe_utils

SPECS = {
    "learning_rate": {"default": 0.0002, "type": "float", "min": 0.0, "max": 1.0},
    "max_epochs": {"default": 3, "type": "integer", "min": 1},
    "dataset_max_len": {"default": 1024, "type": "integer"},
}


def _options():
    return FineTuningOptions(SPECS, sequence_length=2048)


class TestFineTuningOptionsAcceptsPipelineVariable:
    def test_set_does_not_raise(self):
        options = _options()
        options.learning_rate = ParameterFloat(name="LearningRate", default_value=0.0001)
        options.max_epochs = ParameterInteger(name="Epochs", default_value=2)
        assert isinstance(options.learning_rate, PipelineVariable)
        assert {"learning_rate", "max_epochs"} <= options._user_set

    def test_literal_values_are_still_checked(self):
        options = _options()
        with pytest.raises(ValueError, match="must be a number"):
            options.learning_rate = "fast"
        with pytest.raises(ValueError, match="must be <= 1.0"):
            options.learning_rate = 2.0

    def test_to_dict_renders_a_runtime_string(self):
        options = _options()
        options.learning_rate = ParameterFloat(name="LearningRate", default_value=0.0001)
        result = options.to_dict()
        assert result["learning_rate"].expr == {
            "Std:Join": {"On": "", "Values": [{"Get": "Parameters.LearningRate"}]}
        }
        assert result["max_epochs"] == "3"
        user = options.to_user_dict()
        assert isinstance(user["learning_rate"], PipelineVariable)

    def test_length_check_skips_a_pipeline_variable(self):
        options = _options()
        options.dataset_max_len = ParameterInteger(name="MaxLen", default_value=4096)
        options.validate_length_constraints()


class TestRecipeResolutionLeavesPipelineVariablesOut:
    def test_pipeline_variable_is_not_passed_as_an_override(self):
        options = _options()
        options.learning_rate = ParameterFloat(name="LearningRate", default_value=0.0001)
        options.max_epochs = 5
        with patch.object(recipe_utils, "resolve_recipe", return_value={}) as resolve:
            recipe_utils.get_resolved_recipe_from_context(
                recipe_path=None,
                overrides=None,
                hyperparameters=options,
                resolved_cache=None,
                template_section="training_config",
            )
        assert resolve.call_args.kwargs["overrides"] == {"training_config": {"max_epochs": 5}}

    def test_merge_keeps_the_pipeline_variable_over_the_recipe_default(self):
        options = _options()
        options.learning_rate = ParameterFloat(name="LearningRate", default_value=0.0001)
        trainer = SimpleNamespace(
            hyperparameters=options,
            compute=object(),
            get_resolved_recipe=lambda: {"learning_rate": 0.0002, "max_epochs": 3},
        )
        final = BaseTrainer._apply_recipe_to_hyperparameters(trainer, options.to_dict())
        assert isinstance(final["learning_rate"], PipelineVariable)
        assert final["max_epochs"] == "3"
