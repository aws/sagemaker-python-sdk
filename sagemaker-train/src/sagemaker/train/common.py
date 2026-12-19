"""Common types and options shared across SageMaker training modules."""

from typing import Dict, Any, Optional
from enum import Enum
from sagemaker.core.telemetry.telemetry_logging import (
    _telemetry_emitter,
    _emit_failure_telemetry,
)
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.helper.pipeline_variable import PipelineVariable

JOB_TYPE = "FineTuning"


def _hyperparameter_string(value):
    """A hyperparameter value as the training request takes it: a string, or a runtime string."""
    if isinstance(value, PipelineVariable):
        return value.to_string()
    return str(value)


class TrainingType(Enum):
    """Training types for fine-tuning."""

    LORA = "LORA"
    FULL = "FULL"


class CustomizationTechnique(Enum):
    """Customization techniques for fine-tuning."""

    SFT = "SFT"
    RLVR = "RLVR"
    RLAIF = "RLAIF"
    DPO = "DPO"
    CPT = "CPT"


class FineTuningOptions:
    """Dynamic class for fine-tuning options with validation."""

    def __init__(self, options_dict: Dict[str, Any], sequence_length: int = None):
        self._specs = options_dict.copy()
        self._user_set = set()
        self._initialized = False
        # Recipe's supported sequence-length ceiling (prompt + response for RL,
        # or max_length for SFT/DPO). Used by validate_length_constraints().
        self._sequence_length = sequence_length
        # Extract default values and set as attributes (no validation during init)
        for key, spec in options_dict.items():
            default_value = spec.get("default") if isinstance(spec, dict) else spec
            super().__setattr__(key, default_value)
        self._initialized = True

    # SFT/DPO recipes express the single-example length ceiling as
    # "dataset_max_len" (verl and llmft templates). It maps to the recipe's
    # sequence-length ceiling, so validation checks it.
    _MAX_LENGTH_PARAMS = ("dataset_max_len",)

    # Options that carry a length. With ``_enforce_sequence_length`` off (serverful compute),
    # their recipe-spec ``max`` and the recipe sequence-length ceiling are not enforced: on
    # SMTJ the customer picks the settings and an instance that holds them.
    _LENGTH_PARAMS = ("dataset_max_len", "max_prompt_length", "max_response_length")
    _enforce_sequence_length = True

    def set_sequence_length_enforcement(self, enforce: bool) -> None:
        """Turn the recipe sequence-length ceiling on or off for length options."""
        object.__setattr__(self, "_enforce_sequence_length", bool(enforce))

    def validate_length_constraints(self):
        """Enforce that selected lengths fit the recipe's sequence_length.

        For RL recipes: max_prompt_length + max_response_length must not exceed
        sequence_length. For SFT/DPO: the single-example length (dataset_max_len)
        must not exceed it. Per-field min/max are already enforced on assignment;
        this adds the cross-field sum check that a per-field max cannot express.

        Framework-agnostic: gated only on the recipe's sequence_length metadata,
        not on the model family. No-op if sequence_length is unknown or the
        relevant params are absent.
        """
        if self._sequence_length is None or not self._enforce_sequence_length:
            return

        # A pipeline variable's value is known only at execution, so it cannot be checked here.
        def _literal(name):
            value = getattr(self, name, None)
            return None if isinstance(value, PipelineVariable) else value

        prompt = _literal("max_prompt_length")
        response = _literal("max_response_length")
        if prompt is not None and response is not None:
            total = prompt + response
            if total > self._sequence_length:
                raise ValueError(
                    f"max_prompt_length ({prompt}) + max_response_length ({response}) "
                    f"= {total} exceeds the recipe's supported sequence length "
                    f"({self._sequence_length}). Lower max_prompt_length and/or "
                    f"max_response_length so their sum is within {self._sequence_length}."
                )

        for param in self._MAX_LENGTH_PARAMS:
            max_length = _literal(param)
            if max_length is not None and max_length > self._sequence_length:
                raise ValueError(
                    f"{param} ({max_length}) exceeds the recipe's supported sequence "
                    f"length ({self._sequence_length}). Set {param} to "
                    f"{self._sequence_length} or lower."
                )

    def to_dict(self) -> Dict[str, Any]:
        """Convert back to dictionary for hyperparameters with string values.

        A pipeline variable becomes a runtime string (``to_string()``), because
        ``str()`` on one raises and the training request takes strings only.
        """
        return {
            k: _hyperparameter_string(v)
            for k in self._specs.keys()
            if (v := getattr(self, k)) is not None
        }

    @property
    def sequence_length(self) -> Optional[int]:
        """The recipe's sequence length in tokens (the ceiling the length options follow)."""
        return self._sequence_length

    def to_spec_dict(self) -> Dict[str, Dict[str, Any]]:
        """Return every option's spec: ``default``, ``type`` and any ``min``, ``max`` or ``enum``.

        A copy, so the caller can read or serialize it without touching the options. Options
        defined without a spec dict come back as ``{"default": <value>}``.
        """
        import copy

        return {
            name: copy.deepcopy(spec) if isinstance(spec, dict) else {"default": spec}
            for name, spec in self._specs.items()
        }

    def to_user_dict(self) -> Dict[str, Any]:
        """Return only user-explicitly-set hyperparameters as string key-value pairs."""
        return {
            k: _hyperparameter_string(getattr(self, k))
            for k in self._user_set
            if getattr(self, k, None) is not None
        }

    def __setattr__(self, name: str, value: Any):
        """Set an attribute, routing private names to the instance dict."""
        if name.startswith("_"):
            super().__setattr__(name, value)
        elif hasattr(self, "_specs") and name in self._specs:
            # Only validate if initialized (user is setting values)
            if getattr(self, "_initialized", False):
                spec = self._specs[name]
                # A pipeline variable is checked by the service at execution, not here.
                if isinstance(spec, dict) and not isinstance(value, PipelineVariable):
                    try:
                        self._validate_value(name, value, spec)
                    except Exception as exc:
                        _emit_failure_telemetry(
                            Feature.MODEL_CUSTOMIZATION, "FineTuningOptions.__setattr__", exc
                        )
                        raise
                self._user_set.add(name)
            super().__setattr__(name, value)
        elif hasattr(self, "_specs"):
            exc = AttributeError(
                f"'{name}' is not a valid fine-tuning option. "
                f"Valid options: {list(self._specs.keys())}"
            )
            _emit_failure_telemetry(
                Feature.MODEL_CUSTOMIZATION, "FineTuningOptions.__setattr__", exc
            )
            raise exc
        else:
            super().__setattr__(name, value)

    def _validate_value(self, name: str, value: Any, spec: Dict[str, Any]):
        """Validate value against parameter specification."""
        # Type validation
        expected_type = spec.get("type")
        if expected_type == "float" and not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {type(value).__name__}")
        if expected_type == "integer" and not isinstance(value, int):
            raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
        if expected_type == "string" and not isinstance(value, str):
            raise ValueError(f"{name} must be a string, got {type(value).__name__}")

        # Range validation
        if "min" in spec and value < spec["min"]:
            raise ValueError(f"{name} must be >= {spec['min']}, got {value}")
        skip_max = name in self._LENGTH_PARAMS and not self._enforce_sequence_length
        if "max" in spec and value > spec["max"] and not skip_max:
            raise ValueError(f"{name} must be <= {spec['max']}, got {value}")

        # Enum validation
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"{name} must be one of {spec['enum']}, got {value}")

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="FineTuningOptions.get_info")
    def get_info(self, param_name: str = None):
        """Display parameter information in a user-friendly format."""
        if param_name:
            if param_name not in self._specs:
                raise ValueError(
                    f"Parameter '{param_name}' not found. Available: {list(self._specs.keys())}"
                )
            params_to_show = {param_name: self._specs[param_name]}
        else:
            params_to_show = self._specs

        for name, spec in params_to_show.items():
            if isinstance(spec, dict):
                print(f"\n{name}:")
                print(f"  Current value: {getattr(self, name)}")
                print(f"  Type: {spec.get('type', 'unknown')}")
                print(f"  Default: {spec.get('default', 'N/A')}")
                if "min" in spec and "max" in spec:
                    print(f"  Range: {spec['min']} - {spec['max']}")
                elif "min" in spec:
                    print(f"  Min: {spec['min']}")
                elif "max" in spec:
                    print(f"  Max: {spec['max']}")
                if "enum" in spec:
                    print(f"  Valid options: {spec['enum']}")
                if spec.get("required"):
                    print("  Required: Yes")
            else:
                print(f"\n{name}: {getattr(self, name)}")
