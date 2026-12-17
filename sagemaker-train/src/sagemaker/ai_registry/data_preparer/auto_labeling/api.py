# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""Supported public helpers for SageMaker AI auto-labeling callers.

These helpers intentionally expose preflight information without exposing the
project-folder operators used by the skill implementation.
"""

from __future__ import absolute_import

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

from sagemaker.core.experimental import experimental
from sagemaker.core.telemetry import Feature, _telemetry_emitter


@experimental(
    since="3.33.0",
    note="The preflight collision checks and report fields may change based on labeling workflows.",
)
@dataclass(frozen=True)
class FieldCollision:
    """One input field that the selected labeling configuration would overwrite."""

    field: str
    producer: str
    reason: str
    severity: str = "error"


@experimental(
    since="3.33.0",
    note="The preflight collision checks and report fields may change based on labeling workflows.",
)
@dataclass(frozen=True)
class LabelingPreflightReport:
    """The deterministic input-field safety result before a labeling submission."""

    collisions: Tuple[FieldCollision, ...]
    advisory: bool

    @property
    def safe_to_submit(self) -> bool:
        """Whether the supplied authoritative field list has no known conflicts."""
        return not self.advisory and not any(
            collision.severity == "error" for collision in self.collisions
        )


def _normalized_fields(values: Iterable[str], name: str) -> Tuple[str, ...]:
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError("%s must be an iterable of field names" % name) from exc
    if not all(isinstance(value, str) and value for value in result):
        raise ValueError("%s contains an invalid field name" % name)
    if len(set(result)) != len(result):
        raise ValueError("%s contains duplicate field names" % name)
    return result


def _enabled_option_flags(options: Optional[Any]) -> set:
    if options is None:
        return set()
    # Import after public package initialization for the same cycle boundary as
    # the field contract below.
    from sagemaker.ai_registry.data_preparer.auto_labeling.shapes import (
        ClassificationLabelingOptions,
    )

    if not isinstance(options, ClassificationLabelingOptions):
        raise ValueError("options must be a ClassificationLabelingOptions instance")
    confidence = options.confidence
    flags = set()
    if confidence is not None and confidence.method == "verbalized":
        flags.add("--confidence-method verbalized")
    if confidence is not None and confidence.recalibration:
        flags.add("--confidence-recalibration")
    return flags


@experimental(
    since="3.33.0",
    note="The preflight collision checks and report fields may change based on labeling workflows.",
)
@_telemetry_emitter(feature=Feature.DATA_PREPARATION, func_name="validate_labeling_inputs")
def validate_labeling_inputs(
    input_fields: Iterable[str],
    *,
    text_fields: Iterable[str],
    prediction_field: Optional[str] = None,
    options: Optional[Any] = None,
    authoritative_schema: bool = True,
) -> LabelingPreflightReport:
    """Report every known input/output field collision before job submission.

    Args:
        input_fields: Every field in the input schema. Set ``authoritative_schema``
            to ``False`` only when this came from a sample row rather than a full
            schema; the returned report is then advisory and must not be treated as
            proof that a submission is safe.
        text_fields: Fields selected for model input.
        prediction_field: The field that will receive the predicted label.
        options: A typed :class:`ClassificationLabelingOptions` instance. Its
            ``confidence.method="verbalized"`` and non-empty ``recalibration``
            fields enable their corresponding output-field checks.
        authoritative_schema: Whether ``input_fields`` represents the full schema.

    Returns:
        A report with a collision for each selected input field that a labeling job,
        review flow, or enabled option writes or hides.
    """
    # Import after the public auto-labeling package completes initialization.
    # Importing operators at module load creates a configs -> shapes -> public
    # package -> operators -> job/request -> configs cycle.
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _fields

    fields = _normalized_fields(input_fields, "input_fields")
    selected_text = set(_normalized_fields(text_fields, "text_fields"))
    if not selected_text.issubset(set(fields)):
        raise ValueError("text_fields must be present in input_fields")
    if prediction_field is not None and (
        not isinstance(prediction_field, str) or not prediction_field
    ):
        raise ValueError("prediction_field must be a non-empty string when set")
    enabled = _enabled_option_flags(options)
    option_fields = {
        field: flag for field, flag in _fields.OPTION_RESERVED_FIELDS.items() if flag in enabled
    }
    text_conflicts = set(_fields.reserved_text_field_conflicts(selected_text, prediction_field))
    overwritten_fields = set(_fields.JOB_ROW_FIELDS) | (
        {prediction_field} if prediction_field else set()
    )
    hidden_only_fields = (
        set(_fields.BLIND_FIELD_SET) | set(_fields.CONTAINER_BLIND_FIELDS)
    ) - overwritten_fields
    collisions = []
    for field in sorted(fields):
        if field in text_conflicts:
            collisions.append(
                FieldCollision(
                    field,
                    "labeling job",
                    _fields.reserved_field_reason(field, prediction_field)
                    or "the labeling job refuses it as a text field",
                )
            )
        elif field in overwritten_fields:
            collisions.append(
                FieldCollision(
                    field,
                    "labeling job",
                    _fields.reserved_field_reason(field, prediction_field)
                    or "the labeling job writes it on each labeled row",
                )
            )
        elif field in option_fields:
            collisions.append(
                FieldCollision(
                    field, option_fields[field], "the selected option writes it on output rows"
                )
            )
        elif field in hidden_only_fields:
            collisions.append(
                FieldCollision(
                    field,
                    "review flow",
                    "a model-output field hidden from reviewers",
                    severity="warning",
                )
            )
    return LabelingPreflightReport(tuple(collisions), advisory=not authoritative_schema)
