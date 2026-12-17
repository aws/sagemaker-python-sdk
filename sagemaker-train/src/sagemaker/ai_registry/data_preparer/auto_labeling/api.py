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
from typing import TYPE_CHECKING, Dict, Iterable, Optional, Tuple

if TYPE_CHECKING:
    from sagemaker.ai_registry.data_preparer.auto_labeling.shapes import LabelingOptions

from sagemaker.core.experimental import experimental
from sagemaker.core.telemetry import Feature, _telemetry_emitter


@experimental(
    since="3.33.0",
    note="The preflight collision checks and report fields may change based on labeling workflows.",
)
@dataclass(frozen=True)
class FieldCollision:
    """One input-field collision found before a labeling submission."""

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


def _prediction_field_and_option_fields(options: "LabelingOptions") -> Tuple[str, Dict[str, str]]:
    """Get the task-owned prediction field and enabled option outputs.

    The typed ``LabelingOptions.TYPE`` is the source of the task. The request
    contract owns the task-to-prediction-field mapping, so callers cannot make
    preflight validate a field different from the one the job will write.
    """
    # Import after public package initialization. Importing these at module load
    # creates a configs -> shapes -> public package -> operators -> job/request
    # -> configs cycle.
    from sagemaker.ai_registry.data_preparer.auto_labeling import shapes
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _fields
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.request import (
        PREDICTION_FIELDS,
        task_of_type,
    )

    if not isinstance(options, shapes.LabelingOptions):
        raise ValueError("options must be a typed LabelingOptions instance")
    task = task_of_type(options.TYPE)
    if task is None:
        raise ValueError("options must identify a supported labeling task")

    option_fields = {}
    confidence = getattr(options, "confidence", None)
    if confidence is not None:
        if confidence.method == "stated":
            option_fields.update(
                {field: "stated confidence method" for field in _fields.STATED_CONFIDENCE_FIELDS}
            )
        if confidence.method == "verbalized":
            option_fields.update(
                {
                    field: "--confidence-method verbalized"
                    for field in _fields.VERBALIZED_CONFIDENCE_FIELDS
                }
            )
        if confidence.recalibration:
            option_fields.update(
                {field: "--confidence-recalibration" for field in _fields.RECALIBRATION_FIELDS}
            )
    return PREDICTION_FIELDS[task], option_fields


@experimental(
    since="3.33.0",
    note="The preflight collision checks and report fields may change based on labeling workflows.",
)
@_telemetry_emitter(feature=Feature.DATA_PREPARATION, func_name="validate_labeling_inputs")
def validate_labeling_inputs(
    input_fields: Iterable[str],
    *,
    text_fields: Optional[Iterable[str]] = None,
    options: "LabelingOptions",
    authoritative_schema: bool = True,
) -> LabelingPreflightReport:
    """Report every known input/output field collision before job submission.

    Args:
        input_fields: Every field in the input schema. Set ``authoritative_schema``
            to ``False`` only when this came from a sample row rather than a full
            schema; the returned report is then advisory and must not be treated as
            proof that a submission is safe.
        text_fields: Optional compatibility input for fields selected for model input.
            When given, it must exactly match ``options.text_fields``, including
            order, so a preflight always describes the typed options that will be
            submitted. Omit it to derive the fields from ``options.text_fields``.
        options: A required typed :class:`LabelingOptions` instance. Its ``TYPE``
            selects the task's prediction field from the request contract. A
            configured classification ``confidence.method="stated"`` reserves
            ``stated_confidence`` and ``agreement_confidence``. ``verbalized`` and
            ``recalibration`` reserve their additional output fields.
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
    prediction_field, option_fields = _prediction_field_and_option_fields(options)
    option_text_fields = _normalized_fields(options.text_fields, "options.text_fields")
    if text_fields is None:
        selected_text = set(option_text_fields)
    else:
        supplied_text_fields = _normalized_fields(text_fields, "text_fields")
        if supplied_text_fields != option_text_fields:
            raise ValueError("text_fields must exactly match options.text_fields")
        selected_text = set(supplied_text_fields)
    if not selected_text.issubset(set(fields)):
        raise ValueError("text_fields must be present in input_fields")
    text_conflicts = set(_fields.reserved_text_field_conflicts(selected_text, prediction_field))
    overwritten_fields = set(_fields.JOB_ROW_FIELDS) | {prediction_field}
    hidden_only_fields = (
        set(_fields.REVIEW_HIDDEN_FIELDS) | set(_fields.CONTAINER_BLIND_FIELDS)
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
                    field,
                    option_fields[field],
                    "the selected option writes it on output rows",
                )
            )
        elif field in hidden_only_fields:
            collisions.append(
                FieldCollision(
                    field,
                    "review flow",
                    "a field hidden from reviewers",
                    severity="warning",
                )
            )
    return LabelingPreflightReport(tuple(collisions), advisory=not authoritative_schema)
