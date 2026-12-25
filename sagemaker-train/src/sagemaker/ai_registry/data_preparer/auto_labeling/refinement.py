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
"""Typed evidence and validation for auto-labeling refinement reports.

The validator checks evidence only. It does not edit a labeling specification,
request approval, or choose whether to run another labeling round.
"""

from __future__ import absolute_import

import math
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

_HELD_OUT_SCOPE = "held_out"
_BREAKDOWN_KEYS = (
    "breakdown",
    "ClassBreakdown",
    "PerClassF1",
    "per_class_f1",
    "PerTypeF1",
    "per_type_f1",
)


class RefinementReport(BaseModel):
    """The held-out measurements used to assess a labeling refinement.

    Construct this type directly or use :meth:`from_summary` for a raw service
    summary or held-out report. Values remain uncoerced until
    :func:`validate_refinement_report` so malformed service evidence produces
    diagnostics instead of an exception or an inferred value.

    Attributes:
        held_out_rows: Number of held-out rows declared by the service.
        held_out_accuracy: Aggregate held-out accuracy reported by the service.
        breakdown: Per-class held-out measurements.
        confusion_pairs: Optional confusion-pair evidence from the held-out report.
        scope: The measurement scope. Refinement evidence must use ``held_out``.
    """

    model_config = ConfigDict(extra="forbid")

    held_out_rows: Any = None
    held_out_accuracy: Any = None
    breakdown: Any = Field(default_factory=dict)
    confusion_pairs: Any = Field(default_factory=list)
    scope: Any = _HELD_OUT_SCOPE

    @classmethod
    def from_summary(cls, summary: Union["RefinementReport", Mapping[str, Any], Any]):
        """Build a report from a raw service summary or held-out report.

        The source can contain either service-style PascalCase keys or the
        normalized keys written in a held-out report. A nested ``job`` summary
        is used only for fields absent from the enclosing report.
        """
        if isinstance(summary, cls):
            return summary
        document = _as_mapping(summary)
        job = document.get("job")
        job = job if isinstance(job, Mapping) else {}

        def value(*keys):
            for source in (document, job):
                for key in keys:
                    if key in source:
                        return source[key]
            return None

        breakdown = value(*_BREAKDOWN_KEYS)
        scope = value("scope", "Scope", "HeldOutScope", "held_out_scope")
        return cls(
            held_out_rows=value("HeldOutRows", "held_out_rows"),
            held_out_accuracy=value("HeldOutAccuracy", "held_out_accuracy", "accuracy"),
            breakdown={} if breakdown is None else breakdown,
            confusion_pairs=value("confusion_pairs", "ConfusionPairs") or [],
            scope=_HELD_OUT_SCOPE if scope is None else scope,
        )


class RefinementEvidence(BaseModel):
    """Per-class counts for one refinement report's held-out population.

    A plain mapping passed to :func:`validate_refinement_report` is interpreted
    as ``counts_by_class`` with the default ``held_out`` scope.

    Attributes:
        counts_by_class: Count for every known class, including explicit zeroes.
        scope: Population represented by ``counts_by_class``.
    """

    model_config = ConfigDict(extra="forbid")

    counts_by_class: Any = Field(default_factory=dict)
    scope: Any = _HELD_OUT_SCOPE


class ValidationOutcome(BaseModel):
    """The result of validating refinement evidence.

    ``valid`` is false whenever the service report or its per-class counts are
    malformed, incomplete, or incompatible. ``counts_by_class`` contains only
    count entries that passed basic type and range validation; callers must use
    it for routing only when ``valid`` is true.
    """

    model_config = ConfigDict(extra="forbid")

    valid: bool
    diagnostics: List[str] = Field(default_factory=list)
    counts_by_class: Dict[str, int] = Field(default_factory=dict)
    total_rows: Optional[int] = None
    scope: Optional[str] = None
    report: RefinementReport


def validate_refinement_report(
    summary: Union[RefinementReport, Mapping[str, Any], Any],
    *,
    validation_counts: Union[RefinementEvidence, Mapping[str, Any], None],
    known_labels: Optional[Iterable[str]] = None,
) -> ValidationOutcome:
    """Validate held-out refinement evidence without choosing a refinement action.

    Args:
        summary: A raw service summary, a held-out report, or a
            :class:`RefinementReport`.
        validation_counts: Per-class counts for the held-out population. Pass a
            :class:`RefinementEvidence` to state a non-default scope explicitly.
        known_labels: Optional authoritative label set. When supplied, every
            count and breakdown key must belong to this set, and every known
            label must have an explicit count.

    Returns:
        A :class:`ValidationOutcome` with per-class counts and all diagnostics.
        Invalid or incomplete evidence returns ``valid=False``; it is never
        repaired or used to infer missing counts.
    """
    report = RefinementReport.from_summary(summary)
    evidence = _coerce_evidence(validation_counts)
    diagnostics: List[str] = []
    counts = _validate_counts(evidence.counts_by_class, diagnostics)
    labels = _normalize_labels(known_labels, diagnostics)

    if report.scope != _HELD_OUT_SCOPE:
        diagnostics.append(f"report scope must be '{_HELD_OUT_SCOPE}', got {report.scope!r}")
    if evidence.scope != _HELD_OUT_SCOPE:
        diagnostics.append(
            f"validation-count scope must be '{_HELD_OUT_SCOPE}', got {evidence.scope!r}"
        )

    total_rows = _validate_total_rows(report.held_out_rows, diagnostics)
    _validate_accuracy(report.held_out_accuracy, diagnostics)
    breakdown = _validate_breakdown(report.breakdown, diagnostics)

    if labels is not None:
        unknown_count_labels = sorted(set(counts) - labels)
        if unknown_count_labels:
            diagnostics.append(
                "validation counts contain unknown labels: " + ", ".join(unknown_count_labels)
            )
        missing_count_labels = sorted(labels - set(counts))
        if missing_count_labels:
            diagnostics.append(
                "validation counts are missing known labels: " + ", ".join(missing_count_labels)
            )
        unknown_breakdown_labels = sorted(set(breakdown) - labels)
        if unknown_breakdown_labels:
            diagnostics.append(
                "class breakdown contains unknown labels: " + ", ".join(unknown_breakdown_labels)
            )
        missing_breakdown_labels = sorted(labels - set(breakdown))
        if missing_breakdown_labels:
            diagnostics.append(
                "class breakdown is missing known labels: " + ", ".join(missing_breakdown_labels)
            )

    if total_rows is not None and sum(counts.values()) != total_rows:
        diagnostics.append(
            "validation count total "
            f"{sum(counts.values())} does not match HeldOutRows {total_rows}"
        )

    return ValidationOutcome(
        valid=not diagnostics,
        diagnostics=diagnostics,
        counts_by_class=counts,
        total_rows=total_rows,
        scope=report.scope if isinstance(report.scope, str) else None,
        report=report,
    )


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(by_alias=True)
    return {}


def _coerce_evidence(
    value: Union[RefinementEvidence, Mapping[str, Any], None],
) -> RefinementEvidence:
    if isinstance(value, RefinementEvidence):
        return value
    if isinstance(value, Mapping):
        # A mapping is always the documented plain class-count form. Class labels
        # may legitimately be named "scope" or "counts_by_class"; callers that
        # need an explicit scope use RefinementEvidence.
        return RefinementEvidence(counts_by_class=value)
    return RefinementEvidence(counts_by_class=value)


def _normalize_labels(
    known_labels: Optional[Iterable[str]], diagnostics: List[str]
) -> Optional[set]:
    if known_labels is None:
        return None
    labels = set()
    for label in known_labels:
        if not isinstance(label, str) or not label:
            diagnostics.append(f"known label must be a non-empty string, got {label!r}")
            continue
        labels.add(label)
    return labels


def _validate_counts(value: Any, diagnostics: List[str]) -> Dict[str, int]:
    if not isinstance(value, Mapping):
        diagnostics.append("validation counts are missing or are not a mapping")
        return {}
    if not value:
        diagnostics.append("validation counts are empty")
    counts = {}
    for label, count in value.items():
        if not isinstance(label, str) or not label:
            diagnostics.append(f"validation count label must be a non-empty string, got {label!r}")
            continue
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            diagnostics.append(
                f"validation count for {label!r} must be a non-negative integer, got {count!r}"
            )
            continue
        counts[label] = count
    return counts


def _validate_total_rows(value: Any, diagnostics: List[str]) -> Optional[int]:
    if value is None:
        diagnostics.append("report is missing HeldOutRows")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        diagnostics.append(f"HeldOutRows must be a non-negative integer, got {value!r}")
        return None
    return value


def _validate_accuracy(value: Any, diagnostics: List[str]) -> None:
    if not _is_probability(value):
        diagnostics.append("HeldOutAccuracy must be a finite number in [0, 1], " f"got {value!r}")


def _validate_breakdown(value: Any, diagnostics: List[str]) -> Dict[str, float]:
    if not isinstance(value, Mapping):
        diagnostics.append("class breakdown is missing or is not a mapping")
        return {}
    if not value:
        diagnostics.append("class breakdown is empty")
    breakdown = {}
    for label, score in value.items():
        if not isinstance(label, str) or not label:
            diagnostics.append(f"class breakdown label must be a non-empty string, got {label!r}")
            continue
        if not _is_probability(score):
            diagnostics.append(
                f"class breakdown for {label!r} must be a finite number in [0, 1], got {score!r}"
            )
            continue
        breakdown[label] = float(score)
    return breakdown


def _is_probability(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0 <= value <= 1
    )


__all__ = [
    "RefinementEvidence",
    "RefinementReport",
    "ValidationOutcome",
    "validate_refinement_report",
]
