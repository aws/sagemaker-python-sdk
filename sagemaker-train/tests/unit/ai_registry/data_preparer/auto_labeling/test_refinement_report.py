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
"""Unit tests for public auto-labeling refinement evidence validation."""

from __future__ import absolute_import

import math

import pytest

from sagemaker.ai_registry import (
    RefinementEvidence,
    RefinementReport,
    ValidationOutcome,
    validate_refinement_report,
)
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.round import route_refinement


def _summary(**overrides):
    summary = {
        "ExtraServiceField": {"preserved": True},
        "ClassBreakdown": {"billing": 0.8, "technical": 0.9},
        "HeldOutAccuracy": 0.85,
        "HeldOutRows": 10,
    }
    summary.update(overrides)
    return summary


def test_public_types_validate_service_summary_with_extra_fields_and_changed_key_order():
    summary = {
        "HeldOutRows": 10,
        "UnrecognizedFutureField": ["kept", "ignored for validation"],
        "HeldOutAccuracy": 0.85,
        "ClassBreakdown": {"technical": 0.9, "billing": 0.8},
    }

    outcome = validate_refinement_report(
        summary,
        validation_counts={"billing": 4, "technical": 6},
        known_labels=["billing", "technical"],
    )

    assert isinstance(outcome, ValidationOutcome)
    assert outcome.valid is True
    assert outcome.counts_by_class == {"billing": 4, "technical": 6}
    assert outcome.total_rows == 10
    assert outcome.scope == "held_out"
    assert outcome.report.breakdown == {"technical": 0.9, "billing": 0.8}


def test_zero_count_known_class_is_valid_when_explicit():
    outcome = validate_refinement_report(
        _summary(HeldOutRows=5, ClassBreakdown={"billing": 1.0, "technical": 0.0}),
        validation_counts=RefinementEvidence(counts_by_class={"billing": 5, "technical": 0}),
        known_labels=["billing", "technical"],
    )

    assert outcome.valid is True
    assert outcome.counts_by_class["technical"] == 0


def test_plain_counts_allow_wrapper_like_class_names():
    outcome = validate_refinement_report(
        {
            "HeldOutRows": 10,
            "HeldOutAccuracy": 0.9,
            "ClassBreakdown": {"scope": 0.8, "counts_by_class": 1.0},
        },
        validation_counts={"scope": 4, "counts_by_class": 6},
        known_labels=["scope", "counts_by_class"],
    )

    assert outcome.valid is True
    assert outcome.counts_by_class == {"scope": 4, "counts_by_class": 6}


def test_unknown_labels_and_mismatched_total_return_diagnostics():
    outcome = validate_refinement_report(
        _summary(),
        validation_counts={"billing": 4, "unknown": 5},
        known_labels=["billing", "technical"],
    )

    assert outcome.valid is False
    assert outcome.counts_by_class == {"billing": 4, "unknown": 5}
    assert "validation counts contain unknown labels: unknown" in outcome.diagnostics
    assert "validation counts are missing known labels: technical" in outcome.diagnostics
    assert "validation count total 9 does not match HeldOutRows 10" in outcome.diagnostics
    assert "class breakdown is missing known labels: technical" not in outcome.diagnostics


@pytest.mark.parametrize(
    "breakdown",
    [
        {"billing": math.nan, "technical": 0.9},
        {"billing": 1.1, "technical": 0.9},
        {"billing": -0.1, "technical": 0.9},
    ],
)
def test_non_finite_or_out_of_range_breakdown_is_invalid(breakdown):
    outcome = validate_refinement_report(
        _summary(ClassBreakdown=breakdown),
        validation_counts={"billing": 4, "technical": 6},
        known_labels=["billing", "technical"],
    )

    assert outcome.valid is False
    assert any("class breakdown for 'billing'" in message for message in outcome.diagnostics)


@pytest.mark.parametrize("scope", [42, ""])
def test_malformed_raw_scope_returns_diagnostics(scope):
    outcome = validate_refinement_report(
        _summary(Scope=scope),
        validation_counts={"billing": 4, "technical": 6},
        known_labels=["billing", "technical"],
    )

    assert outcome.valid is False
    assert f"report scope must be 'held_out', got {scope!r}" in outcome.diagnostics
    if isinstance(scope, str):
        assert outcome.scope == scope
    else:
        assert outcome.scope is None


@pytest.mark.parametrize("scope", [42, ""])
def test_malformed_explicit_count_scope_returns_diagnostics(scope):
    outcome = validate_refinement_report(
        _summary(),
        validation_counts=RefinementEvidence(
            scope=scope, counts_by_class={"billing": 4, "technical": 6}
        ),
        known_labels=["billing", "technical"],
    )

    assert outcome.valid is False
    assert f"validation-count scope must be 'held_out', got {scope!r}" in outcome.diagnostics


def test_none_validation_counts_are_invalid_not_an_exception():
    outcome = validate_refinement_report(
        _summary(), validation_counts=None, known_labels=["billing", "technical"]
    )

    assert outcome.valid is False
    assert "validation counts are missing or are not a mapping" in outcome.diagnostics


def test_missing_or_partial_report_evidence_is_invalid_without_inferred_counts():
    outcome = validate_refinement_report(
        {"HeldOutAccuracy": 0.8, "ClassBreakdown": {"billing": 0.8}},
        validation_counts={"billing": 4},
        known_labels=["billing", "technical"],
    )

    assert outcome.valid is False
    assert outcome.total_rows is None
    assert outcome.counts_by_class == {"billing": 4}
    assert "report is missing HeldOutRows" in outcome.diagnostics
    assert "validation counts are missing known labels: technical" in outcome.diagnostics
    assert "class breakdown is missing known labels: technical" in outcome.diagnostics


def test_scope_mismatch_surfaces_instead_of_refining():
    validation = validate_refinement_report(
        _summary(),
        validation_counts=RefinementEvidence(
            scope="development", counts_by_class={"billing": 4, "technical": 6}
        ),
        known_labels=["billing", "technical"],
    )

    decision, reason = route_refinement(
        0.8,
        {"billing": 0.8, "technical": 0.9},
        [["billing", "technical", 4]],
        validation.counts_by_class,
        0.85,
        None,
        0,
        validation,
    )

    assert validation.valid is False
    assert "validation-count scope must be 'held_out', got 'development'" in validation.diagnostics
    assert decision == "surface"
    assert "refinement evidence is invalid or incomplete" in reason


def test_refinement_report_reads_nested_job_summary_and_normalized_breakdown():
    report = RefinementReport.from_summary(
        {
            "breakdown": {"billing": 0.7, "technical": 0.8},
            "job": {"HeldOutAccuracy": 0.75, "HeldOutRows": 8},
        }
    )

    outcome = validate_refinement_report(
        report,
        validation_counts={"billing": 3, "technical": 5},
        known_labels=["billing", "technical"],
    )

    assert outcome.valid is True
    assert report.held_out_accuracy == 0.75
    assert report.held_out_rows == 8
