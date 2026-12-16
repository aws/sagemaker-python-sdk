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

from __future__ import absolute_import

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling import (
    ClassificationLabelingOptions,
    Confidence,
    validate_labeling_inputs,
)


def test_preflight_reports_overwrites_and_typed_option_output_collisions():
    report = validate_labeling_inputs(
        ["id", "text", "label", "raw_confidence_score"],
        text_fields=["text"],
        prediction_field="label",
        options=ClassificationLabelingOptions(
            text_fields=["text"],
            confidence=Confidence(method="agreement", recalibration="isotonic"),
        ),
    )

    assert report.advisory is False
    assert report.safe_to_submit is False
    assert [(item.field, item.producer) for item in report.collisions] == [
        ("label", "labeling job"),
        ("raw_confidence_score", "--confidence-recalibration"),
    ]


def test_preflight_rejects_required_metadata_only_as_text_field():
    safe = validate_labeling_inputs(["id", "text"], text_fields=["text"])
    unsafe = validate_labeling_inputs(["id", "text"], text_fields=["id", "text"])

    assert safe.safe_to_submit is True
    assert [(item.field, item.severity) for item in unsafe.collisions] == [("id", "error")]


def test_preflight_warns_for_reviewer_hidden_field():
    report = validate_labeling_inputs(["text", "jury_votes"], text_fields=["text"])

    assert report.safe_to_submit is True
    assert [(item.field, item.severity) for item in report.collisions] == [
        ("jury_votes", "warning"),
    ]


def test_preflight_marks_sampled_schema_advisory():
    report = validate_labeling_inputs(["text"], text_fields=["text"], authoritative_schema=False)

    assert report.collisions == ()
    assert report.advisory is True
    assert report.safe_to_submit is False


@pytest.mark.parametrize(
    "input_fields,text_fields",
    [(["text", "text"], ["text"]), (["text"], ["missing"])],
)
def test_preflight_rejects_incomplete_or_inconsistent_schema(input_fields, text_fields):
    with pytest.raises(ValueError):
        validate_labeling_inputs(input_fields, text_fields=text_fields)


def test_preflight_rejects_untyped_options():
    with pytest.raises(ValueError):
        validate_labeling_inputs(
            ["text"], text_fields=["text"], options={"--confidence-recalibration": True}
        )
