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

import warnings
from unittest.mock import MagicMock, patch

import pytest

import sagemaker.ai_registry as ai_registry
import sagemaker.ai_registry.data_preparer as data_preparer
import sagemaker.ai_registry.data_preparer.auto_labeling as auto_labeling
from sagemaker.ai_registry.data_preparer.auto_labeling import (
    ClassificationLabelingOptions,
    Confidence,
    FieldCollision,
    LabelingPreflightReport,
    validate_labeling_inputs,
)
from sagemaker.core.experimental import (
    SageMakerExperimentalWarning,
    is_experimental,
    list_experimental,
)
from sagemaker.core.telemetry import Feature
from sagemaker.core.telemetry.telemetry_logging import FEATURE_TO_CODE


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


@pytest.mark.parametrize(
    "name, value",
    [
        ("FieldCollision", FieldCollision),
        ("LabelingPreflightReport", LabelingPreflightReport),
        ("validate_labeling_inputs", validate_labeling_inputs),
    ],
)
def test_preflight_public_api_has_identical_supported_imports(name, value):
    assert getattr(ai_registry, name) is value
    assert getattr(data_preparer, name) is value
    assert getattr(auto_labeling, name) is value


def test_preflight_public_api_is_experimental_since_its_first_release():
    public_api = (FieldCollision, LabelingPreflightReport, validate_labeling_inputs)
    experimental = list_experimental()

    for api in public_api:
        assert is_experimental(api)
        info = experimental[f"{api.__module__}.{api.__qualname__}"]
        assert info.since == "3.33.0"
        assert "preflight collision checks and report fields" in info.note
        assert "**Experimental** (added in 3.33.0)" in api.__doc__


def test_validate_labeling_inputs_warns_as_experimental():
    with patch(
        "sagemaker.core.telemetry.telemetry_logging._get_default_sagemaker_session",
        return_value=None,
    ):
        with pytest.warns(
            SageMakerExperimentalWarning, match="validate_labeling_inputs is experimental"
        ):
            validate_labeling_inputs(["text"], text_fields=["text"])


@patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
@patch("sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config", return_value=False)
@patch("sagemaker.core.telemetry.telemetry_logging._get_default_sagemaker_session")
def test_validate_labeling_inputs_emits_data_preparation_telemetry(
    mock_get_default_session, mock_resolve_config, mock_send_telemetry
):
    session = MagicMock()
    session.sagemaker_config = None
    session.local_mode = False
    session.endpoint_arn = None
    mock_get_default_session.return_value = session

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SageMakerExperimentalWarning)
        report = validate_labeling_inputs(["text"], text_fields=["text"])

    assert report.safe_to_submit is True
    mock_resolve_config.assert_called_once()
    mock_send_telemetry.assert_called_once()
    args = mock_send_telemetry.call_args.args
    assert args[1] == [FEATURE_TO_CODE[str(Feature.DATA_PREPARATION)]]
    assert args[2] is session
    assert args[5].startswith("validate_labeling_inputs&")
