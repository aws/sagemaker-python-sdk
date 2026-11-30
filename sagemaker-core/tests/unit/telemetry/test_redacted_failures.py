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
"""PROMPT_OPTIMIZATION feature code and its redacted failure reasons."""

from unittest.mock import Mock, patch

import pytest

from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.resource_creation import get_resource_arn
from sagemaker.core.telemetry.telemetry_logging import (
    FEATURE_TO_CODE,
    _emit_failure_telemetry,
    _failure_reason,
    _telemetry_emitter,
)


def _tagged(message, rule):
    exc = ValueError(message)
    exc.telemetry_rule = rule
    return exc


def test_prompt_optimization_feature_code():
    assert Feature.PROMPT_OPTIMIZATION.value == 24
    assert FEATURE_TO_CODE[str(Feature.PROMPT_OPTIMIZATION)] == 24


def test_redacted_feature_sends_the_rule_id():
    exc = _tagged("row 'secret text' is held out", "rows.overlap")
    assert _failure_reason(Feature.PROMPT_OPTIMIZATION, exc) == "rows.overlap"


def test_redacted_feature_without_a_rule_sends_the_class_name():
    assert _failure_reason(Feature.PROMPT_OPTIMIZATION, KeyError("secret")) == "KeyError"


def test_other_features_keep_the_message():
    exc = _tagged("bad value", "ignored")
    assert _failure_reason(Feature.MODEL_CUSTOMIZATION, exc) == "bad value"


@patch("sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config", return_value=False)
@patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
def test_emit_failure_telemetry_redacts(mock_send, _optout):
    _emit_failure_telemetry(
        Feature.PROMPT_OPTIMIZATION,
        "Grader.__init__",
        _tagged("secret rubric", "grader.init"),
        sagemaker_session=Mock(),
    )
    args = mock_send.call_args.args
    assert args[1] == [24]
    assert args[3] == "grader.init"
    assert "secret" not in args[5]


@patch("sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config", return_value=False)
@patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
def test_decorator_redacts(mock_send, _optout):
    class Thing:
        sagemaker_session = Mock()

        @_telemetry_emitter(Feature.PROMPT_OPTIMIZATION, "Thing.run")
        def run(self):
            raise _tagged("secret prompt", "rows.too_many")

    with pytest.raises(ValueError, match="secret prompt"):
        Thing().run()
    args = mock_send.call_args.args
    assert args[3] == "rows.too_many"
    assert args[4] == "ValueError"


def test_prompt_optimization_run_arn():
    class PromptOptimizationRun:
        execution_arn = "arn:aws:sagemaker:us-west-2:1:pipeline/p/execution/x"

    assert get_resource_arn(PromptOptimizationRun()) == PromptOptimizationRun.execution_arn


@patch("sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config", return_value=False)
@patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
def test_suppressed_calls_send_nothing_and_still_run(mock_send, _optout):
    from sagemaker.core.telemetry.telemetry_logging import _suppress_telemetry

    class Thing:
        sagemaker_session = Mock()

        @_telemetry_emitter(Feature.MODEL_CUSTOMIZATION, "Thing.run")
        def run(self):
            return "ran"

    with _suppress_telemetry():
        assert Thing().run() == "ran"
    mock_send.assert_not_called()
    assert Thing().run() == "ran"  # outside the block it sends again
    mock_send.assert_called_once()
