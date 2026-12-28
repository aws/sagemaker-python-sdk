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
"""Unit tests for ``Config.Scoring.Reruns`` (opt-in): the typed ``max_attempts``.

The service's CreateJob validator is the source of truth: ``Reruns`` takes only
``MaxAttempts`` (a whole number from 1 to 20) from a caller, on a vote task with
EvaluationData, Routing and Scoring.Target; ``Attempt`` is written by the service.
"""

from __future__ import absolute_import

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import Reruns as ExportedReruns
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.request import (
    labeling_options_from_document,
)
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render


def _certifying(cls=S.ClassificationLabelingOptions, reruns=None, **extra):
    kwargs = dict(
        text_fields=["text"],
        evaluation_data=S.EvaluationData(label_field="label", s3_uri="s3://b/gold.jsonl"),
        routing=S.Routing(review_dataset_name="review"),
        scoring=S.Scoring(target=0.9, reruns=reruns),
    )
    kwargs.update(extra)
    return cls(**kwargs)


def test_reruns_absent_is_off_and_the_config_is_unchanged():
    config = _certifying().to_dataset_options()["Config"]
    assert config["Scoring"] == {"Target": 0.9}


@pytest.mark.parametrize(
    "cls", [S.ClassificationLabelingOptions, S.NerLabelingOptions, S.QaLabelingOptions]
)
def test_reruns_serialize_as_the_service_key(cls):
    config = _certifying(cls, reruns=S.Reruns(max_attempts=3)).to_dataset_options()["Config"]
    assert config["Scoring"] == {"Target": 0.9, "Reruns": {"MaxAttempts": 3}}
    assert ExportedReruns is S.Reruns


@pytest.mark.parametrize("value", [0, 21, True, -1, 2.0, "3"])
def test_max_attempts_outside_the_service_range_is_refused(value):
    with pytest.raises(ValidationError, match="max_attempts"):
        S.Reruns(max_attempts=value)


@pytest.mark.parametrize("value", [1, 20])
def test_max_attempts_at_the_bounds_is_kept(value):
    assert S.Reruns(max_attempts=value).max_attempts == value


def test_attempt_is_not_a_caller_field():
    with pytest.raises(ValidationError, match="attempt"):
        S.Reruns(max_attempts=2, attempt=1)


@pytest.mark.parametrize("drop", ["evaluation_data", "routing"])
def test_reruns_need_a_certifying_run(drop):
    with pytest.raises(ValidationError, match="scoring.reruns corrects a certificate"):
        _certifying(reruns=S.Reruns(max_attempts=2), **{drop: None})


@pytest.mark.parametrize("cls", [S.OrdinalLabelingOptions, S.LlmJudgeLabelingOptions])
def test_reruns_are_refused_on_a_task_that_cannot_certify(cls):
    with pytest.raises(ValidationError, match="scoring.reruns corrects a certificate"):
        _certifying(cls, reruns=S.Reruns(max_attempts=2))


def _document(scoring):
    return {
        "GenerationConfig": {
            "DatasetOptions": {
                "Type": "labeling.classification",
                "Config": {
                    "TextFields": ["text"],
                    "EvaluationData": {"LabelField": "label", "S3Uri": "s3://b/gold.jsonl"},
                    "Routing": {"ReviewDatasetName": "review"},
                    "Scoring": scoring,
                },
            }
        }
    }


def test_a_document_with_reruns_keeps_max_attempts_and_drops_the_service_attempt():
    options = labeling_options_from_document(
        _document({"Target": 0.9, "Reruns": {"MaxAttempts": 4, "Attempt": 2}})
    )
    assert options.scoring.reruns == S.Reruns(max_attempts=4)
    assert options.to_dataset_options()["Config"]["Scoring"] == {
        "Target": 0.9,
        "Reruns": {"MaxAttempts": 4},
    }


def test_a_document_reruns_key_the_typed_field_does_not_take_fails_by_name():
    with pytest.raises(ValidationError, match="Alpha"):
        labeling_options_from_document(
            _document({"Target": 0.9, "Reruns": {"MaxAttempts": 4, "Alpha": 0.1}})
        )


def test_the_run_log_summary_keeps_the_reruns_block_and_the_report_explains_the_reason():
    assert _round_parts.OPTION_SUMMARY_KEYS["Reruns"] == "reruns"
    assert "Reruns" in _round_parts._JOB_SUMMARY_KEYS  # pylint: disable=protected-access
    cal = {
        "Type": "labeling.classification",
        "Status": "NotCertified",
        "StatusReason": "rerun_budget_spent",
    }
    reason = render._no_promise_reason(cal)  # pylint: disable=protected-access
    assert "Scoring.Reruns budget" in reason and "certified nothing" in reason
