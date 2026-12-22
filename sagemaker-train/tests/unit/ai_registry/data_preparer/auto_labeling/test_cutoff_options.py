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
"""Unit tests for ``Config.Scoring.PriorTries`` and ``Config.Scoring.CutoffQuantiles`` (opt-in).

The service's CreateJob validator is the source of truth: ``PriorTries`` is a whole number from
1 to 10,000, ``CutoffQuantiles`` is 1 to 10 distinct numbers from 0.05 to 1.0, both need a vote task
with EvaluationData, Routing and Scoring.Target, and ``PriorTries`` cannot sit beside ``Reruns``.
"""

from __future__ import absolute_import

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.request import (
    labeling_options_from_document,
)


def _options(cls=S.ClassificationLabelingOptions, routing=True, evaluation_data=True, **scoring):
    kwargs = dict(text_fields=["text"], scoring=S.Scoring(target=0.9, **scoring))
    if evaluation_data:
        kwargs["evaluation_data"] = S.EvaluationData(
            label_field="label", s3_uri="s3://b/gold.jsonl"
        )
    if routing:
        kwargs["routing"] = S.Routing(review_dataset_name="review")
    return cls(**kwargs)


def test_absent_is_off_and_the_config_is_unchanged():
    assert _options().to_dataset_options()["Config"]["Scoring"] == {"Target": 0.9}


@pytest.mark.parametrize(
    "cls", [S.ClassificationLabelingOptions, S.NerLabelingOptions, S.QaLabelingOptions]
)
def test_both_serialize_as_the_service_keys(cls):
    config = _options(cls, prior_tries=110, cutoff_quantiles=[0.4, 0.5, 0.6]).to_dataset_options()[
        "Config"
    ]
    assert config["Scoring"] == {
        "Target": 0.9,
        "PriorTries": 110,
        "CutoffQuantiles": [0.4, 0.5, 0.6],
    }


@pytest.mark.parametrize("value", [1, 10_000])
def test_prior_tries_at_the_bounds_is_kept(value):
    assert S.Scoring(target=0.9, prior_tries=value).prior_tries == value


@pytest.mark.parametrize("value", [0, -1, 10_001, True, 2.5, "3"])
def test_prior_tries_outside_the_service_range_is_refused(value):
    with pytest.raises(ValidationError, match="prior_tries"):
        S.Scoring(target=0.9, prior_tries=value)


@pytest.mark.parametrize("value", [[0.05, 1.0], [1], [0.1 * i for i in range(1, 11)]])
def test_cutoff_quantiles_inside_the_range_are_kept(value):
    assert S.Scoring(target=0.9, cutoff_quantiles=value).cutoff_quantiles == value


@pytest.mark.parametrize(
    "value",
    [
        [],
        [0.04],
        [0.5, 1.01],
        [0.5, 0.5],
        [0.5, 0.5, 1],
        [0.1 * i for i in range(1, 12)],
        ["0.5"],
        [True],
        0.5,
    ],
)
def test_cutoff_quantiles_outside_the_service_shape_are_refused(value):
    with pytest.raises(ValidationError, match="cutoff_quantiles"):
        S.Scoring(target=0.9, cutoff_quantiles=value)


@pytest.mark.parametrize("drop", ["evaluation_data", "routing"])
@pytest.mark.parametrize("key,value", [("prior_tries", 5), ("cutoff_quantiles", [0.5])])
def test_they_need_a_certifying_run(drop, key, value):
    with pytest.raises(ValidationError, match="set how the certificate's cutoff is picked"):
        _options(**{drop: False}, **{key: value})


def test_prior_tries_cannot_sit_beside_reruns():
    with pytest.raises(ValidationError, match="both correct the certificate"):
        S.Scoring(target=0.9, prior_tries=5, reruns=S.Reruns(max_attempts=3))


def test_cutoff_quantiles_can_sit_beside_reruns():
    _options(cutoff_quantiles=[0.5], reruns=S.Reruns(max_attempts=3))


def test_a_document_with_the_keys_round_trips():
    config = {
        "TextFields": ["text"],
        "EvaluationData": {"LabelField": "label", "S3Uri": "s3://b/gold.jsonl"},
        "Routing": {"ReviewDatasetName": "review"},
        "Scoring": {"Target": 0.9, "PriorTries": 110, "CutoffQuantiles": [0.4, 0.6]},
    }
    document = {
        "GenerationConfig": {
            "DatasetOptions": {"Type": "labeling.classification", "Config": config}
        }
    }
    options = labeling_options_from_document(document)
    assert options.scoring.prior_tries == 110
    assert options.scoring.cutoff_quantiles == [0.4, 0.6]
    assert options.to_dataset_options()["Config"]["Scoring"] == config["Scoring"]
