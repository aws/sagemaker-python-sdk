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
"""job.request.labeling_options_from_document: every Config key reaches the job."""

from __future__ import absolute_import

import copy
import importlib

import pytest

R = importlib.import_module(
    "sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.request"
)


def _doc(task="classification", **config):
    doc = R.build_labeling_request(
        task=task,
        text_fields=["text"],
        spec_s3_uri="s3://b/spec.md",
        model_ids=["model-a"],
        dataset_name="tickets",
        output_s3_uri="s3://b/out/",
        input_s3_uri="s3://b/in.jsonl",
    )
    doc["GenerationConfig"]["DatasetOptions"]["Config"].update(copy.deepcopy(config))
    return doc


def _round_trip(doc):
    return R.labeling_options_from_document(doc).to_dataset_options()


@pytest.mark.parametrize(
    "config",
    [
        {"Review": {"LabelField": "category", "Scope": "seed"}},
        {
            "Review": {
                "LabelField": "gt_label",
                "Scope": "golden",
                "PredictionsS3Uris": ["s3://b/p1.jsonl", "s3://b/p2.jsonl"],
                "RulesS3Uri": "s3://b/rules.json",
                "JudgeModels": [{"ModelId": "judge-a"}],
                "JudgeScope": "flagged",
                "MaxJudgeRows": 200,
                "EstimateOnly": True,
            }
        },
        {"Routing": {"ReviewDatasetName": "tickets-review"}, "Scoring": {"Target": 0.9}},
        {"Routing": {"ReviewDatasetName": "tickets-review", "MaxReviewRows": 200}},
        {"Demos": {"S3Uri": "s3://b/demos.jsonl"}},
        {"EvaluationData": {"LabelField": "gt_label", "S3Uri": "s3://b/gold.jsonl"}},
        {"Confidence": {"Method": "verbalized"}},
        {"Optimizer": {"Mode": "protegi", "Elicitation": "plain"}},
    ],
)
def test_every_option_the_document_carries_reaches_the_typed_options(config):
    doc = _doc(**config)
    assert _round_trip(doc) == doc["GenerationConfig"]["DatasetOptions"]


def test_a_review_request_is_not_submitted_as_a_labeling_job():
    # The regression this pins: Config.Review was dropped, so a label review ran as a
    # billed labeling job over the seed.
    doc = _doc(Review={"LabelField": "category", "Scope": "seed"})
    assert _round_trip(doc)["Config"]["Review"] == {"LabelField": "category", "Scope": "seed"}


def test_a_config_key_the_typed_options_do_not_take_is_refused():
    doc = _doc(SomethingNew={"x": 1})
    with pytest.raises(R.LabelingRequestError, match="SomethingNew"):
        R.labeling_options_from_document(doc)


def _routed(**kw):
    return R.build_labeling_request(
        task="classification",
        text_fields=["text"],
        spec_s3_uri="s3://b/spec.md",
        model_ids=["model-a", "model-b"],
        dataset_name="tickets",
        output_s3_uri="s3://b/out/",
        input_s3_uri="s3://b/in.jsonl",
        **kw,
    )


def test_max_review_rows_is_sent_in_routing_only_when_set():
    plain = _routed(review_dataset_name="tickets-review")
    assert plain["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"] == {
        "ReviewDatasetName": "tickets-review"
    }
    assert "max_review_rows" not in R.request_summary(plain)
    capped = _routed(review_dataset_name="tickets-review", max_review_rows=200)
    assert capped["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"] == {
        "ReviewDatasetName": "tickets-review",
        "MaxReviewRows": 200,
    }
    assert R.request_summary(capped)["max_review_rows"] == 200


@pytest.mark.parametrize("bad", [0, -1, -(10**12), True, False, 2.0, 2.5, "10", [3], float("nan")])
def test_max_review_rows_must_be_a_positive_integer(bad):
    with pytest.raises(R.LabelingRequestError, match="MaxReviewRows must be an integer"):
        _routed(review_dataset_name="tickets-review", max_review_rows=bad)


def test_max_review_rows_needs_routing():
    with pytest.raises(R.LabelingRequestError, match="needs Routing.ReviewDatasetName"):
        R.build_labeling_request(
            task="classification",
            text_fields=["text"],
            spec_s3_uri="s3://b/spec.md",
            model_ids=["model-a"],
            dataset_name="tickets",
            output_s3_uri="s3://b/out/",
            input_s3_uri="s3://b/in.jsonl",
            max_review_rows=10,
        )


def test_a_document_with_a_null_max_review_rows_is_refused():
    """The service refuses "MaxReviewRows": null by name, so the document is not submitted without it."""
    doc = _routed(review_dataset_name="tickets-review")
    doc["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"]["MaxReviewRows"] = None
    with pytest.raises(R.LabelingRequestError, match="MaxReviewRows is null"):
        R.labeling_options_from_document(doc)


def test_a_large_max_review_rows_is_sent_unchanged_and_round_trips():
    huge = 10**30
    doc = _routed(review_dataset_name="tickets-review", max_review_rows=huge)
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"]["MaxReviewRows"] == huge
    assert _round_trip(doc) == doc["GenerationConfig"]["DatasetOptions"]
