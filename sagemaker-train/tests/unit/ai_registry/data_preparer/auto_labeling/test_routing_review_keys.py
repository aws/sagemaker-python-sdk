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
"""Routing.ReviewContradictedLabels, Routing.SplitTemplate and SourceAgreement: opt-in, sent only when set."""

from __future__ import absolute_import

import json

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R

from .operators.job import test_round_image_options as P2

_CFG = ["GenerationConfig", "DatasetOptions", "Config"]


def _config(doc):
    for key in _CFG:
        doc = doc[key]
    return doc


def test_the_builder_sends_review_contradicted_labels_and_reads_it_back():
    doc = P2._request(review_contradicted_labels='{"Share": 0.3, "Folds": 4}')
    assert _config(doc)["Routing"] == {
        "ReviewDatasetName": "r1",
        "ReviewContradictedLabels": {"Share": 0.3, "Folds": 4},
    }
    options = LR.labeling_options_from_document(doc)
    assert options.to_dataset_options()["Config"]["Routing"] == _config(doc)["Routing"]


def test_an_empty_object_takes_the_container_defaults_and_is_still_sent():
    doc = P2._request(review_contradicted_labels={})
    assert _config(doc)["Routing"]["ReviewContradictedLabels"] == {}


def test_the_builder_sends_source_agreement():
    doc = P2._request(source_agreement={"Neighbours": [10, 20]})
    assert _config(doc)["SourceAgreement"] == {"Neighbours": [10, 20]}
    assert LR.labeling_options_from_document(doc).source_agreement.neighbours == [10, 20]


def test_the_builder_sends_split_template_for_ner():
    doc = LR.build_labeling_request(
        **{
            **P2._BASE,
            "task": "ner",
            "text_fields": ["text"],
            "model_ids": ["m1", "m2"],
            "review_dataset_name": "r1",
            "target": 0.9,
            "review_split": "ConflictFirst",
            "split_template": "EntityForm",
        }
    )
    assert _config(doc)["Routing"]["SplitTemplate"] == "EntityForm"


def test_the_builder_sends_label_studio_for_text_classification():
    doc = LR.build_labeling_request(
        **{
            **P2._BASE,
            "task": "classification",
            "text_fields": ["text"],
            "model_ids": ["m1", "m2"],
            "review_dataset_name": "r1",
            "target": 0.9,
            "review_split": "ConflictFirst",
            "split_template": "LabelStudio",
        }
    )
    assert "ImageField" not in _config(doc)
    assert _config(doc)["Routing"]["SplitTemplate"] == "LabelStudio"
    options = LR.labeling_options_from_document(doc)
    assert options.to_dataset_options()["Config"]["Routing"] == _config(doc)["Routing"]


@pytest.mark.parametrize(
    "extra",
    [{}, {"source_agreement": {"Neighbours": [10, 20]}}, {"trained_vote": "cascade"}],
)
def test_the_builder_refuses_label_studio_on_an_image_classification_job(extra):
    # The service takes LabelStudio on NER and text classification only, and refuses it with ImageField.
    with pytest.raises(LR.LabelingRequestError, match="refuses it when ImageField is set"):
        P2._request(review_split="ConflictFirst", split_template="LabelStudio", **extra)


def test_prepare_round_refuses_label_studio_on_an_image_job(tmp_path):
    corpus = P2.kw.__wrapped__(tmp_path)
    with pytest.raises(R.RoundRefused, match="refuses it when ImageField is set"):
        R.prepare_round(**corpus, review_split="ConflictFirst", split_template="LabelStudio")


@pytest.mark.parametrize(
    "extra",
    [
        {"review_contradicted_labels": '{"Share": 0}'},
        {"review_contradicted_labels": "not json"},
        {"review_contradicted_labels": {"Zz": 1}},
        {"source_agreement": {"Neighbours": [0]}},
        {"split_template": "EntityForm"},  # needs review_split, and ner
        {"review_split": "ConflictFirst", "split_template": "EntityForm"},  # classification
        {"review_split": "ConflictFirst", "split_template": "LabelForm"},  # not a template
    ],
)
def test_the_builder_refuses_a_bad_value(extra):
    with pytest.raises(LR.LabelingRequestError):
        P2._request(**extra)


def test_the_builder_refuses_a_grader_with_target_tokens_per_minute():
    # The service refuses TargetTokensPerMinute on Scoring.Graders[]; the builder refuses it first.
    base = {k: v for k, v in P2._BASE.items() if k not in ("label_field", "eval_s3_uri")}
    base.update(task="summarization", text_fields=["text"], model_ids=["m1"])
    doc = LR.build_labeling_request(**base, graders=[{"ModelId": "g1", "ReasoningEffort": "low"}])
    assert _config(doc)["Scoring"]["Graders"] == [{"ModelId": "g1", "ReasoningEffort": "low"}]
    with pytest.raises(LR.LabelingRequestError, match="does not accept TargetTokensPerMinute"):
        LR.build_labeling_request(**base, graders=[{"ModelId": "g1", "TargetTokensPerMinute": 5}])


def test_the_builder_refuses_the_routing_keys_without_routing():
    with pytest.raises(LR.LabelingRequestError, match="need review_dataset_name"):
        P2._request(review_contradicted_labels={}, review_dataset_name=None, target=None)


def test_a_request_that_sets_none_of_them_is_unchanged():
    config = _config(P2._request())
    assert config["Routing"] == {"ReviewDatasetName": "r1"}
    assert "SourceAgreement" not in config


def test_the_invocation_records_the_keys_as_json_text(tmp_path):
    for key in ("review_contradicted_labels", "split_template", "source_agreement"):
        assert key in _round_parts.OPTION_INVOCATION_KEYS
    corpus = P2.kw.__wrapped__(tmp_path)
    plan = R.prepare_round(
        **corpus,
        review_contradicted_labels={"Share": 0.5},
        source_agreement={"MinShare": 0.8},
    )
    assert json.loads(plan.invocation["review_contradicted_labels"]) == {"Share": 0.5}
    assert json.loads(plan.invocation["source_agreement"]) == {"MinShare": 0.8}
    assert _config(json.loads(plan.request_text))["SourceAgreement"] == {"MinShare": 0.8}
