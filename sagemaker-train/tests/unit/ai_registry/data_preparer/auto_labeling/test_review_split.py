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
"""Config.Routing.Split (opt-in): typed, sent only when set, read back, its summary block kept."""

from __future__ import absolute_import

import json

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

from .operators.job import test_round_image_options as IO
from .test_masks import kw  # noqa: F401  pylint: disable=unused-import


def test_unset_split_keeps_every_pinned_request_digest():
    for args, digest in IO.PINNED.values():
        doc = LR.build_labeling_request(**{**IO._BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest
        assert "Split" not in (
            doc["GenerationConfig"]["DatasetOptions"]["Config"].get("Routing") or {}
        )


def test_the_builder_sends_split_and_the_document_reads_it_back():
    doc = IO._request(review_split="ConflictFirst")
    routing = doc["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"]
    assert routing == {"ReviewDatasetName": "r1", "Split": "ConflictFirst"}
    options = LR.labeling_options_from_document(doc)
    assert options.routing.split == "ConflictFirst"
    assert options.to_dataset_options()["Config"]["Routing"] == routing


def test_a_document_without_split_reads_back_without_it():
    options = LR.labeling_options_from_document(IO._request())
    assert options.routing.split is None
    assert options.to_dataset_options()["Config"]["Routing"] == {"ReviewDatasetName": "r1"}


@pytest.mark.parametrize("value", ["conflict_first", "", "Off"])
def test_the_builder_refuses_an_unknown_split(value):
    with pytest.raises(LR.LabelingRequestError, match="Routing.Split must be one of"):
        IO._request(review_split=value)


def test_the_builder_refuses_split_without_routing():
    with pytest.raises(LR.LabelingRequestError, match="needs review_dataset_name"):
        IO._request(review_split="ConflictFirst", review_dataset_name=None, target=None)


def test_the_typed_routing_refuses_an_unknown_split():
    assert S.Routing(review_dataset_name="r", split="ConflictFirst").split == "ConflictFirst"
    with pytest.raises(ValidationError, match="split must be one of"):
        S.Routing(review_dataset_name="r", split="conflict_first")


def test_the_summary_block_is_kept_under_review_split():
    assert _round_parts.OPTION_SUMMARY_KEYS["ReviewSplit"] == "review_split"
    assert "review_split" in _round_parts.OPTION_INVOCATION_KEYS


def test_prepare_round_refuses_split_on_a_round_that_does_not_route(kw):  # noqa: F811
    with pytest.raises(DataPreparerOperatorError, match="needs review_dataset_name"):
        R.prepare_round(**kw, review_split="ConflictFirst")


def test_prepare_round_without_split_records_none(kw):  # noqa: F811
    plan = R.prepare_round(**kw)
    assert "review_split" not in plan.invocation
    assert (
        "Routing"
        not in json.loads(plan.request_text)["GenerationConfig"]["DatasetOptions"]["Config"]
    )


def test_prepare_round_sends_split_on_a_corpus_round_and_records_it(tmp_path):
    corpus = IO.kw.__wrapped__(tmp_path)
    plan = R.prepare_round(**corpus, review_split="ConflictFirst")
    assert IO._cfg(plan)["Routing"] == {
        "ReviewDatasetName": "images-review",
        "Split": "ConflictFirst",
    }
    assert plan.invocation["review_split"] == "ConflictFirst"
