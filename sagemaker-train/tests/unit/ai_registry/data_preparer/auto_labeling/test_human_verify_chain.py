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
"""Config.Routing.HumanVerify (opt-in) and the chained-batch helpers."""

from __future__ import absolute_import

import json

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.review import request as RV
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

from .operators.job import test_round_image_options as IO


def test_unset_human_verify_keeps_every_pinned_request_digest():
    for args, digest in IO.PINNED.values():
        doc = LR.build_labeling_request(**{**IO._BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest
        assert "HumanVerify" not in (
            doc["GenerationConfig"]["DatasetOptions"]["Config"].get("Routing") or {}
        )


def test_the_builder_sends_human_verify_and_the_document_reads_it_back():
    doc = IO._request(review_split="ConflictFirst", human_verify=True)
    routing = doc["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"]
    assert routing == {"ReviewDatasetName": "r1", "Split": "ConflictFirst", "HumanVerify": True}
    options = LR.labeling_options_from_document(doc)
    assert (
        options.routing.human_verify is True
        and options.to_dataset_options()["Config"]["Routing"] == routing
    )
    assert "human_verify" in _round_parts.OPTION_INVOCATION_KEYS


@pytest.mark.parametrize(
    "kw", [{"human_verify": True}, {"review_split": "ConflictFirst", "human_verify": "yes"}]
)
def test_the_builder_refuses_human_verify_without_a_split_or_not_a_bool(kw):
    with pytest.raises(LR.LabelingRequestError, match="Routing.HumanVerify"):
        IO._request(**kw)


def test_the_typed_routing_refuses_human_verify_without_split():
    with pytest.raises(ValidationError, match="human_verify needs split"):
        S.Routing(review_dataset_name="r", human_verify=True)
    assert (
        S.Routing(review_dataset_name="r", split="ConflictFirst", human_verify=True).human_verify
        is True
    )


# --- the chain helpers -----------------------------------------------------------------------------------------


def _line(i, accepted=False):
    return {"source": f"text {i}", "auto-label-review": {"id": f"r{i}", "accepted": accepted}}


SUMMARY = {"RowsAccepted": 0, "ReviewSplit": {"HumanVerify": True}}


def test_check_all_for_people_passes_a_clean_batch_and_refuses_each_break():
    conflict, confirm, left = [_line(1)], [_line(2), _line(3)], [{"id": "r4"}]
    ids = ["r1", "r2", "r3", "r4"]
    RV.check_all_for_people(SUMMARY, conflict, confirm, left, ids)
    bad = [
        (
            {"RowsAccepted": 0, "ReviewSplit": {}},
            conflict,
            confirm,
            left,
            ids,
        ),  # not human-verify mode
        (
            {"RowsAccepted": 1, "ReviewSplit": {"HumanVerify": True}},
            conflict,
            confirm,
            left,
            ids,
        ),  # one accepted
        (SUMMARY, conflict, [_line(2, accepted=True)], left, ids),  # a line marked accepted
        (SUMMARY, conflict, [_line(1)], left, ids),  # one id on both manifests
        (SUMMARY, conflict, confirm, [], ids),  # r4 is on no manifest
    ]
    for args in bad:
        with pytest.raises(DataPreparerOperatorError):
            RV.check_all_for_people(*args)


def test_quality_sample_is_fixed_by_the_seed_and_never_empty():
    confirm = [_line(i) for i in range(50)]
    a, b = RV.quality_sample(confirm, 0.2, "s"), RV.quality_sample(confirm, 0.2, "s")
    assert a == b and len(a) == 10 and a != RV.quality_sample(confirm, 0.2, "t")
    assert (
        len(RV.quality_sample(confirm[:3], 0.01, "s")) == 1
        and RV.quality_sample([], 0.5, "s") == []
    )
    with pytest.raises(DataPreparerOperatorError):
        RV.quality_sample(confirm, 0, "s")


def test_next_batch_gold_adds_verified_rows_only_and_refuses_unknown_ids():
    lines = [_line(1), _line(2), _line(3)]
    gold = [{"id": "g0", "text": "t", "label": "a"}]
    new, left = RV.next_batch_gold(gold, lines, {"r1": "x", "r3": "y"}, "label", "text")
    assert (
        new[1:]
        == [
            {"id": "r1", "text": "text 1", "label": "x"},
            {"id": "r3", "text": "text 3", "label": "y"},
        ]
        and left == 1
    )
    again, _ = RV.next_batch_gold(new, lines, {"r1": "z"}, "label", "text")
    assert again == new  # a row already in the gold is not added twice
    with pytest.raises(DataPreparerOperatorError, match="not on the manifests"):
        RV.next_batch_gold(gold, lines, {"r9": "x"}, "label", "text")


def test_read_review_split_reads_the_three_files(tmp_path):
    for name, rows in zip(RV.SPLIT_FILES, ([_line(1)], [_line(2)], [{"id": "r3"}])):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    conflict, confirm, left = RV.read_review_split(tmp_path)
    assert (len(conflict), len(confirm), left) == (1, 1, [{"id": "r3"}])


def _batch(k, n):
    return [
        {
            "source": f"text {k}-{i}",
            "auto-label-review": {"id": f"b{k}-{i}", "accepted": False, "suggested": "a"},
        }
        for i in range(n)
    ]


def test_gold_chain_accumulates_every_batch_so_the_third_batch_gets_all_earlier_rows(tmp_path):
    chain = RV.GoldChain([{"id": f"g{i}", "text": "t", "label": "a"} for i in range(5)])
    for k in (1, 2):
        lines = _batch(k, 10)
        assert chain.advance(lines, {x["auto-label-review"]["id"]: "a" for x in lines}) == 0
    assert chain.sizes == [5, 15, 25]
    # across processes: the next batch loads the gold the last batch wrote
    chain.save(tmp_path / "gold_next.jsonl")
    third = RV.GoldChain.load(tmp_path / "gold_next.jsonl")
    lines = _batch(3, 10)
    third.advance(lines, {x["auto-label-review"]["id"]: "b" for x in lines[:7]})
    assert third.sizes == [25, 32] and len({r["id"] for r in third.rows}) == 32
    assert {r["id"] for r in third.rows} >= {"g0", "b1-0", "b2-9", "b3-6"} and "b3-7" not in {
        r["id"] for r in third.rows
    }


def test_correction_demos_put_corrected_rows_first_then_the_fallback():
    lines = _batch(1, 6)
    verified = {
        "b1-0": "a",
        "b1-1": "b",
        "b1-2": "b",
        "b1-3": "b",
        "b1-4": "a",
        "b1-5": "c",
    }  # 4 corrections
    fallback = [
        {"id": "g1", "text": "ga", "label": "a"},
        {"id": "g2", "text": "gb", "label": "b"},
        {"id": "g3", "text": "gd", "label": "d"},
    ]
    demos = RV.correction_demos(lines, verified, 2, fallback, "label", "text", "s")
    by = {}
    for r in demos:
        by.setdefault(r["label"], []).append(r["id"])
    assert by["a"] == ["g1"]  # no correction to a: the fallback only (an agreed row is not a demo)
    assert len(by["b"]) == 2 and set(by["b"]) <= {
        "b1-1",
        "b1-2",
        "b1-3",
    }  # corrections fill the class before the fallback
    assert (
        by["c"] == ["b1-5"]
        and by["d"] == ["g3"]
        and [r["label"] for r in demos] == sorted(r["label"] for r in demos)
    )
    assert demos == RV.correction_demos(lines, verified, 2, fallback, "label", "text", "s")
    assert demos[1]["text"] == "text 1-" + demos[1]["id"].split("-")[1] or demos[1][
        "id"
    ].startswith("g")
    with pytest.raises(DataPreparerOperatorError):
        RV.correction_demos(lines, {"zz": "a"}, 2, fallback, "label", "text", "s")
    with pytest.raises(DataPreparerOperatorError):
        RV.correction_demos(lines, verified, 0, fallback, "label", "text", "s")


# --- Config.Routing.ConfirmOrder (opt-in): the confirm rows the trained classifier doubts most first ------------


def test_unset_confirm_order_keeps_every_pinned_request_digest():
    for args, digest in IO.PINNED.values():
        doc = LR.build_labeling_request(**{**IO._BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest
        assert "ConfirmOrder" not in (
            doc["GenerationConfig"]["DatasetOptions"]["Config"].get("Routing") or {}
        )


def test_the_builder_sends_confirm_order_and_the_document_reads_it_back():
    doc = IO._request(
        review_split="ConflictFirst",
        human_verify=True,
        trained_vote="agree",
        confirm_order="TrainedVoteDoubt",
    )
    routing = doc["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"]
    assert routing == {
        "ReviewDatasetName": "r1",
        "Split": "ConflictFirst",
        "HumanVerify": True,
        "ConfirmOrder": "TrainedVoteDoubt",
    }
    options = LR.labeling_options_from_document(doc)
    assert (
        options.routing.confirm_order == "TrainedVoteDoubt"
        and options.to_dataset_options()["Config"]["Routing"] == routing
    )
    assert "confirm_order" in _round_parts.OPTION_INVOCATION_KEYS


@pytest.mark.parametrize(
    "kw,match",
    [
        (
            {"trained_vote": "agree", "confirm_order": "TrainedVoteDoubt"},
            "Routing.ConfirmOrder must be one of",
        ),
        (
            {"trained_vote": "agree", "review_split": "ConflictFirst", "confirm_order": "RowOrder"},
            "Routing.ConfirmOrder must be one of",
        ),
        (
            {"review_split": "ConflictFirst", "confirm_order": "TrainedVoteDoubt"},
            "Routing.ConfirmOrder needs a trained vote",
        ),
    ],
)
def test_the_builder_refuses_confirm_order_without_a_split_a_trained_vote_or_a_known_value(
    kw, match
):
    with pytest.raises(LR.LabelingRequestError, match=match):
        IO._request(**kw)


def test_the_typed_routing_refuses_confirm_order_without_split_or_unknown():
    with pytest.raises(ValidationError, match="confirm_order must be one of"):
        S.Routing(review_dataset_name="r", confirm_order="TrainedVoteDoubt")
    with pytest.raises(ValidationError, match="confirm_order must be one of"):
        S.Routing(review_dataset_name="r", split="ConflictFirst", confirm_order="rows")
    assert (
        S.Routing(
            review_dataset_name="r", split="ConflictFirst", confirm_order="TrainedVoteDoubt"
        ).confirm_order
        == "TrainedVoteDoubt"
    )


def test_prepare_round_forwards_confirm_order_to_the_request_and_the_invocation(tmp_path):
    corpus = IO.kw.__wrapped__(tmp_path)
    plan = R.prepare_round(
        **corpus,
        review_split="ConflictFirst",
        trained_vote="agree",
        confirm_order="TrainedVoteDoubt",
    )
    assert IO._cfg(plan)["Routing"]["ConfirmOrder"] == "TrainedVoteDoubt"
    assert plan.invocation["confirm_order"] == "TrainedVoteDoubt"


def test_gold_chain_appends_rows_under_the_field_names_it_was_given():
    chain = RV.GoldChain([{"id": "g0", "image": "a.png", "gt": "a"}], "gt", "image")
    lines = [{"auto-label-review": {"id": "r1"}, "source": "b.png"}]
    assert chain.advance(lines, {"r1": "b"}) == 0
    assert chain.rows[-1] == {"id": "r1", "image": "b.png", "gt": "b"}
    assert chain.sizes == [1, 2]
