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
"""Known rows are not labeled: they ship the person's label with no ``_model_output``.

With Routing, the job leaves every corpus row a known label joins out of the labeling input: no
model call is made on it, and it comes back in ``labels.jsonl`` with the person's label under the
prediction field, ``_labeled_by: people``, a human ``provenance``, ``source: human`` and no
``_model_output``. It counts in ``RowsLabeled``, ``RowsHumanLabeled`` and ``RowsKnownLabel``, never in
``RowsMissing`` or ``RowsJurorFailed``. Nothing in the SDK may read a model answer off such a row,
and every row or call count the SDK derives leaves the known rows out.
"""

from __future__ import absolute_import

import json
import os

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _fields
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.seed import bootstrap as B
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.seed import labels as S

from .test_round import _Fake, _Proj, _round

# A known row as the job ships it: the corpus row's input, the person's label, no model answer.
KNOWN_ROW = {
    "id": "d0",
    "text": "dev row 0",
    "label": "b",
    "reasoning": "",
    "_labeled_by": "people",
    "provenance": "human_verified",
    "source": "human",
    "accepted": False,
    "routed": False,
}


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


# --- merge_seed_labels -------------------------------------------------------------------------


def test_merging_a_seed_onto_a_known_row_counts_no_changed_label():
    """A known row has no model answer: the merge neither invents one nor counts the label changed."""
    seed = [{"id": "d0", "text": "dev row 0", "gt_label": "b", "provenance": "human_verified"}]
    rows, report = S.merge_seed_labels([dict(KNOWN_ROW)], seed)
    assert rows == [dict(KNOWN_ROW)]  # unchanged: no _model_output, the same label
    assert report["merged"] == 1 and report["already_merged"] == 1
    assert report["label_changed"] == 0
    assert report["no_model_answer"] == 1


def test_a_model_row_merged_beside_a_known_row_still_counts_its_change():
    seed = [
        {"id": "d0", "text": "dev row 0", "gt_label": "b", "provenance": "human_verified"},
        {"id": "c1", "text": "corpus row 1", "gt_label": "a", "provenance": "human_verified"},
    ]
    labeled = [dict(KNOWN_ROW), {"id": "c1", "text": "corpus row 1", "label": "b"}]
    rows, report = S.merge_seed_labels(labeled, seed)
    assert (report["merged"], report["label_changed"], report["no_model_answer"]) == (2, 1, 1)
    assert "_model_output" not in rows[0]
    assert rows[1]["_model_output"] == {"label": "b"}


def test_a_merge_with_every_model_answer_present_has_no_no_model_answer_key():
    """Old outputs stay as they were: the key appears only when a merged row has no model answer."""
    seed = [{"id": "c1", "text": "corpus row 1", "gt_label": "a", "provenance": "human_verified"}]
    _, report = S.merge_seed_labels([{"id": "c1", "text": "corpus row 1", "label": "b"}], seed)
    assert "no_model_answer" not in report and report["label_changed"] == 1


def test_write_merged_labels_keeps_a_known_row_without_a_model_output(tmp_path):
    labels = _write(
        str(tmp_path / "labels_in.jsonl"),
        [dict(KNOWN_ROW), {"id": "c1", "text": "corpus row 1", "label": "a"}],
    )
    seed = _write(
        str(tmp_path / "seed.jsonl"),
        [{"id": "d0", "text": "dev row 0", "gt_label": "b", "provenance": "human_verified"}],
    )
    out = str(tmp_path / "labels.jsonl")
    rep = B.write_merged_labels(labels, seed, out)
    assert (rep["label_changed"], rep["no_model_answer"]) == (0, 1)
    rows = {r["id"]: r for r in _read(out)}
    assert rows["d0"] == KNOWN_ROW and _fields.labeled_by_people(rows["d0"])


# --- the overlay -------------------------------------------------------------------------------


def test_the_overlay_never_moves_a_known_rows_label_into_a_model_output(tmp_path):
    """Step 7b's overlay patches the dev and val rows the job already shipped with the people's labels.

    The job never labeled them, so they have no ``_model_output``; the overlay must not take the
    person's label for the model's answer and move it there. A model row still has its answer moved.
    """
    model_row = {
        "id": "c1",
        "text": "corpus row 1",
        "label": "a",
        "reasoning": "why",
        "confidence": 0.9,
    }
    overlay = [
        {"id": "d0", "label": "b", "provenance": "human_verified", "_labeled_by": "people"},
        {"id": "c1", "label": "b", "provenance": "human_verified", "_labeled_by": "people"},
    ]
    lab, ov, out = tmp_path / "labeled.jsonl", tmp_path / "overlay.jsonl", tmp_path / "out"
    out.mkdir()
    lab.write_text("".join(json.dumps(r) + "\n" for r in (KNOWN_ROW, model_row)), encoding="utf-8")
    ov.write_text("".join(json.dumps(r) + "\n" for r in overlay), encoding="utf-8")
    scope = {}
    exec(compile(S.overlay_code("label", "id"), "transformer.py", "exec"), scope)  # nosec
    stats = scope["transform_dataset"]({"input_0": str(lab), "input_1": str(ov)}, str(out))
    rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines()]
    assert stats["errors"] == 0 and stats["transformed_records"] == 2
    assert rows[0] == KNOWN_ROW  # the same row: no _model_output, the person's label in place
    assert rows[1]["_model_output"] == {"label": "a", "reasoning": "why", "confidence": 0.9}
    assert (rows[1]["label"], rows[1]["source"], rows[1]["_labeled_by"]) == ("b", "human", "people")


# --- score_known_spot_check and the review drop ---------------------------------------------


def test_a_people_row_without_a_model_answer_is_no_model_answer_in_the_known_spot_check():
    dropped = [{"id": "d0", "split": "spot_check"}]
    out = S.score_known_spot_check(dropped, [], [dict(KNOWN_ROW)])
    assert out == {"rows": 1, "corrected": 0, "no_model_answer": 1, "ids": ["d0"]}


def test_the_review_drop_reads_a_known_row_without_a_model_output(tmp_path):
    review = _write(str(tmp_path / "review.jsonl"), [{"id": "d0"}, {"id": "c3"}])
    rep = B._drop_and_score_review(review, [dict(KNOWN_ROW)], "id", "label")
    assert (rep["review_rows_dropped"], rep["review_rows"]) == (1, 1)
    assert "spot_check_known" not in rep


# --- the juror readers ---------------------------------------------------------------------------


def test_the_juror_check_skips_a_known_row():
    voted = {
        "id": "c1",
        "label": "a",
        "ballots": [{"model": "m1", "label": "a"}, {"model": "m2", "label": None}],
    }
    out = _round_parts.juror_shortfall([dict(KNOWN_ROW), voted], ["m1", "m2"])
    assert out["rows"] == 1 and out["missing_by_juror"] == {"m1": 0, "m2": 1}
    rows = _round_parts.labels_from_job([dict(KNOWN_ROW)], "classification")
    assert rows == [KNOWN_ROW]  # no confidence_score, no jury_votes, no _failed


def test_the_stated_confidence_shortfall_is_over_the_labeled_rows_only():
    """A known row casts no ballot, so it is not in the ballots a stated confidence could miss on."""
    summary = {
        "RowsLabeled": 200,
        "RowsHumanLabeled": 80,
        "RowsKnownLabel": 50,
        "StatedConfidenceMissing": 45,
        "JurorModelIds": ["m1", "m2", "m3"],
    }
    out = _fields.stated_confidence_missing(summary)
    assert (out["missing"], out["of"], out["unit"], out["rate"]) == (45, 450, "ballots", 0.1)
    older = {k: v for k, v in summary.items() if k != "RowsKnownLabel"}
    assert _fields.stated_confidence_missing(older)["of"] == 600  # no known row on an older job


def test_the_verbalized_confidence_shortfall_is_over_the_labeled_rows_only():
    summary = {"RowsLabeled": 200, "RowsKnownLabel": 50, "VerbalizedConfidenceMissing": 30}
    out = _fields.verbalized_confidence_missing(summary)
    assert (out["of"], out["rate"]) == (150, 0.2)
    every = {"RowsLabeled": 50, "RowsKnownLabel": 50, "VerbalizedConfidenceMissing": 0}
    assert _fields.verbalized_confidence_missing(every) is None  # no row was labeled


# --- the report ----------------------------------------------------------------------------------

JUDGED = {
    "Status": "Certified",
    "Target": 0.9,
    "AcceptedLowerBound95": 0.92,
    "RowsLabeled": 400,
    "RowsMissing": 0,
    "RowsAccepted": 200,
    "RowsRouted": 51,
    "RowsHumanLabeled": 149,
    "RowsKnownLabel": 50,
    "ConfidenceMethod": "stated",
    "ConfidenceEstimator": "judge",
    "ConfidenceEstimatorUsage": {
        "Calls": 350,
        "InputTokens": 1000,
        "OutputTokens": 100,
        "CallFailures": 0,
        "ParseFailures": 0,
        "RowsJudged": 350,
    },
}


def test_the_judge_usage_is_not_a_lower_bound_because_known_rows_were_not_judged():
    out = render._calibration_block(render.Fmt("md"), JUDGED)
    assert "judge: 350 calls" in out
    assert "a lower bound" not in out
    assert "the 50 known labels were not judged: no model call is made on them" in out


def test_the_judge_usage_is_still_a_lower_bound_when_labeled_rows_were_not_judged():
    use = dict(JUDGED["ConfidenceEstimatorUsage"], RowsJudged=340)
    out = render._calibration_block(render.Fmt("md"), dict(JUDGED, ConfidenceEstimatorUsage=use))
    assert "a lower bound: rows restored from a checkpoint are not counted" in out


def test_the_judge_usage_of_an_older_job_reads_as_before():
    older = {k: v for k, v in JUDGED.items() if k != "RowsKnownLabel"}
    out = render._calibration_block(render.Fmt("md"), older)
    assert "a lower bound: rows restored from a checkpoint are not counted" in out
    assert "known labels were not judged" not in out


def test_the_rows_labeled_tile_says_the_known_rows_had_no_model_call(tmp_path):
    root = str(tmp_path)
    with open(os.path.join(root, "labeled_dataset.json"), "w", encoding="utf-8") as fh:
        json.dump({"dataset_arn": "arn:aws:sagemaker:us-west-2:1:hub-content/h/DataSet/d/1"}, fh)
    with open(os.path.join(root, "labeling_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(JUDGED, fh)
    md = render.build_markdown(root, "t", 0.85, None, None, None, "label")
    assert "| Rows labeled | 400 | 50 known labels shipped as given, no model call |" in md
    assert "| Labeled by people | 149 | 50 known labels (dev and val), 99 test |" in md
    older = {k: v for k, v in JUDGED.items() if k != "RowsKnownLabel"}
    with open(os.path.join(root, "labeling_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(older, fh)
    md = render.build_markdown(root, "t", 0.85, None, None, None, "label")
    assert "| Rows labeled | 400 |  |" in md


def test_the_local_report_counts_a_known_row_as_labeled_by_people(tmp_path):
    root = str(tmp_path)
    _write(
        os.path.join(root, "labels.jsonl"),
        [dict(KNOWN_ROW), {"id": "c1", "text": "x", "label": "a"}],
    )
    md = render.build_markdown(root, "t", 0.85, None, None, None, "label")
    assert "1 labeled by people, 1 by the model" in md


# --- the row estimate -------------------------------------------------------------------------


def _estimate(monkeypatch, rows, cap):
    monkeypatch.setattr(R.inspect_input, "estimate_rows", lambda *_a, **_k: rows)
    monkeypatch.setattr(R.backend, "MAX_LABELING_ROWS", cap)


def test_the_known_rows_go_to_the_job_with_no_model_call(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake().install(monkeypatch)
    plan, _, _ = _round(p.corpus_kw(known_labels=True), fake)
    (note,) = [w for w in plan.warnings if "go to the job as known labels" in w]
    assert (
        "and, when the service supports known labels, labels none of them: no model call is "
        "made on them, so they are not billed." in note
    )
    assert "A service without known-label support labels and bills them like any corpus row" in note


def test_the_row_estimate_leaves_the_known_rows_out(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake().install(monkeypatch)
    _estimate(monkeypatch, 60, 50_000)
    plan, _, outs = _round(p.corpus_kw(known_labels=True), fake)
    # the corpus is not read client-side: the size estimate, less the 12 known rows sent
    assert plan.n_rows == 60 and plan.estimated_rows == 60
    assert plan.estimated_labeled_rows == 48
    (note,) = [w for w in plan.warnings if "rows to label and bill" in w]
    assert note == (
        "NOTE: about 48 of the about 60 --input rows to label and bill: the job makes no model "
        "call on the 12 known-label rows. The figure is an estimate: the --input row count "
        "comes from the file's size, and a known row that is not a corpus row was never one "
        "to label, so the job labels more rows when it ignores some."
    )
    assert "lower bound" not in note
    assert R.round_summary(outs)["estimated_labeled_rows"] == 48
    assert plan.to_json()["estimated_labeled_rows"] == 48


def test_without_known_rows_there_is_no_labeled_row_estimate(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake().install(monkeypatch)
    plan, _, outs = _round(p.corpus_kw(), fake)
    assert plan.estimated_labeled_rows is None
    assert "estimated_labeled_rows" not in plan.to_json()
    assert "estimated_labeled_rows" not in R.round_summary(outs)
    assert not [w for w in plan.warnings if "rows to label and bill" in w]


def test_the_row_cap_warning_counts_only_the_rows_the_job_labels(tmp_path, monkeypatch):
    """The job's cap counts the corpus rows less the known rows: 60 by size less 12 is under 50."""
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake().install(monkeypatch)
    _estimate(monkeypatch, 60, 50)
    plan, _, _ = _round(p.corpus_kw(known_labels=True), fake)
    assert not [w for w in plan.warnings if "and refuses a larger file at load" in w]
    _estimate(monkeypatch, 70, 50)
    plan = R.prepare_round(**p.corpus_kw(known_labels=True, run_id="run-2"))
    (w,) = [w for w in plan.warnings if "and refuses a larger file at load" in w]
    assert w.startswith(
        "WARNING: --input is about 70 rows by size, about 58 without the 12 known-label rows "
        "the job does not label (this assumes every known row joins a corpus row; one that "
        "does not leaves its corpus row to label); the job labels at most 50 "
    )


def test_the_row_cap_warning_without_known_rows_is_as_before(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    _Fake().install(monkeypatch)
    _estimate(monkeypatch, 60, 50)
    plan = R.prepare_round(**p.corpus_kw())
    (w,) = [w for w in plan.warnings if "and refuses a larger file at load" in w]
    assert w.startswith("WARNING: --input is about 60 rows by size; the job labels at most 50 ")


def test_the_gold_cap_warning_leaves_the_known_rows_out(tmp_path, monkeypatch):
    """60 corpus rows by size + 6 test rows passes a cap of 60; less the 12 known rows it does not."""
    p = _Proj(tmp_path, freeze=True)
    _Fake().install(monkeypatch)
    _estimate(monkeypatch, 60, 60)
    plan = R.prepare_round(**p.corpus_kw())
    assert [w for w in plan.warnings if "of these gold rows can be outside the corpus" in w]
    plan = R.prepare_round(**p.corpus_kw(known_labels=True, run_id="run-2"))
    assert not [w for w in plan.warnings if "of these gold rows can be outside the corpus" in w]
    _estimate(monkeypatch, 70, 60)
    plan = R.prepare_round(**p.corpus_kw(known_labels=True, run_id="run-3"))
    (w,) = [w for w in plan.warnings if "of these gold rows can be outside the corpus" in w]
    assert "less the 12 known-label rows the job does not label" in w
    assert "if every known row joins a corpus row" in w
    assert "at most about 2 of these gold rows" in w


@pytest.mark.parametrize("known", [True, None])
def test_the_round_summary_keeps_the_size_estimate(tmp_path, monkeypatch, known):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake().install(monkeypatch)
    _estimate(monkeypatch, 60, 50_000)
    _, _, outs = _round(p.corpus_kw(known_labels=known), fake)
    assert R.round_summary(outs)["estimated_rows"] == 60


# --- a real-shaped job from a service with known labels -------------------------------------
# Captured from the service's end-to-end harness with the known-label change: a judge run of 120
# corpus rows with 60 test rows (r0-r59) and 40 known rows (r60-r99, labels flipped from the
# model's), Routing on. Verbatim but for the SpecSha256 and ProgramSha256 values.

SERVICE_SUMMARY = {
    "Status": "Certified",
    "StatusReason": "spot_check_pending",
    "Type": "labeling.classification",
    "RowsLabeled": 120,
    "RowsAccepted": 20,
    "RowsRouted": 0,
    "RowsHumanLabeled": 100,
    "RowsKnownLabel": 40,
    "Coverage": 1.0,
    "CoverageDenominator": 20,
    "RowsFailed": 0,
    "RowsMissing": 0,
    "RowsJurorFailed": 0,
    "RowsJurorFailedShare": 0.0,
    "HeldOutAccuracy": 1.0,
    "HeldOutLowerBound95": 0.951297,
    "HeldOutRows": 60,
    "AcceptedHeldOutAccuracy": 1.0,
    "AcceptedLowerBound95": 0.951297,
    "AcceptedHeldOutRows": 60,
    "Target": 0.9,
    "AcceptThreshold": 0.95,
    "MinAgreement": 0.75,
    "SpotCheckRows": 20,
    "SpotCheckWithdrawAt": 7,
    "SpecSha256": "0" * 64,
    "ProgramSha256": "1" * 64,
    "JurorModelIds": ["openai.gpt-oss-120b-1:0"],
    "LabeledDatasetArn": None,
    "ReviewDatasetArn": None,
    "ReviewDatasetName": "tickets-review",
    "FailureRows": 4,
    "ConfidenceMethod": "agreement",
    "ConfidenceEstimator": "judge",
    "ConfidenceEstimatorUsage": {
        "JudgeModelIds": ["openai.gpt-oss-120b-1:0"],
        "RowsJudged": 80,
        "Calls": 80,
        "CallFailures": 0,
        "ParseFailures": 0,
        "OutOfRange": 0,
        "InputTokens": 4000,
        "OutputTokens": 560,
        "ByModel": {
            "openai.gpt-oss-120b-1:0": {
                "Calls": 80,
                "CallFailures": 0,
                "ParseFailures": 0,
                "OutOfRange": 0,
                "InputTokens": 4000,
                "OutputTokens": 560,
            }
        },
        "JudgeFailures": 0,
        "MaxJudgeFailureShare": 0.02,
        "MinFailedJudgeCalls": 3,
        "JudgeFailureShare": 0.0,
    },
    "Warnings": [
        "only 20 accepted rows for a 29-row spot-check",
        "confidence is the same (0.95) on all 80 rows, so it cannot rank rows for review; an "
        "empty review set does not mean every label is correct",
    ],
}
SERVICE_HELD_OUT = {
    "eval_rows_read": 60,
    "eval_rows_scored": 60,
    "eval_rows_model_derived": 0,
    "eval_rows_without_id": 0,
    "eval_rows_duplicate_id": 0,
    "eval_rows_unlabeled": 0,
    "eval_rows_without_gold": 0,
    "eval_rows_known_label": 40,
    "eval_rows_known_label_ignored": 0,
    "eval_rows_known_label_not_corpus": 0,
    "eval_rows_known_label_text_differs": 0,
    "eval_rows_known_label_repeated_id": 0,
    "eval_rows_labeled_for_scoring": 0,
    "macro_f1": 1.0,
}
JUDGE = "openai.gpt-oss-120b-1:0"
# labels.jsonl: a scored test row, a known row (no _model_output, no model field) and a model row.
SERVICE_TEST_ROW = {
    "text": "ticket 0 wants parcel",
    "id": "r0",
    "source": "human",
    "accepted": False,
    "routed": False,
    "label": "shipping",
    "reasoning": "",
    "_model_output": {
        "label": "shipping",
        "reasoning": "because",
        "confidence": 0.95,
        "ballots": [{"model": JUDGE, "label": "shipping"}],
    },
    "_labeled_by": "people",
    "provenance": "human_verified",
}
SERVICE_KNOWN_ROW = {
    "text": "ticket 60 wants parcel",
    "id": "r60",
    "source": "human",
    "accepted": False,
    "routed": False,
    "label": "refund",
    "reasoning": "",
    "_labeled_by": "people",
    "provenance": "human_verified",
}
SERVICE_MODEL_ROW = {
    "text": "ticket 100 wants parcel",
    "id": "r100",
    "reasoning": "because",
    "label": "shipping",
    "confidence": 0.95,
    "ballots": [{"model": JUDGE, "label": "shipping"}],
    "source": JUDGE,
    "accepted": True,
    "routed": False,
    "provenance": "auto_approved",
    "confidence_score": 0.95,
}
SERVICE_SIDE_RECORD = {
    "id": "r117",
    "pred_field": "label",
    "model_output": {
        "reasoning": "because",
        "label": "refund",
        "confidence": 0.95,
        "ballots": [{"model": JUDGE, "label": "refund"}],
        "accepted": True,
        "routed": False,
        "confidence_score": 0.95,
        "calib_accepted": True,
    },
}


class _ServiceFake(_Fake):
    """The job's files as a service with known-label support writes them for a tagged judge run."""

    def read(self, **kw):
        out = super().read(**kw)
        for name, text in (
            ("HeldOutReport", json.dumps(SERVICE_HELD_OUT)),
            ("ReviewModelOutput", json.dumps(SERVICE_SIDE_RECORD) + "\n"),
        ):
            if name in out["files"]:
                with open(out["files"][name], "w", encoding="utf-8") as fh:
                    fh.write(text)
        return out


def test_a_real_service_summary_reads_and_renders_with_the_known_rows_unlabeled(
    tmp_path, monkeypatch
):
    p = _Proj(tmp_path, freeze=True)
    fake = _ServiceFake(summary=SERVICE_SUMMARY).install(monkeypatch)
    _, _, outs = _round(p.corpus_kw(known_labels=True), fake)
    s = R.round_summary(outs)
    # a current service: no old-service warning, the certificate stands
    assert "certificate_valid" not in s
    assert not [w for w in outs.warnings if "does not support known labels" in w]
    assert (s["coverage"], s["coverage_denominator"]) == (1.0, 20)
    assert (s["rows_accepted"], s["rows_human_labeled"], s["rows_known_label"]) == (20, 100, 40)
    assert (s["rows_missing"], s["rows_juror_failed"], s["rows_juror_failed_share"]) == (0, 0, 0.0)
    assert s["known_label_rows_ignored"] == 0
    assert not [w for w in outs.warnings if "JURY DEGRADED" in w]
    # the report: the known rows had no model call, and the judge's 80 calls are all there were
    root = str(tmp_path / "report")
    os.makedirs(root)
    with open(os.path.join(root, "labeled_dataset.json"), "w", encoding="utf-8") as fh:
        json.dump({"dataset_arn": "arn:aws:sagemaker:us-west-2:1:hub-content/h/DataSet/d/1"}, fh)
    with open(os.path.join(root, "labeling_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(SERVICE_SUMMARY, fh)
    md = render.build_markdown(root, "t", 0.85, None, None, None, "label")
    assert "| Rows labeled | 120 | 40 known labels shipped as given, no model call |" in md
    assert "| Labeled by people | 100 | 40 known labels (dev and val), 60 test |" in md
    assert "judge: 80 calls, 4000 input and 560 output tokens, 0 failed, 0 unparsed;" in md
    assert "a lower bound" not in md
    assert "100.0% (20 of 20 rows people did not label)" in md


def test_the_real_shaped_rows_merge_and_read_without_a_model_answer_on_the_known_row():
    rows = [dict(SERVICE_TEST_ROW), dict(SERVICE_KNOWN_ROW), dict(SERVICE_MODEL_ROW)]
    seed = [
        {
            "id": "r0",
            "text": "ticket 0 wants parcel",
            "gt_label": "shipping",
            "provenance": "human_verified",
        },
        {
            "id": "r60",
            "text": "ticket 60 wants parcel",
            "gt_label": "refund",
            "provenance": "human_verified",
        },
    ]
    merged, report = S.merge_seed_labels(rows, seed)
    assert (report["merged"], report["already_merged"]) == (2, 2)
    assert (report["label_changed"], report["no_model_answer"]) == (0, 1)
    assert merged == rows  # both people rows were shipped merged; nothing moved
    assert _round_parts.labels_from_job([dict(SERVICE_KNOWN_ROW)], "classification") == [
        SERVICE_KNOWN_ROW
    ]
    shortfall = _round_parts.juror_shortfall(rows, [JUDGE])
    assert shortfall["rows"] == 1  # the model row only: people rows are never counted
    spot = S.score_known_spot_check([{"id": "r60", "split": "spot_check"}], [], rows)
    assert (spot["corrected"], spot["no_model_answer"]) == (0, 1)
