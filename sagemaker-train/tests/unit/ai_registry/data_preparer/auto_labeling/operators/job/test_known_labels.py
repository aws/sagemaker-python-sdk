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
"""The corpus run sends the frozen dev and val rows as known labels, and reads the coverage back.

With ``known_labels=True`` and a frozen split, the corpus run's EvaluationData is the test rows as
before, plus every dev and val row tagged ``_known_label: true`` in the shape of a test row: the job
ships those people's labels on their corpus rows, never scores them and never draws them for the
spot-check. Without the setting nothing changes.
"""

from __future__ import absolute_import

import json
import os
from types import SimpleNamespace

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _fields
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render
from sagemaker.ai_registry.data_preparer.auto_labeling.summary import LabelingSummary

from .test_round import MODEL_A, ROLE, _Fake, _Proj, _round

KNOWN = "_known_label"
OLD_SERVICE = (
    "the service does not support known labels, so dev and val rows were scored as gold and "
    "the certificate is not valid; deploy the service change or rerun without known_labels"
)


@pytest.fixture
def unfrozen(tmp_path):
    """A project whose split is not frozen."""
    return _Proj(tmp_path)


def _gold(plan):
    return [json.loads(x) for x in plan.gold_text.splitlines()]


def _known_kw(p, **kw):
    return p.corpus_kw(known_labels=True, **kw)


# --- the tag and the setting ------------------------------------------------------------------


def test_the_tag_is_the_reserved_underscore_name():
    assert R.KNOWN_LABEL_FIELD == _round_parts.KNOWN_LABEL_FIELD == "_known_label"
    assert "known_labels" in _round_parts.OPTION_INVOCATION_KEYS


def test_a_frozen_corpus_run_sends_dev_and_val_as_known_rows(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake().install(monkeypatch)
    plan, _, _ = _round(_known_kw(p), fake)
    sent = [json.loads(x) for x in fake.uploads["EvaluationData"][1].splitlines()]
    assert sent == _gold(plan) == plan.gold_rows
    test = [g for g in sent if KNOWN not in g]
    known = [g for g in sent if g.get(KNOWN) is True]
    assert [g["id"] for g in test] == [f"t{i}" for i in range(6)]
    assert all(set(g) == {"id", "gt_label", "text"} for g in test)  # the test rows as before
    assert [g["id"] for g in known] == [f"d{i}" for i in range(8)] + [f"v{i}" for i in range(4)]
    assert all(set(g) == {"id", "gt_label", "text", KNOWN} for g in known)
    assert known[0] == {"id": "d0", "text": "dev row 0", "gt_label": "b", KNOWN: True}
    assert not any("known_label" in g for g in sent)  # the old, unreserved name is gone
    assert len(sent) == 18
    # the dev and val reads are not test reads: the one test read is still the certificate's
    assert [(e["step"], e["rows"]) for e in plan.events] == [("certificate", 6)]
    assert any(
        w.startswith("NOTE: 12 dev and val row(s) go to the job as known labels")
        for w in plan.warnings
    )
    assert plan.invocation["known_labels"] is True


def test_without_the_setting_a_frozen_corpus_run_sends_no_known_rows(tmp_path, monkeypatch):
    """The default sends what it sent before known labels: the request and digest are unchanged."""
    p = _Proj(tmp_path, freeze=True)
    _Fake().install(monkeypatch)
    before = R.prepare_round(**p.corpus_kw())
    given = R.prepare_round(**p.corpus_kw(known_labels=None))
    off = R.prepare_round(**p.corpus_kw(known_labels=False))
    for plan in (before, given, off):
        assert not any(KNOWN in g for g in plan.gold_rows)
        assert [g["id"] for g in plan.gold_rows] == [f"t{i}" for i in range(6)]
        assert not any("known labels" in w for w in plan.warnings)
    assert before.request_sha256 == given.request_sha256 == off.request_sha256
    assert before.gold_text == given.gold_text == off.gold_text
    assert "known_labels" not in before.invocation and "known_labels" not in given.invocation
    assert off.invocation["known_labels"] is False  # recorded because it was given


def test_the_test_rows_are_what_they_were_without_known_rows(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    _Fake().install(monkeypatch)
    plan = R.prepare_round(**_known_kw(p))
    test = [g for g in plan.gold_rows if KNOWN not in g]
    expected = [
        {"id": f"t{i}", "gt_label": "a" if i % 2 else "b", "text": f"test row {i}"}
        for i in range(6)
    ]
    assert test == expected


def test_the_split_guard_still_sees_every_test_row(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    part = os.path.join(str(tmp_path), "work", "part.jsonl")
    os.makedirs(os.path.dirname(part))
    with open(p.test, encoding="utf-8") as fh, open(part, "w", encoding="utf-8") as out:
        out.writelines(fh.readlines()[:3])
    with pytest.raises(R.DataPreparerOperatorError, match="--eval leaves out 3 row"):
        R.prepare_round(**_known_kw(p, eval_data=part))


def test_demo_rows_are_sent_as_known_rows_too(tmp_path, monkeypatch):
    """The demos come from dev; a known row is never scored, so the job does not refuse it as a demo."""
    p = _Proj(tmp_path, freeze=True)
    plan = R.prepare_round(**_known_kw(p, demos=p.dev, demos_per_class=1))
    known = {g["id"] for g in plan.gold_rows if g.get(KNOWN)}
    demo_ids = {json.loads(x)["id"] for x in plan.demos_text.splitlines()}
    assert demo_ids and demo_ids <= known


# --- refusals: the setting is on but nothing would be sent ------------------------------------


@pytest.mark.parametrize(
    "why, freeze, change, match",
    [
        ("no frozen split", False, {}, "no frozen split"),
        ("a remote --eval", True, {"eval_data": "s3://b/gold.jsonl"}, "a local --eval"),
        (
            "a DataSet --eval",
            True,
            {"eval_data": "arn:aws:sagemaker:us-west-2:1:hub-content/h/DataSet/g/1.0.0"},
            "a local --eval",
        ),
        (
            "no --eval",
            True,
            {"eval_data": None, "confirm_no_seed": True, "target": None},
            "a local --eval",
        ),
        (
            "no routing",
            True,
            {"target": None, "review_dataset_name": None},
            "--review-dataset-name",
        ),
    ],
)
def test_known_labels_with_nothing_to_send_is_refused(
    tmp_path, monkeypatch, why, freeze, change, match
):
    p = _Proj(tmp_path, freeze=freeze)
    fake = _Fake().install(monkeypatch)
    with pytest.raises(R.DataPreparerOperatorError, match=match) as e:
        R.prepare_round(**_known_kw(p, **change))
    assert "known_labels" in str(e.value) and "Nothing was uploaded" in str(e.value), why
    assert fake.uploads == {} and fake.submits == []


def test_known_labels_on_a_refine_round_is_refused(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    with pytest.raises(R.DataPreparerOperatorError, match="known_labels"):
        R.prepare_round(**p.dev_kw(known_labels=True))


def test_known_labels_with_a_recalibration_fit_is_refused(tmp_path, monkeypatch):
    """The fit rows are the val rows, and a fit row is never a known row (the job refuses one marked both)."""
    p = _Proj(tmp_path, freeze=True)
    with pytest.raises(R.DataPreparerOperatorError, match="recalibration") as e:
        R.prepare_round(
            **_known_kw(
                p,
                confidence_method="verbalized",
                confidence_recalibration="platt",
                recalibration_fit=p.val,
                jury_models=MODEL_A,
            )
        )
    assert "known_labels" in str(e.value)


@pytest.mark.parametrize("value", ["yes", 1, "true"])
def test_known_labels_is_a_boolean(tmp_path, monkeypatch, value):
    p = _Proj(tmp_path, freeze=True)
    with pytest.raises(
        R.DataPreparerOperatorError, match="known_labels must be True, False or None"
    ):
        R.prepare_round(**p.corpus_kw(known_labels=value))


@pytest.mark.parametrize(
    "why, freeze, change",
    [
        ("no frozen split", False, {}),
        ("a refine round", True, {"stage": "dev"}),
        ("no routing", True, {"target": None, "review_dataset_name": None}),
    ],
)
def test_no_known_rows_without_the_setting(tmp_path, monkeypatch, why, freeze, change):
    p = _Proj(tmp_path, freeze=freeze)
    if change.get("stage") == "dev":
        kw = p.dev_kw()
    else:
        kw = p.corpus_kw(**change)
    plan = R.prepare_round(**kw)
    assert not any(g.get(KNOWN) for g in plan.gold_rows), why


def test_no_known_rows_with_a_recalibration_fit_by_default(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    plan = R.prepare_round(
        **p.corpus_kw(
            confidence_method="verbalized",
            confidence_recalibration="platt",
            recalibration_fit=p.val,
            jury_models=MODEL_A,
        )
    )
    assert not any(g.get(KNOWN) for g in plan.gold_rows)
    assert all(not (g.get(KNOWN) and g.get("recalibration_fit")) for g in plan.gold_rows)


def _frozen_with_dev_labels(tmp_path, labels):
    """A project whose dev rows carry ``labels`` (by position), frozen after the edit."""
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.seed import split

    tmp_path.mkdir()
    p = _Proj(tmp_path, freeze=False)
    rows = [json.loads(x) for x in open(p.dev, encoding="utf-8")]
    for i, label in labels.items():
        rows[i]["gt_label"] = label
    with open(p.dev, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    res = split.freeze(p.splits, ["text"])
    with open(res.state_path, "w", encoding="utf-8") as fh:
        json.dump(res.state, fh)
    return p


def test_known_rows_outside_the_label_set_get_the_test_rows_check(tmp_path, monkeypatch):
    """A dev or val label the label set does not name is checked as a test row's would be."""
    p = _frozen_with_dev_labels(tmp_path / "one", {0: "zzz"})
    # the test rows' threshold: past MAX_UNKNOWN_GOLD_SHARE against an explicit label set
    with pytest.raises(R.DataPreparerOperatorError, match="zzz") as e:
        R.prepare_round(**_known_kw(p, label_set='["a", "b"]'))
    assert "1 of the 12" in str(e.value) and "known_labels" in str(e.value)
    # under the threshold it is the same WARNING the test rows get
    real = R.check_gold_labels

    def check(rows, *a):
        if any(r.get(KNOWN) for r in rows):
            assert a[-1] == "the frozen dev and val splits (known_labels)"
            return "1 of the 12 known rows has 'zzz'"
        return real(rows, *a)

    monkeypatch.setattr(R, "check_gold_labels", check)
    plan = R.prepare_round(**_known_kw(p))
    assert "WARNING: 1 of the 12 known rows has 'zzz'" in plan.warnings


def test_a_known_row_with_a_test_rows_id_is_refused(tmp_path, monkeypatch):
    """The service refuses a known row that repeats a scored row's id; the SDK says so first."""
    p = _Proj(tmp_path, freeze=True)
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.known_label_gold(
            project_dir=p.root,
            label_field="gt_label",
            text_fields=["text"],
            taken={"t0", "d3", "v1"},
        )
    msg = str(e.value)
    assert "2 dev and val row(s) have the id of a test row" in msg
    assert "'d3'" in msg and "'v1'" in msg and "Nothing was uploaded" in msg


def test_the_scored_count_warning_leaves_the_known_rows_out(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake(
        summary={
            "Status": "Certified",
            "RowsLabeled": 10,
            "HeldOutRows": 6,
            "RowsKnownLabel": 12,
            "Warnings": [],
        }
    ).install(monkeypatch)
    _, _, outs = _round(_known_kw(p), fake)
    assert not any("--eval gold rows" in w for w in outs.warnings)


# --- the run id, run_labeling_round and label_corpus ------------------------------------------


def _data():
    return SimpleNamespace(
        task="classification",
        text_fields=["text"],
        labels=["a", "b"],
        label_field="gt_label",
        region="us-west-2",
    )


def test_run_labeling_round_keys_its_run_id_on_known_labels_only_when_set(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    seen = []

    def stop(**kw):
        seen.append(kw)
        raise R.DataPreparerOperatorError("stop")

    monkeypatch.setattr(R, "prepare_round", stop)
    kw = dict(
        spec=p.spec,
        stage="corpus",
        s3_prefix="s3://b/p/",
        role_arn=ROLE,
        input_data=p.corpus,
        eval_data=p.test,
        out=os.path.join(p.root, "labeled.json"),
        dataset_name="support",
        demos_per_class=0,
        review_dataset_name="support-review",
    )
    for value in (None, True, False):
        with pytest.raises(R.DataPreparerOperatorError, match="stop"):
            R.run_labeling_round(p.root, _data(), known_labels=value, **kw)
    assert [s["known_labels"] for s in seen] == [None, True, False]
    ids = [s["run_id"] for s in seen]
    key = _digest.sha256_json(
        [_digest.sha256_file(p.spec), R.DEFAULT_LABELING_MODEL, 0, "support", p.corpus, p.test]
    )
    assert ids[0] == ids[2] == f"corpus-iter0-{key[:8]}"  # unset or off: the run id as before
    assert ids[1] != ids[0]


def test_label_corpus_passes_known_labels_through(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    seen = []

    # Explicit parameters and no **kw: a missing or unexpected keyword is a TypeError, and
    # known_labels has no default here, so label_corpus must send it on every call.
    def fake_round(
        project_dir,
        data,
        *,
        spec,
        stage,
        s3_prefix,
        role_arn,
        input_data,
        eval_data,
        out,
        run_id,
        demos_per_class,
        dataset_name,
        target,
        review_dataset_name,
        jury_models,
        confirm_no_seed,
        max_review_rows,
        known_labels,
    ):
        seen.append(known_labels)
        return SimpleNamespace(accuracy=None, warnings=[])

    monkeypatch.setattr(R, "run_labeling_round", fake_round)
    kw = dict(
        corpus=p.corpus,
        dataset_name="support",
        s3_prefix="s3://b/p/",
        role_arn=ROLE,
        target=0.9,
    )
    R.label_corpus(p.root, _data(), **kw)
    R.label_corpus(p.root, _data(), known_labels=None, **kw)
    R.label_corpus(p.root, _data(), known_labels=True, **kw)
    R.label_corpus(p.root, _data(), known_labels=False, **kw)
    assert seen == [None, None, True, False]


# --- the summary -----------------------------------------------------------------------------


def test_the_round_summary_reads_the_coverage_and_the_known_rows(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    summary = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "RowsMissing": 0,
        "RowsAccepted": 2,
        "RowsHumanLabeled": 8,
        "RowsKnownLabel": 2,
        "Coverage": 1.0,
        "HeldOutRows": 6,
        "Warnings": [],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(_known_kw(p), fake)
    s = R.round_summary(outs)
    assert (s["coverage"], s["coverage_denominator"]) == (1.0, 2)
    assert (s["rows_known_label"], s["rows_human_labeled"]) == (2, 8)
    assert s["known_label_rows_ignored"] is None  # the job's report did not count any
    assert "certificate_valid" not in s
    job_summary = outs.record.artifact["job_summary"]
    assert (job_summary["Coverage"], job_summary["RowsKnownLabel"]) == (1.0, 2)


def test_the_coverage_counts_a_people_row_whose_labeling_call_failed(unfrozen, monkeypatch):
    """The denominator is every corpus row no person labeled: RowsLabeled + RowsMissing - RowsHumanLabeled."""
    summary = {
        "Status": "Partial",
        "RowsLabeled": 190,
        "RowsMissing": 10,
        "RowsAccepted": 49,
        "RowsHumanLabeled": 130,
        "RowsKnownLabel": 50,
        "Coverage": 0.7,  # the job's own figure is not what the round reports
        "Warnings": [],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert s["coverage_denominator"] == 70
    assert s["coverage"] == pytest.approx(0.7)


def test_an_older_jobs_summary_gets_the_same_coverage_formula(unfrozen, monkeypatch):
    summary = {
        "Status": "Certified",
        "RowsLabeled": 400,
        "RowsMissing": 0,
        "RowsAccepted": 267,
        "RowsHumanLabeled": 99,
        "Warnings": [],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert s["coverage_denominator"] == 301
    assert s["coverage"] == pytest.approx(267 / 301)
    assert s["rows_known_label"] is None and s["known_label_rows_ignored"] is None


def test_the_coverage_is_none_when_people_labeled_every_row(unfrozen, monkeypatch):
    summary = {
        "Status": "Certified",
        "RowsLabeled": 149,
        "RowsMissing": 0,
        "RowsAccepted": 0,
        "RowsHumanLabeled": 149,
        "RowsKnownLabel": 50,
        "Coverage": None,
        "Warnings": [],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert (s["coverage"], s["coverage_denominator"]) == (None, 0)


def test_a_summary_without_the_counts_has_no_coverage(unfrozen, monkeypatch):
    fake = _Fake(summary={"Status": "Certified", "RowsLabeled": 10, "Warnings": []}).install(
        monkeypatch
    )
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert s["coverage"] is None and s["coverage_denominator"] is None
    assert s["rows_known_label"] is None and s["known_label_rows_ignored"] is None


def test_the_coverage_helper_follows_the_spec_formula():
    cov = _fields.coverage_of
    assert cov(
        {"RowsLabeled": 190, "RowsMissing": 10, "RowsAccepted": 70, "RowsHumanLabeled": 130}
    ) == (1.0, 70)
    assert cov(
        {"RowsLabeled": 149, "RowsMissing": 0, "RowsAccepted": 0, "RowsHumanLabeled": 149}
    ) == (None, 0)
    assert cov({"RowsLabeled": 1000, "RowsMissing": 3, "RowsAccepted": 820}) == (820 / 1003, 1003)
    assert cov({"RowsLabeled": 10}) == (None, None)
    assert cov({"RowsLabeled": True, "RowsAccepted": 1}) == (None, None)
    assert cov(None) == (None, None)


def test_a_negative_coverage_denominator_is_not_clamped_to_zero():
    """More people's rows than corpus rows is an inconsistent summary, not "people labeled every row"."""
    bad = {"RowsLabeled": 10, "RowsMissing": 0, "RowsAccepted": 0, "RowsHumanLabeled": 12}
    assert _fields.coverage_of(bad) == (None, None)
    assert _fields.coverage_denominator_error(bad) == (
        "the job's summary counts more people's rows than corpus rows (RowsHumanLabeled 12 > "
        "RowsLabeled 10 + RowsMissing 0), so the coverage is not computed"
    )
    good = {"RowsLabeled": 10, "RowsAccepted": 0, "RowsHumanLabeled": 10}
    assert _fields.coverage_denominator_error(good) is None
    assert _fields.coverage_denominator_error({"RowsLabeled": 10}) is None
    assert LabelingSummary.model_validate(bad).coverage_denominator is None


# The counts of a job that writes its own Coverage: 267 accepted of 301 rows people did not
# label, 0.887043 rounded to 6 places.
JOB_COUNTS = {"RowsLabeled": 400, "RowsMissing": 0, "RowsAccepted": 267, "RowsHumanLabeled": 99}


def test_coverage_of_takes_the_jobs_own_figure_when_the_summary_has_it():
    cov = _fields.coverage_of
    assert cov(dict(JOB_COUNTS, Coverage=0.887043, CoverageDenominator=301)) == (0.887043, 301)
    # the job's figure as written, not recomputed, even where the two differ
    assert cov(dict(JOB_COUNTS, Coverage=0.5, CoverageDenominator=300)) == (0.5, 300)
    # an int Coverage is a number too; people labeled every row: null over 0
    assert cov(dict(JOB_COUNTS, Coverage=1, CoverageDenominator=301)) == (1, 301)
    assert cov(dict(JOB_COUNTS, Coverage=None, CoverageDenominator=0)) == (None, 0)
    # the job's "not computable" (no routing, or counts it found inconsistent)
    assert cov(dict(JOB_COUNTS, Coverage=None, CoverageDenominator=None)) == (None, None)
    # the job's pair needs no counts
    assert cov({"Coverage": 0.25, "CoverageDenominator": 20}) == (0.25, 20)


def test_coverage_of_computes_for_an_older_job_or_an_unusable_pair():
    computed = (267 / 301, 301)
    assert _fields.coverage_of(JOB_COUNTS) == computed
    for job in (
        {"Coverage": 0.887043},  # one key alone
        {"CoverageDenominator": 301},
        {"Coverage": "0.887043", "CoverageDenominator": 301},  # another type
        {"Coverage": True, "CoverageDenominator": 301},
        {"Coverage": 0.887043, "CoverageDenominator": True},
        {"Coverage": 0.887043, "CoverageDenominator": 301.0},
        {"Coverage": float("nan"), "CoverageDenominator": 301},
        {"Coverage": 0.887043, "CoverageDenominator": -1},
        {"Coverage": 0.887043, "CoverageDenominator": None},
        {"Coverage": None, "CoverageDenominator": 301},  # null over a non-zero denominator
    ):
        assert _fields.coverage_of(dict(JOB_COUNTS, **job)) == computed, job


def test_counts_that_disagree_give_no_coverage_even_next_to_the_jobs_figure():
    bad = {"RowsLabeled": 10, "RowsMissing": 0, "RowsAccepted": 0, "RowsHumanLabeled": 12}
    for job in (
        {},
        {"Coverage": 0.5, "CoverageDenominator": 4},
        {"Coverage": None, "CoverageDenominator": None},
    ):
        summary = dict(bad, **job)
        assert _fields.coverage_of(summary) == (None, None), job
        assert _fields.coverage_denominator_error(summary).startswith(
            "the job's summary counts more people's rows than corpus rows"
        )
    s = LabelingSummary.model_validate(dict(bad, Coverage=0.5, CoverageDenominator=4))
    assert (s.coverage, s.coverage_denominator) == (None, None)


def test_the_round_summary_shows_the_jobs_coverage(unfrozen, monkeypatch):
    summary = dict(
        JOB_COUNTS, Status="Certified", Coverage=0.887043, CoverageDenominator=301, Warnings=[]
    )
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert (s["coverage"], s["coverage_denominator"]) == (0.887043, 301)
    job_summary = outs.record.artifact["job_summary"]
    assert (job_summary["Coverage"], job_summary["CoverageDenominator"]) == (0.887043, 301)


def test_the_round_still_warns_when_the_counts_disagree_next_to_the_jobs_figure(
    unfrozen, monkeypatch
):
    summary = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "RowsMissing": 0,
        "RowsAccepted": 0,
        "RowsHumanLabeled": 12,
        "Coverage": 0.5,
        "CoverageDenominator": 4,
        "Warnings": [],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert (s["coverage"], s["coverage_denominator"]) == (None, None)
    assert any(
        w.startswith("WARNING: the job's summary counts more people's rows than corpus rows")
        for w in outs.warnings
    )


def test_the_round_warns_on_a_negative_coverage_denominator(unfrozen, monkeypatch):
    summary = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "RowsMissing": 0,
        "RowsAccepted": 0,
        "RowsHumanLabeled": 12,
        "Warnings": [],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert (s["coverage"], s["coverage_denominator"]) == (None, None)
    assert any(
        w.startswith("WARNING: the job's summary counts more people's rows than corpus rows")
        for w in outs.warnings
    )


def test_the_report_shows_no_coverage_for_a_negative_denominator():
    cal = dict(REPORT_SUMMARY, RowsLabeled=100, RowsHumanLabeled=149)
    out = render._calibration_block(render.Fmt("md"), cal)
    assert "people labeled every row" not in out
    assert "| Coverage (rows auto-accepted) | n/a (the summary's counts disagree) |" in out


def test_the_report_shows_the_jobs_coverage_and_keeps_the_counts_check():
    # REPORT_SUMMARY carries Coverage alone, so the report computes 200 / 251.
    line = "| Coverage (rows auto-accepted) | {} (200 of 251 rows people did not label) |"
    out = render._calibration_block(render.Fmt("md"), REPORT_SUMMARY)
    assert line.format("79.7%") in out
    # with the job's pair, the report shows the job's figure as written
    cal = dict(REPORT_SUMMARY, Coverage=0.9, CoverageDenominator=251)
    assert line.format("90.0%") in render._calibration_block(render.Fmt("md"), cal)
    # counts that disagree still say so next to the job's pair
    cal = dict(REPORT_SUMMARY, RowsLabeled=100, CoverageDenominator=251)
    out = render._calibration_block(render.Fmt("md"), cal)
    assert "| Coverage (rows auto-accepted) | n/a (the summary's counts disagree) |" in out


def test_labeling_summary_names_the_coverage_and_the_known_rows():
    s = LabelingSummary.model_validate(
        {
            "RowsLabeled": 120,
            "RowsMissing": 0,
            "RowsHumanLabeled": 100,
            "Coverage": 0.25,
            "CoverageDenominator": 20,
            "RowsKnownLabel": 50,
            "RowsAccepted": 5,
        }
    )
    assert (s.coverage, s.coverage_denominator, s.rows_known_label, s.rows_accepted) == (
        0.25,
        20,
        50,
        5,
    )


def test_labeling_summary_takes_the_jobs_coverage_or_computes_it():
    """An older job writes no Coverage; the model computes it as the round summary does."""
    old = {"RowsLabeled": 400, "RowsMissing": 0, "RowsAccepted": 267, "RowsHumanLabeled": 99}
    s = LabelingSummary.model_validate(old)
    assert s.coverage_denominator == 301
    assert s.coverage == pytest.approx(267 / 301)
    assert (s.coverage, s.coverage_denominator) == _fields.coverage_of(old)
    # a new job's rounded Coverage is taken as written, the figure the round summary shows
    new = dict(old, RowsKnownLabel=0, Coverage=0.887043, CoverageDenominator=301)
    s = LabelingSummary.model_validate(new)
    assert (s.coverage, s.coverage_denominator) == (0.887043, 301) == _fields.coverage_of(new)
    # Coverage alone (no CoverageDenominator) is not the job's pair: computed
    assert LabelingSummary.model_validate(dict(old, Coverage=0.5)).coverage == 267 / 301
    # people labeled every row: None over 0, as the round summary says
    every = {"RowsLabeled": 10, "RowsAccepted": 0, "RowsHumanLabeled": 10}
    s = LabelingSummary.model_validate(every)
    assert (s.coverage, s.coverage_denominator) == (None, 0)
    # without Routing the job writes no RowsAccepted: no coverage
    s = LabelingSummary.model_validate({"RowsLabeled": 10, "RowsAccepted": None})
    assert (s.coverage, s.coverage_denominator) == (None, None)
    # by field name too
    s = LabelingSummary(rows_labeled=10, rows_accepted=4, rows_human_labeled=2)
    assert (s.coverage, s.coverage_denominator) == (0.5, 8)


def test_the_round_summary_and_labeling_summary_agree_on_an_untagged_job(unfrozen, monkeypatch):
    summary = {
        "Status": "Certified",
        "RowsLabeled": 400,
        "RowsMissing": 0,
        "RowsAccepted": 267,
        "RowsHumanLabeled": 99,
        "Warnings": [],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(unfrozen.corpus_kw(), fake)
    s = R.round_summary(outs)
    model = LabelingSummary.model_validate(summary)
    assert (s["coverage"], s["coverage_denominator"]) == (
        model.coverage,
        model.coverage_denominator,
    )


# --- an older service, the ignored rows and the overlay ---------------------------------------


def _with_report(fake, report):
    """The fake job's held_out_report.json is ``report``."""
    real = fake.read

    def read(**kw):
        out = real(**kw)
        if "HeldOutReport" in out["files"]:
            with open(out["files"]["HeldOutReport"], "w", encoding="utf-8") as fh:
                json.dump(report, fh)
        return out

    fake.read = read
    return fake


def _old_service_round(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    old = {"Status": "Certified", "RowsLabeled": 10, "HeldOutRows": 18, "Warnings": ["w1"]}
    fake = _Fake(summary=old).install(monkeypatch)
    _, _, outs = _round(_known_kw(p), fake)
    return p, outs


def test_an_older_service_that_scored_the_known_rows_withdraws_the_certificate(
    tmp_path, monkeypatch
):
    """The summary has no RowsKnownLabel: the service read the tag as nothing and scored dev and val as gold."""
    p, outs = _old_service_round(tmp_path, monkeypatch)
    (w,) = [w for w in outs.warnings if OLD_SERVICE in w]
    assert w.startswith("WARNING: this run sent 12 dev and val row(s) as known labels")
    s = R.round_summary(outs)
    assert s["certificate_valid"] is False
    assert s["warnings"][0] == "w1"  # the job's own warnings stay first
    assert any(OLD_SERVICE in x for x in s["warnings"])
    # the deliverable record and the run-log entry say so too
    deliverable = json.loads(outs.texts[os.path.join(p.root, "labeled_dataset.json")])
    assert deliverable["certificate_valid"] is False
    assert any(OLD_SERVICE in x for x in deliverable["warnings"])
    art = outs.record.artifact
    assert art["certificate_valid"] is False
    assert any(OLD_SERVICE in x for x in art["warnings"])
    # the rows were labeled and billed, and the job's own Certified report is named as not valid
    assert "The job labeled and billed those rows like any corpus row." in w
    assert (
        "The job's own report (job_report.html, held_out_report.json) shows Certified; it is "
        "not valid." in w
    )
    # the local copy of the job's summary carries the flag and the warning
    local = json.loads(outs.texts[os.path.join(p.root, "labeled_dataset.summary.json")])
    assert local["certificate_valid"] is False
    assert local["Warnings"][0] == "w1" and w[len("WARNING: ") :] in local["Warnings"]
    assert local["Status"] == "Certified"  # the job's fields stay as the job wrote them


def test_the_old_service_warning_names_no_certified_report_when_the_job_did_not_certify(
    tmp_path, monkeypatch
):
    p = _Proj(tmp_path, freeze=True)
    old = {"Status": "NotCertified", "RowsLabeled": 10, "HeldOutRows": 18, "Warnings": []}
    fake = _Fake(summary=old).install(monkeypatch)
    _, _, outs = _round(_known_kw(p), fake)
    (w,) = [w for w in outs.warnings if OLD_SERVICE in w]
    assert "The job labeled and billed those rows like any corpus row." in w
    assert "shows Certified" not in w
    local = json.loads(outs.texts[os.path.join(p.root, "labeled_dataset.summary.json")])
    assert local["certificate_valid"] is False


def test_a_current_service_raises_no_old_service_warning(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    new = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "HeldOutRows": 6,
        "RowsKnownLabel": 0,
        "Coverage": None,
        "Warnings": [],
    }
    fake = _Fake(summary=new).install(monkeypatch)
    _, _, outs = _round(_known_kw(p), fake)
    assert not any(OLD_SERVICE in w for w in outs.warnings)
    s = R.round_summary(outs)
    assert "certificate_valid" not in s
    deliverable = json.loads(outs.texts[os.path.join(p.root, "labeled_dataset.json")])
    assert "certificate_valid" not in deliverable and "warnings" not in deliverable
    assert "certificate_valid" not in outs.record.artifact
    local = json.loads(outs.texts[os.path.join(p.root, "labeled_dataset.summary.json")])
    assert local == new


def test_no_known_rows_sent_means_no_old_service_warning(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake(summary={"Status": "Certified", "RowsLabeled": 10, "Warnings": []}).install(
        monkeypatch
    )
    _, _, outs = _round(p.corpus_kw(), fake)  # frozen, but known_labels not set
    assert not any("known labels" in w for w in outs.warnings)
    assert "certificate_valid" not in R.round_summary(outs)


def _failing(fake, reason):
    real = fake.submit

    def submit(document, **kw):
        job = real(document, **kw)
        return dict(job, failure_reason=reason)

    fake.submit = submit
    return fake


DEMO_LEAK = (
    "LabelingConfigError: 6 of the 6 demos are EvaluationData rows (same id, or the same text as "
    "an eval row): their gold would be in every prompt"
)


def test_a_demo_leak_failure_with_known_rows_names_an_older_service(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _failing(_Fake(job_status="Failed"), DEMO_LEAK).install(monkeypatch)
    plan = R.prepare_round(**_known_kw(p, demos=p.dev, demos_per_class=1))
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.submit_round(plan)
    msg = str(e.value)
    assert DEMO_LEAK in msg
    assert "a service without known-label support" in msg
    assert "rerun without known_labels" in msg
    assert fake.submits


def test_a_failure_with_known_rows_and_demos_hints_at_an_older_service(tmp_path, monkeypatch):
    """The failure reason may not carry the container's message: the hint is conditional then."""
    p = _Proj(tmp_path, freeze=True)
    _failing(_Fake(job_status="Failed"), "container exit 1").install(monkeypatch)
    plan = R.prepare_round(**_known_kw(p, demos=p.dev, demos_per_class=1))
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.submit_round(plan)
    msg = str(e.value)
    assert "If the job's log says the demos are EvaluationData rows" in msg
    assert "a service without known-label support" in msg


def test_a_demo_leak_failure_without_known_rows_has_no_hint(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    _failing(_Fake(job_status="Failed"), DEMO_LEAK).install(monkeypatch)
    plan = R.prepare_round(**p.corpus_kw(demos=p.dev, demos_per_class=1))
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.submit_round(plan)
    assert "known-label" not in str(e.value)


def test_the_round_summary_counts_the_known_rows_the_job_ignored(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    summary = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "HeldOutRows": 6,
        "RowsKnownLabel": 0,
        "Coverage": 0.8,
        "Warnings": [],
    }
    fake = _with_report(
        _Fake(summary=summary),
        {"macro_f1": 0.8, "eval_rows_known_label": 0, "eval_rows_known_label_ignored": 12},
    ).install(monkeypatch)
    _, _, outs = _round(_known_kw(p), fake)
    s = R.round_summary(outs)
    assert s["known_label_rows_ignored"] == 12
    (note,) = [w for w in outs.warnings if w.startswith("NOTE: the job ignored 12 of the 12")]
    assert "overlay" not in note  # an overlay by id would undo the job's text check


def test_the_overlay_keeps_the_model_output_a_row_already_has(tmp_path):
    """Step 7b's overlay patches the rows the job already shipped with the people's labels: it writes
    the same label and keeps a ``_model_output`` the row has (it moves the model's answer only once).
    A known row has none (the job never labels it), and it gets none
    (test_known_rows_not_labeled.py).
    """
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.seed import labels as S

    shipped = {
        "id": "d0",
        "text": "dev row 0",
        "label": "b",
        "reasoning": "",
        "_model_output": {"label": "a", "reasoning": "why", "confidence": 1.0, "ballots": []},
        "_labeled_by": "people",
        "provenance": "human_verified",
        "source": "human",
        "accepted": False,
        "routed": False,
    }
    model_row = {
        "id": "c1",
        "text": "corpus row 1",
        "label": "a",
        "reasoning": "why",
        "confidence": 0.9,
    }
    overlay = [{"id": "d0", "label": "b", "provenance": "human_verified", "_labeled_by": "people"}]
    lab, ov, out = tmp_path / "labeled.jsonl", tmp_path / "overlay.jsonl", tmp_path / "out"
    out.mkdir()
    lab.write_text("".join(json.dumps(r) + "\n" for r in (shipped, model_row)), encoding="utf-8")
    ov.write_text("".join(json.dumps(r) + "\n" for r in overlay), encoding="utf-8")
    scope = {}
    exec(compile(S.overlay_code("label", "id"), "transformer.py", "exec"), scope)
    stats = scope["transform_dataset"]({"input_0": str(lab), "input_1": str(ov)}, str(out))
    rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines()]
    assert stats["errors"] == 0 and stats["transformed_records"] == 2
    assert rows[0] == shipped  # the same row: same label, same _model_output, same marks
    assert rows[1] == model_row


# --- the run report ---------------------------------------------------------------------------

REPORT_SUMMARY = {
    "Status": "Certified",
    "StatusReason": "spot_check_pending",
    "Type": "labeling.classification",
    "Target": 0.9,
    "AcceptedLowerBound95": 0.92,
    "RowsLabeled": 400,
    "RowsMissing": 0,
    "RowsAccepted": 200,
    "RowsRouted": 51,
    "RowsHumanLabeled": 149,
    "RowsKnownLabel": 50,
    "Coverage": 0.796813,
    "SpotCheckRows": 59,
    "SpotCheckWithdrawAt": 7,
    "HeldOutRows": 99,
}


def _report_proj(tmp_path, summary, deliverable=None, fold=None):
    root = str(tmp_path)
    dl = deliverable or {
        "dataset_arn": "arn:aws:sagemaker:us-west-2:1:hub-content/h/DataSet/ds/1.0.0",
        "job_arn": "arn:aws:sagemaker:us-west-2:1:job/autolabel-corpus-2",
    }
    with open(os.path.join(root, "labeled_dataset.json"), "w", encoding="utf-8") as fh:
        json.dump(dl, fh)
    with open(os.path.join(root, "labeling_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    if fold is not None:
        with open(os.path.join(root, "review_seed.fold.json"), "w", encoding="utf-8") as fh:
            json.dump(fold, fh)
    return root


def _md(root):
    return render.build_markdown(root, "t", 0.85, None, None, None, "label")


def test_the_report_has_a_labeled_by_people_tile(tmp_path):
    md = _md(_report_proj(tmp_path, REPORT_SUMMARY))
    assert "| Labeled by people | 149 | 50 known labels (dev and val), 99 test |" in md
    older = {k: v for k, v in REPORT_SUMMARY.items() if k not in ("RowsKnownLabel", "Coverage")}
    md = _md(_report_proj(tmp_path, older))
    assert "| Labeled by people | 149 |  |" in md


def test_the_report_shows_the_coverage_over_the_rows_people_did_not_label():
    out = render._calibration_block(render.Fmt("md"), REPORT_SUMMARY)
    assert "| Coverage (rows auto-accepted) | 79.7% (200 of 251 rows people did not label) |" in out
    assert "79.7% coverage" in out
    older = {k: v for k, v in REPORT_SUMMARY.items() if k not in ("RowsKnownLabel", "Coverage")}
    # the same formula on an older job's summary: old and new reports agree on the figure
    older_out = render._calibration_block(render.Fmt("md"), older)
    assert "79.7% (200 of 251 corpus rows that are not test rows)" in older_out


def test_an_older_jobs_coverage_does_not_say_rows_people_did_not_label():
    """Without RowsKnownLabel the denominator holds the dev and val rows people labeled too."""
    older = {
        "Status": "Certified",
        "RowsLabeled": 400,
        "RowsMissing": 0,
        "RowsAccepted": 300,
        "RowsHumanLabeled": 99,
        "RowsRouted": 1,
    }
    out = render._calibration_block(render.Fmt("md"), older)
    assert "people did not label" not in out
    assert (
        "| Coverage (rows auto-accepted) | 99.7% (300 of 301 corpus rows that are not test rows) |"
        in out
    )


def test_the_report_coverage_is_n_a_when_people_labeled_every_row():
    cal = dict(REPORT_SUMMARY, RowsLabeled=149, RowsAccepted=0, RowsRouted=0, Coverage=None)
    out = render._calibration_block(render.Fmt("md"), cal)
    assert "| Coverage (rows auto-accepted) | n/a (people labeled every row) |" in out
    assert "| 0.0%" not in out and " 0.0% " not in out  # not the old 0 of 149
    # the Certified sentence names no coverage when there is none
    assert "Certified by the job" in out
    assert "n/a coverage" not in out and "clears the 90.0% target. Measured" in out


def test_the_report_names_the_missing_rows_beside_the_coverage():
    cal = dict(REPORT_SUMMARY, RowsLabeled=390, RowsMissing=10, Status="Partial", StatusReason=None)
    out = render._calibration_block(render.Fmt("md"), cal)
    assert (
        "| Coverage (rows auto-accepted) | 79.7% so far (200 of 251 rows people did not label; "
        "separately, 10 corpus rows have no labeled output, RowsMissing, people's rows included) |"
    ) in out
    assert "of them have no labeled output" not in out


def test_the_missing_rows_are_not_said_to_be_inside_the_coverage_when_they_are_people_rows():
    """The 10 missing rows are known rows, so none of the 70 is missing."""
    cal = {
        "Status": "Partial",
        "RowsLabeled": 190,
        "RowsMissing": 10,
        "RowsHumanLabeled": 130,
        "RowsKnownLabel": 50,
        "RowsAccepted": 70,
        "RowsRouted": 0,
    }
    out = render._calibration_block(render.Fmt("md"), cal)
    assert "100.0% so far (70 of 70 rows people did not label; separately, 10 corpus rows" in out
    assert "10 of them" not in out


def test_the_report_does_not_present_coverage_as_certified_after_a_withdrawal():
    fold = {
        "certificate_withdrawn": True,
        "spot_check_failed": True,
        "spot_check": {"rows": 59, "errors": 7, "confirmed": 52, "agreement_rate": 52 / 59},
    }
    cal = dict(REPORT_SUMMARY, **{render.FOLD_KEY: fold})
    out = render._calibration_block(render.Fmt("md"), cal)
    assert "Certificate withdrawn" in out
    assert (
        "79.7% (200 of 251 rows people did not label; not certified: the certificate was withdrawn)"
        in out
    )
    assert "coverage. Measured" not in out


def test_the_report_withholds_the_certificate_an_older_service_scored(tmp_path):
    warning = f"this run sent 50 dev and val row(s) as known labels and ...: {OLD_SERVICE}."
    root = _report_proj(
        tmp_path,
        {k: v for k, v in REPORT_SUMMARY.items() if k not in ("RowsKnownLabel", "Coverage")},
        deliverable={
            "dataset_arn": "arn:aws:sagemaker:us-west-2:1:hub-content/h/DataSet/ds/1.0.0",
            "job_arn": "arn:aws:sagemaker:us-west-2:1:job/autolabel-corpus-2",
            "certificate_valid": False,
            "warnings": [warning],
        },
    )
    md = _md(root)
    assert "Certified by the job" not in md
    assert "Certificate not valid" in md and OLD_SERVICE in md
    assert "not certified: the certificate is not valid" in md
    # the older service scored the known rows as gold: its people's rows include them
    assert "(200 of 251 rows people did not label; not certified" in md


# --- the fold verdict's fingerprint -----------------------------------------------------------

FOLD = {
    "spot_check": {"rows": 59, "errors": 0, "confirmed": 59, "agreement_rate": 1.0},
    "spot_check_failed": False,
}


def test_an_earlier_runs_fold_verdict_is_never_shown_beside_a_later_run(tmp_path):
    """A re-run can write a byte-identical summary: only the job id tells the two folds apart."""
    run1 = "arn:aws:sagemaker:us-west-2:1:job/autolabel-corpus-1"
    run2 = "arn:aws:sagemaker:us-west-2:1:job/autolabel-corpus-2"
    fold = dict(FOLD, job_summary_sha256=_fields.job_summary_sha256(REPORT_SUMMARY, job_id=run1))
    root = _report_proj(
        tmp_path, REPORT_SUMMARY, deliverable={"dataset_arn": "arn:x", "job_arn": run2}, fold=fold
    )
    md = _md(root)
    assert "The spot-check passed" not in md and "Spot-check agreement" not in md
    # the same fold beside the job it folded is shown
    root = _report_proj(
        tmp_path, REPORT_SUMMARY, deliverable={"dataset_arn": "arn:x", "job_arn": run1}, fold=fold
    )
    assert "The spot-check passed" in _md(root)


def test_a_fold_fingerprint_without_the_job_id_is_not_shown_beside_a_job(tmp_path):
    """A fold that names no job (the summary-only digest) could be an earlier run's."""
    fold = dict(FOLD, job_summary_sha256=_fields.job_summary_sha256(REPORT_SUMMARY))
    root = _report_proj(tmp_path, REPORT_SUMMARY, fold=fold)
    assert "The spot-check passed" not in _md(root)


def test_the_fold_job_id_is_the_job_arn_else_the_job_name():
    assert _fields.fold_job_id({"job_arn": "arn:j", "job_name": "n"}) == "arn:j"
    assert _fields.fold_job_id({"job_name": "n"}) == "n"
    assert _fields.fold_job_id({}) is None and _fields.fold_job_id(None) is None
    s = {"a": 1}
    assert _fields.job_summary_sha256(s, job_id=None) == _fields.job_summary_sha256(s)
    assert _fields.job_summary_sha256(s, job_id="arn:j") != _fields.job_summary_sha256(s)


# --- a legacy fold's withdrawal is still shown ------------------------------------------------

WITHDRAWN = {
    "certificate_withdrawn": True,
    "spot_check_failed": True,
    "spot_check": {"rows": 59, "errors": 7, "confirmed": 52, "agreement_rate": 52 / 59},
}


def test_a_legacy_withdrawn_fold_beside_its_own_job_still_withdraws(tmp_path):
    """A fold the current skill wrote digests the summary alone; its withdrawal is never hidden."""
    fold = dict(WITHDRAWN, job_summary_sha256=_fields.job_summary_sha256(REPORT_SUMMARY))
    md = _md(_report_proj(tmp_path, REPORT_SUMMARY, fold=fold))  # the deliverable has a job_arn
    assert "Certificate withdrawn" in md
    assert "Certified by the job" not in md
    assert "not certified: the certificate was withdrawn" in md
    assert "names no job" in md


def test_a_legacy_failed_bar_fold_is_still_shown(tmp_path):
    summary = dict(REPORT_SUMMARY, Status="NotCertified", StatusReason="no_target", Target=None)
    fold = {
        "spot_check_failed": True,
        "spot_check": {"rows": 59, "errors": 9, "confirmed": 50, "agreement_rate": 50 / 59},
        "job_summary_sha256": _fields.job_summary_sha256(summary),
    }
    md = _md(_report_proj(tmp_path, summary, fold=fold))
    assert "Spot-check failed the bar" in md
    assert "names no job" in md


def test_a_legacy_passing_fold_is_still_hidden(tmp_path):
    fold = dict(FOLD, job_summary_sha256=_fields.job_summary_sha256(REPORT_SUMMARY))
    md = _md(_report_proj(tmp_path, REPORT_SUMMARY, fold=fold))
    assert "The spot-check passed" not in md and "Spot-check agreement" not in md
    assert "names no job" not in md


def test_a_withdrawal_folded_against_another_summary_is_not_shown(tmp_path):
    """The fold of an earlier job with another summary: the rerun after a withdrawal is not withdrawn."""
    earlier = dict(REPORT_SUMMARY, RowsAccepted=180)
    fold = dict(WITHDRAWN, job_summary_sha256=_fields.job_summary_sha256(earlier))
    md = _md(_report_proj(tmp_path, REPORT_SUMMARY, fold=fold))
    assert "Certificate withdrawn" not in md
    job1 = "arn:aws:sagemaker:us-west-2:1:job/autolabel-corpus-1"
    fold = dict(WITHDRAWN, job_summary_sha256=_fields.job_summary_sha256(REPORT_SUMMARY, job1))
    md = _md(_report_proj(tmp_path, REPORT_SUMMARY, fold=fold))  # run 2 beside run 1's fold
    assert "Certificate withdrawn" not in md


def test_a_withdrawn_fold_that_names_this_job_says_nothing_about_a_legacy_fold(tmp_path):
    job = "arn:aws:sagemaker:us-west-2:1:job/autolabel-corpus-2"
    fold = dict(WITHDRAWN, job_summary_sha256=_fields.job_summary_sha256(REPORT_SUMMARY, job))
    md = _md(_report_proj(tmp_path, REPORT_SUMMARY, fold=fold))
    assert "Certificate withdrawn" in md and "names no job" not in md


# --- recovery says a new run id ----------------------------------------------------------------


def test_a_failed_known_labels_run_says_to_rerun_under_a_new_run_id(tmp_path, monkeypatch):
    """The same run id re-attaches to the failed job and fails again."""
    p = _Proj(tmp_path, freeze=True)
    _failing(_Fake(job_status="Failed"), DEMO_LEAK).install(monkeypatch)
    plan = R.prepare_round(**_known_kw(p, demos=p.dev, demos_per_class=1))
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.submit_round(plan)
    msg = str(e.value)
    assert "same --run-id" not in msg
    assert "Re-run under a new --run-id" in msg
    assert "a service without known-label support" in msg


def test_a_known_labels_failure_without_the_hint_says_a_new_run_id_too(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    _failing(_Fake(job_status="Failed"), "container exit 1").install(monkeypatch)
    plan = R.prepare_round(**_known_kw(p))  # no demos: no old-service hint
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.submit_round(plan)
    msg = str(e.value)
    assert "known-label support" not in msg
    assert "same --run-id" not in msg and "Re-run under a new --run-id" in msg


def test_a_failure_without_known_rows_keeps_its_rerun_text(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    _failing(_Fake(job_status="Failed"), "container exit 1").install(monkeypatch)
    plan = R.prepare_round(**p.corpus_kw())
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.submit_round(plan)
    assert "Re-run with the same --run-id and --stage after fixing the input." in str(e.value)


def test_the_old_service_warning_says_to_rerun_under_a_new_run_id(tmp_path, monkeypatch):
    p, outs = _old_service_round(tmp_path, monkeypatch)
    (w,) = [w for w in outs.warnings if OLD_SERVICE in w]
    assert "same --run-id" not in w
    assert w.endswith(
        "Rerun under a new --run-id: this one re-attaches to this job and reads the same summary."
    )
    deliverable = json.loads(outs.texts[os.path.join(p.root, "labeled_dataset.json")])
    assert deliverable["warnings"] == [w[len("WARNING: ") :]]


# --- model-labeled dev and val rows are not sent as known labels --------------------------------


def _frozen_with_dev_fields(tmp_path, fields, val_fields=None):
    """A project whose dev (and val) rows carry ``fields`` (by position), frozen after the edit."""
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.seed import split

    tmp_path.mkdir()
    p = _Proj(tmp_path, freeze=False)
    for path, edits in ((p.dev, fields), (p.val, val_fields or {})):
        rows = [json.loads(x) for x in open(path, encoding="utf-8")]
        for i, extra in edits.items():
            rows[i].update(extra)
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    res = split.freeze(p.splits, ["text"])
    with open(res.state_path, "w", encoding="utf-8") as fh:
        json.dump(res.state, fh)
    return p


def test_model_labeled_dev_rows_are_left_out_of_the_known_rows(tmp_path, monkeypatch):
    """A documented seed case: the service would refuse them as known labels, so they are not sent."""
    p = _frozen_with_dev_fields(
        tmp_path / "p",
        {
            0: {"provenance": "auto_approved"},
            1: {"_bootstrap": "self"},
            2: {"provenance": "human_verified"},
            3: {"_bootstrap": "hil"},
            4: {"source": "Reuters"},  # a customer column: says nothing about who labeled it
            5: {"provenance": "spot_checked", "_provenance": "auto_approved"},  # tags disagree
        },
    )
    _Fake().install(monkeypatch)
    plan = R.prepare_round(**_known_kw(p))
    known = {g["id"] for g in plan.gold_rows if g.get(KNOWN)}
    assert known == {"d2", "d3", "d4", "d6", "d7"} | {f"v{i}" for i in range(4)}
    (note,) = [w for w in plan.warnings if "left out of the known labels" in w]
    assert note.startswith("NOTE: 3 dev and val row(s) are left out of the known labels")
    assert any(
        w.startswith("NOTE: 9 dev and val row(s) go to the job as known labels")
        for w in plan.warnings
    )


def test_no_note_when_every_dev_and_val_row_is_a_persons(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    plan = R.prepare_round(**_known_kw(p))
    assert not any("left out of the known labels" in w for w in plan.warnings)


def test_a_split_with_only_model_labeled_dev_and_val_rows_is_refused(tmp_path, monkeypatch):
    p = _frozen_with_dev_fields(
        tmp_path / "p",
        {i: {"provenance": "auto_approved"} for i in range(8)},
        {i: {"_bootstrap": "self"} for i in range(4)},
    )
    with pytest.raises(R.DataPreparerOperatorError) as e:
        R.prepare_round(**_known_kw(p))
    msg = str(e.value)
    assert "no dev or val rows with a person's label" in msg
    assert "12 left out" in msg and "Nothing was uploaded" in msg


def test_the_public_fold_fingerprint_is_the_one_the_report_checks(tmp_path):
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators import fold_fingerprint

    deliverable = {"dataset_arn": "arn:x", "job_arn": "arn:aws:sagemaker:us-west-2:1:job/j-1"}
    fold = dict(FOLD, job_summary_sha256=fold_fingerprint(REPORT_SUMMARY, deliverable))
    root = _report_proj(tmp_path, REPORT_SUMMARY, deliverable=deliverable, fold=fold)
    assert "The spot-check passed" in _md(root)


def test_an_attached_fold_carries_certificate_valid_false_from_the_deliverable(tmp_path):
    deliverable = {
        "dataset_arn": "arn:x",
        "job_arn": "arn:aws:sagemaker:us-west-2:1:job/j-1",
        "certificate_valid": False,
    }
    fold = dict(
        FOLD, job_summary_sha256=_fields.job_summary_sha256(REPORT_SUMMARY, deliverable["job_arn"])
    )
    root = _report_proj(tmp_path, REPORT_SUMMARY, deliverable=deliverable, fold=fold)
    shown = render._attach_fold_report(dict(REPORT_SUMMARY), root)[render.FOLD_KEY]
    assert shown["certificate_valid"] is False
    # without the flag on the deliverable the fold is attached as written
    deliverable.pop("certificate_valid")
    root = _report_proj(tmp_path, REPORT_SUMMARY, deliverable=deliverable, fold=fold)
    assert render._attach_fold_report(dict(REPORT_SUMMARY), root)[render.FOLD_KEY] == fold
