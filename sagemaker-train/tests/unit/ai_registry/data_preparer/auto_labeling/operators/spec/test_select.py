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
"""Unit tests for operators.auto_labeling.spec_select: the gold gate."""

from __future__ import absolute_import

import importlib
from types import SimpleNamespace

import pytest

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

# the module (the subpackage attribute 'select' is the operator function)
ss = importlib.import_module(
    "sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec.select"
)


def _doc(initial_val, *iter_vals, breakdowns=None):
    d = {
        "initial": {"spec": "work/labeling_spec_iter_0.md", "val": initial_val},
        "iters": [
            {"spec": f"work/labeling_spec_iter_{i + 1}.md", "val": v}
            for i, v in enumerate(iter_vals)
        ],
    }
    if breakdowns:
        d["initial"]["breakdown"] = breakdowns[0]
        for it, bd in zip(d["iters"], breakdowns[1:]):
            it["breakdown"] = bd
    return d


class TestGoldGate:
    def test_ships_best_iteration_not_last(self):
        d = ss.select(_doc(0.885, 0.921, 0.880), min_gain=0.005)
        assert d.ship == "refined" and d.spec.endswith("iter_1.md") and d.gain == 0.036
        assert d.shipped_spec_file == "labeling_spec_iter_1.md" and d.selection_mode == "gold-gate"
        assert d.to_json()["initial_val"] == 0.885

    def test_do_no_harm_floor_is_inclusive(self):
        assert ss.select(_doc(0.90, 0.92), min_gain=0.02).ship == "refined"
        d = ss.select(_doc(0.90, 0.915), min_gain=0.02)
        assert d.ship == "initial" and d.best_refined_val == 0.915 and "do no harm" in d.reason

    def test_regression_and_no_iterations(self):
        assert ss.select(_doc(0.90, 0.80)).ship == "initial"
        d = ss.select(_doc(0.90))
        assert d.ship == "initial" and d.reason == "no refinement iterations ran"
        assert d.to_json() == {
            "ship": "initial",
            "spec": "work/labeling_spec_iter_0.md",
            "val": 0.9,
            "min_gain": 0.02,
            "reason": "no refinement iterations ran",
            "selection_mode": "gold-gate",
            "shipped_spec_file": "labeling_spec_iter_0.md",
        }

    def test_null_val_is_refused_not_skipped(self):
        with pytest.raises(DataPreparerOperatorError, match="must be a number, got NoneType"):
            ss.select(_doc(0.90, None, 0.95))

    def test_null_spec_keeps_keys(self):
        js = ss.select({"initial": {"spec": None, "val": 0.5}, "iters": []}).to_json()
        assert js["spec"] is None and js["shipped_spec_file"] is None
        assert list(js) == ["ship", "spec", "val", "min_gain", "reason"] + [
            "shipped_spec_file",
            "selection_mode",
        ]

    @pytest.mark.parametrize(
        "doc, gain, tol, keys",
        [
            (
                _doc(0.885, 0.921),
                0.0,
                0.5,
                "ship spec val initial_val gain min_gain reason per_type_tol "
                "shipped_spec_file selection_mode",
            ),
            (
                _doc(0.90, 0.915),
                0.02,
                None,
                "ship spec val best_refined_val gain min_gain reason shipped_spec_file "
                "selection_mode",
            ),
            (
                _doc(0.80, 0.90, breakdowns=[{"A": 0.9}, {"A": 0.1}]),
                0.0,
                0.1,
                "ship spec val min_gain per_type_tol reason per_type_rejected "
                "shipped_spec_file selection_mode",
            ),
        ],
    )
    def test_decision_keys_in_the_command_lines_order(self, doc, gain, tol, keys):
        # decision.json's bytes: the command line's key order (no refined pick puts the
        # tolerance before the reason)
        assert list(ss.select(doc, min_gain=gain, per_type_tol=tol).to_json()) == keys.split()


class TestPerTypeFloor:
    def test_rejects_minority_regression_despite_aggregate_gain(self):
        bds = [{"PER": 0.9, "ORG": 0.6}, {"PER": 0.98, "ORG": 0.4}]
        d = ss.select(_doc(0.80, 0.90, breakdowns=bds), min_gain=0.0, per_type_tol=0.1)
        assert d.ship == "initial" and d.per_type_tol == 0.1
        assert d.per_type_rejected == [
            {
                "spec": "work/labeling_spec_iter_1.md",
                "val": 0.9,
                "regressed_types": [
                    {"type": "ORG", "initial": 0.6, "candidate": 0.4, "delta": -0.2}
                ],
            }
        ]
        assert "regressed a passing type" in d.reason

    def test_allows_clean_gain_and_noop_without_breakdowns(self):
        bds = [{"PER": 0.9, "ORG": 0.6}, {"PER": 0.95, "ORG": 0.62}]
        assert (
            ss.select(_doc(0.80, 0.90, breakdowns=bds), min_gain=0.0, per_type_tol=0.1).ship
            == "refined"
        )
        assert ss.select(_doc(0.80, 0.90), min_gain=0.0, per_type_tol=0.1).ship == "refined"
        assert ss.regressed_types(
            {"breakdown": {"A": 0.0, "B": 0.5}}, {"breakdown": {"B": 0.1}}, 0.1
        ) == [{"type": "B", "initial": 0.5, "candidate": 0.1, "delta": -0.4}]


class TestValidation:
    def test_iterations_alias_warns(self):
        d = ss.select(
            {"initial": {"spec": "a", "val": 0.5}, "iterations": [{"spec": "b", "val": 0.9}]}
        )
        assert d.ship == "refined" and d.warnings == [ss.ITERS_ALIAS_WARNING]

    @pytest.mark.parametrize(
        "data, text",
        [
            ([], "must be a JSON object"),
            ({"initial": {"spec": "a", "val": 0.5}}, "missing required key"),
            (
                {"initial": {"spec": "a", "val": 0.5}, "iter": []},
                "Got keys: \\['initial', 'iter'\\]",
            ),
            ({"initial": "x", "iters": []}, "scores\\['initial'\\] must carry"),
            ({"initial": {"spec": "a", "val": True}, "iters": []}, "must be a number, got bool"),
            ({"initial": {"spec": "a", "val": 0.5}, "iters": "x"}, "must be a list"),
            (
                {"initial": {"spec": "a", "val": 0.5}, "iters": [{"spec": "b"}]},
                "iters'\\]\\[0\\] must be a dict",
            ),
            (
                {"initial": {"spec": "a", "val": 0.5, "breakdown": {"A": "x"}}, "iters": []},
                "breakdown'\\]\\['A'\\] must be a number",
            ),
        ],
    )
    def test_refusals(self, data, text):
        with pytest.raises(DataPreparerOperatorError, match=text):
            ss.select(data)

    def test_iter_spec_name(self):
        assert ss.iter_spec_name(0) == "labeling_spec_iter_0.md"
        assert ss.iter_spec_name(2, "sentiment") == "sentiment_labeling_spec_iter_2.md"


class TestNumbersAsPassed:
    def test_int_scores_stay_ints(self):
        """A val of ``1`` is written as ``1``, not ``1.0``, like the candidates file."""
        d = ss.select(_doc(0, 1), min_gain=0.0)
        doc = d.to_json()
        assert doc["val"] == 1 and isinstance(doc["val"], int)
        assert doc["initial_val"] == 0 and isinstance(doc["initial_val"], int)
        assert doc["gain"] == 1 and isinstance(doc["gain"], int)
        assert isinstance(ss.select(_doc(0.5, 0.9)).to_json()["val"], float)


class TestSmallValFloor:
    """[small dev] select ships initial when val is too small to rank specs."""

    def test_refined_wins_when_no_val_counts_given(self):
        # Default (val_counts=None) keeps the prior behavior: a clear gain ships.
        assert ss.select(_doc(0.60, 0.90), min_gain=0.02).ship == "refined"

    def test_tiny_val_ships_initial_with_the_floor_reason(self):
        # 3 classes, 1 val row each: below the 5-per-class floor.
        d = ss.select(_doc(0.33, 0.66), min_gain=0.02, val_counts={"a": 1, "b": 1, "c": 1})
        assert d.ship == "initial" and d.spec.endswith("iter_0.md")
        assert "too small to rank specs" in d.reason and "< 5 per class" in d.reason

    def test_large_val_is_unaffected_by_val_counts(self):
        d = ss.select(_doc(0.60, 0.90), min_gain=0.02, val_counts={"a": 50, "b": 50})
        assert d.ship == "refined"

    def test_floor_not_applied_when_no_iterations(self):
        d = ss.select(_doc(0.33), val_counts={"a": 1, "b": 1, "c": 1})
        assert d.ship == "initial" and d.reason == "no refinement iterations ran"

    def test_empty_val_counts_means_unknown(self):
        # {} (for example, counts read from a missing val file) is "no counts known", the
        # same as None; it is not read as 0 rows, so a clear gain still ships.
        d = ss.select(_doc(0.50, 0.90), min_gain=0.02, val_counts={})
        assert d.ship == "refined" and d.to_json() == ss.select(_doc(0.50, 0.90)).to_json()

    def test_floor_with_one_class(self):
        assert ss.select(_doc(0.5, 0.9), val_counts={"a": 4}).ship == "initial"
        assert ss.select(_doc(0.5, 0.9), val_counts={"a": 5}).ship == "refined"

    def test_floor_matches_route_refinement(self):
        # select and route_refinement each define the val floor; they must agree.
        run_round = importlib.import_module(
            "sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.round"
        )
        assert ss.VAL_ROWS_PER_CLASS_FLOOR == run_round.VAL_ROWS_PER_CLASS_FLOOR

    def test_val_counts_zero_rows_one_class(self):
        d = ss.select(_doc(0.70, 0.90), val_counts={"a": 0})
        assert d.ship == "initial" and "val too small" in d.reason


class TestPerClassValFloor:
    """[small val] select checks only the average val floor; a thin class does not block ranking.

    route_refinement checks the per-class val floor on the classes it refines, before any
    refinement runs, so select ranks whenever the average floor passes.
    """

    def test_a_one_row_class_still_ranks(self):
        # 41 rows for 3 classes averages 13.7; class a has 1 row.
        d = ss.select(_doc(0.50, 0.90), val_counts={"a": 1, "b": 20, "c": 20})
        assert d.ship == "refined" and d.spec.endswith("iter_1.md")

    def test_the_average_floor_still_ships_initial(self):
        assert ss.select(_doc(0.50, 0.90), val_counts={"a": 5, "b": 5}).ship == "refined"
        d = ss.select(_doc(0.50, 0.90), val_counts={"a": 4, "b": 5})
        assert d.ship == "initial" and d.reason == (
            "val too small to rank specs: 9 rows for 2 class(es) (< 5 per class); shipping "
            "initial (do no harm)"
        )

    def test_ordinal_int_scores(self):
        assert ss.select(_doc(0.5, 0.9), val_counts={1: 20, 2: 3, 3: 20, 4: 20}).ship == "refined"

    def test_the_average_reason(self):
        d = ss.select(_doc(0.33, 0.66), val_counts={"a": 1, "b": 1, "c": 1})
        assert "3 rows for 3 class(es) (< 5 per class)" in d.reason

    def test_val_counts_that_pass_the_average_are_byte_identical_to_none(self):
        # The same decision document with no counts, None, {} or counts that pass the
        # average floor, including counts with a thin class.
        for doc in (_doc(0.5, 0.9), _doc(0.7, 0.71), _doc(0.33), _doc(0.6, 0.5, 0.65)):
            before = ss.select(doc).to_json()
            for counts in (None, {}, {"a": 5, "b": 5}, {"a": 1, "b": 20, "c": 20}):
                assert ss.select(doc, val_counts=counts).to_json() == before


def _pair_doc(init_val=0.70, it_val=0.75, init_dev=None, it_dev=None, breakdown=False):
    init = {"spec": "s0.md", "val": init_val}
    it = {"spec": "s1.md", "val": it_val}
    if init_dev is not None:
        init["dev"] = init_dev
    if it_dev is not None:
        it["dev"] = it_dev
    if breakdown:
        init["breakdown"] = {"a": 0.9, "b": 0.5}
        it["breakdown"] = {"a": 0.6, "b": 0.9}
    return {"initial": init, "iters": [it]}


_BEAT = "best refined spec beat initial by {} (>= min_gain 0.02) with no per-type regression "
_BEAT += "beyond tolerance"


class TestDefaultsMatchThePriorDecision:
    """The new select() parameters default to the decisions the code made before them.

    Expected values were recorded from select() on the tip before this change.
    """

    @pytest.mark.parametrize(
        "doc,kw,ship,reason,n_warnings",
        [
            (_pair_doc(), {}, "refined", _BEAT.format("0.0500"), 0),
            (
                _pair_doc(0.7, 0.71),
                {},
                "initial",
                "val do-no-harm floor: best refined gain 0.0100 < min_gain 0.02; shipping "
                "initial (do no harm)",
                0,
            ),
            (_pair_doc(0.7, 0.9, 0.5, 0.4), {}, "refined", _BEAT.format("0.2000"), 0),
            (
                _pair_doc(breakdown=True),
                {"per_type_tol": 0.05},
                "initial",
                "every refined spec that beat initial regressed a passing type beyond "
                "--per-type-tol; shipping initial",
                0,
            ),
            (
                {"initial": {"spec": "s0.md", "val": 1}, "iters": []},
                {},
                "initial",
                "no refinement iterations ran",
                0,
            ),
            (
                {
                    "initial": {"spec": "s0.md", "val": 0.5},
                    "iterations": [{"spec": "s1.md", "val": 0.9}],
                },
                {},
                "refined",
                _BEAT.format("0.4000"),
                1,
            ),
        ],
    )
    def test_defaults(self, doc, kw, ship, reason, n_warnings):
        d = ss.select(doc, **kw)
        assert (d.ship, d.reason, d.selection_mode) == (ship, reason, "gold-gate")
        assert len(d.warnings) == n_warnings


def _doc_dev(initial_val, initial_dev, iter_val, iter_dev):
    return {
        "initial": {"spec": "work/labeling_spec_iter_0.md", "val": initial_val, "dev": initial_dev},
        "iters": [{"spec": "work/labeling_spec_iter_1.md", "val": iter_val, "dev": iter_dev}],
    }


class TestDevGuard:
    """require_dev_gain is off by default and, on, confirms a val win on dev."""

    def test_off_by_default_ships_the_val_winner(self):
        # Val gain, but dev did NOT improve: default (guard off) still ships refined.
        d = ss.select(_doc_dev(0.60, 0.80, 0.90, 0.80), min_gain=0.02)
        assert d.ship == "refined" and d.selection_mode == "gold-gate"

    def test_guard_ships_initial_when_dev_does_not_confirm(self):
        d = ss.select(_doc_dev(0.60, 0.80, 0.90, 0.80), min_gain=0.02, require_dev_gain=True)
        assert d.ship == "initial" and d.selection_mode == "gold-gate+dev-guard"
        assert "dev did not confirm" in d.reason and d.best_refined_val == 0.90

    def test_guard_ships_refined_when_dev_confirms(self):
        d = ss.select(_doc_dev(0.60, 0.60, 0.90, 0.90), min_gain=0.02, require_dev_gain=True)
        assert d.ship == "refined" and d.selection_mode == "gold-gate+dev-guard"

    def test_guard_warns_and_keeps_val_decision_when_dev_missing(self):
        d = ss.select(_doc(0.60, 0.90), min_gain=0.02, require_dev_gain=True)
        assert d.ship == "refined" and any("dev gain unchecked" in w for w in d.warnings)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True])
    def test_non_finite_dev_does_not_pass_the_guard(self, bad):
        d = ss.select(_pair_doc(0.70, 0.75, 0.70, bad), require_dev_gain=True)
        assert d.ship == "refined" and d.selection_mode == "gold-gate"
        assert any("dev gain unchecked" in w for w in d.warnings)

    def test_guard_keeps_the_per_type_rejected_record(self):
        doc = {
            "initial": {
                "spec": "s0.md",
                "val": 0.70,
                "dev": 0.7,
                "breakdown": {"a": 0.9, "b": 0.5},
            },
            "iters": [
                {"spec": "s1.md", "val": 0.80, "dev": 0.6, "breakdown": {"a": 0.5, "b": 0.9}},
                {"spec": "s2.md", "val": 0.75, "dev": 0.6, "breakdown": {"a": 0.9, "b": 0.6}},
            ],
        }
        d = ss.select(doc, per_type_tol=0.05, require_dev_gain=True)
        assert d.ship == "initial" and d.selection_mode == "gold-gate+dev-guard"
        assert [r["spec"] for r in d.per_type_rejected] == ["s1.md"]

    def test_guard_never_flips_an_initial_decision(self):
        d = ss.select(_pair_doc(0.70, 0.71, 0.5, 0.9), require_dev_gain=True)
        assert d.ship == "initial" and d.selection_mode == "gold-gate"

    def test_dev_gain_uses_the_same_float_compare_as_val(self):
        # 0.57 - 0.55 is 0.01999... in float, under min_gain 0.02: the guard ships initial,
        # the same raw compare the val floor makes on 0.55 to 0.57.
        d = ss.select(_doc_dev(0.70, 0.55, 0.80, 0.57), min_gain=0.02, require_dev_gain=True)
        assert d.ship == "initial" and d.selection_mode == "gold-gate+dev-guard"
        assert ss.select(_doc(0.55, 0.57), min_gain=0.02).ship == "initial"

    def test_select_labeling_spec_passes_each_rounds_dev_score(self, tmp_path):
        # Before, the list path wrote no ``dev``, so the guard never ran.
        # Val 0.60 -> 0.70, dev 0.80 -> 0.60: the guard ships initial.
        (tmp_path / "work").mkdir()
        rounds = []
        for i, (val, dev) in enumerate([(0.60, 0.80), (0.70, 0.60)]):
            spec = tmp_path / "work" / f"labeling_spec_iter_{i}.md"
            spec.write_text(f"spec {i}\n")
            rounds.append(
                SimpleNamespace(
                    spec=str(spec),
                    val_accuracy=val,
                    val_macro_f1=None,
                    val=SimpleNamespace(breakdown=None),
                    dev=SimpleNamespace(accuracy=dev),
                )
            )
        d = ss.select_labeling_spec(str(tmp_path), rounds, require_dev_gain=True)
        assert d.ship == "initial" and d.selection_mode == "gold-gate+dev-guard"
        assert "dev did not confirm" in d.reason
        assert (tmp_path / "labeling_spec.md").read_text() == "spec 0\n"
