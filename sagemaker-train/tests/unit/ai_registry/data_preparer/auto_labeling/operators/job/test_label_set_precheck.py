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
"""prepare_round refuses a classification or ner spec with no readable Label Set before any upload.

The labeling job reads the classes (classification) or entity types (ner) with the same
``parse_label_set`` and otherwise stops at load with a generic ClientError; the cause is only
in the job's log.
"""

from __future__ import absolute_import

import json
import os
from pathlib import Path

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect.taxonomy import (
    parse_label_set,
)
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job._round_parts import (
    check_label_set_readable,
)
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec import induce
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

from .test_round import SPEC, _Fake, _jsonl, _Proj

TABLE = "### Label Set\n| Label | Definition |\n|---|---|\n| a | topic A |\n| b | topic B |\n"
NER_TABLE = "### Label Set\n| Label | Definition |\n|---|---|\n| PER | a person |\n"
NO_LABEL_SET = "# Spec\n## Task\nLabel each ticket.\n## Output Schema\n{}\n"
EMPTY_TABLE = "# Spec\n### Label Set\n| Label | Definition |\n|---|---|\n\n### Rules\n- x\n"
PLAIN_BULLETS = "# Spec\n### Label Set\n- a: topic A\n- b: topic B\n"
BOLD_BULLETS = "# Spec\n### Label Set\n- **a:** topic A\n- **b:** topic B\n"

FORMAT = (
    "'### Label Set' section with a '| Label | Definition |' table or '- **label:** definition'"
    " / '- label: definition' bullets"
)


@pytest.fixture
def proj(tmp_path):
    return _Proj(tmp_path)


def _write(proj, text, name="spec_under_test.md"):
    path = os.path.join(proj.root, name)
    Path(path).write_text(text)
    return path


def _ner_proj(proj):
    gold = _jsonl(
        os.path.join(proj.root, "ner", "gold.jsonl"),
        [{"id": f"n{i}", "text": f"Ann met Bob {i}", "gt_entities": []} for i in range(6)],
    )
    return gold


def _refused(proj, monkeypatch, spec_text, **change):
    """prepare_round on spec_text; the error, with nothing uploaded or submitted."""
    fake = _Fake().install(monkeypatch)
    kw = proj.dev_kw(spec=_write(proj, spec_text), **change)
    with pytest.raises(DataPreparerOperatorError) as exc:
        R.prepare_round(**kw)
    assert fake.uploads == {} and fake.files == [] and fake.submits == []
    assert not os.path.exists(os.path.join(proj.root, "_sdg_work"))
    return str(exc.value)


# ---- classification ------------------------------------------------------------------------


def test_no_label_set_heading_is_refused_naming_the_format_and_the_headings(proj, monkeypatch):
    msg = _refused(proj, monkeypatch, NO_LABEL_SET)
    assert msg.startswith("labeling.classification reads its classes from the spec's Label Set")
    assert "spec.md has no Label Set" in msg
    assert FORMAT in msg
    assert "Headings found: '# Spec', '## Task', '## Output Schema'" in msg
    assert msg.endswith("Nothing was uploaded.")


def test_a_label_set_heading_with_an_empty_table_is_refused_and_quotes_it(proj, monkeypatch):
    msg = _refused(proj, monkeypatch, EMPTY_TABLE)
    assert "'### Label Set'" in msg and "'### Rules'" in msg
    assert "the Label Set section holds '| Label | Definition |' / '|---|---|'" in msg


def test_an_empty_label_set_section_is_called_empty(proj, monkeypatch):
    msg = _refused(proj, monkeypatch, "# Spec\n### Label Set\n\n### Rules\n- x\n")
    assert "the Label Set section is empty" in msg


def test_plain_bullets_are_read(proj, monkeypatch):
    # parse_label_set reads '- label: definition' bullets, as the labeling job does.
    assert [n for n, _ in parse_label_set(PLAIN_BULLETS)] == ["a", "b"]
    _Fake().install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw(spec=_write(proj, PLAIN_BULLETS)))
    assert plan.spec_text == PLAIN_BULLETS


def test_a_note_bullet_is_not_a_label_set(proj, monkeypatch):
    msg = _refused(proj, monkeypatch, "# Spec\n### Label Set\n- Note: pick one\n")
    assert "none the labeling job can read" in msg


def test_the_fixture_spec_with_bare_bullets_is_read(proj, monkeypatch):
    # '- a' / '- b' under '## Label Set': the plain-bullet reader takes the names.
    assert [n for n, _ in parse_label_set(SPEC)] == ["a", "b"]


@pytest.mark.parametrize("spec_text", [TABLE, BOLD_BULLETS, PLAIN_BULLETS, SPEC])
def test_a_readable_label_set_plans_as_before(proj, monkeypatch, spec_text):
    _Fake().install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw(spec=_write(proj, spec_text)))
    assert plan.task == "classification" and plan.spec_text == spec_text


def test_bullets_under_a_labelling_rules_heading_are_read_like_the_job(proj, monkeypatch):
    # The job's fourth source: '- **name:** definition' bullets under 'Labelling Rules'.
    text = "# Spec\n### Labelling Rules\n- **a:** topic A\n- **b:** topic B\n"
    _Fake().install(monkeypatch)
    assert R.prepare_round(**proj.dev_kw(spec=_write(proj, text))).task == "classification"


def test_a_label_headed_table_outside_a_label_set_section_is_read_like_the_job(proj, monkeypatch):
    # The job falls back to a label-headed table anywhere in the spec, so this plans.
    text = "# Spec\n## Classes\n| Label | Definition |\n|---|---|\n| a | A |\n"
    assert [n for n, _ in parse_label_set(text)] == ["a"]
    _Fake().install(monkeypatch)
    assert R.prepare_round(**proj.dev_kw(spec=_write(proj, text))).task == "classification"


def test_the_label_set_argument_does_not_stand_in_for_the_spec(proj, monkeypatch):
    # The job reads the spec, never --label-set, so a label set passed beside a spec
    # without one still fails at load.
    msg = _refused(proj, monkeypatch, NO_LABEL_SET, label_set=json.dumps(["a", "b"]))
    assert "none the labeling job can read" in msg


def test_a_long_heading_list_and_lines_are_cut(proj, monkeypatch):
    text = "".join(f"## H{i}\n" for i in range(12)) + "### Label Set\n" + "x" * 200 + "\n"
    msg = _refused(proj, monkeypatch, text)
    assert "'## H7' ..." in msg and "'## H8'" not in msg
    assert "x" * 61 not in msg


# ---- a corpus run, a refine round and the A/B pair -------------------------------------------


def test_the_corpus_run_refuses_too(proj, monkeypatch):
    msg = _refused(proj, monkeypatch, NO_LABEL_SET, **_corpus_change(proj))
    assert "labeling.classification" in msg


def _corpus_change(proj):
    kw = proj.corpus_kw()
    keys = (
        "input_data",
        "out",
        "stage",
        "eval_data",
        "jury_models",
        "target",
        "review_dataset_name",
    )
    return {k: kw[k] for k in keys}


def test_a_refined_spec_that_lost_its_label_set_is_refused_but_the_incumbent_plans(
    proj, monkeypatch
):
    # A/B: the incumbent spec and a refined candidate go through prepare_round in turn.
    _Fake().install(monkeypatch)
    incumbent = _write(proj, TABLE, "labeling_spec.md")
    # The refiner rewrote the section as prose.
    refined_bad = _write(proj, "# Spec\n### Labels\nUse a for topic A, b for topic B.\n", "bad.md")
    refined_ok = _write(proj, TABLE.replace("topic A", "topic A, the first"), "refined_ok.md")
    assert R.prepare_round(**proj.dev_kw(spec=incumbent)).task == "classification"
    assert R.prepare_round(**proj.dev_kw(spec=refined_ok, run_id="run-2")).task == "classification"
    with pytest.raises(DataPreparerOperatorError, match="Headings found: '# Spec', '### Labels'"):
        R.prepare_round(**proj.dev_kw(spec=refined_bad, run_id="run-3"))


def test_run_labeling_round_surfaces_the_refusal_before_any_submit(tmp_path, monkeypatch):
    from sagemaker.ai_registry.data_preparer.auto_labeling import (
        inspect_labeling_data,
        prepare_labeling_seed,
        run_labeling_round,
    )

    root = tmp_path / "proj"
    root.mkdir()
    spec = root / "labeling_spec.md"
    spec.write_text(TABLE)
    rows = [{"id": f"{c}{i}", "text": f"{c} {i}", "gt_label": c} for c in "ab" for i in range(8)]
    _jsonl(root / "seed.jsonl", rows)
    _jsonl(root / "corpus.jsonl", [{"id": f"c{i}", "text": f"row {i}"} for i in range(10)])
    data = inspect_labeling_data(
        spec=str(spec),
        seed=str(root / "seed.jsonl"),
        corpus=str(root / "corpus.jsonl"),
        region="us-west-2",
    )
    prepare_labeling_seed(str(root), data, demos_per_class=2, k=2)
    fake = _Fake().install(monkeypatch)
    spec.write_text(NO_LABEL_SET)  # the refined spec the next round would send
    with pytest.raises(DataPreparerOperatorError, match="none the labeling job can read"):
        run_labeling_round(
            str(root),
            data,
            spec=str(spec),
            stage="dev",
            s3_prefix="s3://b/p/",
            role_arn="arn:aws:iam::123456789012:role/r",
            demos_per_class=2,
        )
    assert fake.uploads == {} and fake.submits == []


# ---- ner ---------------------------------------------------------------------------------------


def test_ner_with_no_label_set_is_refused_naming_entity_types(proj, monkeypatch):
    gold = _ner_proj(proj)
    msg = _refused(
        proj,
        monkeypatch,
        NO_LABEL_SET,
        task="ner",
        input_data=gold,
        eval_data=gold,
        label_field="gt_entities",
    )
    assert msg.startswith("labeling.ner reads its entity types from the spec's Label Set")


def test_ner_with_a_label_set_table_plans(proj, monkeypatch):
    gold = _ner_proj(proj)
    _Fake().install(monkeypatch)
    plan = R.prepare_round(
        **proj.dev_kw(
            spec=_write(proj, NER_TABLE),
            task="ner",
            input_data=gold,
            eval_data=gold,
            label_field="gt_entities",
        )
    )
    assert plan.task == "ner"


# ---- tasks with no Label Set --------------------------------------------------------------------


@pytest.mark.parametrize("task", ["qa", "summarization", "llm_judge", "ordinal", "verifier"])
def test_tasks_with_no_label_set_are_not_checked(task):
    check_label_set_readable(NO_LABEL_SET, task)  # no raise
    check_label_set_readable("", task)
    check_label_set_readable(None, task)


@pytest.mark.parametrize("task", ["classification", "ner"])
@pytest.mark.parametrize("text", ["", None, NO_LABEL_SET])
def test_classification_and_ner_need_one(task, text):
    with pytest.raises(DataPreparerOperatorError, match="Headings found"):
        check_label_set_readable(text, task)


def test_a_qa_spec_with_no_label_set_gets_past_the_check(proj, monkeypatch):
    # The same spec with no Label Set: qa needs none, so prepare_round plans it; for
    # classification it raises the Label Set refusal.
    _Fake().install(monkeypatch)
    spec = _write(proj, NO_LABEL_SET)
    plan = R.prepare_round(**proj.dev_kw(spec=spec, task="qa", label_field="gt_label"))
    assert plan.task == "qa"
    assert plan.spec_text == NO_LABEL_SET
    with pytest.raises(DataPreparerOperatorError, match="none the labeling job can read"):
        R.prepare_round(**proj.dev_kw(spec=spec, task="classification"))


# ---- remote spec ----------------------------------------------------------------------------------


def test_a_remote_spec_is_not_a_prepare_round_input(proj, monkeypatch):
    # The spec is always a local file: prepare_round reads it, size-checks it and
    # submit_round uploads it to <s3_prefix>/labeling/spec.md. An s3:// spec never reaches the check.
    _Fake().install(monkeypatch)
    with pytest.raises(DataPreparerOperatorError, match="cannot read --spec 's3://b/p/spec.md'"):
        R.prepare_round(**proj.dev_kw(spec="s3://b/p/spec.md"))


# ---- an induced spec ----------------------------------------------------------------------------------

_HEAD = "## Labelling Configuration\n\n### Label Set\n"
_TAIL = "\n### Labelling Rules\n**a**\n- It is a.\n\n## Output Schema\n{}\n"


def _induced(reply):
    rows = [{"text": "x", "gt_label": "a"}, {"text": "y", "gt_label": "b"}]
    return induce.induce_spec(
        rows, labels=["a", "b"], text_fields=["text"], invoke=lambda p, m, r: reply
    ).spec


def test_an_induced_spec_with_plain_bullets_plans_as_a_table(proj, monkeypatch):
    reply = _HEAD + "- a: topic A\n- b: topic B\n" + _TAIL
    spec_text = _induced(reply)
    _Fake().install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw(spec=_write(proj, spec_text, "induced.md")))
    assert plan.spec_text == spec_text and "| Label | Definition |" in plan.spec_text


def test_an_induced_spec_with_no_label_set_is_refused(proj, monkeypatch):
    spec_text = _induced("## Labelling Configuration\n\nLabel the ticket a or b.\n" + _TAIL)
    msg = _refused(proj, monkeypatch, spec_text)
    assert "none the labeling job can read" in msg
    assert "Headings found: '## Labelling Configuration', '### Labelling Rules'" in msg


def test_an_induced_spec_with_a_label_set_of_prose_is_refused(proj, monkeypatch):
    spec_text = _induced(_HEAD + "The labels are a and b.\n" + _TAIL)
    msg = _refused(proj, monkeypatch, spec_text)
    assert "the Label Set section holds 'The labels are a and b.'" in msg


# ---- cold start --------------------------------------------------------------------------------------


def test_a_cold_start_corpus_run_with_known_labels_refuses_first(tmp_path, monkeypatch):
    p = _Proj(tmp_path, freeze=True)
    fake = _Fake().install(monkeypatch)
    kw = p.corpus_kw(spec=_write(p, NO_LABEL_SET), known_labels=True)
    with pytest.raises(DataPreparerOperatorError, match="none the labeling job can read"):
        R.prepare_round(**kw)
    assert fake.uploads == {} and fake.submits == []
