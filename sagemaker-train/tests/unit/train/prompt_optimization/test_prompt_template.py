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
"""Golden tests for PromptTemplate serialization and baseline resolution (task 2.2)."""

from sagemaker.train.prompt_optimization.prompt_template import (
    SOURCE_CANONICAL,
    SOURCE_NONE,
    PromptTemplate,
    resolve_baseline_prompt,
)

# --- v1 system-fold serializer ----------------------------------------------


def test_v1_fold_prepends_system_to_user():
    t = PromptTemplate("Answer {{q}}", system="You are a tutor.", user="Answer {{q}}")
    assert t.to_apo_template("v1") == "You are a tutor.\n\nAnswer {{q}}"


def test_v1_fold_without_system_is_the_user_template():
    t = PromptTemplate("Answer {{q}}")
    assert t.to_apo_template("v1") == "Answer {{q}}"


def test_v2_keeps_system_separate_so_template_is_user_only():
    t = PromptTemplate("Answer {{q}}", system="You are a tutor.", user="Answer {{q}}")
    assert t.to_apo_template("v2") == "Answer {{q}}"


def test_to_messages_v1_folds_and_v2_splits():
    t = PromptTemplate("Answer {{q}}", system="SYS", user="Answer {{q}}")
    v1 = t.to_messages("v1")
    assert v1 == {"messages": [{"role": "user", "content": "SYS\n\nAnswer {{q}}"}]}
    v2 = t.to_messages("v2")
    assert v2["system"] == [{"text": "SYS"}]
    assert v2["messages"] == [{"role": "user", "content": [{"text": "Answer {{q}}"}]}]


# --- baseline resolution (prompt=None order) --------------------------------


def test_explicit_string_prompt_is_wrapped():
    out = resolve_baseline_prompt("Do the thing")
    assert isinstance(out, PromptTemplate)
    assert out.template == "Do the thing"


def test_explicit_prompt_template_is_passed_through():
    pt = PromptTemplate("X")
    assert resolve_baseline_prompt(pt) is pt


def test_spec_prompt_is_used_when_no_explicit_prompt():
    out = resolve_baseline_prompt(None, spec_prompt="SPEC PROMPT")
    assert out.template == "SPEC PROMPT"
    assert out.source == SOURCE_CANONICAL


def test_shared_system_across_rows_is_used():
    rows = [
        {"system": "You are a QA assistant.", "query": "a"},
        {"system": "You are a QA assistant.", "query": "b"},
    ]
    out = resolve_baseline_prompt(None, rows=rows)
    assert out.template == "You are a QA assistant."
    assert out.source == SOURCE_CANONICAL


def test_mixed_system_fields_do_not_count_as_shared():
    rows = [{"system": "A", "query": "x"}, {"system": "B", "query": "y"}]
    out = resolve_baseline_prompt(None, rows=rows)
    # Falls through to the agent draft because the systems disagree.
    assert out.source == SOURCE_NONE


def test_agent_draft_is_the_last_resort():
    out = resolve_baseline_prompt(None, rows=[{"query": "x"}])
    assert out.source == SOURCE_NONE
    assert out.template  # a non-empty generic instruction


def test_spec_wins_over_shared_system():
    rows = [{"system": "shared", "query": "x"}]
    out = resolve_baseline_prompt(None, rows=rows, spec_prompt="SPEC")
    assert out.template == "SPEC"


# --- contract fields: text, parts, segments, APO scores (S2) -----------------


def test_text_is_the_full_prompt_and_parts_has_only_set_halves():
    plain = PromptTemplate("Answer {{q}}")
    assert plain.text == "Answer {{q}}"
    assert plain.parts == {"user": "Answer {{q}}"}
    split = PromptTemplate("Answer {{q}}", system="SYS", user="Answer {{q}}")
    assert split.text == "SYS\n\nAnswer {{q}}"
    assert split.parts == {"system": "SYS", "user": "Answer {{q}}"}


def test_parts_dict_builds_the_template():
    t = PromptTemplate(parts={"system": "Be terse {{tone}}", "user": "Q: {{q}}"})
    assert t.system == "Be terse {{tone}}"
    assert t.user == "Q: {{q}}"
    assert t.text == "Be terse {{tone}}\n\nQ: {{q}}"
    assert t.variables == ["q", "tone"]


def test_text_keyword_is_an_alias_for_template():
    assert PromptTemplate(text="Hi {{name}}").template == "Hi {{name}}"


def test_bad_parts_and_conflicting_args_are_rejected():
    import pytest

    with pytest.raises(ValueError, match="parts must be a dict"):
        PromptTemplate("x", parts={"assistant": "no"})
    with pytest.raises(ValueError, match="not both"):
        PromptTemplate("x", parts={"user": "x"}, system="s")
    with pytest.raises(ValueError, match="not both"):
        PromptTemplate("a", text="b")
    with pytest.raises(ValueError, match="needs text"):
        PromptTemplate()


def test_segments_keep_the_old_variable_segmentation():
    t = PromptTemplate("Ticket: {{query}} end")
    assert t.segments == [
        {"type": "text", "value": "Ticket: "},
        {"type": "variable", "name": "query"},
        {"type": "text", "value": " end"},
    ]


def test_apo_scores_default_to_none_and_are_kept():
    assert PromptTemplate("x").apo_train_score is None
    t = PromptTemplate("x", apo_train_score=0.8, apo_initial_score=0.5)
    assert (t.apo_train_score, t.apo_initial_score) == (0.8, 0.5)


def test_results_winner_carries_the_apo_scores():
    from sagemaker.train.prompt_optimization.context import RunContext
    from sagemaker.train.prompt_optimization.results import PromptOptimizationResults

    ctx = RunContext(project_name="p", model="m", prompt=PromptTemplate("Q {{q}}"))
    ctx.optimized_template = "Better {{q}}"
    ctx.winner_key = "optimized"
    ctx.apo_scores = {"initial": {"quality": 0.4}, "optimized": {"quality": 0.9}}
    winner = PromptOptimizationResults(ctx).winner
    assert winner.text == "Better {{q}}"
    assert (winner.apo_train_score, winner.apo_initial_score) == (0.9, 0.4)


def test_to_dict_round_trips():
    t = PromptTemplate(
        parts={"system": "Be brief.", "user": "Q {{q}}"},
        prompt_version_arn="arn:p:1",
        target_model="m",
        apo_train_score=0.9,
        apo_initial_score=0.5,
    )
    data = t.to_dict()
    assert data["parts"] == {"system": "Be brief.", "user": "Q {{q}}"}
    back = PromptTemplate.from_dict(data)
    assert back.to_dict() == data and back.text == t.text


def test_results_document_with_evaluation_and_winner():
    from sagemaker.train.prompt_optimization.results import (
        PromptOptimizationResults,
        pick_winner,
        with_evaluation,
    )

    doc = {
        "run_id": "po-20261104-0123abcd",
        "initial_prompt": "Q {{q}}",
        "initial_prompt_version_arn": "arn:i:1",
        "optimized_prompt": PromptTemplate("Better {{q}}", apo_initial_score=0.4).to_dict(),
        "evaluated": ["initial", "optimized"],
    }
    scores = {"initial": {"quality": 0.5}, "optimized": {"quality": 0.7}}
    full = with_evaluation(doc, scores, {"initial": "arn:ei", "optimized": "arn:eo"})
    results = PromptOptimizationResults.from_document(full)
    assert results.winner_key == "optimized" and results.winner.text == "Better {{q}}"
    assert abs(results.winner.scores["delta"] - 0.2) < 1e-9
    assert results.eval_job_arns == {"initial": "arn:ei", "optimized": "arn:eo"}
    # Not compared (optimized only) or no evaluation: no winner.
    assert pick_winner({"optimized": {"quality": 0.7}}) is None
    alone = with_evaluation(dict(doc, evaluated=[]), {}, {})
    assert "winner" not in alone and PromptOptimizationResults.from_document(alone).winner is None
    lost = with_evaluation(doc, {"initial": {"quality": 0.9}, "optimized": {"quality": 0.1}}, {})
    winner = PromptOptimizationResults.from_document(lost).winner
    assert winner.source == "initial" and winner.prompt_version_arn == "arn:i:1"
