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
"""Unit tests for operators.auto_labeling.taxonomy_gate: the pre-spend taxonomy check."""

from __future__ import absolute_import

import json
import sys

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import taxonomy as tg

TABLE = """# Spec
### Label Set
| Label | Definition |
|---|---|
| **billing** | money owed on an account |
| refund | money given back to the customer |
| other | everything else goes here |
| a \\| b | an escaped pipe |
### Next
| x | y |
|---|---|
| nope | nope |
"""


class TestParseLabelSet:
    def test_table_under_the_heading_first(self):
        assert tg.parse_label_set(TABLE) == [
            ("billing", "money owed on an account"),
            ("refund", "money given back to the customer"),
            ("other", "everything else goes here"),
            ("a | b", "an escaped pipe"),
        ]

    def test_bullet_and_rules_fallbacks_skip_vs_lines(self):
        spec = "### Label Set\n- **billing:** money\n- **a vs b:** disambiguation\n"
        assert tg.parse_label_set(spec) == [("billing", "money")]
        spec = "### Labelling Rules\n- **refund** given back\n## Notes\n- **Warning:** stray\n"
        assert tg.parse_label_set(spec) == [("refund", "given back")]

    def test_whole_spec_table_last_and_dedup(self):
        spec = "## Classes\n| Label | v |\n|---|---|\n| Acc | 0.9 |\n| acc | again |\n"
        assert tg.parse_label_set(spec) == [("Acc", "0.9")]
        assert tg.parse_label_set(None) == []

    def test_whole_spec_table_needs_a_label_column_header(self):
        # Mirrors the job's parse_label_table: a table outside a Label Set section is
        # read only when its first column is headed like a label column, so a metrics or
        # tie-breaker table is not read as the classes. (Before, `| m | v |` read as Acc.)
        assert tg.parse_label_set("## Metrics\n| m | v |\n|---|---|\n| Acc | 0.9 |\n") == []
        tie = "## Tie-breakers\n| Case | Type |\n|---|---|\n| a firm named after a person | ORG |\n"
        assert tg.parse_label_set(tie) == []

    @pytest.mark.parametrize("header", ["Label", "**Type**", "Entity Type", "tags", "Category"])
    def test_whole_spec_table_label_headers(self, header):
        spec = f"## Types\n| {header} | Definition |\n|---|---|\n| PER | a person |\n"
        assert tg.parse_label_set(spec) == [("PER", "a person")]

    @pytest.mark.parametrize(
        "header, expected",
        [
            ("Label", ["A", "B"]),
            ("**Label**", ["A", "B"]),
            ("Entity Type", ["A", "B"]),
            ("Label name", ["A", "B"]),
            ("Class name", ["A", "B"]),
            ("Label:", ["A", "B"]),
            ("**Entity type**", ["A", "B"]),
            ("`LABELS`", ["A", "B"]),
            ("Intent", []),
            ("Case", []),
            ("Example", []),
            ("Name", []),
            ("Labeled", []),
        ],
    )
    def test_label_header_is_the_first_word(self, header, expected):
        # A table is a label table when the first word of its first header cell is a label
        # word, case-insensitive, with trailing colons dropped, as the labeling job reads it.
        spec = f"# Task\n\n| {header} | Definition |\n|---|---|\n| A | a |\n| B | b |\n"
        assert [n for n, _ in tg.parse_label_set(spec)] == expected

    def test_a_label_table_after_a_demo_table_is_found(self):
        # Every table is scanned, as the job does. Before, the first
        # table decided, so this spec had no label set.
        spec = (
            "# Task\n\n| Text | Answer |\n|---|---|\n| hi | A |\n\n"
            "| Label | Definition |\n|---|---|\n| A | a |\n| B | b |\n"
        )
        assert [n for n, _ in tg.parse_label_set(spec)] == ["A", "B"]
        spec = "| Case | Type |\n|---|---|\n| x | ORG |\n\n| Label | D |\n|---|---|\n| PER | p |\n"
        assert tg.parse_label_set(spec) == [("PER", "p")]

    def test_label_set_bullets_win_over_a_tiebreaker_table_under_the_heading(self):
        # A "| Case | Type |" table under the Label Set heading is not
        # read as the entity types while bold bullets there name them.
        spec = "## Entity types\n- PER\n- ORG\n\n| Case | Type |\n|---|---|\n| a firm | ORG |\n"
        assert tg.parse_label_set(spec) == []
        spec = "### Label Set\n- **PER:** person\n- **ORG:** org\n\n| Case | Type |\n|---|---|\n| x | ORG |\n"
        assert tg.parse_label_set(spec) == [("PER", "person"), ("ORG", "org")]
        rep = tg.gate(spec, [], "gt_entities", "ner")
        assert rep.decision == "proceed", rep.issues

    def test_label_set_source_order(self):
        # Under the Label Set heading: a label-headed table, then the bold bullets, then
        # any table; then the Labelling Rules bullets; then a label table anywhere.
        both = (
            "### Label Set\n- **X:** x\n\n| Case | v |\n|---|---|\n| c | v |\n\n"
            "| Label | D |\n|---|---|\n| A | a |\n"
        )
        assert tg.parse_label_set(both) == [("A", "a")]
        any_table = (
            "### Label Set\n| Case | v |\n|---|---|\n| c | v |\n### Labelling Rules\n- **R:** r\n"
        )
        assert tg.parse_label_set(any_table) == [("c", "v")]
        rules = (
            "### Label Set\nprose only\n### Labelling Rules\n- **R:** r\n"
            "| Label | D |\n|---|---|\n| A | a |\n"
        )
        assert tg.parse_label_set(rules) == [("R", "r")]

    def test_escaped_pipe_in_the_header_cell(self):
        # The header cell is split like a body row: "\\|" is not a column break.
        spec = "| Label \\| name | D |\n|---|---|\n| A | a |\n"
        assert tg.parse_label_set(spec) == [("A", "a")]
        spec = "| Case\\|Label | D |\n|---|---|\n| A | a |\n"
        assert tg.parse_label_set(spec) == []


class TestChecks:
    def test_absence_classes(self):
        ls = [
            ("none", ""),
            ("other", "x"),
            ("non-fiction", "books"),
            ("no_label", ""),
            ("not applicable", ""),
            ("fees", "charges not covered by any insurance plan"),
            ("rest", "catch-all for the rest"),
        ]
        assert tg.find_absence_classes(ls) == [
            "none",
            "other",
            "no_label",
            "not applicable",
            "rest",
        ]

    def test_seed_coverage(self):
        ls = [("billing", ""), ("Refund", ""), ("other", "")]
        rows = (
            [{"gt_label": "BILLING"}] * 12
            + [{"gt_label": " refund "}] * 2
            + [{"gt_label": "typo"}, {"gt_label": ["x"]}, "junk", {}]
        )
        counts, under, missing, imbalanced, unknown = tg.seed_coverage(ls, rows, "gt_label")
        assert dict(counts) == {"billing": 12, "Refund": 2}
        assert under == ["Refund"] and missing == ["other"] and imbalanced is True
        assert unknown == ["['x']", "typo"]

    def test_overlap_is_lexical(self, monkeypatch):
        ls = [
            ("joy", "a feeling of great happiness and delight"),
            ("happiness", "a feeling of great happiness and delight"),
            ("weather", "the atmospheric conditions of rain wind and sun"),
        ]
        # an installed sentence-transformers is never imported: the check is lexical
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        pairs, method = tg.overlap_pairs(ls)
        assert method == "lexical"
        flagged = {frozenset(p[:2]) for p in pairs}
        assert frozenset({"joy", "happiness"}) in flagged
        assert frozenset({"joy", "weather"}) not in flagged
        assert tg.overlap_pairs(ls[:1]) == ([], "none")
        assert not hasattr(tg, "EMBED_MODEL") and not hasattr(tg, "SEM_SIM_THRESHOLD")

    def test_clear_and_review(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        spec = "### Label Set\n| L | D |\n|---|---|\n| billing | money owed |\n| login | cannot sign in |\n"
        rows = [{"gt_label": "billing"}] * 10 + [{"gt_label": "login"}] * 10
        rep = tg.gate(spec, rows)
        assert (rep.verdict, rep.decision, rep.n_classes) == ("clear", "proceed", 2)
        assert (
            rep.coverage["per_class"] == {"billing": 10, "login": 10}
            and rep.separability["method"] == "lexical"
        )
        rep = tg.gate(spec, rows[:12])
        assert rep.decision == "review-before-spend"
        assert [i["type"] for i in rep.issues] == ["class_undersampled", "severe_imbalance"]
        assert rep.issues[0]["classes"] == ["login"]

    def test_unparsed_label_set_is_review_for_classification_and_skip_otherwise(self):
        rep = tg.gate("# nothing", None)
        assert (
            rep.decision == "review-before-spend" and rep.issues[0]["type"] == "label_set_unparsed"
        )
        rep = tg.gate("# nothing", None, task="summarization")
        assert (rep.verdict, rep.decision) == (
            "skipped",
            "skip",
        ) and "no label set" in rep.skipped_reason
        assert rep.to_json()["separability"] == {
            "checked": False,
            "skipped_reason": "summarization: no label set expected",
        }

    def test_ordinal_skips_overlap_and_absence_is_a_warning(self):
        spec = "### Label Set\n| L | D |\n|---|---|\n| low | bad |\n| high | good |\n| other | everything else |\n"
        rep = tg.gate(spec, None, task="ordinal")
        assert rep.separability == {
            "checked": False,
            "skipped_reason": "ordinal: adjacent tiers are neighbors, not confusions",
        }
        assert rep.absence_classes == ["other"] and rep.issues[0]["severity"] == "warn"
        assert rep.coverage == {"checked": False}


# A Label Set written as plain bullets. Before, only "- **name:**" bullets were read under
# the heading, so "- name: definition" gave no names and the parser fell through to the
# Labelling Rules bullets (labels from a list that may cover only some of them) or to the
# first table anywhere in the spec. The service job reads the same cases the same way.
EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
EMOTION_HEAD = "# Emotion labeling\n\n## Labelling Configuration\n### Label Set\n"
PARTIAL_BOLD_RULES = (
    "\n### Labelling Rules\n- **sadness:** grief words.\n"
    "- **Multi-intent:** label the main one.\n- **joy vs love:** a person.\n"
)
UNRELATED_TABLE = "\n## Data Verification\n| Check | Rule |\n|---|---|\n| structural | JSON |\n"


def _emotion_list(line):
    return "".join(line.format(n=n, i=i + 1) + "\n" for i, n in enumerate(EMOTIONS))


PLAIN_LABEL_SETS = [
    _emotion_list("- {n}: text showing {n}"),
    _emotion_list("* {n}: text showing {n}"),
    _emotion_list("+ {n}: text showing {n}"),
    _emotion_list("- {n} - text showing {n}"),
    _emotion_list("- {n} \u2013 text showing {n}"),
    _emotion_list("- {n} \u2014 text showing {n}"),
    _emotion_list("- {n}"),
    _emotion_list("- `{n}`: text showing {n}"),
    _emotion_list("{i}. {n}: text showing {n}"),
    _emotion_list("{i}) {n}"),
    _emotion_list("-\t{n}: text showing {n}"),
    _emotion_list("  - {n}: text showing {n}"),
]


def _names(spec):
    return [name for name, _ in tg.parse_label_set(spec)]


class TestPlainBulletLabelSet:
    @pytest.mark.parametrize("label_set", PLAIN_LABEL_SETS)
    @pytest.mark.parametrize(
        "rest",
        [
            "\n## Output Schema\n{}\n",
            PARTIAL_BOLD_RULES,  # before: ['sadness', 'Multi-intent']
            UNRELATED_TABLE,  # before: ['structural']
            PARTIAL_BOLD_RULES + UNRELATED_TABLE,
        ],
    )
    def test_a_plain_bullet_label_set_is_read(self, label_set, rest):
        assert _names(EMOTION_HEAD + label_set + rest) == EMOTIONS

    def test_definitions_are_kept(self):
        spec = "### Label Set\n- joy: happy text\n- fear - scared text\n- `love`\n"
        assert tg.parse_label_set(spec) == [
            ("joy", "happy text"),
            ("fear", "scared text"),
        ]  # "love" has no separator in a list where the others do: a note

    @pytest.mark.parametrize(
        "block, expected",
        [
            ("- Labels:\n  - joy: happy\n  - fear: scared\n", ["joy", "fear"]),
            ("- joy: happy\n  - Example: yay\n  - e.g. 'great'\n- fear: scared\n", ["joy", "fear"]),
            ("- joy: happy\n- fear: scared\n- Pick exactly one label\n", ["joy", "fear"]),
            ("- joy\n- fear\n- Labels are mutually exclusive.\n", ["joy", "fear"]),
            (
                "- joy\n- fear\n- Use the one that fits the main feeling of the text\n",
                ["joy", "fear"],
            ),
            ("- e-mail: a message, e.g. Re: invoice\n- call: a phone call\n", ["e-mail", "call"]),
            (
                "- Account Management: access\n- billing issue: money\n- account management: dup\n",
                ["Account Management", "billing issue"],
            ),
            ("- joy: happy\n- fear: scared\n- Notes:\n", ["joy", "fear"]),
            ("- joy: happy\n- Notes:\n- fear: scared\n", ["joy", "fear"]),
            ("- joy\n- fear\n- Notes:\n", ["joy", "fear"]),
            ("- Notes:\n- joy\n- fear\n", ["joy", "fear"]),
            ("- joy:\n- fear:\n", ["joy", "fear"]),
            ("- joy: happy\n- fear: scared\n- Note: pick the main feeling\n", ["joy", "fear"]),
            ("- joy\n- fear\n- Note: pick the main feeling\n", ["joy", "fear"]),
            ("- Labels: joy, fear\n", []),
            ("- **Note:** bold notes stay with the bold reader\n- joy: happy\n", ["Note"]),
            (
                "- NB: ask if unsure\n- e.g. joy\n- Examples: yay\n- joy: happy\n- Types: two\n",
                ["joy"],
            ),
            ("- Notable: starts like a stop word\n- Typed: another\n", ["Notable", "Typed"]),
            ("- PER: person\n- ORG: org\n- PER vs ORG: pick ORG for a firm\n", ["PER", "ORG"]),
            ("- **PER vs ORG:** tie\n", []),
            ("Use one of:\n\n- joy: happy\n- fear: scared\n\nAsk if unsure.\n", ["joy", "fear"]),
            ("---\n- joy\n-\n- fear\n", ["joy", "fear"]),
            ("Use the labels in the rules below.\n", []),
            ("- This list is filled in later.\n", []),
        ],
    )
    def test_plain_bullet_rules(self, block, expected):
        assert _names("### Label Set\n" + block) == expected

    def test_bold_bullets_still_win(self):
        spec = "### Label Set\n- **joy:** happy\n- **fear:** scared\n- Note: pick one\n"
        assert _names(spec) == ["joy", "fear"]

    def test_a_note_bullet_beside_a_table_under_the_heading_is_not_the_label_set(self):
        # A table under the Label Set heading, whatever its header, is read before plain
        # bullets, so a note bullet beside the table is never read as the labels.
        spec = (
            "### Label Set\n| Intent | Description |\n|---|---|\n"
            "| billing | payment questions |\n| refund | money back |\n"
            "- Tie-break: prefer refund when both apply\n"
        )
        assert _names(spec) == ["billing", "refund"]

    def test_a_table_under_the_heading_still_wins(self):
        spec = (
            "### Label Set\n- x: not this\n\n| Label | Definition |\n|---|---|\n| joy | happy |\n"
        )
        assert _names(spec) == ["joy"]

    def test_plain_bullets_outside_the_heading_are_not_read(self):
        assert _names("# Spec\n- joy: happy\n- fear: scared\n") == []
        assert _names("### Labelling Rules\n- joy: happy\n- fear: scared\n") == []

    def test_the_gate_checks_a_plain_bullet_spec_instead_of_sending_it_to_review(self):
        spec = EMOTION_HEAD + _emotion_list("- {n}: text showing {n}") + PARTIAL_BOLD_RULES
        rows = [{"text": f"t{i}", "gt_label": n} for n in EMOTIONS for i in range(10)]
        rep = tg.gate(spec, rows)
        assert rep.n_classes == 6 and rep.decision == "proceed", rep.issues
        assert "label_set_unparsed" not in [i["type"] for i in rep.issues]
        assert "label_unknown_in_seed" not in str(rep.issues)


def test_the_unparsed_message_names_plain_bullets():
    rep = tg.gate("### Label Set\nSee the rules.\n", None)
    assert "'- name: definition' bullets" in rep.issues[0]["detail"]


class TestPlainBulletLabelSetIsUnderTheHeading:
    """A Label Set of plain bullets is under its heading, so it gets no outside-heading review."""

    @staticmethod
    def _types(spec, task):
        return [i["type"] for i in tg.gate(spec, None, task=task).issues]

    @pytest.mark.parametrize("task", ["classification", "ner"])
    @pytest.mark.parametrize("label_set", PLAIN_LABEL_SETS)
    def test_plain_bullets_only_are_not_flagged(self, label_set, task):
        spec = EMOTION_HEAD + label_set + "\n## Output Schema\n{}\n"
        assert "label_set_not_under_heading" not in self._types(spec, task)
        assert tg._label_set_under_heading(spec)

    def test_plain_bullets_with_a_note_bullet_are_not_flagged(self):
        spec = EMOTION_HEAD + _emotion_list("- {n}: text showing {n}") + "- Note: pick one\n"
        assert [n for n, _ in tg.parse_label_set(spec)] == EMOTIONS
        assert "label_set_not_under_heading" not in self._types(spec, "classification")

    @pytest.mark.parametrize(
        "block",
        ["- Note: pick one\n", "- Notes:\n- Tip: be brief\n", "- Labels:\n", "- See also: x\n"],
    )
    def test_a_note_or_list_heading_bullet_alone_is_not_a_label_set(self, block):
        assert not tg._label_set_under_heading("### Label Set\n" + block)

    def test_a_label_table_outside_the_heading_is_still_flagged(self):
        spec = (
            "### Label Set\n- Note: pick one\n\n## Tie-breakers\n"
            "| Label | When |\n|---|---|\n| joy | happy |\n| fear | scared |\n"
        )
        assert "label_set_not_under_heading" in self._types(spec, "classification")


class TestNerLabelSetPrecheck:
    """[NER missing Label Set] the gate enforces the Label Set for ner the way the job does."""

    _TABLE = (
        "### Label Set\n| Label | Definition |\n|---|---|\n| PER | a person. |\n| ORG | a org. |\n"
    )

    def test_check_spec_label_set_empty_is_not_ok_for_ner(self):
        r = tg.check_spec_label_set("# spec, no label set\n", task="ner", labels=["PER", "ORG"])
        assert r["required"] and not r["ok"] and r["parsed"] == []
        assert "spec.md has no Label Set" in r["reason"] and r["missing"] == ["PER", "ORG"]

    def test_check_spec_label_set_matches(self):
        r = tg.check_spec_label_set(self._TABLE, task="ner", labels=["PER", "ORG"])
        assert r["ok"] and r["parsed"] == ["PER", "ORG"] and r["missing"] == []

    def test_check_spec_label_set_mismatch(self):
        r = tg.check_spec_label_set(self._TABLE, task="ner", labels=["PER", "LOC"])
        assert not r["ok"] and r["missing"] == ["LOC"] and r["unexpected"] == ["ORG"]

    def test_check_spec_label_set_noop_for_tasks_without_a_label_set(self):
        r = tg.check_spec_label_set("# spec\n", task="summarization")
        assert r["ok"] and not r["required"]

    def test_gate_ner_without_label_set_is_review_not_skip(self):
        rep = tg.gate("# spec, no label set\n", None, task="ner")
        assert (rep.verdict, rep.decision) == ("review", "review-before-spend")
        assert rep.issues[0]["type"] == "label_set_unparsed"

    def test_gate_ner_label_set_mismatch_is_review(self):
        rep = tg.gate(self._TABLE, None, task="ner", labels=["PER", "LOC"])
        assert rep.decision == "review-before-spend"
        assert [i["type"] for i in rep.issues] == ["label_set_mismatch"]

    def test_gate_ner_label_set_present_and_matching_is_clear(self):
        rep = tg.gate(self._TABLE, None, task="ner", labels=["PER", "ORG"])
        assert (rep.verdict, rep.decision) == ("clear", "proceed")
        assert rep.separability["checked"] is False and rep.coverage["checked"] is False


class TestNerLabelSetSources:
    """[NER] the gate flags a Label Set the job would read from the wrong place."""

    _TYPES = "## Entity Types\n- PER: a person\n- ORG: an org\n- LOC: a place\n"
    _TIE = "## Type-vs-type tie-breakers\n| Case | Type |\n|---|---|\n| a firm named after a person | ORG |\n"
    _SEED = [{"text": "Anna", "gt_entities": [{"type": "PER", "text": "Anna"}]}]

    def test_gate_without_labels_catches_a_tiebreaker_table_as_the_types(self):
        # A hand-written spec with type bullets plus a tie-breaker table: before, the
        # tie-breaker table was read as the entity types and the gate proceeded.
        rep = tg.gate("# NER\n" + self._TYPES + self._TIE, [], "gt_entities", "ner")
        assert rep.decision != "proceed"
        assert [i["type"] for i in rep.issues] == ["label_set_unparsed"]

    def test_label_table_outside_a_label_set_heading_is_flagged(self):
        spec = "# NER\n## Entity Types\n| Label | Definition |\n|---|---|\n| PER | a person |\n"
        rep = tg.gate(spec, [], "gt_entities", "ner")
        assert rep.decision == "review-before-spend"
        (issue,) = rep.issues
        assert issue["type"] == "label_set_not_under_heading" and issue["classes"] == ["PER"]
        assert "would read this table as the label set" in issue["detail"]

    def test_label_table_outside_a_label_set_heading_is_flagged_for_classification(self):
        spec = "## Classes\n| Label | Definition |\n|---|---|\n| a | x |\n| b | y |\n"
        rep = tg.gate(spec, None, task="classification")
        assert "label_set_not_under_heading" in [i["type"] for i in rep.issues]

    def test_labelling_rules_bullets_are_a_heading_source(self):
        spec = "### Labelling Rules\n- **PER:** a person\n- **ORG:** an org\n"
        rep = tg.gate(spec, None, task="ner", labels=["PER", "ORG"])
        assert rep.decision == "proceed"

    def test_seed_types_missing_from_the_label_set(self):
        spec = "### Label Set\n| Label | Definition |\n|---|---|\n| ORG | an org |\n"
        rep = tg.gate(spec, self._SEED, "gt_entities", "ner")
        (issue,) = rep.issues
        assert issue["type"] == "seed_types_missing_from_label_set" and issue["classes"] == ["PER"]

    def test_a_spec_type_the_seed_never_shows_is_not_an_error(self):
        spec = "### Label Set\n| Label | Definition |\n|---|---|\n| PER | p |\n| LOC | l |\n"
        rep = tg.gate(spec, self._SEED, "gt_entities", "ner")
        assert rep.decision == "proceed", rep.issues

    def test_bold_bullets_under_label_set_are_clear(self):
        spec = "### Label Set\n- **PER:** a person\n- **ORG:** an org\n"
        rep = tg.gate(spec, [], "gt_entities", "ner", labels=["PER", "ORG"])
        assert rep.decision == "proceed"

    def test_check_label_set_with_an_empty_labels_list(self):
        spec = "### Label Set\n| Label | Definition |\n|---|---|\n| PER | p |\n"
        assert tg.check_spec_label_set(spec, task="ner", labels=[])["ok"]

    def test_ner_coverage_and_overlap_checks_are_off(self):
        # Behavior change vs the tip: there, an NER spec with a Label Set ran the
        # per-class seed coverage and overlap checks on entity-list gold and raised
        # spurious unknown_seed_labels / class_missing_from_seed issues.
        spec = "### Label Set\n| Label | Definition |\n|---|---|\n| PER | a person |\n| ORG | an org |\n"
        rep = tg.gate(spec, self._SEED, "gt_entities", "ner")
        assert rep.coverage["checked"] is False and rep.separability["checked"] is False
        assert rep.decision == "proceed"


class TestNerSeedTypes:
    """[NER] the seed's entity types are compared exactly, as the job and the scorer do."""

    _NER = (
        "# NER\n## Label Set\n| Label | Definition |\n|---|---|\n"
        "| PER | a person |\n| ORG | an organization |\n| LOC | a place |\n"
    )

    @staticmethod
    def _issues(rep):
        return [i["type"] for i in rep.to_json().get("issues", [])]

    def test_seed_type_missing_is_flagged(self):
        rows = [{"text": "x", "gt_entities": [{"type": "DATE", "text": "x"}]}]
        rep = tg.gate(self._NER, rows, "gt_entities", "ner")
        assert "seed_types_missing_from_label_set" in self._issues(rep)

    def test_default_gt_field_reads_ner_gold(self):
        # gt_field left at its default: an NER call reads gt_entities, so the seed-type
        # check runs (it used to read gt_label and silently skip it).
        rows = [{"text": "x", "gt_entities": [{"type": "DATE", "text": "x"}]}]
        rep = tg.gate(self._NER, rows, task="ner")
        assert "seed_types_missing_from_label_set" in self._issues(rep), self._issues(rep)

    def test_default_gt_field_is_gt_label_for_classification(self):
        spec = "## Label Set\n| Label | Definition |\n|---|---|\n| a | A |\n| b | B |\n"
        rows = [{"text": "x", "gt_label": "c"}]
        assert tg.gate(spec, rows).to_json() == tg.gate(spec, rows, "gt_label").to_json()

    def test_misc_entity_type_is_not_absence_defined(self):
        # CoNLL's MISC is a real entity type with positive spans; the absence check is
        # off for NER, and a classification spec with the same table still flags it.
        spec = self._NER + "| MISC | any other named entity |\n"
        rows = [{"text": "Anna", "gt_entities": [{"type": "PER", "text": "Anna"}]}]
        rep = tg.gate(spec, rows, task="ner")
        assert rep.decision == "proceed", self._issues(rep)
        assert "absence_defined_class" not in self._issues(rep)
        assert rep.absence_classes == []
        cls = tg.gate(spec, [], task="classification")
        assert "absence_defined_class" in self._issues(cls)
        assert cls.absence_classes == ["MISC"]

    def test_rare_type_unseen_in_seed_is_not_flagged(self):
        rows = [{"text": "Anna", "gt_entities": [{"type": "PER", "text": "Anna"}]}]
        rep = tg.gate(self._NER, rows, "gt_entities", "ner")
        assert rep.decision == "proceed", self._issues(rep)

    def test_seed_gold_as_json_string_is_checked(self):
        # score.scorers.span_multiset parses a JSON-string entity list (a CSV seed, or a
        # stringified JSONL column), so the gate reads it too.
        rows = [{"text": "x", "gt_entities": json.dumps([{"type": "DATE", "text": "x"}])}]
        rep = tg.gate(self._NER, rows, "gt_entities", "ner")
        assert "seed_types_missing_from_label_set" in self._issues(rep), self._issues(rep)

    def test_malformed_json_string_gold_is_skipped(self):
        rows = [{"text": "x", "gt_entities": "[{not json"}]
        rep = tg.gate(self._NER, rows, "gt_entities", "ner")
        assert rep.decision == "proceed", self._issues(rep)

    def test_seed_type_case_differs_from_label_set(self):
        # The job keeps a span only when its type is in the Label Set (exact), and the
        # scorer compares (type, text) case-sensitively, so gold "per" against a Label Set
        # "PER" scores every span as a miss.
        rows = [{"text": "Anna", "gt_entities": [{"type": "per", "text": "Anna"}]}]
        rep = tg.gate(self._NER, rows, "gt_entities", "ner")
        assert rep.decision != "proceed", self._issues(rep)
        (issue,) = rep.issues
        assert issue["type"] == "seed_types_missing_from_label_set"
        assert issue["classes"] == ["per"] and "differ only in case" in issue["detail"]

    def test_unicode_seed_types(self):
        spec = "## Label Set\n| Label | Definition |\n|---|---|\n| \u4eba\u7269 | p |\n"
        rows = [{"text": "x", "gt_entities": [{"type": "\u7d44\u7e54", "text": "x"}]}]
        rep = tg.gate(spec, rows, "gt_entities", "ner")
        assert "seed_types_missing_from_label_set" in self._issues(rep)

    @pytest.mark.parametrize(
        "gold", [None, [], [None, 3, "PER"], [{"type": None}], [{"text": "a"}], {}]
    )
    def test_malformed_seed_gold_does_not_crash(self, gold):
        rep = tg.gate(self._NER, [{"text": "x", "gt_entities": gold}], "gt_entities", "ner")
        assert rep.decision == "proceed", self._issues(rep)

    def test_type_headed_tiebreaker_table_is_flagged_not_under_heading(self):
        # "Type" is a LABEL_HEADER_WORDS entry, so a "| Type | When |" tie-breaker table is
        # read as the label set by both the SDK and the job; the gate says so.
        spec = (
            "# NER\n## Tie-breakers\n| Type | When |\n|---|---|\n"
            "| ORG | a company named after a person |\n"
        )
        rep = tg.gate(spec, [], "gt_entities", "ner")
        assert "label_set_not_under_heading" in self._issues(rep)

    def test_deeply_nested_json_string_gold_is_skipped(self):
        # json.loads raises RecursionError, not ValueError, on a pathologically nested
        # string; the gate skips the row instead of crashing.
        rows = [{"text": "x", "gt_entities": "[" * 100000}]
        rep = tg.gate(self._NER, rows, "gt_entities", "ner")
        assert rep.decision == "proceed", self._issues(rep)

    def test_an_entity_with_no_text_is_skipped(self):
        # score.scorers.span_multiset drops an entity with no text, so its type is not
        # a seed type the Label Set must list.
        for ent in ({"type": "DATE"}, {"type": "DATE", "text": "  "}, {"type": "DATE", "text": 3}):
            rows = [{"text": "x", "gt_entities": [ent, {"type": "PER", "text": "Ana"}]}]
            rep = tg.gate(self._NER, rows, "gt_entities", "ner")
            assert rep.decision == "proceed", (ent, self._issues(rep))
        rows = [{"text": "x", "gt_entities": [{"type": "DATE", "text": "May"}]}]
        assert "seed_types_missing_from_label_set" in self._issues(
            tg.gate(self._NER, rows, "gt_entities", "ner")
        )

    def test_whitespace_around_a_seed_type_is_trimmed(self):
        rows = [{"gt_entities": [{"type": " PER ", "text": "A"}]}]
        assert tg.gate(self._NER, rows, "gt_entities", "ner").decision == "proceed"

    def test_bold_label_set_names_match_an_exact_seed_type(self):
        spec = "## Label Set\n| Label | Definition |\n|---|---|\n| **PER** | p |\n"
        rows = [{"gt_entities": [{"type": "PER", "text": "A"}]}]
        assert tg.gate(spec, rows, "gt_entities", "ner").decision == "proceed"

    def test_json_string_dict_gold_is_skipped(self):
        rows = [{"gt_entities": json.dumps({"type": "DATE", "text": "x"})}]
        assert tg.gate(self._NER, rows, "gt_entities", "ner").decision == "proceed"

    def test_mixed_case_only_and_missing_types_detail(self):
        rows = [{"gt_entities": [{"type": "per", "text": "a"}, {"type": "DATE", "text": "d"}]}]
        rep = tg.gate(self._NER, rows, "gt_entities", "ner")
        (issue,) = [i for i in rep.issues if i["type"] == "seed_types_missing_from_label_set"]
        assert issue["classes"] == ["DATE", "per"]
        assert "['per'] differ only in case" in issue["detail"]

    def test_classification_gate_unchanged_by_case(self):
        spec = "### Label Set\n| Label | Definition |\n|---|---|\n| AGREE | a |\n| DISAGREE | d |\n"
        rep = tg.gate(spec, None, "label", "classification", labels=["agree", "disagree"])
        assert "label_set_mismatch" not in self._issues(rep)

    def test_check_spec_label_set_is_exact_for_ner(self):
        r = tg.check_spec_label_set(self._NER, task="ner", labels=["per", "ORG", "LOC"])
        assert not r["ok"] and r["missing"] == ["per"] and r["unexpected"] == ["PER"]
        rep = tg.gate(self._NER, None, "gt_entities", "ner", labels=["per", "ORG", "LOC"])
        assert "label_set_mismatch" in self._issues(rep)

    def test_check_spec_label_set_stays_case_insensitive_for_classification(self):
        spec = "### Label Set\n| Label | Definition |\n|---|---|\n| AGREE | a |\n| DISAGREE | d |\n"
        r = tg.check_spec_label_set(spec, task="classification", labels=["agree", "disagree"])
        assert r["ok"], r
