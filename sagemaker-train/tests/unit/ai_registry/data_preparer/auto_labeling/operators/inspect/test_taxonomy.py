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
        spec = "## Metrics\n| m | v |\n|---|---|\n| Acc | 0.9 |\n| acc | again |\n"
        assert tg.parse_label_set(spec) == [("Acc", "0.9")]
        assert tg.parse_label_set(None) == []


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
        # Review of #6636 and CR-330577882: any table under the heading is read before plain
        # items, in the SDK and in the job, so a note bullet never replaces the table.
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
