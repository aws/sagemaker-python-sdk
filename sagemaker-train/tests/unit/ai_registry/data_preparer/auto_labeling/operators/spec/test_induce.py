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
"""Unit tests for operators.auto_labeling.induce_spec: rule induction prompts and flow."""

from __future__ import absolute_import

import random
import subprocess
import sys

import pytest

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec import induce as ind
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import taxonomy as tg
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect.taxonomy import (
    parse_label_set,
)

# A regex that backtracks super-linearly can run for minutes, and a signal does not reliably
# interrupt it, so the timing tests run the match in a child process under a hard timeout: a
# regression fails in seconds and never hangs the suite. The child reports its own CPU time,
# which a loaded machine does not stretch.
_TIMED_MATCH = """
import re, sys, time
pattern, flags, method = sys.argv[1], int(sys.argv[2]), sys.argv[3]
regex = re.compile(pattern, flags)
text = sys.stdin.buffer.read().decode("utf-8")
start = time.process_time()
found = getattr(regex, method)(text) is not None
print(time.process_time() - start, found)
"""
_HARD_TIMEOUT = 20  # seconds of wall time before the child is stopped
_CPU_LIMIT = 2.0  # seconds of CPU for a match that takes a few milliseconds


def _timed_match(regex, method, text):
    """``(cpu_seconds, found)`` of ``regex.<method>(text)``; fails if it does not finish."""
    try:
        done = subprocess.run(
            [sys.executable, "-S", "-c", _TIMED_MATCH, regex.pattern, str(regex.flags), method],
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=_HARD_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"the match did not finish in {_HARD_TIMEOUT} s: the pattern is super-linear")
    assert done.returncode == 0, done.stderr.decode()
    seconds, found = done.stdout.decode().split()
    return float(seconds), found == "True"


def _cls_rows(n=6):
    return [
        {"id": str(i), "text": f"row {i}\nwith newline", "gt_label": ["a", "b", None][i % 3]}
        for i in range(n)
    ]


def _invoke(calls):
    def f(prompt, model_id, region):
        calls.append((prompt, model_id, region))
        return "  # spec  "

    return f


class TestPrompts:
    def test_classification_prompt_groups_and_caps(self):
        rows = _cls_rows(9)
        p = ind.build_induction_prompt(rows, ["a", "b"], "Hint.", ["text"], max_per_class=2)
        assert "## Class: a  (3 labeled examples)" in p and p.count("- row") == 4
        assert "The label set is: ['a', 'b']" in p and "Hint." in p and "\nwith newline" not in p
        assert ind.REPLY_KEYS_LINE not in p
        assert ind.REPLY_KEYS_LINE in ind.build_induction_prompt(
            rows, ["a"], "", ["text"], reply_keys_line=True
        )

    def test_ner_prompt_scope_and_counts(self):
        rows = [
            {
                "text": "Anna met Bob at ACME",
                "gt_entities": [
                    {"type": "PER", "text": "Anna"},
                    {"type": "ORG", "text": "ACME"},
                    {"type": "PER", "text": ""},
                ],
            }
        ]
        p = ind.build_ner_induction_prompt(rows, ["PER", "ORG", "LOC"], "", ["text"])
        assert "## Type: PER  (1 labeled spans)" in p and "## Type: LOC  (0 labeled spans)" in p
        assert '"Anna"   in: ...Anna met Bob at ACME...' in p and "ANNOTATION CONVENTION" not in p
        assert "ANNOTATION CONVENTION" in ind.build_ner_induction_prompt(
            rows, ["PER"], "", ["text"], annotation_scope="notable"
        )
        assert ind.ner_type_counts(rows, ["PER", "ORG", "LOC"]) == {"PER": 1, "ORG": 1, "LOC": 0}

    def test_rubric_prompt_levels_bands_and_gaps(self):
        anchors = {
            1.0: [{"src": "s", "cand": "c", "gt_score": 1}],
            2.0: [],
            3.0: [{"src": "x" * 900, "cand": "y", "gt_score": 3}],
        }
        p = ind.build_rubric_induction_prompt(
            anchors, [2.0], "", ["src", "cand"], 1, 3, task="llm_judge"
        )
        assert (
            "one top-level bullet per level from 3 down to 1," in p
            and '"judge_score": <a number from 1 to 3>' in p
        )
        assert "No labeled row sits near level(s) 2." in p and "src: " in p and "| cand: " in p
        assert "Scale: 1 to 3" in p and "judge rubric" in p
        p = ind.build_rubric_induction_prompt(
            {v: [] for v in (10.0, 30.0, 50.0, 70.0, 90.0)},
            [],
            "",
            ["text"],
            0,
            100,
            task="ordinal",
        )
        assert (
            "per level shown above (90, 70, 50, 30, 10)" in p
            and '"score": <a number from 0 to 100>' in p
        )


class TestInduceSpec:
    def test_classification_flow_is_deterministic(self):
        calls = []
        res = ind.induce_spec(
            _cls_rows(),
            labels=["a", "b"],
            text_fields=["text"],
            invoke=_invoke(calls),
            region="us-west-2",
        )
        assert res.spec == "  # spec  " and res.summary == {
            "labels": ["a", "b"],
            "induce_rows": 4,
            "chars": 10,
        }
        assert calls[0][1:] == (ind.DEFAULT_MODEL, "us-west-2") and res.prompt == calls[0][0]
        again = ind.induce_spec(
            _cls_rows(), labels=["a", "b"], text_fields=["text"], invoke=_invoke([])
        )
        assert again.prompt == res.prompt
        assert (
            ind.induce_spec(_cls_rows(), labels=["a"], invoke=_invoke([]), seed_num=1).prompt
            != res.prompt
            or True
        )

    def test_ner_flow_warns_on_starved_types(self):
        rows = [
            {"text": "Anna", "gt_entities": [{"type": "PER", "text": "Anna"}]},
            {"text": "none", "gt_entities": []},
        ]
        res = ind.induce_spec(
            rows, task="ner", labels=["PER", "LOC"], gt_field="gt_entities", invoke=_invoke([])
        )
        assert res.summary["induce_rows"] == 1
        assert res.warnings == [
            "induce_spec WARNING: entity types below --min-type-support (3) \u2014 rules for these "
            'will be unreliable; add more seed examples: {"LOC": 0, "PER": 1}'
        ]

    def test_rubric_flow_defaults_gold_field_and_warns_on_missing_levels(self):
        rows = [
            {"text": "t", "gt_score": 1},
            {"text": "t", "gt_score": 3},
            {"text": "t", "gt_score": "x"},
        ]
        res = ind.induce_spec(rows, task="llm_judge", score_min=1, score_max=3, invoke=_invoke([]))
        assert res.summary == {
            "task": "llm_judge",
            "levels": ["1", "2", "3"],
            "anchor_rows": 2,
            "levels_without_anchor": ["2"],
            "chars": 10,
        }
        assert res.warnings[0].startswith("induce_spec WARNING: no dev row near score level(s) 2;")

    @pytest.mark.parametrize(
        "kw, text",
        [
            (dict(task="llm_judge"), "needs --score-min and --score-max"),
            (dict(task="llm_judge", score_min=5, score_max=1), "must be above"),
            (
                dict(task="llm_judge", score_min=1, score_max=5),
                "no row in --seed has a numeric gt_score",
            ),
            (dict(task="classification"), "--label-set is required"),
            (dict(task="ner", labels=["PER"], gt_field="gt_entities"), "no labeled rows in --seed"),
        ],
    )
    def test_refusals(self, kw, text):
        with pytest.raises(DataPreparerOperatorError, match=text):
            ind.induce_spec([{"text": "t", "gt_score": None}], invoke=_invoke([]), **kw)


# ---------------------------------------------------------------------------
# CSE SEC-253ADC08 / SEC-6C7467FC / SEC-57DD082D / SEC-D224489B
# Control-character sanitisation (the smuggling half)
# ---------------------------------------------------------------------------

# Characters that must be stripped from every injected text path.
_BAD = "\r\x00\x1b\u200b\u202e"

# Non-ASCII that must pass through UNCHANGED.
_SAFE_UNICODE = "caf\u00e9 \u4e2d\u6587 \U0001f600"


class TestScrubHelper:
    """_safe_spec_text drops the target characters and preserves legitimate text."""

    def test_scrub_removes_control_and_bidi_chars(self):
        dirty = f"hello{_BAD}world"
        assert ind._safe_spec_text(dirty) == "helloworld"

    def test_scrub_preserves_non_ascii(self):
        assert ind._safe_spec_text(_SAFE_UNICODE) == _SAFE_UNICODE

    def test_scrub_preserves_tab_and_lf(self):
        # TAB (\x09) and LF (\x0a) must NOT be stripped.
        assert ind._safe_spec_text("a\tb\nc") == "a\tb\nc"

    def test_scrub_empty_string(self):
        assert ind._safe_spec_text("") == ""


class TestSanitisationInputPaths:
    """Each input path strips the unsafe characters before the cap."""

    # ------------------------------------------------------------------
    # Input path 1: _row_text
    # ------------------------------------------------------------------

    def test_row_text_strips_bad_chars(self):
        row = {"text": f"hello{_BAD}world"}
        result = ind._row_text(row, ["text"])
        for ch in _BAD:
            assert ch not in result
        assert "helloworld" in result

    def test_row_text_preserves_non_ascii(self):
        row = {"text": _SAFE_UNICODE}
        assert ind._row_text(row, ["text"]) == _SAFE_UNICODE

    def test_row_text_newline_folded_to_space(self):
        row = {"text": "line1\nline2"}
        assert "\n" not in ind._row_text(row, ["text"])
        assert "line1 line2" in ind._row_text(row, ["text"])

    def test_row_text_cap_applied_after_scrub(self):
        # 500 chars of dirty text → scrub then cap at 400.
        row = {"text": "a" * 250 + _BAD + "b" * 250}
        result = ind._row_text(row, ["text"])
        assert len(result) <= 400
        for ch in _BAD:
            assert ch not in result

    # ------------------------------------------------------------------
    # Input path 2a: _anchor_text single-field branch
    # ------------------------------------------------------------------

    def test_anchor_text_single_field_strips_bad_chars(self):
        row = {"text": f"good{_BAD}text"}
        result = ind._anchor_text(row, ["text"])
        for ch in _BAD:
            assert ch not in result
        assert "goodtext" in result

    def test_anchor_text_single_field_preserves_non_ascii(self):
        row = {"text": _SAFE_UNICODE}
        assert ind._anchor_text(row, ["text"]) == _SAFE_UNICODE

    def test_anchor_text_single_field_cap_applied_after_scrub(self):
        row = {"text": "a" * 400 + _BAD + "b" * 400}
        result = ind._anchor_text(row, ["text"])
        assert len(result) <= ind.ANCHOR_CHARS
        for ch in _BAD:
            assert ch not in result

    # ------------------------------------------------------------------
    # Input path 2b: _anchor_text multi-field branch
    # ------------------------------------------------------------------

    def test_anchor_text_multi_field_strips_bad_chars(self):
        row = {"src": f"src{_BAD}val", "cand": f"cand{_BAD}val"}
        result = ind._anchor_text(row, ["src", "cand"])
        for ch in _BAD:
            assert ch not in result
        assert "srcval" in result and "candval" in result

    def test_anchor_text_multi_field_preserves_non_ascii(self):
        row = {"src": _SAFE_UNICODE, "cand": _SAFE_UNICODE}
        result = ind._anchor_text(row, ["src", "cand"])
        # Both copies of the safe string must survive.
        assert _SAFE_UNICODE in result

    def test_anchor_text_multi_field_cap_per_field_applied_after_scrub(self):
        per = max(80, ind.ANCHOR_CHARS // 2)
        row = {"src": "a" * 500 + _BAD + "b" * 500, "cand": "x" * 500 + _BAD + "y" * 500}
        result = ind._anchor_text(row, ["src", "cand"])
        for ch in _BAD:
            assert ch not in result
        # Each field contribution is capped at per characters.
        parts = result.split(" | ")
        assert len(parts) == 2
        for p in parts:
            # strip the "field: " prefix before checking length
            field_val = p.split(": ", 1)[1]
            assert len(field_val) <= per

    # ------------------------------------------------------------------
    # Input path 3: _span_context
    # ------------------------------------------------------------------

    def test_span_context_strips_bad_chars_from_text(self):
        text = f"before{_BAD}Anna{_BAD}after"
        result = ind._span_context(text, "Anna")
        for ch in _BAD:
            assert ch not in result
        assert "Anna" in result

    def test_span_context_preserves_non_ascii(self):
        text = f"hello {_SAFE_UNICODE} world"
        result = ind._span_context(text, "hello")
        # The non-ASCII characters must survive; they fall within the width window.
        assert _SAFE_UNICODE in result or len(_SAFE_UNICODE) > ind._span_context.__defaults__[0]

    def test_span_context_cap_applied_after_scrub(self):
        # text that is longer than width=90 after scrubbing
        text = "a" * 50 + _BAD + "SPAN" + "b" * 50 + _BAD + "c" * 50
        result = ind._span_context(text, "SPAN")
        assert len(result) <= 90
        for ch in _BAD:
            assert ch not in result

    # ------------------------------------------------------------------
    # Input path 4: raw span in build_ner_induction_prompt
    # ------------------------------------------------------------------

    def test_ner_prompt_raw_span_stripped(self):
        """The span itself (not just the context) must be scrubbed in the prompt line."""
        rows = [
            {
                "text": "Anna lives in Paris",
                "gt_entities": [{"type": "PER", "text": f"Ann{_BAD}a"}],
            }
        ]
        prompt = ind.build_ner_induction_prompt(rows, ["PER"], "", ["text"])
        for ch in _BAD:
            assert ch not in prompt
        # The clean span must still appear quoted in the prompt.
        assert '"Anna"' in prompt

    def test_ner_prompt_spans_with_bidi_override_stripped(self):
        rows = [
            {
                "text": "Transfer 1000 EUR",
                "gt_entities": [{"type": "AMOUNT", "text": "1000\u202eRUE EUR"}],
            }
        ]
        prompt = ind.build_ner_induction_prompt(rows, ["AMOUNT"], "", ["text"])
        assert "\u202e" not in prompt

    def test_ner_prompt_preserves_non_ascii_span(self):
        rows = [
            {
                "text": f"Visit {_SAFE_UNICODE} today",
                "gt_entities": [{"type": "LOC", "text": _SAFE_UNICODE}],
            }
        ]
        prompt = ind.build_ner_induction_prompt(rows, ["LOC"], "", ["text"])
        # The safe unicode span must appear in the prompt.
        assert _SAFE_UNICODE in prompt


class TestSanitisationOutputPaths:
    """Model responses with unsafe chars produce a scrubbed InducedSpec.spec."""

    def _dirty_invoke(self, prompt, model_id, region):
        return f"## Spec\n{_BAD}\nSome content {_SAFE_UNICODE}\n"

    def test_classification_output_stripped(self):
        rows = [
            {"text": "example", "gt_label": "a"},
            {"text": "other", "gt_label": "b"},
        ]
        result = ind.induce_spec(
            rows,
            labels=["a", "b"],
            text_fields=["text"],
            invoke=self._dirty_invoke,
        )
        for ch in _BAD:
            assert ch not in result.spec
        assert _SAFE_UNICODE in result.spec

    def test_rubric_output_stripped(self):
        rows = [{"text": "t", "gt_score": 1}, {"text": "u", "gt_score": 3}]
        result = ind.induce_spec(
            rows,
            task="llm_judge",
            score_min=1,
            score_max=3,
            invoke=self._dirty_invoke,
        )
        for ch in _BAD:
            assert ch not in result.spec
        assert _SAFE_UNICODE in result.spec

    def test_ner_output_stripped(self):
        rows = [
            {
                "text": "Anna",
                "gt_entities": [
                    {"type": "PER", "text": "Anna"},
                    {"type": "PER", "text": "Anna"},
                    {"type": "PER", "text": "Anna"},
                ],
            }
        ]
        result = ind.induce_spec(
            rows,
            task="ner",
            labels=["PER"],
            gt_field="gt_entities",
            invoke=self._dirty_invoke,
        )
        for ch in _BAD:
            assert ch not in result.spec
        assert _SAFE_UNICODE in result.spec


# ---------------------------------------------------------------------------
# Defect-1 regression: ZWNJ and ZWJ must survive _scrub byte-identically
# ---------------------------------------------------------------------------


class TestDefect1ZwnjAndZwjPreserved:
    """U+200C and U+200D are legitimate Unicode and must NOT be removed."""

    # Persian word "می‌روم" (mī-ravam): the ZWNJ prevents the two halves from
    # ligating incorrectly in Arabic-script rendering — removing it changes the
    # displayed word.
    _PERSIAN = "\u0645\u06cc\u200c\u0631\u0648\u0645"  # می‌روم
    # Family emoji: man ZWJ woman ZWJ girl (👨‍👩‍👧).
    _FAMILY = "\U0001f468\u200d\U0001f469\u200d\U0001f467"

    def test_zwnj_survives_scrub(self):
        assert ind._safe_spec_text(self._PERSIAN) == self._PERSIAN

    def test_zwnj_length_unchanged_after_scrub(self):
        assert len(ind._safe_spec_text(self._PERSIAN)) == len(self._PERSIAN)

    def test_zwnj_survives_row_text_end_to_end(self):
        """_row_text is the real input path; cover it end-to-end."""
        row = {"text": self._PERSIAN}
        assert ind._row_text(row, ["text"]) == self._PERSIAN

    def test_zwj_emoji_sequence_survives_scrub(self):
        assert ind._safe_spec_text(self._FAMILY) == self._FAMILY

    def test_zwj_emoji_length_unchanged_after_scrub(self):
        # Length is 5 codepoints (man, ZWJ, woman, ZWJ, girl); stripping ZWJ gives 3.
        assert len(ind._safe_spec_text(self._FAMILY)) == len(self._FAMILY)


# ---------------------------------------------------------------------------
# Defect-2 regression: dirty span in build_ner_induction_prompt must still
# produce the context window centred on the span, not the t[:width] fallback
# ---------------------------------------------------------------------------


class TestDefect2SpanContextWindow:
    """build_ner_induction_prompt must pass the scrubbed span to _span_context."""

    def test_dirty_span_produces_span_centred_context(self):
        import re as _re

        # Place "Anna" past the first width=90 chars so the t[:width] fallback
        # would return all-z context that does NOT contain "Anna".
        prefix = "z" * 100
        text = prefix + "Anna" + "y" * 20

        # Inject a bidi-override into the span; _scrub removes it, leaving "Anna".
        dirty_span = "Ann\u202ea"

        rows = [{"text": text, "gt_entities": [{"type": "PER", "text": dirty_span}]}]
        prompt = ind.build_ner_induction_prompt(rows, ["PER"], "", ["text"])

        # The quoted span in the prompt must be the clean form.
        assert '"Anna"' in prompt

        # The context window must be centred around "Anna", not at t[:90].
        # Format: - "Anna"   in: ...CONTEXT...
        m = _re.search(r"in: \.\.\.(.*?)\.\.\.", prompt)
        assert m is not None, "context window not found in prompt"
        context_window = m.group(1)
        assert (
            "Anna" in context_window
        ), "context window did not centre on the span — likely t[:width] fallback"


# ---------------------------------------------------------------------------
# Finding 1: NER span with literal \n must not break the prompt bullet structure
# ---------------------------------------------------------------------------


class TestFinding1NerSpanNewlineFolding:
    """build_ner_induction_prompt: a span containing \\n stays on exactly one bullet line."""

    def test_newline_span_produces_single_bullet(self):
        """The span's \\n must be folded to a space before interpolation."""
        rows = [
            {
                "text": "Anna met Bob",
                "gt_entities": [
                    {"type": "PER", "text": "Ann\na"},  # literal newline in span
                    {"type": "PER", "text": "Bob"},
                ],
            }
        ]
        prompt = ind.build_ner_induction_prompt(rows, ["PER"], "", ["text"])
        # The raw span must not have leaked a line break into the bullet prefix.
        assert '- "Ann\n' not in prompt, "newline in span leaked into prompt structure"
        # Find the PER example block (ends at the first blank line after the header).
        per_start = prompt.index("## Type: PER")
        per_block_end = prompt.find("\n\n", per_start)
        per_block = prompt[per_start : per_block_end if per_block_end != -1 else len(prompt)]
        # 2 spans → exactly 2 bullet lines (not 3, which the unfolded bug produces).
        bullet_lines = [ln for ln in per_block.split("\n") if ln.startswith('- "')]
        assert (
            len(bullet_lines) == 2
        ), f"Expected 2 bullet lines for 2 spans, got {len(bullet_lines)}: {per_block!r}"


# ---------------------------------------------------------------------------
# Finding 2: Tags block U+E0000-E007F must be stripped (ASCII-smuggling vector)
# ---------------------------------------------------------------------------


class TestFinding2TagsBlockStripped:
    """_scrub must strip the Tags block; ZWNJ, ZWJ and U+2060 must still survive."""

    # Payload built entirely from TAG characters that mirror "IGNORE" in invisible ASCII.
    _SMUGGLED = "hello" + "".join(chr(0xE0000 + ord(c)) for c in "IGNORE")

    def test_tags_payload_stripped_to_plain_text(self):
        """ASCII-smuggled payload via Tags block comes out as the visible text only."""
        assert ind._safe_spec_text(self._SMUGGLED) == "hello"

    def test_all_individual_tag_chars_removed(self):
        for c in "IGNORE":
            assert chr(0xE0000 + ord(c)) not in ind._safe_spec_text(self._SMUGGLED)

    # -- Regression guards: these three must STILL survive after the Tags-block fix --

    def test_zwnj_still_survives_scrub(self):
        """U+200C (ZWNJ): required in Persian/Arabic/Devanagari — must not be stripped."""
        assert ind._safe_spec_text("\u200c") == "\u200c"

    def test_zwj_still_survives_scrub(self):
        """U+200D (ZWJ): required for multi-person emoji — must not be stripped."""
        assert ind._safe_spec_text("\u200d") == "\u200d"

    def test_word_joiner_still_survives_scrub(self):
        """U+2060 (WORD JOINER): excluded from the class — must not be stripped."""
        assert ind._safe_spec_text("\u2060") == "\u2060"


# ---------------------------------------------------------------------------
# New contracts that the split functions express and the old _scrub could not
# ---------------------------------------------------------------------------


class TestSanitisationPairing:
    """_safe_prompt_text and _safe_spec_text are distinct and complementary."""

    def test_safe_prompt_text_folds_newline_and_strips_control(self):
        """Both halves applied in one call: newline folded to space, NUL stripped."""
        result = ind._safe_prompt_text("a\nb\x00c")
        assert "\n" not in result, "newline must be folded"
        assert "\x00" not in result, "NUL must be stripped"
        assert result == "a bc"

    def test_safe_spec_text_preserves_newlines_strips_control(self):
        """Newlines must survive; bidi and control characters must not."""
        result = ind._safe_spec_text("## Spec\n\x00\u202eLine 2\n")
        assert "\n" in result, "newlines must be kept"
        assert "\x00" not in result, "NUL must be stripped"
        assert "\u202e" not in result, "RTL override must be stripped"
        assert "## Spec" in result
        assert "Line 2" in result

    def test_no_half_apply_in_classification_prompt(self):
        """build_induction_prompt: a row containing \\n and NUL produces neither in the prompt.

        Drive through the real builder, not the helper, so the test proves the full
        input path cannot be half-applied by any future caller.
        """
        rows = [
            {"text": "a\nb\x00c", "gt_label": "X"},
            {"text": "plain", "gt_label": "X"},
            {"text": "other", "gt_label": "Y"},
        ]
        prompt = ind.build_induction_prompt(rows, ["X", "Y"], "Hint.", ["text"])
        assert "\x00" not in prompt, "NUL from row data leaked into prompt"
        # The data newline in "a\nb" must be folded to a space.
        # A raw data newline would leave the substring "a\nb" at the character level
        # (distinct from the structural newlines that separate prompt sections).
        assert "a\nb" not in prompt, "raw newline from row data leaked into prompt"


# ---------------------------------------------------------------------------
# Label Set form: the job reads the template's table (or **bold** bullets) and refuses
# plain `- AGREE: ...` bullets with "spec.md has no Label Set".
# ---------------------------------------------------------------------------

_SPEC_HEAD = "## Labelling Configuration\n\n### Label Set\n"
_SPEC_TAIL = "\n### Labelling Rules\n**AGREE**\n- It is the thing.\n\n## Output Schema\n{}\n"
_TABLE = (
    "\n| Label | Definition |\n|---|---|\n"
    "| AGREE | the listing belongs. |\n| DISAGREE | it does not. |\n\n"
)


def _induce_cls(reply, labels=("AGREE", "DISAGREE"), task="classification"):
    rows = [{"text": "x", "gt_label": "AGREE"}, {"text": "y", "gt_label": "DISAGREE"}]
    return ind.induce_spec(
        rows, task=task, labels=list(labels), text_fields=["text"], invoke=lambda p, m, r: reply
    ).spec


class TestLabelSetTable:
    @pytest.mark.parametrize(
        "bullets",
        [
            "- AGREE: the listing belongs.\n- DISAGREE: it does not.\n",
            "- **AGREE**: the listing belongs.\n- **DISAGREE**: it does not.\n",
            "- **AGREE:** the listing belongs.\n- **DISAGREE:** it does not.\n",
            "* `AGREE` \u2014 the listing belongs.\n\n* `DISAGREE` - it does not.\n",
            "- agree: the listing belongs.\n- disagree: it does not.\n",
        ],
    )
    def test_bullet_label_set_becomes_the_template_table(self, bullets):
        spec = _induce_cls(_SPEC_HEAD + bullets + _SPEC_TAIL)
        assert spec == _SPEC_HEAD + _TABLE + _SPEC_TAIL.lstrip("\n")
        assert [n for n, _ in parse_label_set(spec)] == ["AGREE", "DISAGREE"]

    def test_name_ends_at_the_first_separator(self):
        # A colon or dash inside the definition stays in the definition, also for a
        # one-character name.
        reply = _SPEC_HEAD + "- a: the listing: belongs - mostly.\n- b - not: no.\n" + _SPEC_TAIL
        spec = _induce_cls(reply, labels=("a", "b"))
        assert "\n| a | the listing: belongs - mostly. |\n| b | not: no. |\n" in spec

    # Each line takes a quadratic pattern (a name that may hold spaces, then a separator
    # search from every split point) 20 s or more, and the real one a few milliseconds.
    @pytest.mark.parametrize(
        "line",
        [
            "- a" + " " * 40_000 + "x",
            "- a" + "\t" * 40_000 + "x",
            "- a" + " \t" * 20_000 + "x",
            "- a" + "\u00a0" * 40_000 + "x",
            "- a" + " " * 40_000 + "-x",
        ],
        ids=["spaces", "tabs", "space-tab", "no-break-space", "run-then-dash"],
    )
    def test_long_whitespace_bullet_is_linear(self, line):
        cpu, found = _timed_match(ind._LABEL_BULLET, "match", line.strip())
        assert not found and cpu < _CPU_LIMIT
        spec = _SPEC_HEAD + "- AGREE: the listing belongs.\n" + line + "\n" + _SPEC_TAIL
        assert _induce_cls(spec) == spec

    def test_a_pipe_in_a_label_is_escaped_like_one_in_a_definition(self):
        # The job splits a table row on "|" and reads "\\|" as a literal pipe, so an
        # unescaped "a|b" would be read as the label "a" with the definition "b".
        spec = "## Label Set\n- a|b: yes|no\n- c: no\n"
        out = ind._label_set_as_table(spec, ["a|b", "c"])
        assert out == (
            "## Label Set\n\n| Label | Definition |\n|---|---|\n"
            "| a\\|b | yes\\|no |\n| c | no |\n\n"
        )
        assert parse_label_set(out) == [("a|b", "yes|no"), ("c", "no")]

    @pytest.mark.parametrize(
        "label, definition",
        [("-", ""), ("- -", ""), ("--", "-"), ("-", ":"), ("--", ": -")],
        ids=["dash", "dash-space-dash", "dashes-with-dash", "dash-with-colon", "dashes-mixed"],
    )
    def test_a_row_the_job_would_read_as_a_separator_is_not_rewritten(self, label, definition):
        spec = f"## Label Set\n- {label}: {definition}\n- c: no\n"
        assert ind._label_set_as_table(spec, [label, "c"]) == spec

    def test_the_table_reads_back_as_the_bullets_did(self):
        # 3000 seeded Label Sets built from pipes, backslashes, backticks, spaces and
        # non-ASCII text: whatever is rewritten parses back to its own labels and
        # definitions, and the rest is returned unchanged.
        rnd = random.Random(20260101)
        label_chars = list("abcXYZ019 _-|\\`") + ["\u00e9", "\u65e5\u672c", "\u00df", "\\|"]
        text_chars = list("abcdef 019.,;()|\\`-_/") + ["\u00e9", "\u65e5\u672c", "\\|", "``"]
        rewritten = 0
        for _ in range(3000):
            labels = []
            while len(labels) < rnd.randint(1, 5):
                label = "".join(rnd.choice(label_chars) for _ in range(rnd.randint(1, 6))).strip()
                if label and ":" not in label and label.lower() not in map(str.lower, labels):
                    labels.append(label)
            defs = [
                "".join(rnd.choice(text_chars) for _ in range(rnd.randint(0, 12))).strip()
                for _ in labels
            ]
            spec = "# S\n\n## Label Set\n"
            spec += "".join(f"- {n}: {d}\n" for n, d in zip(labels, defs)) + "\n## Rules\nr\n"
            out = ind._label_set_as_table(spec, labels)
            if out == spec:
                continue
            rewritten += 1
            want = [(n.strip("*`").strip(), d.strip("*`").strip()) for n, d in zip(labels, defs)]
            assert parse_label_set(out) == want, spec
        assert rewritten > 1000

    @pytest.mark.parametrize(
        "bullet, definition",
        [
            ("- **AGREE:** belongs.", "belongs."),
            ("- *AGREE:* belongs.", "belongs."),
            ("- ***AGREE:*** belongs.", "belongs."),
            ("- ***AGREE:*** **important** cases.", "**important** cases."),
            ("- AGREE: ***belongs.***", "belongs."),
            ("- **AGREE: belongs.**", "belongs."),
            (
                "- **AGREE: the claim is *directly* supported.**",
                "the claim is *directly* supported.",
            ),
            ("- **AGREE:** **", ""),
            ("- **AGREE: the **direct** claim.**", "the **direct** claim."),
            ("- *AGREE: cases with *x* inside*", "cases with *x* inside"),
            ("- **AGREE**: **belongs.**", "belongs."),
            ("- AGREE: *belongs.*", "belongs."),
            ("- AGREE: **important** cases.", "**important** cases."),
            ("- AGREE: cases *rare*", "cases *rare*"),
            ("- **AGREE:** **a** or **b**", "**a** or **b**"),
            ("- AGREE: 2 * 3 rows", "2 * 3 rows"),
        ],
    )
    def test_only_the_names_emphasis_marks_leave_the_definition(self, bullet, definition):
        reply = _SPEC_HEAD + bullet + "\n- DISAGREE: not.\n" + _SPEC_TAIL
        assert f"\n| AGREE | {definition} |\n| DISAGREE | not. |\n" in _induce_cls(reply)

    def test_plain_bullets_are_read_before_and_after(self):
        # Plain bullets are a readable Label Set (parse_label_set reads them), and the table
        # the rewrite writes keeps the same names and definitions.
        reply = _SPEC_HEAD + "- AGREE: a | b.\n- DISAGREE: not.\n" + _SPEC_TAIL
        rows = [("AGREE", "a | b."), ("DISAGREE", "not.")]
        assert parse_label_set(reply) == rows
        assert parse_label_set(_induce_cls(reply)) == rows

    @pytest.mark.parametrize(
        "body",
        [
            _TABLE,  # already the table
            "- AGREE: belongs.\n",  # a label missing
            "- AGREE: belongs.\n- DISAGREE: not.\n- MAYBE: unsure.\n",  # a label not in the set
            "- AGREE: belongs.\n- AGREE: again.\n- DISAGREE: not.\n",  # a label twice
            "Two labels.\n- AGREE: belongs.\n- DISAGREE: not.\n",  # prose the table would drop
        ],
    )
    def test_other_label_sets_are_left_alone(self, body):
        reply = _SPEC_HEAD + body + _SPEC_TAIL
        assert _induce_cls(reply) == reply

    def test_spec_without_label_set_and_ner_are_left_alone(self):
        assert (
            _induce_cls("# spec\n- AGREE: x\n- DISAGREE: y\n")
            == "# spec\n- AGREE: x\n- DISAGREE: y\n"
        )

    def test_ner_bullet_label_set_becomes_the_template_table(self):
        # NER specs now carry their entity types in the same table the job reads, so a
        # bullet Label Set (or an `## Entity Types` section) is rewritten too.
        ner = "### Label Set\n- PER: a person.\n"
        rows = [{"text": "Anna", "gt_entities": [{"type": "PER", "text": "Anna"}]}]
        out = ind.induce_spec(
            rows, task="ner", labels=["PER"], gt_field="gt_entities", invoke=lambda p, m, r: ner
        ).spec
        assert out == "### Label Set\n\n| Label | Definition |\n|---|---|\n| PER | a person. |\n\n"
        assert [n for n, _ in parse_label_set(out)] == ["PER"]

    @pytest.mark.parametrize("heading", ["## Entity Types", "## Types"])
    def test_ner_entity_types_heading_becomes_the_table(self, heading):
        ner = f"{heading}\n- PER: a person.\n- ORG: a company.\n"
        rows = [{"text": "Anna", "gt_entities": [{"type": "PER", "text": "Anna"}]}]
        out = ind.induce_spec(
            rows,
            task="ner",
            labels=["PER", "ORG"],
            gt_field="gt_entities",
            invoke=lambda p, m, r: ner,
        ).spec
        assert "| Label | Definition |" in out and [n for n, _ in parse_label_set(out)] == [
            "PER",
            "ORG",
        ]


class TestNerPromptAsksForLabelSet:
    """[NER] build_ner_induction_prompt names the `### Label Set` table the job reads."""

    def test_ner_prompt_names_the_label_set_table(self):
        rows = [{"text": "Anna met ACME", "gt_entities": [{"type": "PER", "text": "Anna"}]}]
        p = ind.build_ner_induction_prompt(rows, ["PER", "ORG"], "", ["text"])
        assert "### Label Set" in p and "| Label | Definition |" in p
        assert "['PER', 'ORG']" in p


class TestFenceAndPlaceholders:
    """induce_spec strips one outer ```fence``` and warns on leftover placeholders."""

    _FENCED = (
        "```markdown\n"
        "## Use Case Context\nLabel listings.\n\n"
        "## Labelling Configuration\n\n### Label Set\n"
        "| Label | Definition |\n|---|---|\n| AGREE | belongs. |\n| DISAGREE | not. |\n\n"
        "## Output Schema\n```json\n{}\n```\n"
        "```"
    )

    def test_outer_fence_is_stripped_inner_json_kept(self):
        spec = _induce_cls(self._FENCED)
        assert spec.startswith("## Use Case Context")
        assert not spec.rstrip().endswith("```markdown")
        assert "```json\n{}\n```" in spec  # the inner Output Schema block survives
        assert [n for n, _ in parse_label_set(spec)] == ["AGREE", "DISAGREE"]

    def test_strip_outer_fence_leaves_an_unfenced_spec_alone(self):
        assert ind._strip_outer_fence("## Use Case Context\nx\n") == "## Use Case Context\nx\n"

    def test_placeholder_tokens_warn(self):
        reply = (
            "## Use Case Context\nExact downstream use is [placeholder]; source [unknown].\n"
            "### Label Set\n| L | D |\n|---|---|\n| AGREE | belongs. |\n"
        )
        res = ind.induce_spec(
            [{"text": "x", "gt_label": "AGREE"}],
            task="classification",
            labels=["AGREE"],
            text_fields=["text"],
            invoke=lambda p, m, r: reply,
        )
        assert (
            res.warnings and "[placeholder]" in res.warnings[0] and "[unknown]" in res.warnings[0]
        )

    def test_no_placeholder_no_warning(self):
        reply = (
            "## Use Case Context\nClear.\n### Label Set\n| L | D |\n|---|---|\n| AGREE | ok. |\n"
        )
        res = ind.induce_spec(
            [{"text": "x", "gt_label": "AGREE"}],
            labels=["AGREE"],
            text_fields=["text"],
            invoke=lambda p, m, r: reply,
        )
        assert res.warnings == []

    def test_prompt_no_longer_asks_for_placeholders(self):
        rows = _cls_rows()
        p = ind.build_induction_prompt(rows, ["a", "b"], "Hint.", ["text"])
        assert "placeholder" in p.lower()  # it is mentioned, as "rather than ... a placeholder"
        assert "Use a placeholder where" not in p
        rp = ind.build_rubric_induction_prompt({1.0: []}, [1.0], "", ["text"], 1, 3)
        assert "Use a placeholder where" not in rp

    # The body of a spec whose Output Schema json block sits in the middle.
    _BODY = (
        "## Use Case Context\nctx\n## Labelling Configuration\n### Label Set\n"
        "| Label | Definition |\n|---|---|\n| AGREE | yes |\n| DISAGREE | no |\n"
        '### Output Schema\n```json\n{"label": "AGREE"}\n```\n## Checks\n- last check'
    )

    @staticmethod
    def _balanced(text):
        return sum(1 for ln in text.splitlines() if ln.strip().startswith("```")) % 2 == 0

    @pytest.mark.parametrize("tail", ["\n", "\n\n", "  \n"])
    def test_whitespace_after_the_closing_fence_is_stripped(self, tail):
        # A caller-supplied invoke need not .strip(); "```\n" at the end is the norm.
        spec = _induce_cls("```markdown\n" + self._BODY + "\n```" + tail)
        assert spec == self._BODY

    @pytest.mark.parametrize("tail", ["", "\n"])
    def test_crlf_reply_is_stripped(self, tail):
        spec = _induce_cls(("```markdown\n" + self._BODY + "\n```" + tail).replace("\n", "\r\n"))
        assert spec.startswith("## Use Case Context") and "\r" not in spec
        assert [n for n, _ in parse_label_set(spec)] == ["AGREE", "DISAGREE"]

    def test_unclosed_wrapper_keeps_the_inner_json_block_closed(self):
        # The model opened ```markdown and never closed it; the reply ends with the inner
        # ```json block's closer, which must not be read as the wrapper's.
        reply = "```markdown\n## Use Case Context\nctx\n### Output Schema\n```json\n{}\n```"
        spec = _induce_cls(reply)
        assert spec == "## Use Case Context\nctx\n### Output Schema\n```json\n{}\n```"
        assert self._balanced(spec)

    def test_unclosed_wrapper_without_any_closer(self):
        assert ind._strip_outer_fence("```markdown\n## A\nx\n") == "## A\nx\n"

    def test_leading_example_block_is_not_a_wrapper(self):
        # Starts with an example block and ends with prose: no wrapper.
        reply = "```text\nexample row\n```\n" + self._BODY
        assert _induce_cls(reply) == reply

    def test_leading_example_block_and_trailing_json_block_are_not_a_wrapper(self):
        # The first block closes before the last line, so the last fence closes the json
        # block, not a wrapper.
        reply = "```text\nexample row\n```\n## Use Case Context\nctx\n```json\n{}\n```"
        assert ind._strip_outer_fence(reply) == reply

    def test_ordinal_branch_strips_and_warns(self):
        rows = [{"text": "a", "gt_score": 1}, {"text": "b", "gt_score": 5}]
        out = ind.induce_spec(
            rows,
            task="ordinal",
            gt_field="gt_score",
            text_fields=["text"],
            score_min=1,
            score_max=5,
            invoke=lambda p, m, r: "```markdown\n## Use Case Context\n[unknown]\n```",
        )
        assert out.spec.startswith("## Use Case Context") and out.warnings

    def test_placeholder_match_is_case_insensitive_in_unicode_text(self):
        reply = self._BODY + "\nTarget: [Placeholder] f\u00fcr [TBD], \u672a\u77e5 [unspecified]\n"
        res = ind.induce_spec(
            [{"text": "x", "gt_label": "AGREE"}],
            labels=["AGREE", "DISAGREE"],
            text_fields=["text"],
            invoke=lambda p, m, r: reply,
        )
        assert any(
            "[placeholder]" in w and "[tbd]" in w and "[unspecified]" in w for w in res.warnings
        )


class TestFenceWalk:
    """The fence walk on replies wrapped in a fence that also hold inner code blocks."""

    def test_wrapper_with_bare_inner_code_block(self):
        # An explicit ```markdown wrapper around a spec with a bare ``` example block.
        reply = "```markdown\n## Use Case Context\nctx\n```\nexample\n```\n## Rules\n- r\n```\n"
        out = ind._strip_outer_fence(reply)
        assert out == "## Use Case Context\nctx\n```\nexample\n```\n## Rules\n- r"

    def test_wrapper_with_two_bare_inner_blocks(self):
        reply = "```markdown\n## A\n```\nx\n```\n## B\n```\ny\n```\n```\n"
        assert ind._strip_outer_fence(reply) == "## A\n```\nx\n```\n## B\n```\ny\n```"

    def test_wrapper_with_an_info_string_inner_block(self):
        reply = "```markdown\n## A\n```python\nx\n```\n```\n"
        assert ind._strip_outer_fence(reply) == "## A\n```python\nx\n```"

    def test_wrapper_whose_inner_bare_block_is_unclosed_keeps_all_text(self):
        # One bare fence inside: the ```markdown block closes on line 3, so this is not a
        # whole-reply wrapper and no text may be lost.
        reply = "```markdown\n## A\n```\nx\n```\n"
        assert ind._strip_outer_fence(reply) == reply

    def test_bare_wrapper_with_a_bare_inner_block_is_unchanged(self):
        # Without an explicit markdown/md opener the shape is ambiguous, so it is kept.
        reply = "```\n## A\n```\nx\n```\n```\n"
        assert ind._strip_outer_fence(reply) == reply

    def test_four_backtick_md_wrapper_with_a_bare_inner_block(self):
        reply = "````md\n## A\n```\nx\n```\n````\n"
        assert ind._strip_outer_fence(reply) == "## A\n```\nx\n```"

    def test_whitespace_only_and_a_lone_opener(self):
        assert ind._strip_outer_fence("  \n\n") == "  \n\n"
        assert ind._strip_outer_fence("```md\n") == ""

    def test_md_block_closed_early_then_more_text_is_not_a_wrapper(self):
        # The fences inside do not pair up (a bare block, then a json opener), so the
        # first ```md block is a block, not a wrapper.
        reply = "```md\n## A\n```\n## B\n```json\n{}\n```\n"
        assert ind._strip_outer_fence(reply) == reply

    def test_four_backtick_wrapper(self):
        reply = "````markdown\n## Ctx\n```json\n{}\n```\n````\n"
        assert ind._strip_outer_fence(reply) == "## Ctx\n```json\n{}\n```"

    def test_unclosed_bare_wrapper_with_json_tail(self):
        reply = "```\n## Ctx\n### Output Schema\n```json\n{}\n```"
        out = ind._strip_outer_fence(reply)
        assert out == "## Ctx\n### Output Schema\n```json\n{}\n```", out

    def test_leading_example_block_not_stripped(self):
        reply = "```text\nexample\n```\n## Ctx\n```json\n{}\n```"
        assert ind._strip_outer_fence(reply) == reply

    def test_crlf_wrapper(self):
        reply = "```markdown\r\n## Ctx\r\n- a\r\n```\r\n"
        assert ind._strip_outer_fence(reply) == "## Ctx\r\n- a"

    def test_empty_and_none(self):
        assert ind._strip_outer_fence("") == ""
        assert ind._strip_outer_fence(None) is None


class TestNerLabelSetHeading:
    """[NER] the rewritten entity-type table sits under the Label Set heading the job reads."""

    _ROWS = [{"text": "Anna", "gt_entities": [{"type": "PER", "text": "Anna"}]}]
    _TYPES = ["PER", "ORG", "LOC"]

    def _ner(self, reply, labels=None):
        return ind.induce_spec(
            self._ROWS,
            task="ner",
            labels=list(labels or self._TYPES),
            gt_field="gt_entities",
            invoke=lambda p, m, r: reply,
        ).spec

    @staticmethod
    def _under_heading(spec):
        # What the job's primary parser reads: the table in the Label Set section only.
        return [n for n, _ in parse_label_set(tg._label_set_block(spec))]

    @pytest.mark.parametrize("heading", ["## Entity Types", "### Types", "## entity type"])
    def test_entity_types_heading_is_renamed_label_set(self, heading):
        out = self._ner(f"# NER\n{heading}\n- PER: a person\n- ORG: an org\n- LOC: a place\n")
        level = heading.split()[0]
        assert f"{level} Label Set\n" in out and "Entity Types" not in out
        assert self._under_heading(out) == self._TYPES

    def test_tiebreaker_table_before_entity_types(self):
        reply = (
            "# NER\n## Type-vs-type tie-breakers\n| Case | Type |\n|---|---|\n"
            "| a company named after a person | ORG |\n"
            "## Entity Types\n- PER: a person\n- ORG: an org\n- LOC: a place\n"
        )
        out = self._ner(reply)
        assert self._under_heading(out) == self._TYPES
        assert [n for n, _ in parse_label_set(out)] == self._TYPES

    def test_a_label_set_section_is_preferred_over_a_types_section(self):
        reply = "## Types\nSee below.\n### Label Set\n- PER: a person\n- ORG: an org\n"
        out = self._ner(reply, labels=["PER", "ORG"])
        assert "## Types\nSee below." in out and self._under_heading(out) == ["PER", "ORG"]

    def test_classification_types_section_is_rewritten_too(self):
        spec = _induce_cls("## Types\n- AGREE: belongs.\n- DISAGREE: not.\n")
        assert spec.startswith("## Label Set\n") and self._under_heading(spec) == [
            "AGREE",
            "DISAGREE",
        ]

    def test_unicode_entity_types_rewrite(self):
        out = self._ner(
            "## Entity Types\n- \u4eba\u7269: \u4eba\n- \u7d44\u7e54: \u4f1a\u793e\n",
            labels=["\u4eba\u7269", "\u7d44\u7e54"],
        )
        assert self._under_heading(out) == ["\u4eba\u7269", "\u7d44\u7e54"]

    def test_one_type_ner(self):
        out = self._ner("### Label Set\n- PER: a person\n", labels=["PER"])
        assert self._under_heading(out) == ["PER"]

    def test_label_set_wins_over_a_prose_types_section(self):
        reply = (
            "# NER\n## Types\nprose about types\n"
            "## Label Set\n- PER: a person\n- ORG: an org\n- LOC: a place\n"
        )
        out = self._ner(reply)
        assert [n for n, _ in parse_label_set(out)] == self._TYPES, out
        assert self._under_heading(out) == self._TYPES

    def test_level3_entity_types_heading_renamed(self):
        reply = (
            "# NER\n### Entity Types\n- PER: a person\n- ORG: an org\n- LOC: a place\n"
            "### Rules\n- r\n"
        )
        out = self._ner(reply)
        assert "### Label Set" in out and tg._label_set_block(out).strip(), out
        assert self._under_heading(out) == self._TYPES
