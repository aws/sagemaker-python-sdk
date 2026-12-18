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
"""Tests for ``sdg.check_spec``, the structural check of a SyntheticDataGeneration spec.

``fixtures/`` holds the agent skill's sample specs and template verbatim (as of the
commit ``code_lint/module_lists.json`` records). The two field-driven samples, and
each of the four tabular specs embedded in the tabular sample, pass with zero errors;
the unfilled template does not. Each rule then fails on a minimal spec, and the
command line exits 0, 1 or 2.
"""

from __future__ import absolute_import

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from sagemaker.ai_registry.data_preparer import sdg
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.sdg import SUPPORTED_OUTPUT_FORMATS, check_spec
from sagemaker.ai_registry.data_preparer.sdg import spec as spec_mod
from sagemaker.ai_registry.data_preparer.sdg import spec_check

FIXTURES = Path(__file__).resolve().parent / "fixtures"

DETERMINISTIC = spec_mod.MODE_DIRECTIVES["deterministic"]
LLM_AUGMENTED = spec_mod.MODE_DIRECTIVES["llm-augmented"]

SPEC = f"""# Support Answers

## Use Case Context
Train a model to answer customer support questions.

## Quality Standards
- Accuracy: answers are correct.

## Output Schema
OpenAI_Messages format (JSONL).
```json
{{"messages": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}]}}
```

## Data Generation

### Data Fields
1. **Sample categorical attributes**:
    - topic (Core): one of [billing, shipping, returns]
2. **LLM-generated fields**:
    - question (Core): Use topic. Write a customer question.

## Data Verification

### Verification Mode
deterministic

{DETERMINISTIC}

### Checks
1. **Structural checks**:
    - output format: only `messages`, roles user and assistant.
"""

TABULAR = """# Tabular Data Generation

## Overall Goal
Generate synthetic CSV rows.

## prepare_batch
Store the column names.

## generator
Output one CSV row with 3 comma-separated values.

## verify_sample
Confirm the output has exactly 3 fields.

## Tabular Output Constraints
- Output format: CSV
"""


def _sample(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def _tabular_specs():
    """The four specs embedded in the tabular sample, in ```markdown fences."""
    return re.findall(
        r"^```markdown\n(.*?)^```$", _sample("sample-spec-tabular-augmentation.md"), re.S | re.M
    )


def _errors(result):
    return [f.rule for f in result.findings if f.severity == "error"]


def _warnings(result):
    return [f.rule for f in result.findings if f.severity == "warning"]


def _replace_section(text, title, new):
    """``text`` with the ``## title`` section (to the next ``## ``) replaced by ``new``."""
    pattern = re.compile(r"^## " + re.escape(title) + r"\n.*?(?=^## |\Z)", re.S | re.M)
    assert pattern.search(text), title
    return pattern.sub(lambda _: new, text, count=1)


# ── the samples ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("has_input_data", [True, None])
def test_the_restaurant_reviews_sample_passes(has_input_data):
    result = check_spec(_sample("sample-spec-restaurant-reviews.md"), has_input_data)
    assert result.ok and _errors(result) == [], result.findings
    assert result.layout == "field-driven" and result.output_format == "Bedrock_Converse"


@pytest.mark.parametrize("has_input_data", [False, None])
def test_the_review_classification_sample_passes(has_input_data):
    result = check_spec(_sample("sample-spec-review-classification.md"), has_input_data)
    assert result.ok and _errors(result) == [], result.findings
    assert result.layout == "field-driven" and result.output_format == "HF_Prompt_Completion"


def test_the_field_driven_samples_warn_only_that_they_state_no_verification_mode():
    for name in ("sample-spec-restaurant-reviews.md", "sample-spec-review-classification.md"):
        result = check_spec(_sample(name))
        assert _warnings(result) == ["verification-mode"], (name, result.findings)
        assert result.verification_mode is None


@pytest.mark.parametrize("index, has_input_data", [(0, True), (1, True), (2, False), (3, False)])
def test_each_spec_of_the_tabular_sample_passes(index, has_input_data):
    specs = _tabular_specs()
    assert len(specs) == 4
    for given in (has_input_data, None):
        result = check_spec(specs[index], given)
        assert result.ok and _errors(result) == [], result.findings
        assert result.layout == "tabular" and result.output_format == "Custom"


def test_the_tabular_sample_document_itself_is_not_a_spec():
    """Its specs sit in code fences, so the document has none of a layout's sections."""
    result = check_spec(_sample("sample-spec-tabular-augmentation.md"))
    assert not result.ok and set(_errors(result)) == {"required-section"}


def test_the_unfilled_template_fails():
    result = check_spec(_sample("spec-template.md"))
    assert not result.ok and _errors(result) == ["output-format"]
    assert "placeholder" in _warnings(result)
    assert "verification-mode" in _warnings(result)  # it names both modes


def test_the_minimal_specs_pass_with_no_finding():
    for text, has_input_data in ((SPEC, False), (TABULAR, False)):
        result = check_spec(text, has_input_data)
        assert result.ok and result.findings == [], result.findings
    assert check_spec(SPEC).verification_mode == "deterministic"
    assert check_spec(SPEC).output_format == "OpenAI_Messages"


# ── required-section, empty-section ──────────────────────────────────────────────


@pytest.mark.parametrize("title", spec_mod.FIELD_DRIVEN_REQUIRED)
def test_a_missing_field_driven_section_is_an_error(title):
    result = check_spec(_replace_section(SPEC, title, ""))
    assert not result.ok
    missing = [f for f in result.findings if f.rule == "required-section"]
    assert [f.section for f in missing] == [title] and missing[0].severity == "error"


@pytest.mark.parametrize("title", spec_mod.TABULAR_REQUIRED)
def test_a_missing_tabular_section_is_an_error(title):
    result = check_spec(_replace_section(TABULAR, title, ""))
    assert not result.ok and result.layout == "tabular"
    assert [f.section for f in result.findings if f.rule == "required-section"] == [title]


def test_an_empty_spec_is_missing_every_field_driven_section():
    result = check_spec("")
    assert not result.ok and result.layout == "field-driven"
    assert [f.section for f in result.findings if f.rule == "required-section"] == list(
        spec_mod.FIELD_DRIVEN_REQUIRED
    )


def test_an_empty_required_section_is_an_error():
    result = check_spec(_replace_section(SPEC, "Quality Standards", "## Quality Standards\n\n"))
    assert not result.ok and _errors(result) == ["empty-section"]
    assert result.findings[0].section == "Quality Standards"


def test_a_section_with_only_subsections_is_not_empty():
    result = check_spec(SPEC)  # Data Generation holds only its Data Fields subsection
    assert "empty-section" not in _errors(result)


def test_a_heading_inside_a_code_block_is_not_a_section():
    fenced = SPEC.replace("## Quality Standards\n", "```\n## Quality Standards\n```\n", 1)
    result = check_spec(fenced)
    assert "required-section" in _errors(result)


@pytest.mark.parametrize(
    "heading",
    [
        "## output schema",
        "## Output Schema:",
        "### Output Schema",
        "## **Output Schema**",
        "## Output Schema ##",
    ],
)
def test_titles_match_case_insensitively_at_any_level(heading):
    result = check_spec(SPEC.replace("## Output Schema", heading, 1))
    assert result.ok and result.output_format == "OpenAI_Messages", result.findings


def test_an_optional_marker_in_a_title_is_ignored():
    text = SPEC.replace("### Data Fields", "### Data Fields (optional)")
    assert "recommended-section" not in _warnings(check_spec(text))


# ── input-data ────────────────────────────────────────────────────────────────────

INPUT_SECTION = '## Input Data\n- `faq.jsonl` — one record per line: {"question", "answer"}\n\n'


def test_input_data_missing_when_the_job_has_input_data_is_an_error():
    result = check_spec(SPEC, has_input_data=True)
    assert not result.ok and _errors(result) == ["input-data"]
    assert result.findings[0].section == "Input Data"


def test_input_data_present_when_the_job_has_none_is_an_error():
    text = SPEC.replace("## Output Schema", INPUT_SECTION + "## Output Schema")
    result = check_spec(text, has_input_data=False)
    assert not result.ok and _errors(result) == ["input-data"]
    assert check_spec(text, has_input_data=True).ok
    assert check_spec(text).ok  # None checks neither way


def test_input_data_preparation_without_input_data_is_a_warning():
    text = SPEC.replace(
        "## Output Schema", "## Input Data Preparation\n- Drop empty rows.\n\n## Output Schema"
    )
    result = check_spec(text, has_input_data=False)
    assert result.ok and _warnings(result) == ["input-data"]
    assert result.findings[0].section == "Input Data Preparation"


def test_the_tabular_input_section_is_input_format():
    result = check_spec(TABULAR, has_input_data=True)
    assert not result.ok and result.findings[0].section == "Input Format"
    with_input = TABULAR.replace(
        "## prepare_batch", "## Input Format\nseed.csv with columns a,b,c\n\n## prepare_batch"
    )
    assert check_spec(with_input, has_input_data=True).ok
    assert _errors(check_spec(with_input, has_input_data=False)) == ["input-data"]


# ── output-format ─────────────────────────────────────────────────────────────────


def test_an_output_schema_naming_no_supported_format_is_an_error():
    result = check_spec(SPEC.replace("OpenAI_Messages format", "Chat format"))
    assert not result.ok and _errors(result) == ["output-format"]
    assert result.output_format is None
    assert all(name in result.findings[0].message for name in SUPPORTED_OUTPUT_FORMATS)


def test_the_format_name_counts_only_inside_the_output_schema():
    text = SPEC.replace("OpenAI_Messages format", "Chat format").replace(
        "Train a model", "Train an OpenAI_Messages model"
    )
    assert _errors(check_spec(text)) == ["output-format"]


@pytest.mark.parametrize(
    "spelling, name",
    [
        ("Bedrock Converse", "Bedrock_Converse"),
        ("bedrock-converse", "Bedrock_Converse"),
        ("HuggingFace Prompt Completion", "HF_Prompt_Completion"),
        ("Hugging Face preference", "HF_Preference"),
        ("NOVA_RLVR", "Nova_RLVR"),
        ("SageMaker Eval", "SageMaker_Eval"),
        ("Nova CPT", "Nova_CPT"),
        ("Nova PPO", "Nova_PPO"),
        ("Verl", "Verl"),
    ],
)
def test_a_format_name_matches_with_any_separator_and_case(spelling, name):
    result = check_spec(SPEC.replace("OpenAI_Messages format", f"{spelling} format"))
    assert result.ok and result.output_format == name, result.findings


def test_several_formats_named_is_a_warning():
    result = check_spec(
        SPEC.replace("OpenAI_Messages format", "OpenAI_Messages or Nova_RLVR format")
    )
    assert result.ok and _warnings(result) == ["output-format"] and result.output_format is None


def test_a_custom_output_schema_is_a_warning():
    result = check_spec(SPEC.replace("OpenAI_Messages format", "Custom format"))
    assert result.ok and _warnings(result) == ["output-format"]


def test_a_tabular_delivery_other_than_csv_parquet_or_sqlite_is_a_warning():
    result = check_spec(TABULAR.replace("Output format: CSV", "Output format: Excel"))
    assert result.ok and _warnings(result) == ["output-format"]
    for delivery in ("Parquet", "SQLite", "csv"):
        assert (
            check_spec(TABULAR.replace("Output format: CSV", f"Output format: {delivery}")).findings
            == []
        )


def test_supported_output_formats_are_the_nine_detector_names():
    assert SUPPORTED_OUTPUT_FORMATS == (
        "Bedrock_Converse",
        "Nova_CPT",
        "Nova_PPO",
        "HF_Prompt_Completion",
        "HF_Preference",
        "Verl",
        "OpenAI_Messages",
        "SageMaker_Eval",
        "Nova_RLVR",
    )
    assert isinstance(SUPPORTED_OUTPUT_FORMATS, tuple)


# ── verification-mode ─────────────────────────────────────────────────────────────


def _mode_section(body):
    return SPEC.replace(f"deterministic\n\n{DETERMINISTIC}\n", body)


def test_a_verification_mode_naming_neither_mode_is_an_error():
    result = check_spec(_mode_section("strict\n"))
    assert not result.ok and _errors(result) == ["verification-mode"]
    assert result.verification_mode is None


def test_llm_augmented_with_its_directive_passes():
    result = check_spec(_mode_section(f"llm-augmented\n\n{LLM_AUGMENTED}\n"))
    assert result.ok and result.findings == [] and result.verification_mode == "llm-augmented"


def test_the_directive_matches_across_line_breaks():
    wrapped = DETERMINISTIC.replace(". ", ".\n")
    result = check_spec(_mode_section(f"`deterministic`\n\n{wrapped}\n"))
    assert result.findings == [], result.findings


def test_a_mode_without_its_directive_sentence_is_a_warning():
    result = check_spec(_mode_section("deterministic\n"))
    assert result.ok and _warnings(result) == ["verification-mode"]
    assert DETERMINISTIC in result.findings[0].message
    assert result.verification_mode == "deterministic"


def test_both_modes_named_is_a_warning():
    result = check_spec(_mode_section("deterministic or llm-augmented\n"))
    assert result.ok and _warnings(result) == ["verification-mode"]
    assert result.verification_mode is None


def test_no_verification_mode_section_is_a_warning():
    text = SPEC.replace(f"### Verification Mode\ndeterministic\n\n{DETERMINISTIC}\n\n", "")
    result = check_spec(text)
    assert result.ok and _warnings(result) == ["verification-mode"]


# ── recommended-section, duplicate-section, placeholder ──────────────────────────


def test_no_data_fields_is_a_warning():
    result = check_spec(SPEC.replace("### Data Fields", "### Fields"))
    assert result.ok and _warnings(result) == ["recommended-section"]
    assert result.findings[0].section == "Data Fields"


def test_no_tabular_output_constraints_is_a_warning():
    text = TABULAR.split("## Tabular Output Constraints")[0]
    result = check_spec(text)
    assert result.ok and _warnings(result) == ["recommended-section"]


def test_a_duplicate_section_is_a_warning():
    result = check_spec(SPEC + "\n## Quality Standards\n- Diversity.\n")
    assert result.ok and _warnings(result) == ["duplicate-section"]


def test_an_unfilled_placeholder_is_a_warning():
    text = SPEC.replace(
        "- Accuracy: answers are correct.", "[High-level criteria for what good data looks like.]"
    )
    result = check_spec(text)
    assert result.ok and _warnings(result) == ["placeholder"]


@pytest.mark.parametrize(
    "line",
    [
        '  ["orders", {"id": <int>, "amount": <float>}]',
        "[short]",
        "- one of [billing, shipping, returns]",
    ],
)
def test_a_bracketed_value_is_not_a_placeholder(line):
    text = SPEC.replace(
        "- Accuracy: answers are correct.", "- Accuracy: answers are correct.\n" + line
    )
    assert "placeholder" not in _warnings(check_spec(text))


# ── refusals and the result ──────────────────────────────────────────────────────


@pytest.mark.parametrize("spec_text", [None, b"## Use Case Context", ["## Output Schema"]])
def test_a_spec_that_is_not_text_is_refused(spec_text):
    with pytest.raises(DataPreparerOperatorError, match="spec_text must be"):
        check_spec(spec_text)


@pytest.mark.parametrize("has_input_data", ["yes", 1, 0])
def test_has_input_data_must_be_a_bool_or_none(has_input_data):
    with pytest.raises(DataPreparerOperatorError, match="has_input_data must be"):
        check_spec(SPEC, has_input_data)


def test_the_result_json_keeps_every_key():
    report = check_spec(
        SPEC.replace("## Quality Standards\n- Accuracy: answers are correct.\n", "")
    ).to_json()
    assert list(report) == ["ok", "layout", "output_format", "verification_mode", "findings"]
    (finding,) = report["findings"]
    assert list(finding) == ["rule", "section", "severity", "message"]
    placeholder = check_spec(
        SPEC.replace("- Accuracy: answers are correct.", "[A long enough unfilled placeholder]")
    )
    assert placeholder.to_json()["findings"][0]["section"] is None


def test_the_package_exports():
    assert sdg.__all__ == ["check_spec", "SUPPORTED_OUTPUT_FORMATS"]
    assert "Example::" in check_spec.__doc__


# ── the command line ─────────────────────────────────────────────────────────────


def _main(capsys, *args):
    try:
        code = spec_check.main(list(args))
    except SystemExit as exc:
        code = exc.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_exit_0_with_the_json_result(capsys):
    rc, out, _ = _main(
        capsys, str(FIXTURES / "sample-spec-restaurant-reviews.md"), "--has-input-data"
    )
    assert rc == 0
    report = json.loads(out)
    assert report["ok"] is True and report["output_format"] == "Bedrock_Converse"


def test_exit_1_on_an_error(capsys):
    rc, out, _ = _main(
        capsys, str(FIXTURES / "sample-spec-restaurant-reviews.md"), "--no-input-data"
    )
    assert rc == 1 and [
        f["rule"] for f in json.loads(out)["findings"] if f["severity"] == "error"
    ] == ["input-data"]
    rc, _, _ = _main(capsys, str(FIXTURES / "spec-template.md"))
    assert rc == 1


def test_exit_2_on_a_usage_error_or_an_unreadable_spec(tmp_path, capsys):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC)
    assert _main(capsys)[0] == 2
    assert _main(capsys, str(spec), "--has-input-data", "--no-input-data")[0] == 2
    assert _main(capsys, str(spec), "extra.md")[0] == 2
    binary = tmp_path / "spec.bin"
    binary.write_bytes(b"\xff\xfe\x00bad")
    for path in (tmp_path / "missing.md", tmp_path, binary):
        rc, out, err = _main(capsys, str(path))
        assert rc == 2 and out == "" and err.startswith("spec_check: cannot read ")


def test_help_prints_the_rules(capsys):
    rc, out, _ = _main(capsys, "--help")
    assert rc == 0
    for line in spec_mod.__doc__.strip().splitlines():
        assert line.strip() in out, line


def test_python_dash_m_runs_the_check(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC)
    out = subprocess.run(
        [sys.executable, "-m", "sagemaker.ai_registry.data_preparer.sdg.spec_check", "spec.md"]
        + ["--no-input-data"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["ok"] is True
    assert "RuntimeWarning" not in out.stderr
