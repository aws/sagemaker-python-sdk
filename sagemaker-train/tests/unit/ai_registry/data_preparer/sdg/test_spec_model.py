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
"""Tests for ``sdg.SdgSpec`` / ``sdg.TabularSdgSpec``, the typed spec builders.

A spec that builds renders to markdown ``check_spec`` passes with no finding (or
exactly the spec's warnings); each error rule raises at build time; the fixtures load
with ``from_markdown`` and render back to specs with zero errors.
"""

from __future__ import absolute_import

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.sdg import (
    SUPPORTED_OUTPUT_FORMATS,
    CategoricalField,
    DataField,
    DataGeneration,
    DataVerification,
    InputData,
    InputFile,
    OutputSchema,
    SdgSpec,
    TabularSdgSpec,
    check_spec,
)
from sagemaker.ai_registry.data_preparer.sdg import spec as spec_mod

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIELD_DRIVEN_SAMPLES = ["sample-spec-restaurant-reviews.md", "sample-spec-review-classification.md"]


def _sample(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def _tabular_specs():
    return re.findall(
        r"^```markdown\n(.*?)^```$", _sample("sample-spec-tabular-augmentation.md"), re.S | re.M
    )


def _kwargs(**over):
    base = dict(
        title="Support Answers",
        use_case_context="Train a model to answer customer support questions.",
        quality_standards=["Accuracy: answers are correct.", "Tone: polite."],
        output_schema=OutputSchema(
            output_format="OpenAI_Messages",
            record_structure={
                "messages": [
                    {"role": "user", "content": "{question}"},
                    {"role": "assistant", "content": "{answer}"},
                ]
            },
        ),
        data_generation=DataGeneration(
            categorical=[
                CategoricalField(
                    name="topic",
                    description="the support topic",
                    values=["billing", "shipping", "returns"],
                    distribution="uniform",
                )
            ],
            llm_generated=[
                DataField(name="question", description="Use topic. Write a question."),
                DataField(name="answer", priority="auxiliary", description="Answer it."),
            ],
            programmatic=[DataField(name="id", description="uuid4")],
        ),
        data_verification=DataVerification(
            verification_mode="llm-augmented",
            structural_checks=["only `messages`, roles user then assistant"],
            semantic_checks=["the answer addresses the question", "polite", "on topic"],
            best_of_k=2,
        ),
    )
    base.update(over)
    return base


def _tabular(**over):
    base = dict(
        overall_goal="Generate synthetic CSV rows.",
        prepare_batch="Store the column names.",
        generator="Output one CSV row with 3 comma-separated values.",
        verify_sample="Confirm the output has exactly 3 fields.",
        output_constraints=["One record per sample."],
        delivery="csv",
    )
    base.update(over)
    return base


def _clean(spec):
    result = check_spec(spec.render(), has_input_data=spec.has_input_data)
    assert result.ok and result.findings == [], result.findings
    return result


# ── happy path and the render invariant ──────────────────────────────────────────


def test_a_field_driven_spec_builds_and_renders_a_clean_spec():
    spec = SdgSpec(**_kwargs())
    assert spec.warnings == [] and spec.has_input_data is False
    result = _clean(spec)
    assert result.layout == "field-driven"
    assert result.output_format == "OpenAI_Messages"
    assert result.verification_mode == "llm-augmented"
    text = spec.render()
    assert spec_mod.MODE_DIRECTIVES["llm-augmented"] in text
    assert "- answer (Auxiliary): Answer it." in text
    assert "- topic (Core): the support topic, one of [billing, shipping, returns], uniform" in text
    assert "accept the sample if at least 2 of these 3 checks pass" in text
    headings = re.findall(r"^(#+ .+)$", text, re.M)
    assert headings == [
        "# Support Answers",
        "## Use Case Context",
        "## Quality Standards",
        "## Output Schema",
        "## Data Generation",
        "### Data Fields",
        "## Data Verification",
        "### Verification Mode",
        "### Checks",
    ]


def test_a_deterministic_spec_with_input_data_and_every_optional_section():
    spec = SdgSpec(
        **_kwargs(
            input_data=InputData(
                files=[InputFile(name="faq.jsonl", record_schema='{"question", "answer"}')],
                anchor_field="question",
                text="One FAQ entry anchors each sample.",
            ),
            input_data_preparation="Drop rows with an empty answer.",
            generation_constraints=["Avoid template-like language"],
            additional_notes="Questions may be multilingual.",
            data_verification=DataVerification(
                verification_mode="Deterministic",
                structural_checks=["answer is non-empty"],
                notes="Use re.match for formats.",
            ),
        )
    )
    assert spec.has_input_data is True and spec.data_verification.verification_mode == (
        "deterministic"
    )
    result = _clean(spec)
    assert result.verification_mode == "deterministic"
    text = spec.render()
    for heading in (
        "## Input Data\n",
        "## Input Data Preparation\n",
        "### Generation Constraints\n",
        "### Additional Notes\n",
    ):
        assert heading in text
    assert "Semantic checks" not in text


@pytest.mark.parametrize("spelling", ["bedrock converse", "HuggingFace-Preference", "nova_rlvr"])
def test_an_output_format_is_stored_under_its_canonical_name(spelling):
    schema = OutputSchema(output_format=spelling, record_structure="{}")
    assert schema.output_format in SUPPORTED_OUTPUT_FORMATS


def test_every_supported_format_renders_clean():
    for name in SUPPORTED_OUTPUT_FORMATS:
        spec = SdgSpec(
            **_kwargs(output_schema=OutputSchema(output_format=name, record_structure="{...}"))
        )
        assert _clean(spec).output_format == name


def test_a_tabular_spec_builds_and_renders_a_clean_spec():
    spec = TabularSdgSpec(**_tabular())
    assert spec.warnings == [] and spec.has_input_data is False
    result = _clean(spec)
    assert result.layout == "tabular" and result.output_format == "Custom"
    assert "- Output format: CSV" in spec.render()


@pytest.mark.parametrize("delivery, name", [("parquet", "Parquet"), ("SQLite", "SQLite")])
def test_a_tabular_delivery_is_stated_in_goal_and_constraints(delivery, name):
    spec = TabularSdgSpec(**_tabular(delivery=delivery))
    text = spec.render()
    assert f"Output as {delivery.lower()}." in text and f"- Output format: {name}" in text
    _clean(spec)


def test_a_tabular_spec_with_input_format_expects_input_data():
    spec = TabularSdgSpec(**_tabular(input_format="seed.csv with columns a,b,c"))
    assert spec.has_input_data is True
    _clean(spec)


def test_save_writes_the_rendering(tmp_path):
    spec = SdgSpec(**_kwargs())
    path = spec.save(tmp_path / "spec.md")
    assert path.read_text(encoding="utf-8") == spec.render()


def test_a_built_spec_is_frozen_and_rebuilds_from_its_dump():
    spec = SdgSpec(**_kwargs())
    with pytest.raises(ValidationError):
        spec.title = "Other"
    again = SdgSpec.model_validate({**spec.model_dump(), "title": "Other"})
    assert again.title == "Other" and again.render().startswith("# Other\n")


# ── error rules raise at build time ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "over",
    [
        {"use_case_context": "  "},
        {"quality_standards": []},
        {"quality_standards": ["ok", " "]},
        {"title": "two\nlines"},
        {"title": "# Hashed"},
        {"unknown_section": "x"},
    ],
)
def test_a_missing_empty_or_unknown_section_raises(over):
    with pytest.raises(ValidationError):
        SdgSpec(**_kwargs(**over))


@pytest.mark.parametrize(
    "missing", ["use_case_context", "quality_standards", "output_schema", "data_generation"]
)
def test_each_required_section_is_required(missing):
    kwargs = _kwargs()
    del kwargs[missing]
    with pytest.raises(ValidationError, match=missing):
        SdgSpec(**kwargs)


def test_an_unsupported_output_format_raises_naming_the_supported_ones():
    with pytest.raises(ValidationError) as err:
        OutputSchema(output_format="ChatML", record_structure="{}")
    assert all(name in str(err.value) for name in SUPPORTED_OUTPUT_FORMATS)


@pytest.mark.parametrize("structure", ["", {}, "```json\n{}\n```"])
def test_a_missing_or_fenced_record_structure_raises(structure):
    with pytest.raises(ValidationError):
        OutputSchema(output_format="Verl", record_structure=structure)


def test_input_data_must_agree_with_has_input_data():
    with pytest.raises(ValidationError, match="has_input_data=True"):
        SdgSpec(**_kwargs(has_input_data=True))
    with pytest.raises(ValidationError, match="has_input_data=False"):
        SdgSpec(**_kwargs(has_input_data=False, input_data=InputData(text="faq.jsonl")))
    with pytest.raises(ValidationError, match="has_input_data=True"):
        TabularSdgSpec(**_tabular(has_input_data=True))


def test_input_data_needs_files_or_text_and_a_file_needs_its_schema():
    with pytest.raises(ValidationError):
        InputData()
    with pytest.raises(ValidationError):
        InputFile(name="faq.jsonl", record_schema=" ")


def test_semantic_checks_under_deterministic_raise():
    with pytest.raises(ValidationError, match="llm-augmented"):
        DataVerification(
            verification_mode="deterministic",
            structural_checks=["a"],
            semantic_checks=["the answer is polite"],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"verification_mode": "strict", "structural_checks": ["a"]},
        {"verification_mode": "deterministic"},
        {"verification_mode": "deterministic", "structural_checks": [" "]},
        {"verification_mode": "llm-augmented", "structural_checks": ["a"], "best_of_k": 1},
        {
            "verification_mode": "llm-augmented",
            "structural_checks": ["a"],
            "semantic_checks": ["b", "c"],
            "best_of_k": 3,
        },
    ],
)
def test_data_verification_rules_raise(kwargs):
    with pytest.raises(ValidationError):
        DataVerification(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"llm_generated": [DataField(name="a", description="x")] * 2},
        {
            "categorical": [CategoricalField(name="a", description="x")],
            "programmatic": [DataField(name="a", description="y")],
        },
    ],
)
def test_data_generation_needs_unique_fields(kwargs):
    with pytest.raises(ValidationError):
        DataGeneration(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "two words", "description": "x"},
        {"name": "a", "description": " "},
        {"name": "a", "description": "x", "priority": "Optional"},
    ],
)
def test_a_bad_field_raises(kwargs):
    with pytest.raises(ValidationError):
        DataField(**kwargs)


def test_categorical_values_are_non_blank_and_unique():
    with pytest.raises(ValidationError):
        CategoricalField(name="a", description="x", values=["b", "b"])
    with pytest.raises(ValidationError):
        CategoricalField(name="a", description="x", values=[])


@pytest.mark.parametrize(
    "over",
    [
        {"overall_goal": ""},
        {"verify_sample": []},
        {"delivery": "excel"},
        {"delivery": "parquet", "output_constraints": "- Output format: SQLite"},
        {"delivery": "csv", "overall_goal": "Generate rows. Output as parquet."},
    ],
)
def test_tabular_rules_raise(over):
    with pytest.raises(ValidationError):
        TabularSdgSpec(**_tabular(**over))


def test_a_check_spec_error_on_the_rendering_raises():
    """A heading in free text that shadows a required section is caught by check_spec."""
    with pytest.raises(ValidationError, match="fails check_spec"):
        SdgSpec(**_kwargs(use_case_context="Context.\n\n## Quality Standards\n"))


# ── warnings are collected, never raised ─────────────────────────────────────────


def _rules(spec):
    return [w.split(":", 1)[0] for w in spec.warnings]


def test_a_custom_output_format_is_a_warning():
    spec = SdgSpec(
        **_kwargs(output_schema=OutputSchema(output_format="custom", record_structure="{}"))
    )
    assert _rules(spec) == ["output-format"]
    result = check_spec(spec.render(), has_input_data=False)
    assert result.ok and [f"{f.rule}: {f.message}" for f in result.findings] == spec.warnings


def test_a_placeholder_is_a_warning():
    spec = SdgSpec(
        **_kwargs(additional_notes="[Edge cases, special considerations, implementation hints]")
    )
    assert _rules(spec) == ["placeholder"]


def test_input_data_preparation_without_input_data_is_a_warning():
    spec = SdgSpec(**_kwargs(input_data_preparation="Drop empty rows."))
    assert _rules(spec) == ["input-data"]


def test_llm_augmented_without_semantic_checks_is_a_warning():
    spec = SdgSpec(
        **_kwargs(
            data_verification=DataVerification(
                verification_mode="llm-augmented", structural_checks=["a"]
            )
        )
    )
    assert _rules(spec) == ["verification-mode"]
    assert check_spec(spec.render(), has_input_data=False).findings == []


def test_a_tabular_spec_without_output_constraints_is_a_warning():
    spec = TabularSdgSpec(**_tabular(output_constraints=None, delivery=None))
    assert _rules(spec) == ["recommended-section"]


def test_a_non_tabular_output_format_line_is_a_warning():
    spec = TabularSdgSpec(**_tabular(delivery=None, output_constraints="- Output format: Excel"))
    assert _rules(spec) == ["output-format"]


# ── from_markdown ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", FIELD_DRIVEN_SAMPLES)
def test_the_field_driven_samples_round_trip(name):
    spec = SdgSpec.from_markdown(_sample(name))
    result = _clean(spec)
    assert result.output_format == check_spec(_sample(name)).output_format
    assert spec.data_generation.text is None and spec.data_verification.text is None
    assert spec.data_generation.categorical and spec.data_generation.llm_generated
    assert spec.data_verification.structural_checks and spec.data_verification.semantic_checks
    # neither sample states a mode; the semantic checks make it llm-augmented
    assert spec.data_verification.verification_mode == "llm-augmented"
    assert any("names no verification mode" in w for w in spec.warnings)
    # loading the rendering gives the same spec
    again = SdgSpec.from_markdown(spec.render())
    assert again.model_dump() == spec.model_dump()


def test_the_samples_input_data_decides_has_input_data():
    assert SdgSpec.from_markdown(_sample(FIELD_DRIVEN_SAMPLES[0])).has_input_data is True
    assert SdgSpec.from_markdown(_sample(FIELD_DRIVEN_SAMPLES[1])).has_input_data is False
    with pytest.raises(ValidationError):
        SdgSpec.from_markdown(_sample(FIELD_DRIVEN_SAMPLES[1]), has_input_data=True)


def test_the_restaurant_sample_fields_are_typed():
    spec = SdgSpec.from_markdown(_sample(FIELD_DRIVEN_SAMPLES[0]))
    gen = spec.data_generation
    assert [f.name for f in gen.categorical] == [
        "restaurant_name",
        "cuisine_type",
        "restaurant_type",
        "star_rating",
        "seed_review",
    ]
    assert gen.categorical[-1].priority == "Auxiliary"
    assert [f.name for f in gen.programmatic] == ["sentiment"]
    assert spec.output_schema.output_format == "Bedrock_Converse"
    assert '"messages"' in spec.output_schema.record_structure


@pytest.mark.parametrize("index, has_input_data", [(0, True), (1, True), (2, False), (3, False)])
def test_each_tabular_spec_round_trips(index, has_input_data):
    specs = _tabular_specs()
    assert len(specs) == 4
    spec = TabularSdgSpec.from_markdown(specs[index])
    assert spec.has_input_data is has_input_data
    result = check_spec(spec.render(), has_input_data=has_input_data)
    assert result.ok and result.layout == "tabular", result.findings
    assert [f"{f.rule}: {f.message}" for f in result.findings] == spec.warnings


def test_the_tabular_deliveries_are_read():
    assert [TabularSdgSpec.from_markdown(t).delivery for t in _tabular_specs()] == [
        None,
        "sqlite",
        "parquet",
        None,
    ]


def test_a_stated_mode_and_checks_subsection_are_read():
    text = SdgSpec(**_kwargs()).render()
    spec = SdgSpec.from_markdown(text)
    assert spec.warnings == []
    assert spec.data_verification.best_of_k == 2
    assert spec.data_verification.notes is None
    assert spec.render() == text


def test_a_list_off_the_template_shape_is_kept_as_text():
    text = _sample(FIELD_DRIVEN_SAMPLES[1]).replace(
        "    - prompt (Core):", "    - the prompt, built from a template:"
    )
    text = text.replace("    - Request prediction in XML", "        - Request prediction in XML")
    spec = SdgSpec.from_markdown(text)
    assert spec.data_generation.text is not None and not spec.data_generation.categorical
    assert spec.data_verification.text is not None
    assert spec.data_verification.verification_mode == "llm-augmented"
    _ = _clean(spec)


def test_content_outside_the_sections_is_kept_under_additional_notes():
    text = _sample(FIELD_DRIVEN_SAMPLES[1]).replace(
        "## Output Schema", "## Background\nThe retailer sells online.\n\n## Output Schema"
    )
    spec = SdgSpec.from_markdown(text)
    assert "The retailer sells online." in spec.additional_notes
    assert any("Additional Notes" in w for w in spec.warnings)
    assert check_spec(spec.render()).ok


def test_from_markdown_refuses_the_other_layout_and_non_text():
    with pytest.raises(DataPreparerOperatorError, match="TabularSdgSpec"):
        SdgSpec.from_markdown(_tabular_specs()[0])
    with pytest.raises(DataPreparerOperatorError, match="SdgSpec"):
        TabularSdgSpec.from_markdown(_sample(FIELD_DRIVEN_SAMPLES[0]))
    with pytest.raises(DataPreparerOperatorError):
        SdgSpec.from_markdown(b"# bytes")


def test_the_unfilled_template_does_not_build():
    """check_spec fails it on output-format, so the builder refuses it too."""
    with pytest.raises(ValidationError):
        SdgSpec.from_markdown(_sample("spec-template.md"))
