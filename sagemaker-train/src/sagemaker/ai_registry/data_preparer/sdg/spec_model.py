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
"""Typed builders of a SyntheticDataGeneration spec, validated when they are built.

:func:`~sagemaker.ai_registry.data_preparer.sdg.check_spec` checks a spec someone
already wrote as markdown. The classes here go the other way: a spec is built from
typed sections and fields, the same rules run when it is built, and
:meth:`SdgSpec.render` writes the markdown the service reads. A spec that builds
renders to markdown ``check_spec`` passes.

There is one class per layout of
:mod:`~sagemaker.ai_registry.data_preparer.sdg.spec`:

* :class:`SdgSpec` — the field-driven layout (LLM training data, the default),
  section by section as in the template: Use Case Context, Quality Standards,
  Input Data, Input Data Preparation, Output Schema, Data Generation (Data Fields,
  Generation Constraints, Additional Notes) and Data Verification (Verification
  Mode, Checks). Its nested types are :class:`InputData` (:class:`InputFile`),
  :class:`OutputSchema`, :class:`DataGeneration` (:class:`CategoricalField`,
  :class:`DataField`) and :class:`DataVerification`.
* :class:`TabularSdgSpec` — the tabular layout (CSV, Parquet or SQLite rows):
  Overall Goal, Input Format, prepare_batch, generator, verify_sample, Tabular
  Output Constraints.

How a spec is checked:

* **Errors raise.** A rule ``check_spec`` reports as an error, and the typed rules
  the builder adds, raise ``pydantic.ValidationError`` (a ``ValueError``) when the
  spec is built, with the field that is wrong and what to pass instead.
* **Warnings are collected.** A rule ``check_spec`` reports as a warning (a
  ``Custom`` output format, an unfilled ``[Bracketed placeholder]``, an Input Data
  Preparation section without input data, no Tabular Output Constraints, ...) is
  kept in the spec's :attr:`~SdgSpec.warnings`, as ``"<rule>: <message>"``. It is
  never raised.
* **Input data.** ``has_input_data`` says whether the job is given input data
  (``InputDataS3Uri``). Left None, it is taken from the spec: Input Data (tabular:
  Input Format) present means the job is given input data. Set, it must agree with
  the spec.

A built spec is frozen. To change one, build a new one from its fields, for
example ``SdgSpec.model_validate({**spec.model_dump(), "title": "New title"})``, so
the rules run again.

Example (field-driven, no input data)::

    from sagemaker.ai_registry.data_preparer.sdg import (
        CategoricalField, DataField, DataGeneration, DataVerification, OutputSchema,
        SdgSpec, check_spec,
    )

    spec = SdgSpec(
        title="Support Answers",
        use_case_context="Train a model to answer customer support questions.",
        quality_standards=["Accuracy: answers are correct.", "Tone: polite and brief."],
        output_schema=OutputSchema(
            output_format="OpenAI_Messages",
            record_structure={"messages": [
                {"role": "user", "content": "{question}"},
                {"role": "assistant", "content": "{answer}"},
            ]},
        ),
        data_generation=DataGeneration(
            categorical=[CategoricalField(
                name="topic", description="the support topic",
                values=["billing", "shipping", "returns"], distribution="uniform",
            )],
            llm_generated=[
                DataField(name="question", description="Use topic. Write a customer question."),
                DataField(name="answer", description="Answer the question in 2-4 sentences."),
            ],
        ),
        data_verification=DataVerification(
            verification_mode="llm-augmented",
            structural_checks=["the record has only `messages`, roles user then assistant"],
            semantic_checks=["the answer addresses the question", "the answer is polite"],
        ),
    )
    spec.warnings                     # [] — nothing to fix
    text = spec.render()              # the markdown to upload as the job's spec
    assert check_spec(text, has_input_data=spec.has_input_data).ok
    spec.save("support_spec.md")

Example (tabular, with input data)::

    from sagemaker.ai_registry.data_preparer.sdg import TabularSdgSpec

    spec = TabularSdgSpec(
        overall_goal="Generate synthetic CSV rows matching the schema of seed_data.csv.",
        input_format="input_data contains seed_data.csv with columns: id,name,age",
        prepare_batch="Parse seed_data.csv and store the column names and a few rows.",
        generator="Output one CSV row with 3 comma-separated values in column order.",
        verify_sample="Confirm the output has exactly 3 comma-separated fields.",
        delivery="csv",
        output_constraints=["One record per sample."],
    )
    spec.has_input_data               # True: Input Format is present

An existing markdown spec loads with :meth:`SdgSpec.from_markdown` or
:meth:`TabularSdgSpec.from_markdown`. Loading is best effort: the Data Fields and
the Checks are read into typed fields when every line follows the template's
``- name (Core): ...`` / ``- check`` list shape, and otherwise kept as text; every
other section is kept as text. Rendering a loaded spec keeps its content but not its
exact bytes (headings are normalised, the verification directive is added).
"""

from __future__ import absolute_import

import json
import re
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.sdg.formats import SUPPORTED_OUTPUT_FORMATS
from sagemaker.ai_registry.data_preparer.sdg.spec import (
    _CUSTOM,
    _FORMAT_PATTERNS,
    _MODES,
    MODE_DIRECTIVES,
    TABULAR_DELIVERIES,
    _collapse,
    _parse,
    _Section,
    check_spec,
)

#: A section's text: one string (markdown, kept as written) or a list of items,
#: each rendered as a ``- `` bullet.
Text = Union[str, List[str]]

_DELIVERY_NAMES = {"csv": "CSV", "parquet": "Parquet", "sqlite": "SQLite"}
_FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")
_FENCE_LINE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_OUTPUT_FORMAT_LINE = re.compile(r"output format\s*:\s*\**([A-Za-z]+)", re.I)
_OUTPUT_AS = re.compile(r"output as\s+\**([A-Za-z]+)", re.I)


def _render_text(value: Text) -> str:
    if isinstance(value, str):
        return value.strip("\n").rstrip()
    return "\n".join(f"- {item.strip()}" for item in value)


def _check_text(value: Optional[Text], what: str) -> Optional[Text]:
    """``value`` unchanged, or a ValueError when it is blank or a list with a blank item."""
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{what} is empty; write the section's text or leave it out")
        return value
    if not value:
        raise ValueError(f"{what} is an empty list; give at least one item or leave it out")
    if any(not item.strip() for item in value):
        raise ValueError(f"{what} has a blank item")
    return value


def _check_line(value: str, what: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{what} is empty")
    if "\n" in value:
        raise ValueError(f"{what} must be one line")
    return value


class _SpecPart(BaseModel):
    """Shared configuration: unknown keys are errors and a built part is frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# ── Input Data ────────────────────────────────────────────────────────────────────


class InputFile(_SpecPart):
    """One input file the job is given, under the spec's Input Data section.

    ``name`` is the file name as it appears under ``InputDataS3Uri`` (for example
    ``reviews.parquet``); ``record_schema`` the schema of its records (the columns,
    or the keys of one JSON line), the only way the generator learns what is in the
    file; ``description`` (optional) what the file is for.
    """

    name: str
    record_schema: str
    description: Optional[str] = None

    @field_validator("name", "record_schema")
    @classmethod
    def _one_line(cls, value, info):
        return _check_line(value, f"InputFile.{info.field_name}")

    def render(self) -> str:
        """The file as a markdown bullet with its record schema."""
        head = f"- `{self.name}`" + (f" — {self.description.strip()}" if self.description else "")
        return f"{head}\n    - Record schema: {self.record_schema}"


class InputData(_SpecPart):
    """The spec's Input Data section: required when the job is given input data.

    Give the files (``files``, one :class:`InputFile` each), the ``anchor_field``
    when each sample is drawn from one input row (the field that identifies the
    row), and any other text (``text``: seed examples, context documents, how the
    files relate). At least one of ``files`` and ``text`` is required.
    """

    files: List[InputFile] = Field(default_factory=list)
    anchor_field: Optional[str] = None
    text: Optional[Text] = None

    @field_validator("text")
    @classmethod
    def _text(cls, value):
        return _check_text(value, "InputData.text")

    @field_validator("anchor_field")
    @classmethod
    def _anchor(cls, value):
        return None if value is None else _check_line(value, "InputData.anchor_field")

    @model_validator(mode="after")
    def _something(self):
        if not self.files and self.text is None:
            raise ValueError(
                "InputData needs files (name and record schema of each input file) or text"
            )
        return self

    def render(self) -> str:
        """The section's body: the files, the anchor field, then the text."""
        parts = [f.render() for f in self.files]
        if self.anchor_field:
            parts.append(
                f"- Anchor field: `{self.anchor_field}` — each sample is drawn from one "
                "input row, identified by this field"
            )
        body = "\n".join(parts)
        if self.text is not None:
            body = "\n\n".join(p for p in (body, _render_text(self.text)) if p)
        return body


# ── Output Schema ─────────────────────────────────────────────────────────────────


def _canonical_format(value: str) -> str:
    raw = value.strip().strip("`").strip()
    for name, pattern in _FORMAT_PATTERNS.items():
        if pattern.fullmatch(raw):
            return name
    if _CUSTOM.fullmatch(raw):
        return "Custom"
    raise ValueError(
        f"output_format {value!r} is none of the supported formats ("
        + ", ".join(SUPPORTED_OUTPUT_FORMATS)
        + "), nor Custom"
    )


class OutputSchema(_SpecPart):
    """The spec's Output Schema section: the format of every record, and one record.

    ``output_format`` is one of
    :data:`~sagemaker.ai_registry.data_preparer.sdg.SUPPORTED_OUTPUT_FORMATS`
    (any case, ``_``/``-``/space interchangeable, ``HuggingFace`` for ``HF``; it is
    stored under its canonical name), or ``Custom``, which builds with a warning
    (it finalizes, but no fine-tuning pipeline takes it as is).
    ``record_structure`` is one record's JSON structure, with ``{placeholders}``
    for generated values: a dict (rendered as JSON) or the JSON text. Strict-key
    formats allow only their keys, so generation-time fields stay out of it.
    ``description`` (optional) is the prose before the structure: which pipeline
    takes the data, which keys are allowed.
    """

    output_format: str
    record_structure: Union[Dict[str, Any], List[Any], str]
    description: Optional[str] = None

    @field_validator("output_format")
    @classmethod
    def _format(cls, value):
        return _canonical_format(value)

    @field_validator("record_structure")
    @classmethod
    def _structure(cls, value):
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("OutputSchema.record_structure is empty; show one record")
            if any(_FENCE_LINE.match(line) for line in value.splitlines()):
                raise ValueError(
                    "OutputSchema.record_structure is the record itself, without ``` fences"
                )
        elif not value:
            raise ValueError("OutputSchema.record_structure is empty; show one record")
        return value

    @field_validator("description")
    @classmethod
    def _description(cls, value):
        return _check_text(value, "OutputSchema.description")

    def render(self) -> str:
        """The section's body: the format by name, the description, the structure."""
        lines = []
        if not self.description or not self._names_format(self.description):
            lines.append(f"Format: `{self.output_format}`.")
        if self.description:
            lines.append(self.description.strip("\n").rstrip())
        structure = self.record_structure
        if not isinstance(structure, str):
            structure = json.dumps(structure, indent=2, ensure_ascii=False)
        lines.append(f"```json\n{structure.strip(chr(10)).rstrip()}\n```")
        return "\n\n".join(lines)

    def _names_format(self, text: str) -> bool:
        pattern = _FORMAT_PATTERNS.get(self.output_format, _CUSTOM)
        return bool(pattern.search(text))


# ── Data Generation ──────────────────────────────────────────────────────────────


class DataField(_SpecPart):
    """One field of a record, under Data Fields.

    ``name`` is the field's name (letters, digits, ``_``, ``.`` or ``-``; no
    spaces); ``priority`` ``Core`` (default; the record is wrong without it) or
    ``Auxiliary`` (shapes the record, may be dropped from it); ``description`` how
    the field is generated: for an LLM-generated field, the fields it uses and the
    instructions; for a programmatic field, the template, Faker call or logic.
    Rendered ``- name (Priority): description``.
    """

    name: str
    priority: Literal["Core", "Auxiliary"] = "Core"
    description: str

    @field_validator("priority", mode="before")
    @classmethod
    def _priority(cls, value):
        return value.strip().capitalize() if isinstance(value, str) else value

    @field_validator("name")
    @classmethod
    def _name(cls, value):
        value = value.strip()
        if not _FIELD_NAME.match(value):
            raise ValueError(
                f"field name {value!r} must start with a letter or _ and hold only letters, "
                "digits, _, . or -"
            )
        return value

    @field_validator("description")
    @classmethod
    def _description(cls, value):
        if not value.strip():
            raise ValueError("a field's description is empty; say how the field is generated")
        return value.strip()

    def _line(self, description: str) -> str:
        return f"- {self.name} ({self.priority}): {description}"

    def render(self) -> str:
        """The field as one ``- name (Priority): description`` bullet."""
        return self._line(self.description)


class CategoricalField(DataField):
    """A field sampled from a set of values with a distribution, under Data Fields.

    On top of :class:`DataField`: ``values`` (optional) the values it takes, and
    ``distribution`` (optional) how they are drawn, for example ``uniform`` or
    ``weighted (40% positive, 30% negative, 30% neutral)``. Values that come from
    an input file are described in ``description`` instead.
    """

    values: Optional[List[str]] = None
    distribution: Optional[str] = None

    @field_validator("values")
    @classmethod
    def _values(cls, value):
        if value is not None and (not value or any(not v.strip() for v in value)):
            raise ValueError("CategoricalField.values needs at least one non-blank value")
        if value is not None and len(set(value)) != len(value):
            raise ValueError("CategoricalField.values names a value twice")
        return value

    @field_validator("distribution")
    @classmethod
    def _distribution(cls, value):
        return None if value is None else _check_line(value, "CategoricalField.distribution")

    def render(self) -> str:
        """The field as one bullet: description, values, distribution."""
        parts = [self.description]
        if self.values:
            parts.append(f"one of [{', '.join(self.values)}]")
        if self.distribution:
            parts.append(self.distribution)
        return self._line(", ".join(parts))


_GROUP_HEADERS = {
    "categorical": "**Sample categorical attributes** with specified distributions:",
    "llm_generated": "**LLM-generated fields**:",
    "programmatic": "**Compute programmatic fields**:",
}


class DataGeneration(_SpecPart):
    """The spec's Data Generation section: the record's fields by generation step.

    * ``categorical`` — fields sampled first, each a :class:`CategoricalField`;
    * ``llm_generated`` — fields an LLM writes from them, each a :class:`DataField`;
    * ``programmatic`` — fields computed in code, each a :class:`DataField`.

    Field names are unique across the three. ``overview`` (optional) is text
    before the Data Fields; ``text`` (optional) is Data Fields text kept as
    written (what :meth:`SdgSpec.from_markdown` keeps when the list does not follow
    the template's shape), rendered after the groups. At least one field, or
    ``text``, is required.
    """

    categorical: List[CategoricalField] = Field(default_factory=list)
    llm_generated: List[DataField] = Field(default_factory=list)
    programmatic: List[DataField] = Field(default_factory=list)
    overview: Optional[Text] = None
    text: Optional[Text] = None

    @field_validator("overview", "text")
    @classmethod
    def _texts(cls, value, info):
        return _check_text(value, f"DataGeneration.{info.field_name}")

    @model_validator(mode="after")
    def _fields(self):
        fields = self.categorical + self.llm_generated + self.programmatic
        if not fields and self.text is None:
            raise ValueError(
                "DataGeneration needs at least one field (categorical, llm_generated or "
                "programmatic), or the Data Fields text"
            )
        seen = set()
        for f in fields:
            if f.name in seen:
                raise ValueError(f"the field {f.name!r} is defined twice in DataGeneration")
            seen.add(f.name)
        return self

    def render_fields(self) -> str:
        """The Data Fields subsection's body: the numbered groups, then the text."""
        groups = [
            (key, getattr(self, key))
            for key in ("categorical", "llm_generated", "programmatic")
            if getattr(self, key)
        ]
        blocks = []
        for number, (key, fields) in enumerate(groups, 1):
            lines = [f"{number}. {_GROUP_HEADERS[key]}"]
            lines += ["    " + f.render() for f in fields]
            blocks.append("\n".join(lines))
        if self.text is not None:
            blocks.append(_render_text(self.text))
        return "\n\n".join(blocks)


# ── Data Verification ────────────────────────────────────────────────────────────


class DataVerification(_SpecPart):
    """The spec's Data Verification section: how each record is verified.

    * ``verification_mode`` — ``deterministic`` (pure Python checks, no LLM call)
      or ``llm-augmented`` (one LLM call per record for semantic checks). The
      rendered spec carries the mode's directive sentence
      (:data:`~sagemaker.ai_registry.data_preparer.sdg.spec.MODE_DIRECTIVES`)
      verbatim, so the generated verifier is the intended kind.
    * ``structural_checks`` — format, field presence, value ranges; always run.
    * ``semantic_checks`` — subjective checks, consolidated into one LLM call per
      record; ``llm-augmented`` only (an error under ``deterministic``).
    * ``best_of_k`` (optional) — accept a record when at least K of the semantic
      checks pass (1 <= K <= the number of semantic checks). The template's
      default: N <= 2 all must pass, N = 3-4 K = N-1, N >= 5 K = N-2.
    * ``notes`` (optional) — text on how the mode is implemented, rendered under
      the directive.
    * ``text`` (optional) — Checks text kept as written (what
      :meth:`SdgSpec.from_markdown` keeps when the list does not follow the
      template's shape), rendered after the check lists.

    At least one structural check, or ``text``, is required. ``llm-augmented``
    with no semantic check (and no ``text``) builds with a warning.
    """

    verification_mode: Literal["deterministic", "llm-augmented"]
    structural_checks: List[str] = Field(default_factory=list)
    semantic_checks: List[str] = Field(default_factory=list)
    best_of_k: Optional[int] = None
    notes: Optional[Text] = None
    text: Optional[Text] = None

    @field_validator("verification_mode", mode="before")
    @classmethod
    def _mode(cls, value):
        if isinstance(value, str):
            value = value.strip().strip("`").strip().lower()
            if re.fullmatch(r"llm[\s_-]*augmented", value):
                return "llm-augmented"
        return value

    @field_validator("structural_checks", "semantic_checks")
    @classmethod
    def _checks(cls, value, info):
        if any(not check.strip() for check in value):
            raise ValueError(f"DataVerification.{info.field_name} has a blank check")
        return [check.strip() for check in value]

    @field_validator("notes", "text")
    @classmethod
    def _texts(cls, value, info):
        return _check_text(value, f"DataVerification.{info.field_name}")

    @model_validator(mode="after")
    def _rules(self):
        if not self.structural_checks and self.text is None:
            raise ValueError(
                "DataVerification needs at least one structural check (format, field "
                "presence, value ranges), or the Checks text"
            )
        if self.verification_mode == "deterministic" and self.semantic_checks:
            raise ValueError(
                "semantic_checks need an LLM call, so they require "
                "verification_mode='llm-augmented'; under 'deterministic' move them to "
                "structural_checks as pure Python checks, or drop them"
            )
        if self.best_of_k is not None:
            n = len(self.semantic_checks)
            if not n:
                raise ValueError("best_of_k counts semantic checks; give semantic_checks too")
            if not 1 <= self.best_of_k <= n:
                raise ValueError(f"best_of_k must be between 1 and {n}, the semantic checks")
        return self

    def render_mode(self) -> str:
        """The Verification Mode subsection's body: the mode, its directive, the notes."""
        parts = [f"Mode: `{self.verification_mode}`", MODE_DIRECTIVES[self.verification_mode]]
        if self.notes is not None:
            parts.append(_render_text(self.notes))
        return "\n\n".join(parts)

    def render_checks(self) -> str:
        """The Checks subsection's body: the structural and semantic lists, the text."""
        blocks = []
        number = 0
        if self.structural_checks:
            number += 1
            lines = [f"{number}. **Structural checks**:"]
            lines += [f"    - {c}" for c in self.structural_checks]
            blocks.append("\n".join(lines))
        if self.semantic_checks:
            number += 1
            n = len(self.semantic_checks)
            accept = (
                f"; accept the sample if at least {self.best_of_k} of these {n} checks pass"
                if self.best_of_k is not None
                else ""
            )
            lines = [
                f"{number}. **Semantic checks (LLM-based)** — single consolidated LLM call "
                f"per record{accept}:"
            ]
            lines += [f"    - {c}" for c in self.semantic_checks]
            blocks.append("\n".join(lines))
        if self.text is not None:
            blocks.append(_render_text(self.text))
        return "\n\n".join(blocks)


# ── the specs ─────────────────────────────────────────────────────────────────────


class _SpecBase(_SpecPart):
    """What both layouts share: the title, ``has_input_data``, warnings, render."""

    title: str
    has_input_data: Optional[bool] = None

    _warnings: List[str] = PrivateAttr(default_factory=list)

    _INPUT_FIELD: ClassVar[str] = "input_data"
    _INPUT_TITLE: ClassVar[str] = "Input Data"

    @property
    def warnings(self) -> List[str]:
        """The warning-level findings, ``"<rule>: <message>"`` each; never raised."""
        return list(self._warnings)

    @field_validator("title")
    @classmethod
    def _title(cls, value):
        value = _check_line(value, "title")
        if value.startswith("#"):
            raise ValueError("title is the heading's text, without the leading #")
        return value

    @model_validator(mode="before")
    @classmethod
    def _resolve_input(cls, data):
        """``has_input_data`` left None is the presence of the input section."""
        if isinstance(data, dict) and data.get("has_input_data") is None:
            data = {**data, "has_input_data": data.get(cls._INPUT_FIELD) is not None}
        return data

    def _check_input(self) -> None:
        present = getattr(self, self._INPUT_FIELD) is not None
        if self.has_input_data and not present:
            raise ValueError(
                f"has_input_data=True but {self._INPUT_FIELD} is not set: name each input "
                "file and the schema of its records, the only way the generator learns what "
                "is in the file"
            )
        if self.has_input_data is False and present:
            raise ValueError(
                f"has_input_data=False but {self._INPUT_FIELD} is set: a job without input "
                f"data omits the {self._INPUT_TITLE} section"
            )

    def _check_rendered(self, extra: List[str]) -> None:
        """Run check_spec on the rendering: an error raises, warnings are kept."""
        result = check_spec(self.render(), has_input_data=self.has_input_data)
        errors = [f"{f.rule}: {f.message}" for f in result.findings if f.severity == "error"]
        if errors:
            raise ValueError("the rendered spec fails check_spec: " + "; ".join(errors))
        self._warnings = extra + [
            f"{f.rule}: {f.message}" for f in result.findings if f.severity == "warning"
        ]

    def render(self) -> str:  # pragma: no cover - overridden
        """The spec as markdown."""
        raise NotImplementedError

    def save(self, path: Union[str, Path]) -> Path:
        """Write :meth:`render` to ``path`` (UTF-8, local only) and return the path."""
        path = Path(path)
        path.write_text(self.render(), encoding="utf-8")
        return path


def _section(title: str, body: str, level: int = 2) -> str:
    return f"{'#' * level} {title}\n{body}\n" if body else f"{'#' * level} {title}\n"


class SdgSpec(_SpecBase):
    """A field-driven SyntheticDataGeneration spec, validated when it is built.

    Fields, one per section of the template (in render order):

    * ``title`` (str): the spec's ``#`` heading, one line.
    * ``use_case_context`` (str or list of str): the problem, the users, how the
      data is used (which model, SFT or DPO, ...).
    * ``quality_standards`` (str or list of str): what good records look like.
    * ``input_data`` (:class:`InputData`, optional): the input files and their
      schema, the anchor field. Required when the job is given input data, absent
      otherwise.
    * ``input_data_preparation`` (str or list of str, optional): preprocessing of
      the input data.
    * ``output_schema`` (:class:`OutputSchema`): the record format by name, and one
      record's JSON structure.
    * ``data_generation`` (:class:`DataGeneration`): the fields by generation step.
    * ``generation_constraints`` (str or list of str, optional): rules for reaching
      the quality standards.
    * ``additional_notes`` (str or list of str, optional): edge cases, hints.
    * ``data_verification`` (:class:`DataVerification`): the verification mode and
      the checks.
    * ``has_input_data`` (bool, optional): whether the job is given input data.
      None (default) takes it from ``input_data``; set, it must agree.

    A list of str renders as ``- `` bullets; a str renders as written (markdown).

    Raises:
        pydantic.ValidationError: a rule fails: a required section is missing or
            empty, ``output_format`` is not a supported format, ``input_data``
            disagrees with ``has_input_data``, semantic checks under
            ``deterministic``, a field defined twice, ``best_of_k`` out of range,
            an unknown key, or a ``check_spec`` error on the rendering.

    The rest (warnings, ``render``, ``from_markdown``) is in this module's
    docstring: ``help(sagemaker.ai_registry.data_preparer.sdg.spec_model)``.

    Example::

        from sagemaker.ai_registry.data_preparer.sdg import (
            DataField, DataGeneration, DataVerification, OutputSchema, SdgSpec,
        )

        spec = SdgSpec(
            title="Support Answers",
            use_case_context="Train a model to answer customer support questions.",
            quality_standards=["Accuracy: answers are correct."],
            output_schema=OutputSchema(
                output_format="HF_Prompt_Completion",
                record_structure={"prompt": "{question}", "completion": "{answer}"},
            ),
            data_generation=DataGeneration(llm_generated=[
                DataField(name="question", description="Write a customer question."),
                DataField(name="answer", description="Answer the question."),
            ]),
            data_verification=DataVerification(
                verification_mode="deterministic",
                structural_checks=["prompt and completion are non-empty strings"],
            ),
        )
        open("spec.md", "w", encoding="utf-8").write(spec.render())
    """

    title: str = "Synthetic Data Specification"
    use_case_context: Text
    quality_standards: Text
    input_data: Optional[InputData] = None
    input_data_preparation: Optional[Text] = None
    output_schema: OutputSchema
    data_generation: DataGeneration
    generation_constraints: Optional[Text] = None
    additional_notes: Optional[Text] = None
    data_verification: DataVerification

    @field_validator(
        "use_case_context",
        "quality_standards",
        "input_data_preparation",
        "generation_constraints",
        "additional_notes",
    )
    @classmethod
    def _texts(cls, value, info):
        return _check_text(value, info.field_name)

    @model_validator(mode="after")
    def _rules(self):
        self._check_input()
        extra = []
        verification = self.data_verification
        if (
            verification.verification_mode == "llm-augmented"
            and not verification.semantic_checks
            and verification.text is None
        ):
            extra.append(
                "verification-mode: llm-augmented with no semantic check: the verifier makes "
                "an LLM call with nothing named to check; add semantic_checks or use "
                "deterministic"
            )
        self._check_rendered(extra)
        return self

    def render(self) -> str:
        """The spec as markdown, in the template's heading structure.

        Sections are ``##`` (the title ``#``, Data Fields, Generation Constraints,
        Additional Notes, Verification Mode and Checks ``###``). The Output Schema
        names the format, and the Verification Mode carries the chosen mode's
        directive sentence verbatim.
        ``check_spec(spec.render(), has_input_data=spec.has_input_data)`` reports
        no error, and exactly the spec's warnings.
        """
        out = [
            f"# {self.title}\n",
            _section("Use Case Context", _render_text(self.use_case_context)),
            _section("Quality Standards", _render_text(self.quality_standards)),
        ]
        if self.input_data is not None:
            out.append(_section("Input Data", self.input_data.render()))
        if self.input_data_preparation is not None:
            out.append(
                _section("Input Data Preparation", _render_text(self.input_data_preparation))
            )
        out.append(_section("Output Schema", self.output_schema.render()))
        generation = self.data_generation
        out.append(
            _section(
                "Data Generation",
                "" if generation.overview is None else _render_text(generation.overview),
            )
        )
        out.append(_section("Data Fields", generation.render_fields(), 3))
        if self.generation_constraints is not None:
            out.append(
                _section("Generation Constraints", _render_text(self.generation_constraints), 3)
            )
        if self.additional_notes is not None:
            out.append(_section("Additional Notes", _render_text(self.additional_notes), 3))
        out.append(_section("Data Verification", ""))
        out.append(_section("Verification Mode", self.data_verification.render_mode(), 3))
        out.append(_section("Checks", self.data_verification.render_checks(), 3))
        return "\n".join(out)

    @classmethod
    def from_markdown(cls, text: str, has_input_data: Optional[bool] = None) -> "SdgSpec":
        """Build a spec from an existing field-driven markdown spec, best effort.

        Each section is found the way ``check_spec`` finds it. The Data Fields and
        Checks become typed fields when every line follows the template's list
        shape (``N. **Group**:`` headers, ``- name (Core): ...`` fields, ``- check``
        items), and are kept as ``text`` otherwise; every other section is kept as
        text. Content outside the template's sections goes to ``additional_notes``.
        A spec with no Verification Mode gets ``llm-augmented`` when it has semantic
        checks and ``deterministic`` otherwise. Both choices are noted in
        ``warnings``. The rendering keeps the content, not the exact bytes.

        Args:
            text (str): The spec, as markdown.
            has_input_data (bool): As for the constructor; None (default) takes it
                from the Input Data section.

        Returns:
            SdgSpec: The built spec.

        Raises:
            DataPreparerOperatorError: ``text`` is not a string, or is a tabular
                spec (use :meth:`TabularSdgSpec.from_markdown`).
            pydantic.ValidationError: The spec breaks a rule (for example, its
                Output Schema names no supported format or shows no JSON
                structure).

        Example::

            from sagemaker.ai_registry.data_preparer.sdg import SdgSpec

            with open("my_data_spec.md", encoding="utf-8") as fh:
                spec = SdgSpec.from_markdown(fh.read())
            print(spec.warnings)
            spec.save("my_data_spec.md")
        """
        doc = _Doc(text, "tabular")
        notes: List[str] = []
        fields: Dict[str, Any] = {"has_input_data": has_input_data}
        if doc.title:
            fields["title"] = doc.title
        for key, name in (
            ("use case context", "use_case_context"),
            ("quality standards", "quality_standards"),
            ("input data preparation", "input_data_preparation"),
            ("generation constraints", "generation_constraints"),
            ("additional notes", "additional_notes"),
        ):
            fields[name] = doc.text(doc.find(key))
        input_text = doc.text(doc.find("input data"))
        if input_text is not None:
            fields["input_data"] = {"text": input_text}
        elif doc.find("input data") is not None:
            fields["input_data"] = {"text": "(no text)"}
        fields["output_schema"] = _output_schema(doc)
        fields["data_generation"] = _data_generation(doc)
        fields["data_verification"] = _data_verification(doc, notes)
        leftover = doc.leftover()
        if leftover:
            notes.append(
                "from-markdown: text outside the template's sections was kept under "
                "Additional Notes"
            )
            fields["additional_notes"] = "\n\n".join(
                t for t in (fields["additional_notes"], leftover) if t
            )
        spec = cls.model_validate({k: v for k, v in fields.items() if v is not None})
        spec._warnings = notes + spec._warnings
        return spec


class TabularSdgSpec(_SpecBase):
    """A tabular SyntheticDataGeneration spec (CSV, Parquet or SQLite rows).

    Fields, one per section of the tabular layout (in render order):

    * ``title`` (str): the ``#`` heading; default ``Tabular Data Generation``.
    * ``overall_goal`` (str or list of str): what to generate.
    * ``input_format`` (str or list of str, optional): the input files and their
      columns or tables. Required when the job is given input data, absent
      otherwise.
    * ``prepare_batch`` (str or list of str): what to load or define once.
    * ``generator`` (str or list of str): one row (or one parent+children group)
      per call, with the row's shape.
    * ``verify_sample`` (str or list of str): per-row structural checks.
    * ``output_constraints`` (str or list of str, optional): the Tabular Output
      Constraints, the delivery format and row rules. Missing builds with a warning.
    * ``delivery`` (``csv``, ``parquet`` or ``sqlite``, optional): the delivery
      format. Rendered as ``Output as <delivery>.`` in the goal (Parquet and
      SQLite) and ``- Output format: <Delivery>`` in the constraints, unless the
      text already says so; an ``Output format:`` or ``Output as`` that names
      another delivery is an error. None leaves the text as written (CSV unless
      it says otherwise).
    * ``has_input_data`` (bool, optional): as for :class:`SdgSpec`, against
      ``input_format``.

    A tabular dataset's hub format is always ``Custom``; there is no Output Schema.

    Raises:
        pydantic.ValidationError: a required section is missing or empty,
            ``input_format`` disagrees with ``has_input_data``, ``delivery``
            disagrees with the text, an unknown key, or a ``check_spec`` error on
            the rendering.

    Example::

        from sagemaker.ai_registry.data_preparer.sdg import TabularSdgSpec

        spec = TabularSdgSpec(
            overall_goal="Generate 500 synthetic e-commerce transaction records.",
            prepare_batch="Store the schema: transaction_id, quantity, unit_price.",
            generator='Output a JSON object: {"transaction_id": <int>, "quantity": <int>, '
            '"unit_price": <float>}',
            verify_sample=["Confirm the record has exactly 3 fields",
                           "Confirm quantity is an integer between 1 and 10"],
            delivery="parquet",
            output_constraints=["One record per sample.", "Decimals: round to 2 places."],
        )
        spec.save("ecommerce_parquet.md")
    """

    _INPUT_FIELD: ClassVar[str] = "input_format"
    _INPUT_TITLE: ClassVar[str] = "Input Format"

    title: str = "Tabular Data Generation"
    overall_goal: Text
    input_format: Optional[Text] = None
    prepare_batch: Text
    generator: Text
    verify_sample: Text
    output_constraints: Optional[Text] = None
    delivery: Optional[Literal["csv", "parquet", "sqlite"]] = None

    @field_validator(
        "overall_goal",
        "input_format",
        "prepare_batch",
        "generator",
        "verify_sample",
        "output_constraints",
    )
    @classmethod
    def _texts(cls, value, info):
        return _check_text(value, info.field_name)

    @field_validator("delivery", mode="before")
    @classmethod
    def _delivery(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _rules(self):
        self._check_input()
        if self.delivery is not None:
            for where, pattern in (
                ("output_constraints", _OUTPUT_FORMAT_LINE),
                ("overall_goal", _OUTPUT_AS),
            ):
                value = getattr(self, where)
                for m in pattern.finditer("" if value is None else _render_text(value)):
                    name = m.group(1).lower()
                    if name in TABULAR_DELIVERIES and name != self.delivery:
                        raise ValueError(
                            f"delivery={self.delivery!r} but {where} states {name}; "
                            "make them agree"
                        )
        self._check_rendered([])
        return self

    def render(self) -> str:
        """The spec as markdown, in the tabular layout's heading structure.

        ``check_spec(spec.render(), has_input_data=spec.has_input_data)`` reports
        no error, and exactly the spec's warnings.
        """
        goal = _render_text(self.overall_goal)
        if self.delivery in ("parquet", "sqlite") and not _OUTPUT_AS.search(goal):
            goal += f"\n\nOutput as {self.delivery}."
        out = [f"# {self.title}\n", _section("Overall Goal", goal)]
        if self.input_format is not None:
            out.append(_section("Input Format", _render_text(self.input_format)))
        out += [
            _section("prepare_batch", _render_text(self.prepare_batch)),
            _section("generator", _render_text(self.generator)),
            _section("verify_sample", _render_text(self.verify_sample)),
        ]
        constraints = (
            "" if self.output_constraints is None else _render_text(self.output_constraints)
        )
        if self.delivery is not None and not _OUTPUT_FORMAT_LINE.search(constraints):
            line = f"- Output format: {_DELIVERY_NAMES[self.delivery]}"
            constraints = f"{line}\n{constraints}" if constraints else line
        if constraints:
            out.append(_section("Tabular Output Constraints", constraints))
        return "\n".join(out)

    @classmethod
    def from_markdown(cls, text: str, has_input_data: Optional[bool] = None) -> "TabularSdgSpec":
        """Build a spec from an existing tabular markdown spec, best effort.

        Each section is found the way ``check_spec`` finds it and kept as text.
        ``delivery`` is read from an ``Output format:`` line of the Tabular Output
        Constraints, or else from ``Output as <format>`` in the Overall Goal.
        Content outside the layout's sections is appended to ``overall_goal``,
        noted in ``warnings``. The rendering keeps the content, not the exact bytes.

        Args:
            text (str): The spec, as markdown.
            has_input_data (bool): As for the constructor; None (default) takes it
                from the Input Format section.

        Returns:
            TabularSdgSpec: The built spec.

        Raises:
            DataPreparerOperatorError: ``text`` is not a string, or is a
                field-driven spec (use :meth:`SdgSpec.from_markdown`).
            pydantic.ValidationError: The spec breaks a rule.

        Example::

            from sagemaker.ai_registry.data_preparer.sdg import TabularSdgSpec

            with open("tabular_spec.md", encoding="utf-8") as fh:
                spec = TabularSdgSpec.from_markdown(fh.read(), has_input_data=True)
        """
        doc = _Doc(text, "field-driven")
        fields: Dict[str, Any] = {"has_input_data": has_input_data}
        if doc.title:
            fields["title"] = doc.title
        for key, name in (
            ("overall goal", "overall_goal"),
            ("input format", "input_format"),
            ("prepare_batch", "prepare_batch"),
            ("generator", "generator"),
            ("verify_sample", "verify_sample"),
            ("tabular output constraints", "output_constraints"),
        ):
            fields[name] = doc.text(doc.find(key))
        if doc.find("input format") is not None and fields["input_format"] is None:
            fields["input_format"] = "(no text)"
        fields["delivery"] = _stated_delivery(fields["output_constraints"], fields["overall_goal"])
        notes = []
        leftover = doc.leftover()
        if leftover:
            notes.append(
                "from-markdown: text outside the tabular layout's sections was appended to "
                "Overall Goal"
            )
            fields["overall_goal"] = "\n\n".join(t for t in (fields["overall_goal"], leftover) if t)
        spec = cls.model_validate({k: v for k, v in fields.items() if v is not None})
        spec._warnings = notes + spec._warnings
        return spec


# ── from_markdown helpers ────────────────────────────────────────────────────────


class _Doc:
    """A markdown spec split the way ``check_spec`` splits it, with line ranges."""

    def __init__(self, text: str, refuse_layout: str):
        if not isinstance(text, str):
            raise DataPreparerOperatorError(
                f"text must be the spec's markdown (str), not {type(text).__name__}"
            )
        layout = check_spec(text).layout
        if layout == refuse_layout:
            other = "TabularSdgSpec" if layout == "tabular" else "SdgSpec"
            raise DataPreparerOperatorError(
                f"this is a {layout} spec; load it with {other}.from_markdown"
            )
        self.lines = text.splitlines()
        self.sections, _ = _parse(text)
        self.title: Optional[str] = None
        self._covered = set()
        first = self.sections[0] if self.sections else None
        known = _KNOWN_KEYS
        if first is not None and first.level == 1 and first.key not in known:
            self.title = re.sub(r"[*`]", "", first.title).strip() or None
            self._covered.add(first.start)

    def end(self, section: _Section) -> int:
        """The line index after ``section``'s last line, subsections included."""
        index = self.sections.index(section)
        for later in self.sections[index + 1 :]:
            if later.level <= section.level:
                return later.start
        return len(self.lines)

    def find(self, key: str, within: Optional[_Section] = None) -> Optional[_Section]:
        """The first section titled ``key`` (normalised), inside ``within`` if given."""
        for s in self.sections:
            if s.key != key:
                continue
            if within is not None and not within.start < s.start < self.end(within):
                continue
            return s
        return None

    def raw(self, section: _Section, skip: Tuple[Optional[_Section], ...] = ()) -> List[str]:
        """``section``'s lines without its heading, minus the ranges of ``skip``."""
        drop = set()
        for s in skip:
            if s is not None:
                drop.update(range(s.start, self.end(s)))
        span = range(section.start, self.end(section))
        self._covered.update(span)
        return [self.lines[i] for i in span if i != section.start and i not in drop]

    def text(self, section: Optional[_Section], skip=()) -> Optional[str]:
        """:meth:`raw` as one string with blank edges trimmed, None when blank."""
        if section is None:
            return None
        return _join(self.raw(section, skip))

    def leftover(self) -> Optional[str]:
        """The lines no section read, as text (None when blank)."""
        return _join([line for i, line in enumerate(self.lines) if i not in self._covered])


_KNOWN_KEYS = {
    "use case context",
    "quality standards",
    "input data",
    "input data preparation",
    "output schema",
    "data generation",
    "data fields",
    "generation constraints",
    "additional notes",
    "data verification",
    "verification mode",
    "checks",
    "overall goal",
    "input format",
    "prepare_batch",
    "generator",
    "verify_sample",
    "tabular output constraints",
}


def _join(lines: List[str]) -> Optional[str]:
    text = "\n".join(lines).strip("\n").rstrip()
    return text if text.strip() else None


def _output_schema(doc: _Doc) -> Optional[Dict[str, Any]]:
    section = doc.find("output schema")
    if section is None:
        return None
    lines = doc.raw(section)
    structure: Optional[str] = None
    rest: List[str] = []
    fence: Optional[str] = None
    block: List[str] = []
    for line in lines:
        m = _FENCE_LINE.match(line)
        if fence is None and m and structure is None:
            fence = m.group(1)[0] * 3
        elif fence is not None and line.strip().startswith(fence):
            structure, fence = "\n".join(block), None
        elif fence is not None:
            block.append(line)
        else:
            rest.append(line)
    description = _join(rest)
    text = "\n".join(lines)
    named = sorted(
        (pattern.search(text).start(), name)
        for name, pattern in _FORMAT_PATTERNS.items()
        if pattern.search(text)
    )
    output_format = named[0][1] if named else ("Custom" if _CUSTOM.search(text) else "")
    return {
        "output_format": output_format,
        "record_structure": structure if structure is not None else "",
        "description": description,
    }


_FIELD_LINE = re.compile(
    r"^(\s*)[-*]\s+`?([A-Za-z_][\w.\-]*)`?\s*\(\s*(core|auxiliary)\s*\)\s*:\s*(.+)$", re.I
)
_ITEM_LINE = re.compile(r"^(\s*)[-*]\s+(.+)$")
_GROUP_LINE = re.compile(r"^\s*\d+[.)]\s+(.+)$")


def _group_of(header: str, groups: Dict[str, str]) -> Optional[str]:
    lowered = header.lower()
    return next((group for word, group in groups.items() if word in lowered), None)


def _parse_list(lines: List[str], groups: Dict[str, str], item: "re.Pattern"):
    """``{group: [match, ...]}`` when every line is a header, an item or blank, else None.

    An indented line that is not an item continues the item before it; an item
    nested under another makes the list too rich to keep typed, so it is None.
    """
    parsed: Dict[str, List[List[str]]] = {}
    current: Optional[str] = None
    indent: Optional[int] = None
    for line in lines:
        if not line.strip():
            continue
        header = _GROUP_LINE.match(line)
        m = item.match(line)
        if header and not m:
            current = _group_of(header.group(1), groups)
            if current is None:
                return None
            parsed.setdefault(current, [])
            indent = None
        elif m and current is not None:
            if indent is None:
                indent = len(m.group(1))
            if len(m.group(1)) != indent:
                return None
            parsed[current].append(list(m.groups()[1:]))
        elif current is not None and parsed[current] and line[:1].isspace():
            parsed[current][-1][-1] += " " + line.strip()
        else:
            return None
    return parsed if any(parsed.values()) else None


def _data_generation(doc: _Doc) -> Optional[Dict[str, Any]]:
    section = doc.find("data generation")
    fields_section = doc.find("data fields")
    if section is None and fields_section is None:
        return None
    skip = tuple(doc.find(k) for k in ("data fields", "generation constraints", "additional notes"))
    overview = doc.text(section, skip) if section is not None else None
    raw = doc.raw(fields_section) if fields_section is not None else []
    out: Dict[str, Any] = {"overview": overview}
    if fields_section is None:
        out = {"text": overview}
        return out
    parsed = _parse_list(
        raw,
        {"categorical": "categorical", "llm": "llm_generated", "programmatic": "programmatic"},
        _FIELD_LINE,
    )
    if parsed is None:
        out["text"] = _join(raw)
        return out
    for group, items in parsed.items():
        out[group] = [
            {"name": name, "priority": priority, "description": description}
            for name, priority, description in items
        ]
    return out


def _data_verification(doc: _Doc, notes: List[str]) -> Optional[Dict[str, Any]]:
    section = doc.find("data verification")
    mode_section = doc.find("verification mode")
    if section is None and mode_section is None:
        return None
    checks_section = doc.find("checks", within=section) if section is not None else None
    rest = doc.text(section, (mode_section, checks_section)) if section is not None else None
    if checks_section is not None:
        checks_raw = doc.raw(checks_section)
        mode_notes = [rest] if rest else []
    else:
        checks_raw = rest.splitlines() if rest else []
        mode_notes = []
    out: Dict[str, Any] = {}
    parsed = _parse_list(
        checks_raw, {"structural": "structural_checks", "semantic": "semantic_checks"}, _ITEM_LINE
    )
    semantic = False
    if parsed is None:
        out["text"] = _join(checks_raw)
        semantic = bool(re.search(r"\bsemantic\b", "\n".join(checks_raw), re.I))
    else:
        for group, items in parsed.items():
            out[group] = [check for (check,) in items]
        semantic = bool(out.get("semantic_checks"))
        for line in checks_raw:
            k = re.search(r"at least\s+(\d+)\b", line, re.I)
            if k and _GROUP_LINE.match(line) and "semantic" in line.lower():
                out["best_of_k"] = int(k.group(1))
    mode_text = doc.text(mode_section) if mode_section is not None else None
    stated = [m for m, p in _MODES.items() if mode_text and p.search(mode_text)]
    if len(stated) == 1:
        out["verification_mode"] = stated[0]
        mode_text = _strip_mode(mode_text, stated[0])
    else:
        out["verification_mode"] = "llm-augmented" if semantic else "deterministic"
        why = "names both modes" if stated else "names no verification mode"
        notes.append(
            f"from-markdown: the spec {why}; using `{out['verification_mode']}`, from "
            f"whether it has semantic checks"
        )
    if mode_text:
        mode_notes.insert(0, mode_text)
    out["notes"] = "\n\n".join(mode_notes) or None
    return out


def _strip_mode(text: str, mode: str) -> Optional[str]:
    """``text`` without ``mode``'s directive sentence and a line that only names it."""
    words = MODE_DIRECTIVES[mode].split()
    text = re.sub(r"\"?" + r"\s+".join(re.escape(w) for w in words) + r"\"?", "", text, flags=re.I)
    kept = []
    for line in text.splitlines():
        bare = re.sub(r"[*`>\-\"]", " ", line)
        bare = re.sub(r"^\s*(verification\s+)?mode\s*:", "", bare, flags=re.I)
        if _collapse(bare) in (mode, mode.replace("-", " ")):
            continue
        kept.append(line)
    return _join(kept)


def _stated_delivery(constraints: Optional[str], goal: Optional[str]) -> Optional[str]:
    for pattern, text in ((_OUTPUT_FORMAT_LINE, constraints), (_OUTPUT_AS, goal)):
        if not text:
            continue
        m = pattern.search(text)
        if m and m.group(1).lower() in TABULAR_DELIVERIES:
            return m.group(1).lower()
    return None
