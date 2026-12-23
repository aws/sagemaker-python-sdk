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
"""A structural check of a SyntheticDataGeneration spec before it is uploaded.

The service reads a spec (a ``.md`` or ``.txt`` file at ``SpecS3Uri``) as text
and writes the job's generation and verification code from it, so no API refuses
a malformed spec: a missing section only shows up as wrong code or wrong records.
:func:`check_spec` flags what is unambiguous from the spec's markdown headings
and a few named values. It does not judge content.

A spec takes one of two layouts:

**Field-driven** (LLM training data, and the default)::

    # <Title>
    ## Use Case Context          the problem, the users, how the data is used
    ## Quality Standards         what good records look like
    ## Input Data                only when the job is given input data
    ## Input Data Preparation    (optional) preprocessing of the input data
    ## Output Schema             one of SUPPORTED_OUTPUT_FORMATS by name, plus
                                 the JSON structure of one record
    ## Data Generation
    ### Data Fields              fields by generation step: sampled categorical
                                 fields, LLM-generated fields, programmatic fields;
                                 one line each, "- name (Core|Auxiliary): ..."
    ### Generation Constraints   (optional)
    ### Additional Notes         (optional)
    ## Data Verification
    ### Verification Mode        `deterministic` or `llm-augmented`, with the
                                 directive sentence of that mode (below)
    ### Checks                   1. structural checks  2. semantic checks (one
                                 LLM call per record; llm-augmented only)

**Tabular** (CSV, Parquet or SQLite rows; the dataset's format is ``Custom``)::

    ## Overall Goal              what to generate; "Output as parquet" or
                                 "Output as sqlite" for a non-CSV delivery
    ## Input Format              only when the job is given input data
    ## prepare_batch             what to load or define once
    ## generator                 one row (or one parent+children group) per call
    ## verify_sample             per-row structural checks
    ## Tabular Output Constraints  the delivery format and row rules

A heading is a markdown ATX heading (``#`` to ``######``) outside a fenced code
block; titles match case-insensitively, ignoring a trailing ``(optional)`` or
``:``. The layout is the one whose required sections the spec has more of; a tie
is field-driven.

The directive sentence of each verification mode, which the Verification Mode
section should carry verbatim so the generated verifier is the intended kind:

* ``deterministic``: "Do not use LLM to verify samples. All verification must be
  pure Python only. Do not make any LLM calls in the verification function."
* ``llm-augmented``: "Verification MUST include an LLM call to semantically
  validate each generated record. The verify_sample function must call the LLM
  to check subjective quality criteria. Do not skip the LLM verification step."

Rules (severity in brackets; any error makes ``ok`` False):

- required-section [error]: a required section of the layout is missing
  (field-driven: Use Case Context, Quality Standards, Output Schema, Data
  Generation, Data Verification; tabular: Overall Goal, prepare_batch,
  generator, verify_sample).
- empty-section [error]: a required section has no text, its subsections'
  included.
- input-data [error]: ``has_input_data=True`` and no Input Data (tabular: Input
  Format) section, which is the only place the generator learns the input's
  schema; or ``has_input_data=False`` and the section is present, which a job
  without input data must omit. [warning]: ``has_input_data=False`` and an
  Input Data Preparation section is present. Not checked when
  ``has_input_data`` is None.
- output-format [error]: the field-driven Output Schema names none of
  :data:`SUPPORTED_OUTPUT_FORMATS` (spaces, ``_`` and ``-`` are
  interchangeable, case does not matter, ``HuggingFace`` stands for ``HF``).
  [warning]: it names only ``Custom``, which finalizes but no fine-tuning
  pipeline takes as is; it names more than one format; or a tabular spec's
  ``Output format:`` line names a delivery other than CSV, Parquet or SQLite.
- verification-mode [error]: the field-driven Verification Mode section names
  neither ``deterministic`` nor ``llm-augmented``. [warning]: there is no
  Verification Mode section (the code generator then picks); it names both
  modes; or it lacks the directive sentence of the mode it names.
- recommended-section [warning]: a section the layout's template has but the
  service can do without is missing (field-driven: Data Fields; tabular:
  Tabular Output Constraints).
- duplicate-section [warning]: a section title appears more than once.
- placeholder [warning]: a line that is a whole ``[Bracketed instruction]``
  (a capitalised sentence in square brackets, no quotes or braces), as the
  template's placeholders are, outside a code block.
"""

from __future__ import absolute_import

import re
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict

from sagemaker.ai_registry.data_preparer._operator_result import OperatorResult
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.sdg.formats import SUPPORTED_OUTPUT_FORMATS

FIELD_DRIVEN_REQUIRED = (
    "Use Case Context",
    "Quality Standards",
    "Output Schema",
    "Data Generation",
    "Data Verification",
)
TABULAR_REQUIRED = ("Overall Goal", "prepare_batch", "generator", "verify_sample")
MODE_DIRECTIVES = {
    "deterministic": "Do not use LLM to verify samples. All verification must be pure Python "
    "only. Do not make any LLM calls in the verification function.",
    "llm-augmented": "Verification MUST include an LLM call to semantically validate each "
    "generated record. The verify_sample function must call the LLM to check subjective "
    "quality criteria. Do not skip the LLM verification step.",
}
TABULAR_DELIVERIES = ("csv", "parquet", "sqlite")

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_PLACEHOLDER = re.compile(r"^\s*\[[A-Z][^\[\]{}\"]{19,}\]\s*$")
_MODES = {
    "deterministic": re.compile(r"\bdeterministic\b", re.I),
    "llm-augmented": re.compile(r"\bllm[\s_-]*augmented\b", re.I),
}


def _format_pattern(name: str) -> "re.Pattern":
    parts = [re.escape(p) for p in name.split("_")]
    if parts[0].lower() == "hf":
        parts[0] = r"(?:hf|hugging[\s_-]*face)"
    return re.compile(r"(?<![a-z0-9])" + r"[\s_-]*".join(parts) + r"(?![a-z0-9])", re.I)


_FORMAT_PATTERNS = {name: _format_pattern(name) for name in SUPPORTED_OUTPUT_FORMATS}
_CUSTOM = re.compile(r"(?<![a-z0-9])custom(?![a-z0-9])", re.I)


class SpecFinding(BaseModel):
    """One finding of :func:`check_spec`.

    ``rule`` names the check, ``section`` the section title it concerns (None
    for the spec as a whole), ``severity`` is ``error`` or ``warning`` and
    ``message`` says what to change.
    """

    model_config = ConfigDict(extra="forbid")

    rule: str
    section: Optional[str] = None
    severity: str
    message: str


class SpecCheckResult(OperatorResult):
    """What :func:`check_spec` found.

    ``ok`` is True when no finding is an error (warnings allowed). ``layout`` is
    ``field-driven`` or ``tabular``; ``output_format`` the supported format the
    Output Schema names (``Custom`` for a tabular spec, None when none or
    several are named); ``verification_mode`` the mode the Verification Mode
    section names, or None. ``findings`` lists errors and warnings, rule by
    rule. ``to_json()`` keeps None values, so every finding has the
    same four keys.
    """

    ok: bool
    layout: str
    output_format: Optional[str] = None
    verification_mode: Optional[str] = None
    findings: List[SpecFinding]

    def to_json(self):
        """The JSON-ready result the command line prints, None values kept."""
        return self.model_dump(exclude={"events", "warnings"}, mode="json")


class _Section:
    """A heading and the lines up to the next heading of the same or a higher level."""

    def __init__(self, level: int, title: str, start: int):
        self.level, self.title, self.start = level, title, start
        self.own: List[str] = []  # lines before the first subheading
        self.body: List[str] = []  # every line of the section, subsections included

    @property
    def key(self) -> str:
        return _normalize_title(self.title)


def _normalize_title(title: str) -> str:
    title = re.sub(r"[*`]", "", title).strip()
    title = re.sub(r"\s*\(optional\)\s*$", "", title, flags=re.I)
    return re.sub(r"\s+", " ", title.rstrip(":").strip()).lower()


def _parse(text: str) -> Tuple[List[_Section], List[str]]:
    """The sections of ``text`` in order, and its lines outside fenced code blocks."""
    sections: List[_Section] = []
    prose: List[str] = []
    open_stack: List[_Section] = []
    fence: Optional[str] = None
    for i, line in enumerate(text.splitlines()):
        m = _FENCE.match(line)
        if fence is None and m:
            fence = m.group(1)[0] * 3
        elif fence is not None and line.strip().startswith(fence):
            fence = None
        elif fence is None:
            h = _HEADING.match(line)
            if h:
                section = _Section(len(h.group(1)), h.group(2), i)
                while open_stack and open_stack[-1].level >= section.level:
                    open_stack.pop()
                open_stack.append(section)
                sections.append(section)
                continue
            prose.append(line)
        for s in open_stack:
            s.body.append(line)
        if open_stack:
            open_stack[-1].own.append(line)
    return sections, prose


def _first(sections: List[_Section], title: str) -> Optional[_Section]:
    key = title.lower()
    return next((s for s in sections if s.key == key), None)


def _has_text(lines: List[str]) -> bool:
    return any(line.strip() and not re.fullmatch(r"\s*(`{3,}|~{3,}).*", line) for line in lines)


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class _Checker:
    """Collects the findings of one spec."""

    def __init__(self, text: str, has_input_data: Optional[bool]):
        self.sections, self.prose = _parse(text)
        self.has_input_data = has_input_data
        self.findings: List[SpecFinding] = []
        self.output_format: Optional[str] = None
        self.verification_mode: Optional[str] = None
        keys = {s.key for s in self.sections}
        field_hits = sum(t.lower() in keys for t in FIELD_DRIVEN_REQUIRED)
        tabular_hits = sum(t.lower() in keys for t in TABULAR_REQUIRED)
        self.layout = "tabular" if tabular_hits > field_hits else "field-driven"

    def add(self, rule: str, section: Optional[str], severity: str, message: str) -> None:
        self.findings.append(
            SpecFinding(rule=rule, section=section, severity=severity, message=message)
        )

    def run(self) -> SpecCheckResult:
        tabular = self.layout == "tabular"
        self._required(TABULAR_REQUIRED if tabular else FIELD_DRIVEN_REQUIRED)
        self._input_data("Input Format" if tabular else "Input Data")
        if tabular:
            self.output_format = "Custom"
            self._tabular_delivery()
            self._recommended("Tabular Output Constraints", "the delivery format and row rules")
        else:
            self._output_format()
            self._verification_mode()
            self._recommended("Data Fields", "the field definitions, under Data Generation")
        self._duplicates()
        self._placeholders()
        return SpecCheckResult(
            ok=not any(f.severity == "error" for f in self.findings),
            layout=self.layout,
            output_format=self.output_format,
            verification_mode=self.verification_mode,
            findings=self.findings,
        )

    def _required(self, titles) -> None:
        for title in titles:
            section = _first(self.sections, title)
            if section is None:
                other = (
                    " (or use the tabular layout: Overall Goal, prepare_batch, generator, "
                    "verify_sample)"
                    if self.layout == "field-driven"
                    else ""
                )
                self.add(
                    "required-section",
                    title,
                    "error",
                    f"no `{title}` section; the {self.layout} layout requires it{other}",
                )
            elif not _has_text(section.body):
                self.add("empty-section", title, "error", f"the `{title}` section has no text")

    def _input_data(self, title: str) -> None:
        present = _first(self.sections, title) is not None
        if self.has_input_data is True and not present:
            self.add(
                "input-data",
                title,
                "error",
                f"the job is given input data but the spec has no `{title}` section: name "
                "each input file and the schema of its records, the only way the generator "
                "learns what is in the file",
            )
        elif self.has_input_data is False and present:
            self.add(
                "input-data",
                title,
                "error",
                f"the job has no input data, so omit the `{title}` section entirely",
            )
        if self.has_input_data is False and _first(self.sections, "Input Data Preparation"):
            self.add(
                "input-data",
                "Input Data Preparation",
                "warning",
                "the job has no input data, so the `Input Data Preparation` section has "
                "nothing to prepare",
            )

    def _output_format(self) -> None:
        section = _first(self.sections, "Output Schema")
        if section is None:
            return
        text = "\n".join(section.body)
        named = [name for name, pattern in _FORMAT_PATTERNS.items() if pattern.search(text)]
        if len(named) == 1:
            self.output_format = named[0]
        elif len(named) > 1:
            self.add(
                "output-format",
                "Output Schema",
                "warning",
                f"the Output Schema names several formats ({', '.join(named)}); name the one "
                "every record follows",
            )
        elif _CUSTOM.search(text):
            self.add(
                "output-format",
                "Output Schema",
                "warning",
                "the Output Schema names `Custom`: the dataset finalizes, but a fine-tuning "
                "pipeline needs a DataTransformation step before it can take it",
            )
        else:
            self.add(
                "output-format",
                "Output Schema",
                "error",
                "the Output Schema names none of the supported formats ("
                + ", ".join(SUPPORTED_OUTPUT_FORMATS)
                + "); state the format by name and show one record's JSON structure",
            )

    def _tabular_delivery(self) -> None:
        for line in self.prose:
            m = re.search(r"output format\s*:\s*([A-Za-z]+)", line, re.I)
            if m and m.group(1).lower() not in TABULAR_DELIVERIES:
                self.add(
                    "output-format",
                    "Tabular Output Constraints",
                    "warning",
                    f"`Output format: {m.group(1)}` is not a tabular delivery; "
                    "use CSV, Parquet or SQLite",
                )

    def _verification_mode(self) -> None:
        section = _first(self.sections, "Verification Mode")
        if section is None:
            if _first(self.sections, "Data Verification") is not None:
                self.add(
                    "verification-mode",
                    "Verification Mode",
                    "warning",
                    "no `Verification Mode` section, so the code generator picks the kind of "
                    "verifier; state `deterministic` or `llm-augmented` with its directive "
                    "sentence",
                )
            return
        text = "\n".join(section.body)
        modes = [mode for mode, pattern in _MODES.items() if pattern.search(text)]
        if not modes:
            self.add(
                "verification-mode",
                "Verification Mode",
                "error",
                "the Verification Mode section names neither `deterministic` nor "
                "`llm-augmented`",
            )
            return
        if len(modes) > 1:
            self.add(
                "verification-mode",
                "Verification Mode",
                "warning",
                "the Verification Mode section names both `deterministic` and "
                "`llm-augmented`; state only the chosen mode",
            )
            return
        self.verification_mode = modes[0]
        if _collapse(MODE_DIRECTIVES[modes[0]]) not in _collapse(text):
            self.add(
                "verification-mode",
                "Verification Mode",
                "warning",
                f"the Verification Mode section names `{modes[0]}` without its directive "
                f'sentence: "{MODE_DIRECTIVES[modes[0]]}"',
            )

    def _recommended(self, title: str, what: str) -> None:
        if _first(self.sections, title) is None:
            self.add(
                "recommended-section",
                title,
                "warning",
                f"no `{title}` section ({what})",
            )

    def _duplicates(self) -> None:
        seen: Dict[str, int] = {}
        for s in self.sections:
            seen[s.key] = seen.get(s.key, 0) + 1
            if seen[s.key] == 2:
                self.add(
                    "duplicate-section",
                    s.title,
                    "warning",
                    f"the `{s.title}` section appears more than once",
                )

    def _placeholders(self) -> None:
        for line in self.prose:
            if _PLACEHOLDER.match(line):
                self.add(
                    "placeholder",
                    None,
                    "warning",
                    f"looks like an unfilled template placeholder: {line.strip()[:80]}",
                )


def check_spec(spec_text: str, has_input_data: Optional[bool] = None) -> SpecCheckResult:
    """Check a SyntheticDataGeneration spec's structure before it is uploaded.

    Run it on every spec you write or edit, and fix every error before the job
    is submitted: the service writes the job's code from the spec text, so a
    missing section shows up only as wrong code or wrong records. The layouts,
    the sections each requires and every rule are in this module's docstring
    (``help(sagemaker.ai_registry.data_preparer.sdg.spec)``).

    Args:
        spec_text (str): The spec, as markdown text.
        has_input_data (bool): Whether the job is given input data
            (``InputDataS3Uri``). True requires the Input Data section (tabular:
            Input Format), False forbids it, None (default) checks neither.

    Returns:
        SpecCheckResult: ``ok``, the ``findings``, and the ``layout``,
        ``output_format`` and ``verification_mode`` the spec states.

    Raises:
        DataPreparerOperatorError: ``spec_text`` is not a string, or
            ``has_input_data`` is not a bool or None.

    Example::

        from sagemaker.ai_registry.data_preparer.sdg import check_spec

        with open("my_data_spec.md", encoding="utf-8") as fh:
            result = check_spec(fh.read(), has_input_data=False)
        for f in result.findings:
            print(f"{f.severity}: {f.section}: {f.rule}: {f.message}")
        assert result.ok
    """
    if not isinstance(spec_text, str):
        raise DataPreparerOperatorError(
            f"spec_text must be the spec's text (str), not {type(spec_text).__name__}"
        )
    if has_input_data is not None and not isinstance(has_input_data, bool):
        raise DataPreparerOperatorError(
            f"has_input_data must be True, False or None, not {has_input_data!r}"
        )
    return _Checker(spec_text, has_input_data).run()
