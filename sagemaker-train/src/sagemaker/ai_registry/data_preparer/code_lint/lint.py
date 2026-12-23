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
"""Check job code before it is uploaded.

Two kinds of job code run in a sandbox that refuses constructs ordinary Python
accepts, and a refusal fails the job only after it launches:

* ``sdg``: the code artifacts of a SyntheticDataGeneration job, the
  ``generation.py`` and ``verifiers.py`` a job runs instead of code built from a
  spec (``CodeArtifacts``). The paths together are one job's code: one module
  uploaded under both names, or a ``generation.py`` and a ``verifiers.py``.
  Byte-identical files count once for the job checks.
* ``byoc``: a custom code module of a DataTransformation job (the direct BYOC
  path, ``TransformationCodeS3Uri``). Each path is one module, checked on its own.

:func:`lint_job_code` reads the files and writes nothing. The module lists it
checks imports against ship with the package (:func:`module_lists`); they are
observed on jobs, no API publishes them, and they may change. When a job's error
and a list disagree, the job's error decides. Outside the lists, the one fixed
case is ``os`` (``import-os``, and ``os-call`` for ``byoc``).

Report (``CodeLintResult.to_json()``)::

    {"kind": "sdg" | "byoc", "ok": bool,
     "files": [{"path", "errors", "warnings"}, ...],
     "job": {"errors", "warnings"}}

Each finding is ``{"rule", "line", "message"}``; ``line`` is null for a finding
about the job as a whole. ``job`` holds the findings across the files of one SDG
job, and is empty for ``byoc``. ``ok`` is true when there is no error; warnings
are allowed. A file that does not parse gets one ``syntax`` error.

An error blocks the upload. A warning names a construct the service may reject:
rewrite your own code to clear it; code the service generated is never edited,
so show its warnings with its sample.

Code artifacts rules (``--kind sdg``):

- import (error): every imported module is in the allow-list: its top-level
  module is a listed standard-library or third-party module, and a dotted
  standard-library module is listed itself (``collections.abc``); no relative
  import.
- import-os (warning): an import of ``os`` or a submodule of it. ``os`` imports
  in the service although the allow-list omits it, but job code should avoid it:
  join paths with string operations. Never also an ``import`` error.
- builtin (error): the name ``eval``, ``exec`` or ``compile``. nonlocal (error):
  a ``nonlocal`` statement. Both are rejected by RestrictedPython, the sandbox.
- class (error): a ``class`` statement. A module-level class whose ``__init__``
  writes ``self._llm`` fails the job with a SyntaxError (observed), and job code
  never needs a class.
- underscore-target (error): a ``for``, comprehension or ``with ... as`` target
  other than ``_`` that starts with ``_``, which the sandbox rejects (observed).
- augassign-item (warning): an augmented assignment to an item, a slice or an
  attribute (``counts[k] += 1``), which RestrictedPython rejects in its default
  policy. For a counter in the datastore use
  ``auxiliary_datastore.atomic_increment(key)``.
- entrypoint (error): module-level ``prepare_batch(batch_size, generator_llm,
  input_data)``; ``generator(auxiliary_datastore, generator_llm)``, or indexed
  ``generator(auxiliary_datastore, generator_llm, *, item_index)``;
  ``verify_sample`` with 2 or 3 positional parameters (``sample_content``,
  ``auxiliary_datastore`` and optionally ``verifier_llm``). No ``*args``,
  ``**kwargs``, positional-only parameters or ``async``, and no default on
  ``item_index``, the indexed-mode marker; a default on a positional parameter is
  allowed. Across the job's files each of the three is defined.
- shared-name (error, job): a module-level name that two files of the job bind
  differently: its bindings in one file, in file order, differ from those in the
  other, as when one file binds it twice and the other once. Both files resolve
  into one namespace, so one binding replaces the other. A name both files bind
  with the same imports or statements, in the same order (a helper copied into
  both), is not reported, except an augmented assignment.

For the entrypoint and shared-name rules, module level includes the bodies of
module-level ``if``, ``try``, ``for``, ``while``, ``with`` and ``match``
statements, which open no scope of their own. Underscore-prefixed names in
assignments and definitions are allowed, and ``__sample_count__`` is not checked:
the indexed template sets it through a module constant. An attribute store
(``o.x = 1``) and a model call in ``prepare_batch`` give no finding.

Custom code (BYOC) rules (``--kind byoc``):

- entrypoint (error): exactly one module-level ``def transform_dataset(inputs,
  output_dir)``, these two positional parameters and no others. ``inputs`` maps
  each input DataSet's name to a local file path; write output files into
  ``output_dir`` (it exists) and return a stats dict.
- underscore-name (error): an identifier other than ``_`` that starts with
  ``_``, dunders included (``__name__``): names, function and argument names,
  attributes, import aliases, keyword names. The code is compiled with
  RestrictedPython, and such a name fails the job with a SyntaxError.
- import (error): a module of the refused list, or a submodule of one.
- import-unlisted (warning): a module in neither list, or a relative import,
  which the runtime may refuse.
- os-call (error): an ``os`` attribute other than ``os.path`` and ``os.listdir``
  (``os.makedirs``), by attribute (``os`` or its ``import os as`` alias) or
  ``from os import``, which the sandbox refuses at run time.
- augassign-item (warning), as for code artifacts.

Each finding names the line of the nearest node that has one, the statement's
first line for an import alias.

Command line: ``python -m sagemaker.ai_registry.data_preparer.code_lint --kind
sdg generation.py [verifiers.py]`` prints the report as JSON and exits 0 with no
error, 1 with at least one error, 2 on a usage error or a path it cannot read.
``--list-modules sdg`` (or ``byoc``) prints the module lists instead.
"""

from __future__ import absolute_import

import copy
import json
import os
import re
from functools import lru_cache
from importlib import resources
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from sagemaker.ai_registry.data_preparer._operator_result import OperatorResult
from sagemaker.ai_registry.data_preparer.code_lint import _rules
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

#: The kinds of job code :func:`lint_job_code` checks.
KINDS = ("sdg", "byoc")

# The list names of each kind in module_lists.json, in the order the rules take them.
_LIST_NAMES = {"sdg": ("stdlib", "third_party", "submodules"), "byoc": ("imported", "refused")}
_MODULE = re.compile(r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*")
_RESOURCE = "module_lists.json"


class Finding(BaseModel):
    """One finding: the ``rule`` that fired, the ``line`` it names, and why.

    ``line`` is None for a finding about the job as a whole (a missing
    entrypoint), and for a syntax error Python gives no line for.
    """

    model_config = ConfigDict(extra="forbid")

    rule: str
    line: Optional[int] = None
    message: str


class FileFindings(BaseModel):
    """The findings of one file: its ``path`` as passed, then its errors and warnings."""

    model_config = ConfigDict(extra="forbid")

    path: str
    errors: List[Finding] = Field(default_factory=list)
    warnings: List[Finding] = Field(default_factory=list)


class JobFindings(BaseModel):
    """The findings across the files of one SDG job; always empty for ``byoc``."""

    model_config = ConfigDict(extra="forbid")

    errors: List[Finding] = Field(default_factory=list)
    warnings: List[Finding] = Field(default_factory=list)


class CodeLintResult(OperatorResult):
    """What :func:`lint_job_code` found.

    ``kind`` is the kind checked, ``ok`` is True when no file and no job check
    has an error, ``files`` holds one :class:`FileFindings` per path in the order
    given, and ``job`` the cross-file :class:`JobFindings`. ``to_json()`` is the
    report the command line prints; it keeps ``line: null``.
    """

    kind: str
    ok: bool
    files: List[FileFindings]
    job: JobFindings

    def to_json(self) -> Dict[str, Any]:
        """The JSON-ready report: ``kind``, ``ok``, ``files``, ``job``.

        Unlike other operator results, a finding keeps ``line`` when it is None,
        so every finding has the same three keys.
        """
        return self.model_dump(exclude={"events", "warnings"}, mode="json")


@lru_cache(maxsize=1)
def _packaged_lists() -> Dict[str, Any]:
    """The parsed and validated ``module_lists.json`` shipped with this package."""
    try:
        text = resources.files(__package__).joinpath(_RESOURCE).read_text(encoding="utf-8")
    except OSError as exc:
        raise DataPreparerOperatorError(f"cannot read the packaged {_RESOURCE}: {exc}") from None
    return _parse_lists(text)


def _parse_lists(text: str) -> Dict[str, Any]:
    """Parse ``module_lists.json`` text, refusing any list that is not module names."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise DataPreparerOperatorError(f"{_RESOURCE} is not JSON: {exc}") from None
    for kind, names in _LIST_NAMES.items():
        entry = data.get(kind) if isinstance(data, dict) else None
        for name in names:
            values = entry.get(name) if isinstance(entry, dict) else None
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(m, str) and _MODULE.fullmatch(m) for m in values)
            ):
                raise DataPreparerOperatorError(
                    f"{_RESOURCE}: {kind}.{name} is not a non-empty list of module names"
                )
    return data


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise DataPreparerOperatorError(f"kind must be one of {list(KINDS)}, not {kind!r}")
    return kind


def module_lists(kind: str) -> Dict[str, Any]:
    """The module lists the lint checks imports of ``kind`` job code against.

    The lists are observed on jobs: no API publishes them, and they may change.
    They ship with the package as ``code_lint/module_lists.json``, copied from the
    documents named in ``source_doc`` at ``source_commit``.

    Args:
        kind (str): ``"sdg"`` for SyntheticDataGeneration code artifacts, or
            ``"byoc"`` for a DataTransformation custom code module.

    Returns:
        dict: A copy of the lists, in document order. For ``sdg``: ``stdlib``
        (importable, and pre-imported, standard-library modules),
        ``third_party`` (installed packages; any submodule of them imports) and
        ``submodules`` (dotted standard-library modules allowed by name). For
        ``byoc``: ``imported`` (modules that import) and ``refused`` (modules
        whose import fails the job). Both carry ``kind``, ``source_doc``,
        ``source_section``, ``source_commit`` and a ``note`` on ``os``.

    Raises:
        DataPreparerOperatorError: ``kind`` is not ``"sdg"`` or ``"byoc"``, or
            the packaged lists cannot be read.

    Example::

        from sagemaker.ai_registry.data_preparer.code_lint import module_lists

        allowed = module_lists("sdg")
        "numpy" in allowed["third_party"]  # True
        "sys" in module_lists("byoc")["refused"]  # True
    """
    data = _packaged_lists()
    entry = copy.deepcopy(data[_kind(kind)])
    return {"kind": kind, **entry, "source_commit": data.get("source_commit")}


def _allowed(kind: str) -> Tuple:
    entry = _packaged_lists()[kind]
    return tuple(set(entry[name]) for name in _LIST_NAMES[kind])


def _read(paths) -> List[Tuple[str, bytes]]:
    if isinstance(paths, (str, bytes, os.PathLike)):
        paths = [paths]
    sources = []
    for path in paths:
        name = os.fsdecode(path)
        try:
            with open(path, "rb") as fh:
                sources.append((name, fh.read()))
        except OSError as exc:
            raise DataPreparerOperatorError(f"cannot read {name}: {exc.strerror or exc}") from None
    if not sources:
        raise DataPreparerOperatorError("pass at least one path to check")
    return sources


def lint_job_code(
    paths: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]], kind: str
) -> CodeLintResult:
    """Check job code against the sandbox's rules before it is uploaded.

    Run it on every file you are about to upload as SyntheticDataGeneration code
    artifacts (``kind="sdg"``) or as a DataTransformation custom code module
    (``kind="byoc"``), and fix every error before the upload: each one fails the
    job after it launches. The rules, with the reason for each, are in this
    module's docstring (``help(sagemaker.ai_registry.data_preparer.code_lint.lint)``).

    Args:
        paths (str | os.PathLike | list): The file, or files, to check. For
            ``sdg`` they are one job's code: the module uploaded as both
            ``generation.py`` and ``verifiers.py``, or the two files. For
            ``byoc`` each path is one module.
        kind (str): ``"sdg"`` or ``"byoc"``.

    Returns:
        CodeLintResult: ``ok``, plus the findings per file in ``files`` and across
        the job in ``job``. ``to_json()`` is the report the command line prints.

    Raises:
        DataPreparerOperatorError: ``kind`` is not ``"sdg"`` or ``"byoc"``, no
            path is given, or a path cannot be read. A file that does not parse
            is not a refusal: it is a ``syntax`` error in the result.

    Example::

        from sagemaker.ai_registry.data_preparer.code_lint import lint_job_code

        result = lint_job_code(["generation.py", "verifiers.py"], kind="sdg")
        if not result.ok:
            for entry in result.files:
                for f in entry.errors:
                    print(f"{entry.path}:{f.line}: {f.rule}: {f.message}")
            for f in result.job.errors:
                print(f"job: {f.rule}: {f.message}")
    """
    allowed = _allowed(_kind(kind))
    report = _rules.lint(kind, _read(paths), allowed)
    return CodeLintResult(**report)
