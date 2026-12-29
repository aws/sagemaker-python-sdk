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
"""Guardrails that keep default-bucket ownership enforcement in one place.

The SDK default bucket ``sagemaker-{region}-{account_id}`` is predictable, so another
account can pre-create it and grant the victim access (bucket sniping; see the
``sagemaker >=3.1.0,<3.22.1`` advisory). ``Session.default_bucket()`` has refused a
foreign-owned bucket since 2023, yet the advisory happened because new modules rebuilt the
name themselves with raw boto3 and never went through the ``Session``. The fix was then
copied into each module, leaving several guards with different failure semantics.

These tests make that class of regression fail CI instead of a security review:

1. The default bucket name is spelled in exactly one place,
   ``Session.generate_default_sagemaker_bucket_name``. Every other module must call
   ``Session.default_bucket()``.
2. ``ExpectedBucketOwner`` is only spelled by the gate (``Session.s3_owner_kwargs``) and by
   a short, reviewed allowlist of modules that expose it as an explicit parameter for
   user-supplied buckets. New S3 code must spread ``session.s3_owner_kwargs(bucket)``
   instead of hand-rolling the header.

The scan covers every ``sagemaker-*/src`` tree found at the repository root, so a new
submodule is covered automatically. Docstrings and comments are ignored.
"""

from __future__ import absolute_import

import ast
import os
import re

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _repo_root():
    """Walk up from this file to the monorepo root (the directory holding sagemaker-*/)."""
    path = _THIS_DIR
    while True:
        if os.path.isdir(os.path.join(path, "sagemaker-core", "src")):
            return path
        parent = os.path.dirname(path)
        if parent == path:
            raise RuntimeError("Could not locate the repository root from {}".format(_THIS_DIR))
        path = parent


REPO_ROOT = _repo_root()

# The one function allowed to build the default bucket name.
NAME_OWNER = "sagemaker-core/src/sagemaker/core/helper/session_helper.py"

# Files allowed to spell ``ExpectedBucketOwner`` outside the gate. Each entry must either
# BE the gate or expose the owner as an explicit parameter for user-supplied buckets.
# This list may only shrink. To add S3 code, call ``session.s3_owner_kwargs(bucket)``.
EXPECTED_BUCKET_OWNER_ALLOWLIST = {
    NAME_OWNER,  # Session.s3_owner_kwargs: the gate itself
    "sagemaker-core/src/sagemaker/core/exceptions.py",  # DefaultBucketOwnershipError docs
    "sagemaker-core/src/sagemaker/core/fw_utils.py",  # explicit expected_bucket_owner param
    "sagemaker-core/src/sagemaker/core/lambda_helper.py",  # explicit expected_bucket_owner param
    "sagemaker-mlops/src/sagemaker/mlops/workflow/athena_step.py",  # Athena ResultConfiguration
    "sagemaker-train/src/sagemaker/train/prompt_optimization/apo_backend.py",  # explicit param
    "sagemaker-train/src/sagemaker/train/prompt_optimization/dataset_source.py",  # explicit param
    # Reads the account back out of the gate's kwargs to build an error message.
    "sagemaker-train/src/sagemaker/train/common_utils/finetune_utils.py",
}

# ``"sagemaker-" + region``, ``"sagemaker-{}-{}".format(...)``, ``"sagemaker-%s-%s" % ...``
# and the f-string form (reconstructed as ``sagemaker-{}``) all match this.
_DERIVATION = re.compile(r"^sagemaker-(\{|%s|\$)")


def _source_files():
    for entry in sorted(os.listdir(REPO_ROOT)):
        src = os.path.join(REPO_ROOT, entry, "src")
        if not (entry.startswith("sagemaker-") and os.path.isdir(src)):
            continue
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in filenames:
                if name.endswith(".py"):
                    yield os.path.join(dirpath, name)


def _rel(path):
    return os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")


def _docstring_nodes(tree):
    """Return the ``Constant`` nodes that are docstrings, to exclude them from the scan."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr):
                value = body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    found.add(id(value))
    return found


def _code_strings(tree):
    """Yield ``(lineno, text)`` for every string literal in code (not docstrings).

    f-strings are flattened with ``{}`` standing in for each interpolated value, and
    ``"sagemaker-" + x`` concatenations yield ``sagemaker-{}``.
    """
    docstrings = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                yield node.lineno, node.value
        elif isinstance(node, ast.JoinedStr):
            parts = []
            for value in node.values:
                if isinstance(value, ast.Constant):
                    parts.append(str(value.value))
                else:
                    parts.append("{}")
            yield node.lineno, "".join(parts)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = node.left
            if isinstance(left, ast.Constant) and isinstance(left.value, str):
                yield node.lineno, left.value + "{}"


def _violations(predicate):
    hits = []
    for path in _source_files():
        with open(path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
        for lineno, text in predicate(tree):
            hits.append("{}:{}: {!r}".format(_rel(path), lineno, text))
    return hits


def test_default_bucket_name_is_derived_in_exactly_one_place():
    """Only ``Session.generate_default_sagemaker_bucket_name`` may build the name.

    A module that rebuilds ``sagemaker-{region}-{account}`` itself bypasses the ownership
    check in ``Session.default_bucket()``; that is exactly how the sniping advisory
    happened. Call ``sagemaker_session.default_bucket()`` instead.
    """

    def derivations(tree):
        for lineno, text in _code_strings(tree):
            if _DERIVATION.match(text):
                yield lineno, text

    offenders = [hit for hit in _violations(derivations) if not hit.startswith(NAME_OWNER)]
    assert not offenders, (
        "The default bucket name may only be built in {}; use "
        "sagemaker_session.default_bucket() instead:\n  {}".format(
            NAME_OWNER, "\n  ".join(offenders)
        )
    )

    # Sanity: the owner still spells it (otherwise the regex silently stopped matching).
    owner_hits = [hit for hit in _violations(derivations) if hit.startswith(NAME_OWNER)]
    assert owner_hits, "Expected {} to build the default bucket name".format(NAME_OWNER)


def test_expected_bucket_owner_is_only_spelled_by_the_gate_or_allowlisted_modules():
    """New S3 code must get the header from ``session.s3_owner_kwargs(bucket)``.

    Hand-rolled ``ExpectedBucketOwner`` plumbing is how the SDK ended up with ten copies
    of the rule, two of them fail-open. Modules that legitimately expose the owner as a
    parameter for user-supplied buckets are allowlisted above; the list may only shrink.
    """

    def spellings(tree):
        for lineno, text in _code_strings(tree):
            if "ExpectedBucketOwner" in text:
                yield lineno, text
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "ExpectedBucketOwner":
                yield node.lineno, "ExpectedBucketOwner="

    offenders = [
        hit
        for hit in _violations(spellings)
        if hit.split(":", 1)[0] not in EXPECTED_BUCKET_OWNER_ALLOWLIST
    ]
    assert not offenders, (
        "ExpectedBucketOwner must come from sagemaker_session.s3_owner_kwargs(bucket), "
        "not be spelled in module code:\n  {}".format("\n  ".join(offenders))
    )


def test_allowlist_entries_still_exist():
    """Keep the allowlist honest: an entry for a deleted or renamed file must go."""
    missing = [
        rel
        for rel in EXPECTED_BUCKET_OWNER_ALLOWLIST
        if not os.path.isfile(os.path.join(REPO_ROOT, rel))
    ]
    assert not missing, "Stale allowlist entries: {}".format(missing)


@pytest.mark.parametrize(
    "text",
    [
        'f"sagemaker-{region}-{account_id}"',
        '"sagemaker-{}-{}".format(region, account)',
        '"sagemaker-%s-%s" % (region, account)',
        '"sagemaker-" + region + "-" + account',
    ],
)
def test_scanner_recognizes_every_derivation_form(text):
    """The derivation detector itself must catch each way of spelling the name."""
    tree = ast.parse("x = {}".format(text))
    assert any(_DERIVATION.match(s) for _, s in _code_strings(tree)), text


def test_scanner_ignores_docstrings():
    tree = ast.parse('def f():\n    """Uses sagemaker-{region}-{account}."""\n    return 1\n')
    assert not list(_code_strings(tree))
