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
"""Local copy of Bedrock APO's strict grader-Lambda scan.

Before a job runs, APO downloads the grader Lambda's package, requires exactly one
``.py`` file (at most 1 MB) and runs ``scan_metric_source(source, strict=True)`` on it.
This module copies those rules exactly so a grader is refused locally, with the
service's own message, instead of at APO job time.

Source of truth (copied 2026-10-29):
  AmazonBedrockCustomMetricAPE  src/amazon_bedrock_custom_metric_ape/registries/metric_safety.py
  (ALLOWED_MODULES, ALLOWED_BUILTINS, DANGEROUS_MODULES, DANGEROUS_BUILTINS,
  scan_metric_source strict mode), called from
  AmazonBedrockPromptOptimizerContainerLambda  src/.../ape/promptForgeOptimizer.py
  (``_MAX_METRIC_SOURCE_BYTES`` and "Metric code validation failed: ...").
Keep the sets below byte-identical to that file when it changes.

The SDK adds stricter rules after the service's (see ``_sdk_hardening_errors``).
The service's rules only inspect names that are called directly, so a dangerous
builtin that is referenced without being called (``[eval][0]("...")``,
``{"f": getattr}``) or reached through introspection attributes
(``().__class__.__base__.__subclasses__()``) passes them. The SDK rejects those
patterns before deploying a grader, so it can refuse a grader that the service
itself would accept. A static scan cannot make Python safe to run: the grader
Lambda still runs with the caller's own role, which is the real boundary.
"""

from __future__ import annotations

import ast
import builtins
from typing import List, Set

# --- copied from metric_safety.py ------------------------------------------------ #
DANGEROUS_MODULES: Set[str] = {
    "os", "subprocess", "shutil", "socket", "ctypes", "multiprocessing", "signal",
    "pty", "fcntl", "resource", "mmap", "webbrowser", "http", "ftplib", "smtplib",
    "telnetlib", "xmlrpc", "pickle", "shelve", "marshal",
}  # fmt: skip

DANGEROUS_BUILTINS: Set[str] = {
    "exec", "eval", "compile", "__import__", "globals", "locals", "breakpoint",
    "exit", "quit",
}  # fmt: skip

ALLOWED_MODULES: Set[str] = {
    # Safe stdlib
    "abc", "array", "ast", "base64", "binascii", "bisect", "collections",
    "contextlib", "copy", "csv", "dataclasses", "datetime", "difflib", "enum",
    "fractions", "functools", "hashlib", "heapq", "html", "itertools", "json",
    "logging", "math", "numbers", "operator", "random", "re", "secrets",
    "statistics", "string", "struct", "textwrap", "time", "traceback", "typing",
    "unicodedata", "warnings", "weakref", "zlib",
    # Approved third-party packages (import names)
    "numpy", "scipy", "pandas", "sklearn", "nltk", "rouge_score", "sacrebleu",
    "evaluate", "rapidfuzz", "editdistance", "jiwer", "regex", "transformers",
    "torch", "sentence_transformers", "bert_score",
}  # fmt: skip

ALLOWED_BUILTINS: Set[str] = {
    # Type constructors
    "bool", "bytes", "bytearray", "complex", "dict", "float", "frozenset", "int",
    "list", "object", "set", "str", "tuple",
    # Functions
    "abs", "all", "any", "bin", "callable", "chr", "divmod", "enumerate", "filter",
    "format", "hash", "hex", "id", "isinstance", "issubclass", "iter", "len", "map",
    "max", "min", "next", "oct", "ord", "pow", "print", "range", "repr", "reversed",
    "round", "slice", "sorted", "sum", "zip",
    # Common exception types
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "AttributeError", "RuntimeError", "NotImplementedError", "StopIteration",
    "ImportError", "ZeroDivisionError", "OverflowError", "AssertionError",
    "ArithmeticError", "LookupError", "OSError", "IOError", "UnicodeError",
    "UnicodeDecodeError", "UnicodeEncodeError", "MemoryError", "RecursionError",
    "FileNotFoundError", "PermissionError", "TimeoutError", "ConnectionError",
    "EOFError", "SystemExit", "KeyboardInterrupt", "GeneratorExit", "BaseException",
    "Warning", "UserWarning", "DeprecationWarning", "FutureWarning",
    "RuntimeWarning", "SyntaxError", "SyntaxWarning",
}  # fmt: skip
# --- end copy ---------------------------------------------------------------------- #

# promptForgeOptimizer.py: _MAX_METRIC_SOURCE_BYTES
MAX_SOURCE_BYTES = 1 * 1024 * 1024

REQUIRED_FUNCTION = "compute_score"

# --- SDK-only hardening (not in the service's metric_safety.py) -------------------- #
# Attributes that reach interpreter internals (classes, frames, code objects, module
# globals) and so let a grader get back to a builtin the scan forbids.
RESTRICTED_ATTRIBUTES: Set[str] = {
    "__class__", "__base__", "__bases__", "__mro__", "__subclasses__",
    "__globals__", "__builtins__", "__code__", "__closure__", "__func__",
    "__self__", "__dict__", "__getattribute__", "__reduce__", "__reduce_ex__",
    "__init_subclass__", "__subclasshook__", "__loader__", "__spec__",
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "tb_frame", "tb_next",
}  # fmt: skip

# Module-level names that expose the builtins or the import machinery.
RESTRICTED_NAMES: Set[str] = {"__builtins__", "__loader__", "__spec__", "__build_class__"}

# Builtins a grader may not reference by name unless it rebinds the name itself.
# Dunder module attributes such as ``__name__`` are not builtins a grader calls.
_PYTHON_BUILTINS: Set[str] = {name for name in dir(builtins) if not name.startswith("__")}


class ScanError(Exception):
    """Raised when a grader file would fail APO's strict scan.

    ``errors`` holds the individual messages in the service's wording; ``str()`` is
    the service's ``Metric code validation failed: <errors joined by '; '>``.
    """

    def __init__(self, errors: List[str]):
        self.errors = list(errors)
        super().__init__("Metric code validation failed: " + "; ".join(self.errors))


def scan_errors(source: str) -> List[str]:
    """Return every error APO's strict scan would report, then the SDK's stricter ones."""
    errors: List[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ["Syntax error: %s" % exc]

    # Locally bound names (defs, classes, imported names) may be called bare.
    local_defs: Set[str] = set()
    has_compute_score = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local_defs.add(node.name)
            if isinstance(node, ast.FunctionDef) and node.name == REQUIRED_FUNCTION:
                has_compute_score = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local_defs.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    local_defs.add(alias.asname or alias.name)

    if not has_compute_score:
        errors.append("Missing required 'compute_score' function")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in DANGEROUS_MODULES:
                    errors.append("Imports potentially dangerous module: %s" % alias.name)
                elif top not in ALLOWED_MODULES:
                    errors.append("Imports module not in allowlist: %s" % alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".")[0]
                if top in DANGEROUS_MODULES:
                    errors.append("Imports from potentially dangerous module: %s" % node.module)
                elif top not in ALLOWED_MODULES:
                    errors.append("Imports from module not in allowlist: %s" % node.module)
        elif isinstance(node, ast.Call):
            func = node.func
            name = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr  # strict mode also rejects x.eval(...), re.compile(...)
            if name:
                if name in DANGEROUS_BUILTINS:
                    errors.append("Uses potentially dangerous builtin: %s()" % name)
                elif (
                    isinstance(func, ast.Name)
                    and name not in ALLOWED_BUILTINS
                    and name not in local_defs
                ):
                    errors.append("Calls builtin not in allowlist: %s()" % name)
                if name == "open":
                    errors.append("Uses open() for file access")
    errors.extend(_sdk_hardening_errors(tree))
    return errors


def _bound_names(tree: ast.AST) -> Set[str]:
    """Every name the grader binds itself: assignments, arguments, defs, imports, handlers."""
    bound: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound


def _sdk_hardening_errors(tree: ast.AST) -> List[str]:
    """Errors for patterns the service's rules miss: builtins used without a direct call.

    The service's rules check a builtin only where it is called directly
    (``eval(...)``), so referencing it some other way (``[eval][0](...)``,
    ``{"f": getattr}``, ``pd.eval`` kept for later) or reaching it through
    introspection (``x.__class__.__subclasses__()``) passes. A direct call is still
    reported by the service's rules above, so it is skipped here to avoid a duplicate.
    """
    errors: List[str] = []
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    bound = _bound_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in RESTRICTED_ATTRIBUTES:
                errors.append("Accesses restricted attribute: %s" % node.attr)
            elif node.attr in DANGEROUS_BUILTINS and id(node) not in called:
                errors.append("References potentially dangerous builtin: %s" % node.attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            name = node.id
            if name in RESTRICTED_NAMES:
                errors.append("References restricted name: %s" % name)
            elif id(node) in called:
                continue  # a direct call: the service's rules above already judged it
            elif name in DANGEROUS_BUILTINS:
                errors.append("References potentially dangerous builtin: %s" % name)
            elif name in _PYTHON_BUILTINS and name not in ALLOWED_BUILTINS and name not in bound:
                errors.append("References builtin not in allowlist: %s" % name)
    return errors


def scan_source(source: str) -> None:
    """Raise :class:`ScanError` if APO's strict scan would reject ``source``."""
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ScanError(
            [
                "Metric source code exceeds maximum size (%d bytes > %d bytes)"
                % (len(source.encode("utf-8")), MAX_SOURCE_BYTES)
            ]
        )
    errors = scan_errors(source)
    if errors:
        raise ScanError(errors)
