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
"""

from __future__ import annotations

import ast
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


class ScanError(Exception):
    """Raised when a grader file would fail APO's strict scan.

    ``errors`` holds the individual messages in the service's wording; ``str()`` is
    the service's ``Metric code validation failed: <errors joined by '; '>``.
    """

    def __init__(self, errors: List[str]):
        self.errors = list(errors)
        super().__init__("Metric code validation failed: " + "; ".join(self.errors))


def scan_errors(source: str) -> List[str]:
    """Return every error ``scan_metric_source(source, strict=True)`` would report."""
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
