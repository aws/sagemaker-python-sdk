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
"""Parity tests: the local scan must match APO's strict ``scan_metric_source``."""

import pytest

from sagemaker.train.prompt_optimization.grading.apo_scan import (
    MAX_SOURCE_BYTES,
    ScanError,
    scan_errors,
    scan_source,
)

_GOOD = """
import json
import logging
import re
import time
import hashlib
import numpy as np


def compute_score(predictions, golds, **kwargs):
    logging.getLogger(__name__).info("x")
    h = hashlib.sha256(b"x").hexdigest()
    return [1.0 if re.search(r"\\d", str(p)) else 0.0 for p, g in zip(predictions, golds)]
"""


def _with(body):
    return body + "\n\ndef compute_score(preds, golds, **kwargs):\n    return []\n"


def test_good_grader_passes():
    scan_source(_GOOD)  # logging / time / hashlib / numpy are allowed


def test_missing_compute_score_rejected():
    with pytest.raises(ScanError, match="Missing required 'compute_score' function"):
        scan_source("def score(p, g):\n    return 0\n")


def test_compute_score_as_method_counts_like_the_service():
    # The service walks the whole tree, so a method named compute_score satisfies it.
    src = "class S:\n    def compute_score(self, p, g):\n        return []\n"
    assert "Missing required 'compute_score' function" not in scan_errors(src)


@pytest.mark.parametrize(
    "body, message",
    [
        ("import boto3", "Imports module not in allowlist: boto3"),
        ("import botocore.config", "Imports module not in allowlist: botocore.config"),
        ("import os", "Imports potentially dangerous module: os"),
        ("from os import path", "Imports from potentially dangerous module: os"),
        ("import requests", "Imports module not in allowlist: requests"),
        ("import sys", "Imports module not in allowlist: sys"),
        ("import re\nP = re.compile('x')", "Uses potentially dangerous builtin: compile()"),
        ("def f(x):\n    return x.eval('1')", "Uses potentially dangerous builtin: eval()"),
        ("X = eval('1')", "Uses potentially dangerous builtin: eval()"),
        ("X = getattr(object, 'x')", "Calls builtin not in allowlist: getattr()"),
        ("X = type(1)", "Calls builtin not in allowlist: type()"),
        ("X = open('/etc/passwd')", "Uses open() for file access"),
        ("X = globals()", "Uses potentially dangerous builtin: globals()"),
    ],
)
def test_rejections_match_service_wording(body, message):
    with pytest.raises(ScanError) as err:
        scan_source(_with(body))
    assert message in err.value.errors
    assert str(err.value).startswith("Metric code validation failed: ")


def test_open_call_reports_both_errors_like_the_service():
    errors = scan_errors(_with("X = open('f')"))
    assert "Calls builtin not in allowlist: open()" in errors
    assert "Uses open() for file access" in errors


def test_locally_defined_and_imported_names_may_be_called():
    src = _with(
        "from collections import Counter\nimport statistics as st\n"
        "class _Rx:\n    pass\n"
        "def helper():\n    return Counter('ab'), st.mean([1]), _Rx()\n"
    )
    scan_source(src)


def test_syntax_error_rejected():
    with pytest.raises(ScanError, match="Syntax error"):
        scan_source("def compute_score(:\n")


def test_oversized_source_rejected():
    with pytest.raises(ScanError, match="exceeds maximum size"):
        scan_source(_with("X = '%s'" % ("a" * (MAX_SOURCE_BYTES + 1))))


def test_re_compile_attribute_call_is_banned():
    # APO's builtin check flags the compile( token even as an attribute call; mirror it.
    src = (
        "import re\n\n"
        "_P = re.compile('x')\n\n\n"
        "def compute_score(preds, golds):\n"
        "    return {'score': 0.0, 'scores': []}\n"
    )
    with pytest.raises(ScanError, match="compile"):
        scan_source(src)


def test_re_sub_and_search_are_allowed():
    src = (
        "import re\n\n"
        "def compute_score(preds, golds):\n"
        "    re.sub('a', 'b', 'a')\n"
        "    re.search('a', 'a')\n"
        "    return {'score': 0.0, 'scores': []}\n"
    )
    scan_source(src)  # must not raise


# --- SDK-only hardening: patterns the service's rules miss ---------------------------- #


@pytest.mark.parametrize(
    "body, message",
    [
        # A dangerous builtin referenced without being called directly.
        ("X = [eval][0]('1')", "References potentially dangerous builtin: eval"),
        ("X = (exec,)[0]('1')", "References potentially dangerous builtin: exec"),
        ("F = {'f': compile}", "References potentially dangerous builtin: compile"),
        ("X = [__import__][0]('os')", "References potentially dangerous builtin: __import__"),
        # A dangerous attribute kept for a later call (pandas.eval).
        ("import pandas as pd\nF = [pd.eval][0]", "References potentially dangerous builtin: eval"),
        # A builtin outside the allowlist, referenced instead of called.
        ("X = [getattr][0](object, 'x')", "References builtin not in allowlist: getattr"),
        ("X = [open][0]('/etc/passwd')", "References builtin not in allowlist: open"),
        ("X = [vars][0]()", "References builtin not in allowlist: vars"),
        # Introspection escapes back to the builtins.
        ("X = ().__class__.__base__.__subclasses__()", "Accesses restricted attribute: __class__"),
        ("def f():\n    return f.__globals__", "Accesses restricted attribute: __globals__"),
        ("def f():\n    return f.__code__", "Accesses restricted attribute: __code__"),
        ("X = __builtins__", "References restricted name: __builtins__"),
    ],
)
def test_sdk_rejects_builtins_used_without_a_direct_call(body, message):
    with pytest.raises(ScanError) as err:
        scan_source(_with(body))
    assert message in err.value.errors


@pytest.mark.parametrize(
    "body",
    [
        # Each of these passes the service's own rules, so it is what a grader could use.
        "X = [eval][0]('1')",
        "X = [getattr][0](object, 'x')",
        "X = ().__class__.__base__.__subclasses__()",
    ],
)
def test_the_patterns_pass_the_service_rules_alone(body):
    # Guards the reason the SDK rules exist: drop this test only if the service's
    # copied rules start catching these too.
    import ast

    from sagemaker.train.prompt_optimization.grading import apo_scan

    src = _with(body)
    sdk_only = apo_scan._sdk_hardening_errors(ast.parse(src))
    assert sdk_only
    assert [e for e in scan_errors(src) if e not in sdk_only] == []


def test_a_direct_dangerous_call_is_reported_once():
    errors = scan_errors(_with("X = eval('1')"))
    assert errors.count("Uses potentially dangerous builtin: eval()") == 1
    assert not any(e.startswith("References") for e in errors)


@pytest.mark.parametrize(
    "body",
    [
        # Dispatch through a dict or list of the grader's own functions.
        "def a(p, g):\n    return 1.0\n\nSCORERS = {'a': a}\n\n"
        "def helper(p, g):\n    return SCORERS['a'](p, g)",
        "def a(p, g):\n    return 1.0\n\nFUNCS = [a]\n\ndef helper(p, g):\n    return FUNCS[0](p, g)",
        # Allowlisted builtins passed around as values.
        "def helper(xs):\n    return list(map(str, xs)), sorted(xs, key=len)",
        # A grader rebinding a builtin name for its own variable.
        "def helper(vars):\n    return vars",
        # Module dunder names and ordinary attributes.
        "import logging\nLOG = logging.getLogger(__name__)",
        "def helper(x):\n    return x.real, x.imag",
        "import numpy as np\ndef helper(a):\n    return np.mean(a), a.shape",
        "def helper():\n    try:\n        return 1\n    except ValueError as err:\n        return str(err)",
    ],
)
def test_normal_grader_code_still_passes(body):
    scan_source(_with(body))
