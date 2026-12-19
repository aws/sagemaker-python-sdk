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
