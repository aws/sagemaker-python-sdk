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
"""Contract tests for ``code_lint.lint_job_code``, the check of SDG code artifacts and
custom code (BYOC) modules before upload.

Ported from the agent skill's tests of the ``lint_job_code.py`` script this package
replaces, every behavioural case kept. The module lists now ship as
``code_lint/module_lists.json`` instead of being read from two documents, so the
document-loader cases become cases of the packaged lists (their content, and an
unreadable or malformed file exits 2); that the lists equal the documents' is in
``test_parity.py``. Each rule fires on a minimal fixture, a clean module passes,
``shared-name`` is a job-level error (a name one file binds twice, and a binding
inside a module-level ``with``, ``for`` or ``while`` body, included), an attribute
store and a model call in ``prepare_batch`` give no finding, the docstring documents
each rule at the level it reports, and the command line prints the report, exits
0, 1 or 2, and prints the rules as its help.
"""

from __future__ import absolute_import

import json
import os
import re
import subprocess
import sys
import tempfile

import pytest

from sagemaker.ai_registry.data_preparer import code_lint
from sagemaker.ai_registry.data_preparer.code_lint import __main__ as cli
from sagemaker.ai_registry.data_preparer.code_lint import lint as lint_mod
from sagemaker.ai_registry.data_preparer.code_lint import lint_job_code, module_lists
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

CLEAN_SDG = """import json


def prepare_batch(batch_size, generator_llm, input_data):
    with open(input_data) as fh:
        items = [json.loads(line) for line in fh if line.strip()]
    return {"items": items, "__sample_count__": len(items)}


def generator(auxiliary_datastore, generator_llm, *, item_index: int):
    return json.dumps(auxiliary_datastore["items"][item_index])


def verify_sample(sample_content, auxiliary_datastore):
    return True, "", sample_content
"""

CLEAN_BYOC = """import json


def transform_dataset(inputs, output_dir):
    count = 0
    for name, path in inputs.items():
        with open(path) as fh:
            count += sum(1 for line in fh if json.loads(line))
    return {"outputs": [], "total_records": count, "transformed_records": count, "errors": 0}
"""


def _lint(kind, *texts):
    """The JSON report of ``texts`` as files ``file0.py``, ``file1.py``, ... (paths as passed)."""
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            names = []
            for i, text in enumerate(texts):
                names.append(f"file{i}.py")
                with open(names[-1], "w", encoding="utf-8") as fh:
                    fh.write(text)
            return lint_job_code(names, kind).to_json()
        finally:
            os.chdir(cwd)


def _rules(report, severity):
    return [f["rule"] for f in report["job"][severity]] + [
        f["rule"] for entry in report["files"] for f in entry[severity]
    ]


def _main(capsys, *args):
    """(exit code, stdout, stderr) of the command line run in-process."""
    try:
        code = cli.main(list(args))
    except SystemExit as exc:  # argparse usage errors
        code = exc.code
    out = capsys.readouterr()
    return code, out.out, out.err


# ── the module lists ─────────────────────────────────────────────────────────────


def test_the_sdg_lists_are_the_three_lists_of_allowed_modules():
    lists = module_lists("sdg")
    stdlib, third_party, submodules = (
        set(lists["stdlib"]),
        set(lists["third_party"]),
        set(lists["submodules"]),
    )
    assert len(stdlib) == 28 and {"json", "re", "random", "collections", "uuid"} <= stdlib
    assert third_party == {"faker", "numpy", "pandas"}
    assert submodules == {"collections.abc"}
    assert lists["source_doc"].endswith("execution-environment.md")
    assert lists["source_section"] == "Allowed Modules"
    assert re.fullmatch(r"[0-9a-f]{40}", lists["source_commit"])


def test_the_byoc_lists_are_the_imported_then_refused_lists():
    lists = module_lists("byoc")
    imported, refused = set(lists["imported"]), set(lists["refused"])
    assert {"json", "csv", "re", "os", "hashlib", "pandas"} <= imported
    assert {"sys", "sqlite3", "pyarrow", "boto3", "zipfile", "glob"} <= refused
    assert not imported & refused
    assert lists["source_doc"].endswith("api-execution-flow.md")
    assert lists["source_section"] == "Direct BYOC path"


def test_module_lists_returns_a_copy_and_refuses_an_unknown_kind():
    module_lists("sdg")["stdlib"].append("sys")
    assert "sys" not in module_lists("sdg")["stdlib"]
    with pytest.raises(DataPreparerOperatorError, match="kind must be one of"):
        module_lists("python")


def test_the_module_lists_ship_as_package_data():
    from importlib import resources

    text = resources.files(code_lint).joinpath("module_lists.json").read_text(encoding="utf-8")
    assert json.loads(text)["sdg"]["third_party"] == ["faker", "numpy", "pandas"]


@pytest.mark.parametrize(
    "text, match",
    [
        ("not json", "is not JSON"),
        (json.dumps({"sdg": {"stdlib": ["json"], "third_party": ["numpy"]}}), "sdg.submodules"),
        (
            json.dumps(
                {
                    "sdg": {"stdlib": ["json"], "third_party": ["numpy"], "submodules": ["a.b"]},
                    "byoc": {"imported": ["json"], "refused": ["not, a, list"]},
                }
            ),
            "byoc.refused",
        ),
        (
            json.dumps(
                {
                    "sdg": {"stdlib": ["json"], "third_party": ["numpy"], "submodules": ["a.b"]},
                    "byoc": {"imported": ["json"], "refused": []},
                }
            ),
            "byoc.refused",
        ),
    ],
)
def test_a_malformed_module_list_file_is_refused(text, match):
    with pytest.raises(DataPreparerOperatorError, match=match):
        lint_mod._parse_lists(text)


@pytest.mark.parametrize("kind", ["sdg", "byoc"])
def test_an_unreadable_module_list_file_exits_2(tmp_path, monkeypatch, capsys, kind):
    code = tmp_path / "generation.py"
    code.write_text(CLEAN_SDG)

    def broken():
        raise DataPreparerOperatorError("cannot read the packaged module_lists.json: gone")

    monkeypatch.setattr(lint_mod, "_packaged_lists", broken)
    rc, out, err = _main(capsys, "--kind", kind, str(code))
    assert rc == 2 and out == "" and err.startswith("code_lint: ")
    assert _main(capsys, "--list-modules", kind)[0] == 2


# ── clean generator code of the shapes SDG jobs run ──────────────────────────────


def test_a_clean_indexed_module_passes():
    report = _lint("sdg", CLEAN_SDG)
    assert report["ok"] and _rules(report, "errors") == [] and _rules(report, "warnings") == []


def test_a_clean_sampling_module_with_an_llm_verifier_passes():
    text = CLEAN_SDG.replace(", *, item_index: int", "").replace(
        '["items"][item_index]', '["items"][0]'
    )
    text = text.replace(
        "(sample_content, auxiliary_datastore)",
        "(sample_content, auxiliary_datastore, verifier_llm)",
    )
    assert _lint("sdg", text)["ok"]


LABELING_GENERATION = """import json


def prepare_batch(batch_size, generator_llm, input_data):
    with open(input_data) as fh:
        items = [json.loads(line) for line in fh if line.strip()]
    return {"items": items, "__sample_count__": len(items), "label_set": ["positive", "negative"]}


def generator(auxiliary_datastore, generator_llm, *, item_index: int):
    item = auxiliary_datastore["items"][item_index]
    labels = auxiliary_datastore.setdefault("labels_seen", [])
    prompt = "Label the text as one of " + ", ".join(auxiliary_datastore["label_set"]) + ": " + item["text"]
    answer = generator_llm(prompt).strip().lower()
    auxiliary_datastore.atomic_increment("labeled")
    return json.dumps({"id": item["id"], "label": answer, "first_label": labels[0] if labels else None})
"""

LABELING_VERIFIERS = """import json


def verify_sample(sample_content, auxiliary_datastore, verifier_llm):
    try:
        s = sample_content if isinstance(sample_content, dict) else json.loads(sample_content)
    except (TypeError, ValueError):
        return False, "the sample is not JSON", None
    if s.get("label") not in auxiliary_datastore["label_set"]:
        return False, "the label is outside the label set", None
    vote = verifier_llm("Is '" + s["label"] + "' the right label? Answer yes or no.").strip().lower()
    if not vote.startswith("yes"):
        return False, "the verification model disagrees", None
    return True, "", json.dumps(s)
"""


def test_a_two_file_labeling_job_with_llm_calls_passes_with_no_finding():
    """The shape an auto-labeling job runs: indexed generation with one model call per item,
    shared state through setdefault and atomic_increment, and an LLM-assisted verifier that
    parses its input defensively and returns the 3-tuple."""
    report = _lint("sdg", LABELING_GENERATION, LABELING_VERIFIERS)
    assert report["ok"], report
    assert _rules(report, "errors") == [] and _rules(report, "warnings") == [], report


# ── SDG rules ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "extra, rule",
    [
        ("def broken(:\n", "syntax"),
        ("import requests\n", "import"),
        ("import json.decoder\n", "import"),
        ("import logging.handlers\n", "import"),
        ("from . import helpers\n", "import"),
        ("VALUE = eval('1')\n", "builtin"),
        ("def run(text):\n    exec(text)\n", "builtin"),
        ("CODE = compile('1', 'x', 'eval')\n", "builtin"),
        (
            "def outer():\n    n = 0\n    def inner():\n        nonlocal n\n        n = 1\n"
            "    return inner\n",
            "nonlocal",
        ),
        ("class Helper:\n    pass\n", "class"),
        ("def f(rows):\n    for _row in rows:\n        pass\n", "underscore-target"),
        (
            "def f(path):\n    with open(path) as _fh:\n        return _fh.read()\n",
            "underscore-target",
        ),
        ("PAIRS = [_k for _k, v in {}.items()]\n", "underscore-target"),
    ],
)
def test_each_sdg_error_rule_fires(extra, rule):
    report = _lint("sdg", CLEAN_SDG + "\n\n" + extra)
    assert not report["ok"]
    assert rule in _rules(report, "errors"), report


@pytest.mark.parametrize(
    "extra",
    ["def f(o):\n    o.x = 1\n", "def f(o):\n    del o.x\n", "def f(o):\n    o._llm = 1\n"],
)
def test_an_attribute_store_gives_no_finding(extra):
    report = _lint("sdg", CLEAN_SDG + "\n\n" + extra)
    assert report["ok"] and _rules(report, "errors") == [] and _rules(report, "warnings") == []


@pytest.mark.parametrize("kind, clean", [("sdg", CLEAN_SDG), ("byoc", CLEAN_BYOC)])
@pytest.mark.parametrize(
    "extra",
    [
        "def f(counts, k):\n    counts[k] += 1\n",
        "def f(rows):\n    rows[1:] += []\n",
        "def f(o):\n    o.x += 1\n",
    ],
)
def test_an_augmented_assignment_to_an_item_or_attribute_is_one_warning(kind, clean, extra):
    report = _lint(kind, clean + "\n\n" + extra)
    assert report["ok"] and _rules(report, "warnings") == ["augassign-item"], report


def test_the_augassign_message_names_atomic_increment_and_no_rewrite():
    report = _lint("sdg", CLEAN_SDG + "\n\ndef f(counts, k):\n    counts[k] += 1\n")
    (warning,) = report["files"][0]["warnings"]
    assert "atomic_increment" in warning["message"]
    assert "x[k] = x[k]" not in warning["message"]


def test_underscore_alone_and_underscore_names_outside_loop_targets_pass_for_sdg():
    extra = (
        "def _helper(rows):\n    _params = {}\n    for _ in rows:\n        pass\n"
        "    for k, _ in {}.items():\n        pass\n    passed, feedback, _ = (True, '', None)\n"
        "    return _params\n"
    )
    report = _lint("sdg", CLEAN_SDG + "\n\n" + extra)
    assert report["ok"] and _rules(report, "warnings") == [], report


@pytest.mark.parametrize("statement", ["import os", "import os.path", "from os import path"])
def test_os_is_one_import_os_warning_and_never_an_import_error(statement):
    report = _lint("sdg", statement + "\n" + CLEAN_SDG)
    assert report["ok"] and _rules(report, "errors") == []
    assert _rules(report, "warnings") == ["import-os"]


@pytest.mark.parametrize(
    "statement",
    [
        "from collections.abc import Mapping",
        "import numpy",
        "import numpy.random",
        "from pandas import DataFrame",
        "import faker",
    ],
)
def test_allowed_imports_pass(statement):
    report = _lint("sdg", statement + "\n" + CLEAN_SDG)
    assert report["ok"] and _rules(report, "warnings") == []


@pytest.mark.parametrize(
    "old, new",
    [
        (", *, item_index: int", ", item_index"),  # positional item_index
        (", *, item_index: int", ", *, item_index=0"),  # the indexed marker
        (", *, item_index: int", ", *args"),
        ("(sample_content, auxiliary_datastore)", "(sample_content)"),
        (
            "(sample_content, auxiliary_datastore)",
            "(sample_content, auxiliary_datastore, **kwargs)",
        ),
        ("(batch_size, generator_llm, input_data)", "(batch_size, llm, input_data)"),
        ("def generator", "async def generator"),
    ],
)
def test_an_entrypoint_with_another_shape_fails(old, new):
    report = _lint("sdg", CLEAN_SDG.replace(old, new))
    assert not report["ok"] and "entrypoint" in _rules(report, "errors"), report


@pytest.mark.parametrize(
    "old, new",
    [
        (
            "(batch_size, generator_llm, input_data)",
            "(batch_size: int, generator_llm, input_data=None)",
        ),
        ("(sample_content, auxiliary_datastore)", "(sample_content, auxiliary_datastore=None)"),
    ],
)
def test_a_default_on_a_positional_entrypoint_parameter_passes(old, new):
    report = _lint("sdg", CLEAN_SDG.replace(old, new))
    assert report["ok"] and _rules(report, "errors") == [], report


def test_an_entrypoint_inside_a_module_level_if_or_try_counts():
    generation, _, _ = CLEAN_SDG.partition("def verify_sample")
    verifier = (
        "try:\n"
        "    import numpy\n"
        "except ImportError:\n"
        "    numpy = None\n"
        "\n"
        "if numpy is None:\n"
        "    def verify_sample(sample_content, auxiliary_datastore):\n"
        '        return True, "", sample_content\n'
        "else:\n"
        "    def verify_sample(sample_content, auxiliary_datastore, verifier_llm):\n"
        '        return True, "", sample_content\n'
    )
    report = _lint("sdg", generation + verifier)
    assert report["ok"] and _rules(report, "warnings") == [], report


def test_a_two_file_job_missing_verify_sample_fails_at_the_job():
    generation, _, _ = CLEAN_SDG.partition("def verify_sample")
    report = _lint("sdg", generation, "import json\n\n\nTHRESHOLD = 1\n")
    assert not report["ok"]
    assert [f["rule"] for f in report["job"]["errors"]] == ["entrypoint"]
    assert "verify_sample" in report["job"]["errors"][0]["message"]
    assert report["job"]["errors"][0]["line"] is None
    assert all(entry["errors"] == [] for entry in report["files"])


def test_a_two_file_job_split_across_its_files_passes():
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    assert _lint("sdg", generation, sep + verifier)["ok"]


def test_a_name_bound_two_ways_in_the_two_files_is_a_shared_name_error():
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    report = _lint(
        "sdg", "LABELS = ['a', 'b']\n" + generation, "LABELS = {'a', 'b'}\n" + sep + verifier
    )
    assert not report["ok"]
    assert [f["rule"] for f in report["job"]["errors"]] == ["shared-name"]
    assert report["job"]["warnings"] == []
    assert "LABELS" in report["job"]["errors"][0]["message"]


def test_a_name_bound_twice_in_one_file_and_once_in_the_other_is_a_shared_name_error():
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    report = _lint("sdg", "LIMIT = 1\nLIMIT = 2\n" + generation, "LIMIT = 1\n" + sep + verifier)
    assert not report["ok"]
    assert [f["rule"] for f in report["job"]["errors"]] == ["shared-name"]
    assert "LIMIT" in report["job"]["errors"][0]["message"]
    same = _lint(
        "sdg", "LIMIT = 1\nLIMIT = 2\n" + generation, "LIMIT = 1\nLIMIT = 2\n" + sep + verifier
    )
    assert same["ok"] and same["job"] == {"errors": [], "warnings": []}, same


@pytest.mark.parametrize(
    "compound",
    [
        "with open('limits.txt') as handle:\n    LIMIT = 1\n",
        "for k in range(1):\n    LIMIT = 1\n",
        "while False:\n    pass\nelse:\n    LIMIT = 1\n",
    ],
)
def test_a_name_bound_inside_a_module_level_compound_body_is_checked(compound):
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    report = _lint("sdg", compound + generation, "LIMIT = 2\n" + sep + verifier)
    assert not report["ok"]
    assert [f["rule"] for f in report["job"]["errors"]] == ["shared-name"]
    assert "LIMIT" in report["job"]["errors"][0]["message"]
    same = _lint("sdg", compound + generation, compound + sep + verifier)
    assert same["ok"] and same["job"] == {"errors": [], "warnings": []}, same


@pytest.mark.parametrize(
    "first, second",
    [("import numpy.random", "import numpy"), ("import collections.abc", "import collections")],
)
def test_a_submodule_import_and_its_package_import_bind_the_same_name(first, second):
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    report = _lint("sdg", first + "\n" + generation, second + "\n" + sep + verifier)
    assert report["ok"] and report["job"]["errors"] == [], report


def test_a_package_aliased_to_another_name_is_a_shared_name_error():
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    report = _lint(
        "sdg", "import numpy.random as numpy\n" + generation, "import numpy\n" + sep + verifier
    )
    assert [f["rule"] for f in report["job"]["errors"]] == ["shared-name"]
    assert all(entry["errors"] == [] for entry in report["files"])


def test_the_same_import_in_both_files_and_a_byte_identical_copy_are_not_shared_names():
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    assert _lint("sdg", generation, "import json\n" + sep + verifier)["job"] == {
        "errors": [],
        "warnings": [],
    }
    report = _lint("sdg", CLEAN_SDG, CLEAN_SDG)
    assert report["ok"] and report["job"] == {"errors": [], "warnings": []}


def test_a_byte_identical_copy_is_one_module_for_the_job_but_each_file_is_reported():
    report = _lint(
        "sdg",
        CLEAN_SDG + "\n\nclass Helper:\n    pass\n",
        CLEAN_SDG + "\n\nclass Helper:\n    pass\n",
    )
    assert [entry["path"] for entry in report["files"]] == ["file0.py", "file1.py"]
    assert [[f["rule"] for f in entry["errors"]] for entry in report["files"]] == [
        ["class"],
        ["class"],
    ]
    assert report["job"] == {"errors": [], "warnings": []}


def test_a_statement_copied_into_both_files_is_not_a_shared_name_but_an_augmented_one_is():
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    helper = "LIMIT = 3\n\n\ndef extract_tag(text):\n    return text.strip()\n\n\n"
    assert _lint("sdg", helper + generation, helper + sep + verifier)["job"] == {
        "errors": [],
        "warnings": [],
    }
    counter = "COUNT = 0\nCOUNT += 1\n"
    report = _lint("sdg", counter + generation, "COUNT += 1\n" + sep + verifier)
    assert not report["ok"] and [f["rule"] for f in report["job"]["errors"]] == ["shared-name"]


def test_a_model_call_in_prepare_batch_gives_no_finding():
    text = CLEAN_SDG.replace(
        "    with open(input_data)",
        "    generator_llm.invoke_model('topics', 'system')\n    with open(input_data)",
    )
    report = _lint("sdg", text)
    assert report["ok"] and _rules(report, "errors") == [] and _rules(report, "warnings") == []


def test_a_job_with_a_syntax_error_reports_no_missing_entrypoint():
    report = _lint("sdg", "def broken(:\n", "THRESHOLD = 1\n")
    assert _rules(report, "errors") == ["syntax"]


# ── BYOC rules ───────────────────────────────────────────────────────────────────


def test_a_clean_transform_passes():
    report = _lint("byoc", CLEAN_BYOC)
    assert report["ok"] and report["job"] == {"errors": [], "warnings": []}
    assert report["files"][0]["errors"] == [] and report["files"][0]["warnings"] == []


@pytest.mark.parametrize(
    "text, rule",
    [
        (CLEAN_BYOC + "\n\ndef _helper():\n    return 1\n", "underscore-name"),
        (CLEAN_BYOC + '\n\nif __name__ == "__main__":\n    pass\n', "underscore-name"),
        (CLEAN_BYOC.replace("count = 0", "_count = 0"), "underscore-name"),
        (CLEAN_BYOC.replace("inputs.items()", "inputs.__iter__()"), "underscore-name"),
        ("import sys\n" + CLEAN_BYOC, "import"),
        ("from sqlite3 import connect\n" + CLEAN_BYOC, "import"),
        ("import pyarrow.parquet\n" + CLEAN_BYOC, "import"),
        ("import boto3\n" + CLEAN_BYOC, "import"),
        (CLEAN_BYOC.replace("(inputs, output_dir)", "(inputs, output_dir, options)"), "entrypoint"),
        (
            CLEAN_BYOC.replace("(inputs, output_dir)", "(inputs, output_dir, *, options)"),
            "entrypoint",
        ),
        (CLEAN_BYOC.replace("transform_dataset", "transform"), "entrypoint"),
        (CLEAN_BYOC + "\n\n" + CLEAN_BYOC.split("\n\n\n", 1)[1], "entrypoint"),
        ("def broken(:\n", "syntax"),
    ],
)
def test_each_byoc_rule_fires(text, rule):
    report = _lint("byoc", text)
    assert not report["ok"]
    assert rule in _rules(report, "errors"), report


@pytest.mark.parametrize(
    "statement", ["import os", "import os.path", "from collections import Counter", "import pandas"]
)
def test_a_byoc_import_of_an_imported_module_passes(statement):
    report = _lint("byoc", statement + "\n" + CLEAN_BYOC)
    assert report["ok"] and report["files"][0]["errors"] == []
    assert report["files"][0]["warnings"] == []


@pytest.mark.parametrize(
    "statement", ["import requests", "from xml.etree import ElementTree", "from . import helpers"]
)
def test_a_byoc_import_in_neither_list_is_one_import_unlisted_warning(statement):
    report = _lint("byoc", statement + "\n" + CLEAN_BYOC)
    assert report["ok"] and report["files"][0]["errors"] == []
    assert [f["rule"] for f in report["files"][0]["warnings"]] == ["import-unlisted"]


@pytest.mark.parametrize("statement", ["import zipfile", "import glob", "from sys import argv"])
def test_a_byoc_import_of_a_refused_module_is_an_import_error(statement):
    report = _lint("byoc", statement + "\n" + CLEAN_BYOC)
    assert not report["ok"] and [f["rule"] for f in report["files"][0]["errors"]] == ["import"]


def test_byoc_accepts_underscore_alone():
    text = CLEAN_BYOC.replace(
        "    count = 0\n",
        "    count = 0\n    for _ in range(2):\n        pass\n    key, _ = 'a=b'.split('=')\n",
    )
    report = _lint("byoc", text)
    assert report["ok"] and report["files"][0]["errors"] == [], report


def test_a_byoc_finding_on_an_import_alias_names_the_import_line():
    report = _lint("byoc", "import json\nimport string as _s\n" + CLEAN_BYOC)
    assert [(f["rule"], f["line"]) for f in report["files"][0]["errors"]] == [
        ("underscore-name", 2)
    ]


def test_a_byoc_finding_on_an_alias_of_a_multi_line_import_names_the_statements_first_line():
    report = _lint(
        "byoc", "import json\nfrom string import (\n    ascii_letters,\n    _re,\n)\n" + CLEAN_BYOC
    )
    assert [(f["rule"], f["line"]) for f in report["files"][0]["errors"]] == [
        ("underscore-name", 2)
    ]


def test_byoc_paths_are_checked_one_by_one():
    report = _lint("byoc", CLEAN_BYOC, CLEAN_BYOC)
    assert report["ok"] and len(report["files"]) == 2


# ── the os functions custom code may call ────────────────────────────────────


@pytest.mark.parametrize(
    "line", ["    os.makedirs(output_dir, exist_ok=True)", "    os.remove(output_dir)"]
)
def test_an_os_function_the_byoc_sandbox_refuses_is_an_error(line):
    code = CLEAN_BYOC.replace("import json\n", "import json\nimport os\n").replace(
        "    count = 0\n", "    count = 0\n" + line + "\n"
    )
    assert "os-call" in _rules(_lint("byoc", code), "errors")


def test_an_os_function_called_through_an_import_alias_is_an_error():
    code = CLEAN_BYOC.replace("import json\n", "import json\nimport os as o\n").replace(
        "    count = 0\n", "    count = 0\n    o.makedirs(output_dir, exist_ok=True)\n"
    )
    assert "os-call" in _rules(_lint("byoc", code), "errors")


def test_from_os_import_of_a_refused_function_is_an_error():
    code = CLEAN_BYOC.replace("import json\n", "import json\nfrom os import makedirs\n")
    assert "os-call" in _rules(_lint("byoc", code), "errors")


def test_os_path_and_os_listdir_pass_for_byoc():
    code = CLEAN_BYOC.replace("import json\n", "import json\nimport os\n").replace(
        "    count = 0\n",
        "    count = len(os.listdir(output_dir))\n    target = os.path.join(output_dir, 'x')\n",
    )
    report = _lint("byoc", code)
    assert "os-call" not in _rules(report, "errors") and report["ok"]


def test_a_relative_os_import_is_not_an_os_call():
    """``from .os import x`` names a local module, not the restricted ``os``."""
    report = _lint(
        "byoc",
        "from .os import helper\n\n\ndef transform_dataset(inputs, output_dir):\n    return {}\n",
    )
    assert not [e for f in report["files"] for e in f["errors"] if e["rule"] == "os-call"], report


def test_a_relative_os_import_is_an_import_error_and_no_import_os_warning_for_sdg():
    """For SDG code, a relative import is refused as an import, and it is not the ``os`` module."""
    report = _lint("sdg", CLEAN_SDG + "\n\nfrom .os import helper\n")
    assert "import" in _rules(report, "errors")
    assert "import-os" not in _rules(report, "warnings")


# ── the operator's contract ──────────────────────────────────────────────────────


def test_the_result_model_and_its_json(tmp_path):
    path = tmp_path / "generation.py"
    path.write_text("import os\n" + CLEAN_SDG)
    result = lint_job_code(path, "sdg")  # one path, as a PathLike
    assert result.kind == "sdg" and result.ok is True
    (entry,) = result.files
    assert entry.path == str(path) and entry.errors == []
    assert [(w.rule, w.line) for w in entry.warnings] == [("import-os", 1)]
    assert result.job.errors == [] and result.events == [] and result.warnings == []
    report = result.to_json()
    assert list(report) == ["kind", "ok", "files", "job"]


@pytest.mark.parametrize("kind", ["SDG", "python", None])
def test_an_unknown_kind_is_refused(tmp_path, kind):
    path = tmp_path / "generation.py"
    path.write_text(CLEAN_SDG)
    with pytest.raises(DataPreparerOperatorError, match="kind must be one of"):
        lint_job_code([path], kind)


def test_no_path_or_an_unreadable_path_is_refused(tmp_path):
    with pytest.raises(DataPreparerOperatorError, match="at least one path"):
        lint_job_code([], "sdg")
    with pytest.raises(DataPreparerOperatorError, match="cannot read"):
        lint_job_code([tmp_path / "nope.py"], "sdg")
    with pytest.raises(DataPreparerOperatorError, match="cannot read"):
        lint_job_code([tmp_path], "sdg")


def test_the_operator_writes_nothing(tmp_path):
    (tmp_path / "generation.py").write_text(CLEAN_SDG)
    lint_job_code([str(tmp_path / "generation.py")], "sdg")
    assert os.listdir(tmp_path) == ["generation.py"]


# ── the command line ─────────────────────────────────────────────────────────────


def test_the_report_shape_and_exit_0(tmp_path, capsys):
    code = tmp_path / "generation.py"
    code.write_text("import os\n" + CLEAN_SDG)
    rc, out, err = _main(capsys, "--kind", "sdg", str(code))
    assert rc == 0, err
    report = json.loads(out)
    assert list(report) == ["kind", "ok", "files", "job"]
    assert report["kind"] == "sdg" and report["ok"] is True
    (entry,) = report["files"]
    assert list(entry) == ["path", "errors", "warnings"] and entry["path"] == str(code)
    (warning,) = entry["warnings"]
    assert set(warning) == {"rule", "line", "message"} and warning["line"] == 1
    assert list(report["job"]) == ["errors", "warnings"]


def test_exit_1_on_an_error(tmp_path, capsys):
    code = tmp_path / "generation.py"
    code.write_text("import requests\n" + CLEAN_SDG)
    rc, out, _ = _main(capsys, "--kind", "sdg", str(code))
    assert rc == 1
    report = json.loads(out)
    assert report["ok"] is False and report["files"][0]["errors"][0]["rule"] == "import"


def test_exit_1_on_a_refused_byoc_import_from_the_lists(tmp_path, capsys):
    code = tmp_path / "transform.py"
    code.write_text("import sys\n" + CLEAN_BYOC)
    rc, out, err = _main(capsys, "--kind", "byoc", str(code))
    assert rc == 1, err
    report = json.loads(out)
    assert report["ok"] is False and report["files"][0]["errors"][0]["rule"] == "import"


def test_exit_1_on_a_shared_name(tmp_path, capsys):
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    (tmp_path / "generation.py").write_text("LABELS = ['a']\n" + generation)
    (tmp_path / "verifiers.py").write_text("LABELS = {'a'}\n" + sep + verifier)
    rc, out, _ = _main(
        capsys, "--kind", "sdg", str(tmp_path / "generation.py"), str(tmp_path / "verifiers.py")
    )
    assert rc == 1
    assert [f["rule"] for f in json.loads(out)["job"]["errors"]] == ["shared-name"]


def test_help_prints_the_rules(capsys):
    rc, out, _ = _main(capsys, "--help")
    assert rc == 0
    for line in lint_mod.__doc__.strip().splitlines():
        assert line.strip() in out, line


def _documented_levels(kind_heading):
    """``{rule: level}`` of the docstring's rule list under ``kind_heading``."""
    doc = lint_mod.__doc__
    section = doc.split(kind_heading, 1)[1]
    section = re.split(r"\n\n(?=Custom code|For the entrypoint|Each finding)", section, maxsplit=1)[
        0
    ]
    return dict(re.findall(r"(?:^- |\. )([a-z][a-z-]+) \((error|warning)", section, re.M))


def test_the_docstring_documents_each_rule_at_the_level_it_reports():
    sdg = _documented_levels("Code artifacts rules (``--kind sdg``):")
    assert sdg == {
        "import": "error",
        "import-os": "warning",
        "builtin": "error",
        "nonlocal": "error",
        "class": "error",
        "underscore-target": "error",
        "augassign-item": "warning",
        "entrypoint": "error",
        "shared-name": "error",
    }
    byoc = _documented_levels("Custom code (BYOC) rules (``--kind byoc``)")
    assert byoc == {
        "entrypoint": "error",
        "underscore-name": "error",
        "import": "error",
        "import-unlisted": "warning",
        "augassign-item": "warning",
        "os-call": "error",
    }
    generation, sep, verifier = CLEAN_SDG.partition("def verify_sample")
    findings = {
        "class": _lint("sdg", CLEAN_SDG + "\n\nclass Helper:\n    pass\n"),
        "augassign-item": _lint("sdg", CLEAN_SDG + "\n\ndef f(counts, k):\n    counts[k] += 1\n"),
        "shared-name": _lint(
            "sdg", "LABELS = ['a']\n" + generation, "LABELS = {'a'}\n" + sep + verifier
        ),
    }
    for rule, report in findings.items():
        severity = "errors" if rule in _rules(report, "errors") else "warnings"
        assert rule in _rules(report, severity) and severity == sdg[rule] + "s", (rule, report)


def test_exit_2_on_a_usage_error_or_an_unreadable_path(tmp_path, capsys):
    code = tmp_path / "generation.py"
    code.write_text(CLEAN_SDG)
    assert _main(capsys, str(code))[0] == 2  # --kind is required
    assert _main(capsys, "--kind", "other", str(code))[0] == 2
    assert _main(capsys, "--kind", "sdg")[0] == 2
    assert _main(capsys, "--list-modules", "sdg", "--kind", "sdg", str(code))[0] == 2
    assert _main(capsys, "--list-modules", "python")[0] == 2
    for path in (tmp_path / "nope.py", tmp_path):
        rc, out, err = _main(capsys, "--kind", "sdg", str(code), str(path))
        assert rc == 2 and out == "" and err.startswith("code_lint: cannot read ")


@pytest.mark.parametrize("kind", ["sdg", "byoc"])
def test_list_modules_prints_the_lists_and_exits_0(capsys, kind):
    rc, out, _ = _main(capsys, "--list-modules", kind)
    assert rc == 0 and json.loads(out) == module_lists(kind)


def test_python_dash_m_runs_from_any_working_directory_and_writes_nothing(tmp_path):
    code = tmp_path / "generation.py"
    code.write_text("import requests\n" + CLEAN_SDG)
    out = subprocess.run(
        [sys.executable, "-m", "sagemaker.ai_registry.data_preparer.code_lint"]
        + ["--kind", "sdg", "generation.py"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert out.returncode == 1, out.stderr
    assert json.loads(out.stdout)["files"][0]["path"] == "generation.py"
    assert os.listdir(tmp_path) == ["generation.py"]  # the lint writes nothing
