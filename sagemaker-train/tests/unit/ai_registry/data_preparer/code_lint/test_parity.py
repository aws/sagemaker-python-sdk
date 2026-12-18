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
"""Parity of ``code_lint`` with the agent skill's ``lint_job_code.py`` it replaces.

``original/`` holds that script verbatim (as ``lint_job_code.py.txt``) and the two
sections of the skill documents it reads its module lists from, as of the commit
``module_lists.json`` records. Each test lays them out in a temporary directory at
the paths the script expects, then runs the script and ``lint_job_code`` (or the
``code_lint`` command line) over the same files and asserts the same report as
parsed JSON, the same exit code, and the same module lists. The corpus covers every
rule of both kinds, the two-file SDG job, byte-identical copies and the shared-name
rule.
"""

from __future__ import absolute_import

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sagemaker.ai_registry.data_preparer.code_lint import __main__ as cli
from sagemaker.ai_registry.data_preparer.code_lint import lint_job_code, module_lists

from .test_lint_job_code import CLEAN_BYOC, CLEAN_SDG, LABELING_GENERATION, LABELING_VERIFIERS

ORIGINAL = Path(__file__).resolve().parent / "original"

_GEN, _SEP, _VER = CLEAN_SDG.partition("def verify_sample")
_VERIFIERS = _SEP + _VER

# (case id, kind, file texts). One case per rule and per edge the contract tests pin.
CASES = [
    ("sdg-clean", "sdg", [CLEAN_SDG]),
    ("sdg-labeling-two-files", "sdg", [LABELING_GENERATION, LABELING_VERIFIERS]),
    ("sdg-syntax", "sdg", [CLEAN_SDG + "\n\ndef broken(:\n"]),
    ("sdg-import", "sdg", ["import requests\nimport json.decoder\n" + CLEAN_SDG]),
    ("sdg-import-relative", "sdg", [CLEAN_SDG + "\n\nfrom . import helpers\nfrom .os import x\n"]),
    ("sdg-import-os", "sdg", ["import os\nimport os.path\nfrom os import path\n" + CLEAN_SDG]),
    (
        "sdg-allowed-imports",
        "sdg",
        ["import numpy.random\nfrom collections.abc import Mapping\n" + CLEAN_SDG],
    ),
    ("sdg-builtin", "sdg", [CLEAN_SDG + "\n\nV = eval('1')\nC = compile('1', 'x', 'eval')\n"]),
    (
        "sdg-nonlocal",
        "sdg",
        [
            CLEAN_SDG
            + "\n\ndef outer():\n    n = 0\n    def inner():\n        nonlocal n\n    return inner\n"
        ],
    ),
    ("sdg-class", "sdg", [CLEAN_SDG + "\n\nclass Helper:\n    pass\n"]),
    (
        "sdg-underscore-target",
        "sdg",
        [
            CLEAN_SDG + "\n\ndef f(rows, path):\n    for _row in rows:\n        pass\n"
            "    with open(path) as _fh:\n        pass\n    return [_k for _k, v in {}.items()]\n"
        ],
    ),
    (
        "sdg-augassign-item",
        "sdg",
        [CLEAN_SDG + "\n\ndef f(c, k, o):\n    c[k] += 1\n    c[1:] += []\n    o.x += 1\n"],
    ),
    (
        "sdg-entrypoint-positional-index",
        "sdg",
        [CLEAN_SDG.replace(", *, item_index: int", ", item_index")],
    ),
    (
        "sdg-entrypoint-index-default",
        "sdg",
        [CLEAN_SDG.replace(", *, item_index: int", ", *, item_index=0")],
    ),
    ("sdg-entrypoint-async", "sdg", [CLEAN_SDG.replace("def generator", "async def generator")]),
    (
        "sdg-entrypoint-kwargs",
        "sdg",
        [CLEAN_SDG.replace("(sample_content, auxiliary_datastore)", "(sample_content, **kwargs)")],
    ),
    ("sdg-missing-verify-sample", "sdg", [_GEN, "import json\n\n\nTHRESHOLD = 1\n"]),
    ("sdg-two-files-split", "sdg", [_GEN, _VERIFIERS]),
    ("sdg-shared-name", "sdg", ["LABELS = ['a']\n" + _GEN, "LABELS = {'a'}\n" + _VERIFIERS]),
    ("sdg-shared-name-twice", "sdg", ["LIMIT = 1\nLIMIT = 2\n" + _GEN, "LIMIT = 1\n" + _VERIFIERS]),
    (
        "sdg-shared-name-compound",
        "sdg",
        ["with open('l.txt') as handle:\n    LIMIT = 1\n" + _GEN, "LIMIT = 2\n" + _VERIFIERS],
    ),
    (
        "sdg-shared-name-alias",
        "sdg",
        ["import numpy.random as numpy\n" + _GEN, "import numpy\n" + _VERIFIERS],
    ),
    (
        "sdg-shared-name-augassign",
        "sdg",
        ["COUNT = 0\nCOUNT += 1\n" + _GEN, "COUNT += 1\n" + _VERIFIERS],
    ),
    ("sdg-same-helper-both-files", "sdg", ["LIMIT = 3\n" + _GEN, "LIMIT = 3\n" + _VERIFIERS]),
    ("sdg-byte-identical-copies", "sdg", [CLEAN_SDG, CLEAN_SDG]),
    (
        "sdg-byte-identical-copies-with-errors",
        "sdg",
        [CLEAN_SDG + "\nclass A:\n    pass\n", CLEAN_SDG + "\nclass A:\n    pass\n"],
    ),
    ("sdg-syntax-and-other-file", "sdg", ["def broken(:\n", "THRESHOLD = 1\n"]),
    ("byoc-clean", "byoc", [CLEAN_BYOC]),
    ("byoc-two-modules", "byoc", [CLEAN_BYOC, CLEAN_BYOC]),
    ("byoc-syntax", "byoc", ["def broken(:\n"]),
    (
        "byoc-underscore-name",
        "byoc",
        [
            "import string as _s\nfrom string import (\n    ascii_letters,\n    _re,\n)\n"
            + CLEAN_BYOC.replace("count = 0", "_count = 0")
            + '\n\ndef _helper():\n    return 1\n\n\nif __name__ == "__main__":\n    pass\n'
        ],
    ),
    (
        "byoc-import-refused",
        "byoc",
        [
            "import sys\nfrom sqlite3 import connect\nimport pyarrow.parquet\nimport glob\n"
            + CLEAN_BYOC
        ],
    ),
    (
        "byoc-import-unlisted",
        "byoc",
        [
            "import requests\nfrom xml.etree import ElementTree\nfrom . import helpers\n"
            + CLEAN_BYOC
        ],
    ),
    (
        "byoc-os-call",
        "byoc",
        [
            "import os\nimport os as o\nfrom os import makedirs, path\nfrom .os import helper\n"
            + CLEAN_BYOC.replace(
                "    count = 0\n",
                "    count = len(os.listdir(output_dir))\n    os.makedirs(output_dir)\n"
                "    o.remove(output_dir)\n    t = os.path.join(output_dir, 'x')\n",
            )
        ],
    ),
    ("byoc-augassign-item", "byoc", [CLEAN_BYOC + "\n\ndef f(c, k):\n    c[k] += 1\n"]),
    (
        "byoc-entrypoint-extra-arg",
        "byoc",
        [CLEAN_BYOC.replace("(inputs, output_dir)", "(inputs, output_dir, options)")],
    ),
    ("byoc-entrypoint-missing", "byoc", [CLEAN_BYOC.replace("transform_dataset", "transform")]),
    ("byoc-entrypoint-twice", "byoc", [CLEAN_BYOC + "\n\n" + CLEAN_BYOC.split("\n\n\n", 1)[1]]),
    ("byoc-sdg-code", "byoc", [CLEAN_SDG]),
    ("sdg-byoc-code", "sdg", [CLEAN_BYOC]),
]


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    """The original script laid out with its two documents, and imported as a module."""
    root = tmp_path_factory.mktemp("skill") / "references"
    script = root / "eval-dataset-construction" / "scripts" / "lint_job_code.py"
    docs = {
        "execution-environment.md": root / "synthetic-dataset-generation" / "references",
        "api-execution-flow.md": root / "dataset-transformation" / "references",
    }
    script.parent.mkdir(parents=True)
    shutil.copy(ORIGINAL / "lint_job_code.py.txt", script)
    for name, folder in docs.items():
        folder.mkdir(parents=True)
        shutil.copy(ORIGINAL / name, folder / name)
    spec = importlib.util.spec_from_file_location("original_lint_job_code", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SCRIPT = script
    return module


def _write(folder, texts):
    folder.mkdir(parents=True, exist_ok=True)
    names = ["generation.py", "verifiers.py"] if len(texts) == 2 else []
    names = names or [f"module{i}.py" for i in range(len(texts))]
    paths = []
    for name, text in zip(names, texts):
        (folder / name).write_text(text, encoding="utf-8")
        paths.append(str(folder / name))
    return paths


def _run_original(original, *args, cwd=None):
    out = subprocess.run(
        [sys.executable, "-I", str(original.SCRIPT), *args], capture_output=True, text=True, cwd=cwd
    )
    return out.returncode, out.stdout, out.stderr


def _run_new(capsys, *args):
    try:
        code = cli.main(list(args))
    except SystemExit as exc:
        code = exc.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_the_packaged_lists_are_the_lists_the_original_reads_from_the_documents(original):
    stdlib, third_party, submodules = original.load_allow_list()
    sdg = module_lists("sdg")
    assert (set(sdg["stdlib"]), set(sdg["third_party"]), set(sdg["submodules"])) == (
        stdlib,
        third_party,
        submodules,
    )
    imported, refused = original.load_byoc_modules()
    byoc = module_lists("byoc")
    assert (set(byoc["imported"]), set(byoc["refused"])) == (imported, refused)
    # no duplicates were lost to the sets
    for lists in (sdg, byoc):
        for name in ("stdlib", "third_party", "submodules", "imported", "refused"):
            if name in lists:
                assert len(lists[name]) == len(set(lists[name]))


@pytest.mark.parametrize("case, kind, texts", CASES, ids=[c[0] for c in CASES])
def test_lint_job_code_reports_what_the_original_reports(original, tmp_path, case, kind, texts):
    paths = _write(tmp_path / case, texts)
    allowed = original.load_allow_list() if kind == "sdg" else original.load_byoc_modules()
    expected = original.lint(kind, [(p, Path(p).read_bytes()) for p in paths], allowed)
    assert lint_job_code(paths, kind).to_json() == expected


def test_the_corpus_fires_every_rule_of_both_kinds(original, tmp_path):
    fired = {"sdg": set(), "byoc": set()}
    for case, kind, texts in CASES:
        report = lint_job_code(_write(tmp_path / case, texts), kind).to_json()
        for severity in ("errors", "warnings"):
            fired[kind] |= {f["rule"] for f in report["job"][severity]}
            fired[kind] |= {f["rule"] for e in report["files"] for f in e[severity]}
    assert fired["sdg"] == {
        "syntax",
        "import",
        "import-os",
        "builtin",
        "nonlocal",
        "class",
        "underscore-target",
        "augassign-item",
        "entrypoint",
        "shared-name",
    }
    assert fired["byoc"] == {
        "syntax",
        "entrypoint",
        "underscore-name",
        "import",
        "import-unlisted",
        "os-call",
        "augassign-item",
    }


_CLI_CASES = [
    c
    for c in CASES
    if c[0] in ("sdg-clean", "sdg-import-os", "sdg-shared-name", "sdg-syntax", "byoc-os-call")
]


@pytest.mark.parametrize("case, kind, texts", _CLI_CASES, ids=[c[0] for c in _CLI_CASES])
def test_the_command_line_prints_what_the_original_prints(
    original, tmp_path, capsys, case, kind, texts
):
    paths = _write(tmp_path / case, texts)
    rc_old, out_old, _ = _run_original(original, "--kind", kind, *paths)
    rc_new, out_new, _ = _run_new(capsys, "--kind", kind, *paths)
    assert rc_new == rc_old and json.loads(out_new) == json.loads(out_old)
    if case == "sdg-syntax":
        # The one textual difference: the original writes a syntax-error file entry as
        # {"path", "warnings", "errors"}; the package keeps {"path", "errors", "warnings"}
        # for every entry. Same JSON value, different key order.
        old_entry = json.loads(out_old)["files"][0]
        assert list(old_entry) == ["path", "warnings", "errors"]
        assert list(json.loads(out_new)["files"][0]) == ["path", "errors", "warnings"]
    else:
        assert out_new == out_old  # byte for byte, indent included


@pytest.mark.parametrize(
    "args",
    [
        ["generation.py"],  # no --kind
        ["--kind", "other", "generation.py"],
        ["--kind", "sdg"],  # no PATH
        ["--kind", "sdg", "generation.py", "missing.py"],
        ["--kind", "sdg", "generation.py", "."],  # a directory
        ["--kind", "byoc", "missing.py"],
    ],
)
def test_usage_errors_and_unreadable_paths_exit_2_in_both(
    original, tmp_path, capsys, monkeypatch, args
):
    (tmp_path / "generation.py").write_text(CLEAN_SDG)
    monkeypatch.chdir(tmp_path)
    rc_old, out_old, err_old = _run_original(original, *args, cwd=tmp_path)
    rc_new, out_new, err_new = _run_new(capsys, *args)
    assert rc_old == rc_new == 2
    assert out_old == out_new == ""
    assert err_old and err_new


def test_exit_codes_0_and_1_match(original, tmp_path, capsys):
    for case, kind, texts in CASES:
        paths = _write(tmp_path / case, texts)
        rc_old, _, _ = _run_original(original, "--kind", kind, *paths)
        rc_new, _, _ = _run_new(capsys, "--kind", kind, *paths)
        assert rc_new == rc_old, case
