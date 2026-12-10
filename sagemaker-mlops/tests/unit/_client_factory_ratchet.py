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
"""Find SageMaker clients built without ``sagemaker.core.utils.client_factory``.

Each SDK package keeps an identical copy of this file next to its ratchet test, so
the check runs for whichever package a pull request changes.
"""

from __future__ import absolute_import

import ast
from pathlib import Path

#: The one module allowed to call ``.client(...)`` for a SageMaker service.
FACTORY_MODULE = "sagemaker-core/src/sagemaker/core/utils/client_factory.py"
_SERVICE_ALIASES = {"runtime.sagemaker"}


def is_sagemaker_service(name):
    """Return True for any SageMaker-family botocore service name."""
    return isinstance(name, str) and (name.startswith("sagemaker") or name in _SERVICE_ALIASES)


def _module_string_constants(tree):
    constants = {}
    for node in tree.body:
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value.value
    return constants


def _service_name(call, constants):
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "client"):
        return None
    arg = call.args[0] if call.args else None
    if arg is None:
        arg = next((kw.value for kw in call.keywords if kw.arg == "service_name"), None)
    if isinstance(arg, ast.Constant):
        return arg.value
    if isinstance(arg, ast.Name):
        return constants.get(arg.id)
    return None


def find_direct_clients(src_dir, repo_root):
    """Return ``relpath:lineno`` for every SageMaker ``.client(...)`` call under ``src_dir``.

    Calls inside :data:`FACTORY_MODULE` are the factory itself and are not reported.
    """
    src_dir, repo_root = Path(src_dir), Path(repo_root)
    found, scanned = [], 0
    for path in sorted(src_dir.rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        scanned += 1
        if rel == FACTORY_MODULE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = _module_string_constants(tree)
        found.extend(
            f"{rel}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and is_sagemaker_service(_service_name(node, constants))
        )
    return found, scanned
