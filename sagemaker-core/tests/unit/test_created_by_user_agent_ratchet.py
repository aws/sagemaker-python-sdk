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
"""Every SageMaker client sagemaker-core builds must carry the createdBy hook.

Fails when a ``.client("sagemaker...")`` call in this package's source is not wrapped
in ``register_created_by_user_agent(...)``, which is what makes ``set_attribution()``
reach the User-Agent of that client's requests.
"""

from __future__ import absolute_import

import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PACKAGE_ROOT = _HERE.parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "_created_by_ratchet_core", _HERE / "_created_by_ratchet.py"
)
ratchet = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ratchet)

EXEMPT = {
    # These build their clients, then register the hook on each attribute.
    ("sagemaker-core/src/sagemaker/core/helper/session_helper.py", "Session._initialize"),
    ("sagemaker-core/src/sagemaker/core/utils/utils.py", "SageMakerClient.__init__"),
}


def test_every_sagemaker_client_construction_is_wrapped():
    found, scanned = ratchet.find_unwrapped_clients(
        _PACKAGE_ROOT / "src", _PACKAGE_ROOT.parent, EXEMPT
    )
    assert scanned > 0, "no source found to scan"
    assert not found, (
        "These SageMaker clients will not carry set_attribution()'s md/createdBy tag. "
        "Wrap them in register_created_by_user_agent(...):\n  " + "\n  ".join(found)
    )


def test_ratchet_flags_unwrapped_clients_and_honours_exemptions(tmp_path):
    """Guards the ratchet against silently matching nothing."""
    src = tmp_path / "pkg" / "src"
    src.mkdir(parents=True)
    (src / "mod.py").write_text(
        "import boto3\n"
        'RUNTIME = "sagemakertrainingsessionruntime"\n'
        'a = boto3.client("sagemaker")\n'
        'b = register_created_by_user_agent(boto3.client("sagemaker"))\n'
        'c = boto3.client(service_name="sagemaker-runtime")\n'
        'd = boto3.client("s3")\n'
        "e = boto3.client(RUNTIME)\n"
        'f = boto3.client("runtime.sagemaker")\n'
        "class K:\n"
        "    def build(self):\n"
        '        return boto3.client("sagemaker")\n'
    )
    found, scanned = ratchet.find_unwrapped_clients(src, tmp_path)
    assert scanned == 1
    assert found == [f"pkg/src/mod.py:{n}" for n in (3, 5, 7, 8, 11)]
    found, _ = ratchet.find_unwrapped_clients(src, tmp_path, {("pkg/src/mod.py", "K.build")})
    assert found == [f"pkg/src/mod.py:{n}" for n in (3, 5, 7, 8)]


def test_scanner_copies_are_identical():
    """Each package carries the same scanner; keep the copies from drifting apart."""
    copies = [
        _PACKAGE_ROOT.parent / pkg / "tests" / "unit" / "_created_by_ratchet.py"
        for pkg in ("sagemaker-core", "sagemaker-train", "sagemaker-serve", "sagemaker-mlops")
    ]
    texts = {p.read_text(encoding="utf-8") for p in copies if p.exists()}
    assert len(texts) == 1
