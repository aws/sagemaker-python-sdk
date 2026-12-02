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
"""sagemaker-core builds every SageMaker client through the client factory.

Fails when this package's source calls ``.client("sagemaker...")`` anywhere but
``sagemaker.core.utils.client_factory``, because such a client would miss the SDK's
request customizations (today, ``set_attribution()`` reaching the User-Agent).
"""

from __future__ import absolute_import

import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PACKAGE_ROOT = _HERE.parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "_client_factory_ratchet_core", _HERE / "_client_factory_ratchet.py"
)
ratchet = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ratchet)


def test_every_sagemaker_client_is_built_by_the_factory():
    found, scanned = ratchet.find_direct_clients(_PACKAGE_ROOT / "src", _PACKAGE_ROOT.parent)
    assert scanned > 0, "no source found to scan"
    assert not found, (
        "Build these with sagemaker.core.utils.client_factory.create_sagemaker_client"
        "(source, service_name, ...) instead of source.client(...):\n  " + "\n  ".join(found)
    )


def test_ratchet_flags_direct_clients_and_skips_the_factory(tmp_path):
    """Guards the ratchet against silently matching nothing."""
    src = tmp_path / "pkg" / "src"
    src.mkdir(parents=True)
    (src / "mod.py").write_text(
        "import boto3\n"
        'RUNTIME = "sagemakertrainingsessionruntime"\n'
        'a = boto3.client("sagemaker")\n'
        'b = create_sagemaker_client(boto3, "sagemaker")\n'
        'c = boto3.client(service_name="sagemaker-runtime")\n'
        'd = boto3.client("s3")\n'
        "e = boto3.client(RUNTIME)\n"
        'f = boto3.client("runtime.sagemaker")\n'
        "class K:\n"
        "    def build(self):\n"
        '        return customize_sagemaker_client(boto3.client("sagemaker"))\n'
    )
    found, scanned = ratchet.find_direct_clients(src, tmp_path)
    assert scanned == 1
    assert found == [f"pkg/src/mod.py:{n}" for n in (3, 5, 7, 8, 11)]

    factory = tmp_path / ratchet.FACTORY_MODULE
    factory.parent.mkdir(parents=True)
    factory.write_text('import boto3\nx = boto3.client("sagemaker")\n')
    found, scanned = ratchet.find_direct_clients(tmp_path / "sagemaker-core" / "src", tmp_path)
    assert scanned == 1 and found == []


def test_scanner_copies_are_identical():
    """Each package carries the same scanner; keep the copies from drifting apart."""
    copies = [
        _PACKAGE_ROOT.parent / pkg / "tests" / "unit" / "_client_factory_ratchet.py"
        for pkg in ("sagemaker-core", "sagemaker-train", "sagemaker-serve", "sagemaker-mlops")
    ]
    texts = {p.read_text(encoding="utf-8") for p in copies if p.exists()}
    assert len(texts) == 1
