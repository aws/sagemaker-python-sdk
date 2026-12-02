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
"""Every SageMaker client sagemaker-mlops builds must carry the createdBy hook.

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
    "_created_by_ratchet_mlops", _HERE / "_created_by_ratchet.py"
)
ratchet = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ratchet)


def test_every_sagemaker_client_construction_is_wrapped():
    found, scanned = ratchet.find_unwrapped_clients(_PACKAGE_ROOT / "src", _PACKAGE_ROOT.parent)
    assert scanned > 0, "no source found to scan"
    assert not found, (
        "These SageMaker clients will not carry set_attribution()'s md/createdBy tag. "
        "Wrap them in register_created_by_user_agent(...):\n  " + "\n  ".join(found)
    )
