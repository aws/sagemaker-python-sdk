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
"""Every SageMaker client the SDK builds must carry the createdBy request-time hook.

The ratchet below parses the source of every SDK package present in this checkout and
fails when a ``.client("sagemaker...")`` call is not wrapped in
``register_created_by_user_agent(...)``. The behavioural tests send real botocore
requests (throwaway credentials, aborted before the network) through representative
sites in sagemaker-core and check the User-Agent the service would have received.
"""

from __future__ import absolute_import

import ast
import os
from pathlib import Path

import pytest

from sagemaker.core.telemetry.attribution import (
    Attribution,
    _CREATED_BY_ENV_VAR,
    set_attribution,
)

EXPECTED = "md/createdBy#awslabs-agent-plugins-sagemaker-ai"
SERVICES = {"sagemaker", "sagemaker-runtime", "sagemaker-featurestore-runtime", "sagemaker-metrics"}
WRAPPER = "register_created_by_user_agent"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE_SRCS = [
    _REPO_ROOT / pkg / "src"
    for pkg in ("sagemaker-core", "sagemaker-train", "sagemaker-serve", "sagemaker-mlops")
]

# These build their clients and then register the hook on the attribute afterwards,
# so their construction calls are intentionally not wrapped inline.
_REGISTERED_AFTER_CONSTRUCTION = {
    "sagemaker-core/src/sagemaker/core/helper/session_helper.py",
    "sagemaker-core/src/sagemaker/core/utils/utils.py",
}


def _service(call):
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "client"):
        return None
    if call.args and isinstance(call.args[0], ast.Constant):
        return call.args[0].value
    for kw in call.keywords:
        if kw.arg == "service_name" and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return None


def _unwrapped_sites():
    found, scanned = [], 0
    for src in _PACKAGE_SRCS:
        if not src.is_dir():
            continue
        for path in sorted(src.rglob("*.py")):
            rel = path.relative_to(_REPO_ROOT).as_posix()
            if rel in _REGISTERED_AFTER_CONSTRUCTION:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            scanned += 1
            wrapped = {
                id(arg)
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == WRAPPER
                for arg in node.args
            }
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and _service(node) in SERVICES:
                    if id(node) not in wrapped:
                        found.append(f"{rel}:{node.lineno}")
    return found, scanned


def test_every_sagemaker_client_construction_is_wrapped():
    found, scanned = _unwrapped_sites()
    assert scanned > 0, "no SDK source found to scan"
    assert not found, (
        "These SageMaker clients will not carry set_attribution()'s md/createdBy tag. "
        "Wrap them in register_created_by_user_agent(...):\n  " + "\n  ".join(found)
    )


def test_ratchet_detects_an_unwrapped_client(tmp_path, monkeypatch):
    """Guard against the ratchet silently scanning nothing or matching nothing."""
    pkg = tmp_path / "sagemaker-train" / "src"
    pkg.mkdir(parents=True)
    (pkg / "bad.py").write_text(
        "import boto3\n"
        "a = boto3.client('sagemaker')\n"
        "b = register_created_by_user_agent(boto3.client('sagemaker'))\n"
        "c = boto3.client(service_name='sagemaker-runtime')\n"
        "d = boto3.client('s3')\n"
    )
    monkeypatch.setattr(__import__(__name__, fromlist=["x"]), "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(__import__(__name__, fromlist=["x"]), "_PACKAGE_SRCS", [pkg])
    found, scanned = _unwrapped_sites()
    assert scanned == 1
    assert found == ["sagemaker-train/src/bad.py:2", "sagemaker-train/src/bad.py:4"]


# --------------------------------------------------------------------------- #
# Behaviour through real botocore requests
# --------------------------------------------------------------------------- #


class _Sent(Exception):
    pass


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN", _CREATED_BY_ENV_VAR):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTESTCOVERAGE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    yield
    os.environ.pop(_CREATED_BY_ENV_VAR, None)


def user_agent_sent_by(client):
    """Send one ListDomains request and return the User-Agent that would go on the wire."""
    seen = {}

    def capture(request, **kwargs):
        ua = request.headers.get("User-Agent")
        seen["ua"] = ua.decode() if isinstance(ua, bytes) else ua
        raise _Sent()

    client.meta.events.register_last("before-send", capture)
    with pytest.raises(_Sent):
        client.list_domains()
    return seen["ua"]


def test_interactive_app_client_created_before_attribution_carries_tag():
    from sagemaker.core.interactive_apps.base_interactive_app import BaseInteractiveApp

    class _App(BaseInteractiveApp):
        def get_app_url(self, *args, **kwargs):
            return ""

    app = _App(region="us-west-2")
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert user_agent_sent_by(app._sagemaker_client).count(EXPECTED) == 1


def test_code_injection_base_client_created_before_attribution_carries_tag():
    from sagemaker.core.utils.code_injection.base import Base

    base = Base(region="us-west-2")
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    ua = user_agent_sent_by(base.client)
    assert ua.count(EXPECTED) == 1
    assert "SageMakerSDK/3.0" in ua  # the site's own user_agent_extra is kept


def test_wrapped_client_without_attribution_sends_no_tag():
    from sagemaker.core.utils.code_injection.base import Base

    assert "md/createdBy" not in user_agent_sent_by(Base(region="us-west-2").client)
