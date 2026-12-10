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
"""SageMaker clients built directly by sagemaker-core carry set_attribution()'s tag.

These tests send real botocore requests (throwaway keys, aborted before the network)
through representative sites and check the User-Agent the service would have
received. test_created_by_user_agent_ratchet.py covers every other site statically.
"""

from __future__ import absolute_import

import os

import boto3
import pytest

from sagemaker.core.telemetry.attribution import (
    Attribution,
    _CREATED_BY_ENV_VAR,
    set_attribution,
)

EXPECTED = "md/createdBy#awslabs-agent-plugins-sagemaker-ai"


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
    # Sites call boto3.client(), which caches a default session built from the fake
    # environment above; restore the original so later tests do not inherit it.
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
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
