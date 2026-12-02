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
"""SageMaker clients built directly by sagemaker-train carry set_attribution()'s tag.

Each test builds the client through the SDK's own helper BEFORE attribution is set,
then sends a real botocore request (throwaway credentials, aborted before the
network) and checks the User-Agent the service would have received.
"""

from __future__ import absolute_import

import os
from unittest.mock import MagicMock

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
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTESTTRAINSITES")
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


def _user_agent_sent_by(client):
    seen = {}

    def capture(request, **kwargs):
        ua = request.headers.get("User-Agent")
        seen["ua"] = ua.decode() if isinstance(ua, bytes) else ua
        raise _Sent()

    client.meta.events.register_last("before-send", capture)
    with pytest.raises(_Sent):
        client.list_domains()
    return seen["ua"]


def test_air_hub_client(monkeypatch):
    from sagemaker.ai_registry.air_hub import AIRHub

    monkeypatch.setattr(AIRHub, "_sagemaker_client", None)
    client = AIRHub._get_sagemaker_client()
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _user_agent_sent_by(client).count(EXPECTED) == 1


def test_auto_labeling_register_client():
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import register

    client = register._sm_client("us-west-2")
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _user_agent_sent_by(client).count(EXPECTED) == 1


def test_finetune_prod_client():
    from sagemaker.train.common_utils.finetune_utils import _get_prod_sm_client

    sm_session = MagicMock()
    sm_session.boto_session.region_name = "us-west-2"
    client = _get_prod_sm_client(sm_session)
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _user_agent_sent_by(client).count(EXPECTED) == 1


def test_register_client_without_attribution_sends_no_tag():
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import register

    assert "md/createdBy" not in _user_agent_sent_by(register._sm_client("us-west-2"))
