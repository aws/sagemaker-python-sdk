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
"""Tests for sagemaker.core.utils.client_factory."""

from __future__ import absolute_import

import os
from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.config import Config

from sagemaker.core.telemetry.attribution import (
    Attribution,
    _CREATED_BY_ENV_VAR,
    set_attribution,
)
from sagemaker.core.utils import client_factory
from sagemaker.core.utils.client_factory import (
    create_sagemaker_client,
    customize_sagemaker_client,
)

EXPECTED = "md/createdBy#awslabs-agent-plugins-sagemaker-ai"


class _Sent(Exception):
    pass


@pytest.fixture(autouse=True)
def _no_attribution(monkeypatch):
    monkeypatch.delenv(_CREATED_BY_ENV_VAR, raising=False)
    yield
    os.environ.pop(_CREATED_BY_ENV_VAR, None)


def _boto_session():
    return boto3.Session(
        aws_access_key_id="AKIDTESTFACTORY",
        aws_secret_access_key="test-secret",
        region_name="us-west-2",
    )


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


def test_create_passes_everything_through_to_the_source():
    source = MagicMock()
    config = Config(read_timeout=80)

    client = create_sagemaker_client(
        source, "sagemaker-runtime", "us-east-1", config=config, endpoint_url="https://x"
    )

    source.client.assert_called_once_with(
        "sagemaker-runtime", "us-east-1", config=config, endpoint_url="https://x"
    )
    assert client is source.client.return_value


def test_create_defaults_to_the_sagemaker_service():
    source = MagicMock()
    create_sagemaker_client(source)
    source.client.assert_called_once_with("sagemaker")


def test_create_applies_the_customizations():
    source = MagicMock()
    with patch.object(
        client_factory, "customize_sagemaker_client", side_effect=lambda c: c
    ) as customize:
        client = create_sagemaker_client(source, "sagemaker")
    customize.assert_called_once_with(source.client.return_value)
    assert client is source.client.return_value


def test_create_uses_the_given_source_not_the_global_boto3():
    """Callers pass their own boto3 reference, so tests that replace it still work."""
    source = MagicMock()
    with patch("boto3.client") as global_client:
        create_sagemaker_client(source, "sagemaker")
    global_client.assert_not_called()
    source.client.assert_called_once()


def test_client_created_before_attribution_carries_the_tag():
    client = create_sagemaker_client(_boto_session(), "sagemaker")
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _user_agent_sent_by(client).count(EXPECTED) == 1


def test_client_without_attribution_sends_no_tag():
    client = create_sagemaker_client(_boto_session(), "sagemaker")
    assert "md/createdBy" not in _user_agent_sent_by(client)


def test_customize_reaches_a_client_built_elsewhere():
    client = _boto_session().client("sagemaker")
    assert customize_sagemaker_client(client) is client
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _user_agent_sent_by(client).count(EXPECTED) == 1


def test_customize_is_idempotent():
    client = create_sagemaker_client(_boto_session(), "sagemaker")
    customize_sagemaker_client(client)
    customize_sagemaker_client(client)
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _user_agent_sent_by(client).count(EXPECTED) == 1


def test_customize_leaves_non_botocore_objects_alone():
    plain = object()
    assert customize_sagemaker_client(plain) is plain
