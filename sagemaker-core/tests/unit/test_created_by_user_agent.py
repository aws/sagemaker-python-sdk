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
"""SDK-built SageMaker clients send the PySDK marker and the current attribution.

These tests send real botocore requests with throwaway credentials. A handler
registered last records the final headers and aborts the send, so nothing leaves
the process.
"""

from __future__ import absolute_import

import os

import boto3
import pytest
from botocore.awsrequest import AWSPreparedRequest

from sagemaker.core import user_agent as ua
from sagemaker.core.telemetry.attribution import (
    Attribution,
    _CREATED_BY_ENV_VAR,
    set_attribution,
)
from sagemaker.core.utils.utils import SageMakerClient

REGION = "us-west-2"
SDK_MARKER = "lib/AWS-SageMaker-Python-SDK#"
CREATED_BY = "md/createdBy#awslabs-agent-plugins-sagemaker-ai"


class _Sent(Exception):
    """Raised by the capture handler so no request is sent."""


@pytest.fixture(autouse=True)
def _no_attribution():
    saved = os.environ.pop(_CREATED_BY_ENV_VAR, None)
    yield
    os.environ.pop(_CREATED_BY_ENV_VAR, None)
    if saved is not None:
        os.environ[_CREATED_BY_ENV_VAR] = saved


def _boto_session(region=REGION):
    return boto3.Session(
        aws_access_key_id="AKIDTESTUSERAGENT",
        aws_secret_access_key="test-secret",
        region_name=region,
    )


def _user_agent(client, operation="list_domains", **kwargs):
    """Send one request through ``client`` and return the User-Agent it would carry."""
    seen = {}

    def capture(request, **_):
        value = request.headers.get("User-Agent")
        seen["ua"] = value.decode() if isinstance(value, bytes) else value
        raise _Sent()

    client.meta.events.register_last("before-send", capture)
    try:
        with pytest.raises(_Sent):
            getattr(client, operation)(**kwargs)
    finally:
        client.meta.events.unregister("before-send", capture)
    return seen["ua"]


def _request(user_agent):
    headers = {} if user_agent is None else {"User-Agent": user_agent}
    return AWSPreparedRequest(
        method="POST", url="https://example.invalid", headers=headers, body=b"", stream_output=False
    )


class TestSuffix:
    def test_suffix_uses_the_sdk_marker(self):
        assert ua.get_user_agent_extra_suffix().startswith(SDK_MARKER)

    def test_core_utils_module_is_the_same_implementation(self):
        from sagemaker.core.utils import user_agent as core_ua

        assert core_ua.get_user_agent_extra_suffix is ua.get_user_agent_extra_suffix
        assert core_ua.register_created_by_user_agent is ua.register_created_by_user_agent

    def test_suffix_has_no_created_by_without_attribution(self):
        assert "md/createdBy#" not in ua.get_user_agent_extra_suffix()

    def test_suffix_has_created_by_with_attribution(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert ua.get_user_agent_extra_suffix().endswith(" " + CREATED_BY)

    def test_component_reads_the_environment_on_each_call(self):
        assert ua.get_created_by_user_agent_component() is None
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert ua.get_created_by_user_agent_component() == CREATED_BY

    def test_component_is_sanitized(self):
        os.environ[_CREATED_BY_ENV_VAR] = "my agent/v1.0 (test)"
        assert ua.get_created_by_user_agent_component() == "md/createdBy#my-agent-v1.0--test-"


class TestHandler:
    def test_appends_the_component(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        req = _request("Boto3/1.0 Botocore/1.0")
        assert ua._add_created_by_to_user_agent(req) is None
        assert req.headers["User-Agent"] == "Boto3/1.0 Botocore/1.0 " + CREATED_BY

    def test_leaves_the_header_alone_without_attribution(self):
        req = _request("Boto3/1.0")
        ua._add_created_by_to_user_agent(req)
        assert req.headers["User-Agent"] == "Boto3/1.0"

    def test_adds_the_component_once_across_retries(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        req = _request("Boto3/1.0")
        for _ in range(3):
            ua._add_created_by_to_user_agent(req)
        assert req.headers["User-Agent"] == "Boto3/1.0 " + CREATED_BY

    def test_handles_bytes_and_missing_headers(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        as_bytes = _request(b"Boto3/1.0")
        ua._add_created_by_to_user_agent(as_bytes)
        assert as_bytes.headers["User-Agent"] == "Boto3/1.0 " + CREATED_BY
        missing = _request(None)
        ua._add_created_by_to_user_agent(missing)
        assert missing.headers["User-Agent"] == CREATED_BY

    def test_never_raises(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert ua._add_created_by_to_user_agent(object()) is None

    @pytest.mark.parametrize("obj", [None, object()])
    def test_register_ignores_objects_without_botocore_events(self, obj):
        assert ua.register_created_by_user_agent(obj) is obj


class TestSageMakerClient:
    def test_sends_the_sdk_marker(self):
        client = SageMakerClient(session=_boto_session()).sagemaker_client
        assert SDK_MARKER in _user_agent(client)

    def test_cached_client_built_before_attribution_picks_it_up(self):
        smc = SageMakerClient(session=_boto_session())
        assert "md/createdBy#" not in _user_agent(smc.sagemaker_client)

        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        again = SageMakerClient(session=smc.session)

        assert again is smc
        assert _user_agent(again.sagemaker_client).count("md/createdBy#") == 1
        assert (
            _user_agent(again.get_other_client("logs"), "describe_log_groups").count(
                "md/createdBy#"
            )
            == 1
        )

    def test_client_built_after_attribution_has_the_component_once(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        smc = SageMakerClient(session=_boto_session())
        assert _user_agent(smc.sagemaker_client).count(CREATED_BY) == 1
        assert (
            _user_agent(
                smc.sagemaker_runtime_client, "invoke_endpoint", EndpointName="e", Body=b"{}"
            ).count(CREATED_BY)
            == 1
        )

    def test_endpoint_url_applies_to_the_sagemaker_client_only(self):
        url = "https://sagemaker.example.invalid"
        smc = SageMakerClient(session=_boto_session(), endpoint_url=url)
        assert smc.sagemaker_client.meta.endpoint_url == url
        assert smc.sagemaker_runtime_client.meta.endpoint_url != url

    def test_endpoint_url_is_part_of_the_cache_key(self):
        session = _boto_session()
        plain = SageMakerClient(session=session)
        custom = SageMakerClient(session=session, endpoint_url="https://sagemaker.example.invalid")
        assert plain is not custom
        assert SageMakerClient(session=session, endpoint_url=custom.endpoint_url) is custom

    def test_caller_config_user_agent_extra_is_kept(self):
        from botocore.config import Config

        config = Config(user_agent_extra="caller/1.0")
        client = SageMakerClient(session=_boto_session(), config=config).sagemaker_client
        value = _user_agent(client)
        assert "caller/1.0" in value and SDK_MARKER in value


class TestSession:
    def test_session_client_sends_the_sdk_marker_and_current_attribution(self):
        from sagemaker.core.helper.session_helper import Session

        session = Session(boto_session=_boto_session(), sagemaker_config={})
        assert SDK_MARKER in _user_agent(session.sagemaker_client)

        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert _user_agent(session.sagemaker_client).count(CREATED_BY) == 1

    def test_session_reuses_the_cached_sagemaker_client(self):
        from sagemaker.core.helper.session_helper import Session

        boto_session = _boto_session()
        session = Session(boto_session=boto_session, sagemaker_config={})
        cached = SageMakerClient(session=boto_session, region_name=REGION).sagemaker_client
        assert session.sagemaker_client is cached

    def test_caller_supplied_client_is_kept_as_is(self):
        from sagemaker.core.helper.session_helper import Session

        own = _boto_session().client("sagemaker")
        session = Session(boto_session=_boto_session(), sagemaker_client=own, sagemaker_config={})
        assert session.sagemaker_client is own
