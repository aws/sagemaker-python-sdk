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
"""The training-session Hub/registry client must carry ``set_attribution`` too.

``ServiceClient._build_core_sagemaker_client`` builds its own ``sagemaker`` client
when an ``endpoint_url`` override is given; that client did not carry
``md/createdBy`` before. Requests are captured before they leave the process.
"""

from __future__ import absolute_import

import os

import boto3
import pytest

from sagemaker.core.helper.session_helper import Session
from sagemaker.core.telemetry.attribution import Attribution, _CREATED_BY_ENV_VAR, set_attribution
from sagemaker.train.training_session.service_client import ServiceClient

EXPECTED = "md/createdBy#awslabs-agent-plugins-sagemaker-ai"


class _Sent(Exception):
    pass


@pytest.fixture(autouse=True)
def _clean_attribution():
    os.environ.pop(_CREATED_BY_ENV_VAR, None)
    yield
    os.environ.pop(_CREATED_BY_ENV_VAR, None)


def _service_client():
    boto_session = boto3.Session(
        aws_access_key_id="AKIDTESTATTRIBUTION",
        aws_secret_access_key="test-secret",
        region_name="us-west-2",
    )
    svc = ServiceClient.__new__(ServiceClient)  # only the session is needed for this method
    svc._sagemaker_session = Session(boto_session=boto_session, sagemaker_config={})
    return svc


def _ua(client):
    seen = {}

    def grab(request, **_):
        value = request.headers["User-Agent"]
        seen["ua"] = value.decode() if isinstance(value, bytes) else value
        raise _Sent()

    client.meta.events.register_last("before-send", grab)
    try:
        client.list_hubs()
    except _Sent:
        pass
    finally:
        client.meta.events.unregister("before-send", grab)
    return seen["ua"]


@pytest.mark.parametrize("endpoint_url", [None, "https://sagemaker.example.invalid"])
def test_attribution_set_before_client(endpoint_url):
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    client = _service_client()._build_core_sagemaker_client(endpoint_url)
    value = _ua(client)
    assert value.count("md/createdBy#") == 1
    assert value.endswith(EXPECTED)


@pytest.mark.parametrize("endpoint_url", [None, "https://sagemaker.example.invalid"])
def test_attribution_set_after_client(endpoint_url):
    client = _service_client()._build_core_sagemaker_client(endpoint_url)
    assert "md/createdBy#" not in _ua(client)
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _ua(client).endswith(EXPECTED)


@pytest.mark.parametrize("endpoint_url", [None, "https://sagemaker.example.invalid"])
def test_no_attribution(endpoint_url):
    client = _service_client()._build_core_sagemaker_client(endpoint_url)
    value = _ua(client)
    assert "md/createdBy#" not in value
    assert "lib/AWS-SageMaker-Python-SDK#" in value
