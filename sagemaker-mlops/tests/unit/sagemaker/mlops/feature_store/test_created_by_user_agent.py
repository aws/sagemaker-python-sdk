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
"""get_session_from_role's Session sends set_attribution()'s tag on real requests.

End to end through the Session that feature-store helpers use. Session also
registers the hook on clients passed into it, so this checks the path rather than
any single wrap; test_created_by_user_agent_ratchet.py checks the wraps statically.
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
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTESTMLOPS")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
    yield
    os.environ.pop(_CREATED_BY_ENV_VAR, None)


def _capture(client, call):
    seen = {}

    def capture(request, **kwargs):
        ua = request.headers.get("User-Agent")
        seen["ua"] = ua.decode() if isinstance(ua, bytes) else ua
        raise _Sent()

    client.meta.events.register_last("before-send", capture)
    with pytest.raises(_Sent):
        call(client)
    return seen["ua"]


def test_session_from_role_clients_created_before_attribution_carry_tag():
    from sagemaker.mlops.feature_store.feature_utils import get_session_from_role

    session = get_session_from_role("us-west-2")
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    assert _capture(session.sagemaker_client, lambda c: c.list_domains()).count(EXPECTED) == 1
    assert (
        _capture(
            session.sagemaker_featurestore_runtime_client,
            lambda c: c.get_record(FeatureGroupName="fg", RecordIdentifierValueAsString="1"),
        ).count(EXPECTED)
        == 1
    )
