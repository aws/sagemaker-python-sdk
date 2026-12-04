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
"""``set_attribution`` must reach the User-Agent of every SDK SageMaker request.

Before this change ``md/createdBy#...`` was written into ``user_agent_extra`` when a
client was created, so it was missing whenever:

* ``set_attribution()`` ran after the client existed (``SageMakerClient`` instances
  are cached, so one early client fixed the User-Agent for the whole process), or
* the request went through ``sagemaker.core.helper.session_helper.Session``, whose
  User-Agent builder never added it.

These tests send real botocore requests (static throwaway credentials, no network:
a capture handler registered after the SDK's handler records the final headers and
aborts the send) and assert on the User-Agent the service would have received.
"""

from __future__ import absolute_import

import os
import threading

import boto3
import pytest
from botocore.awsrequest import AWSPreparedRequest

from sagemaker.core.telemetry.attribution import (
    Attribution,
    _CREATED_BY_ENV_VAR,
    set_attribution,
)
from sagemaker.core.utils import user_agent as ua
from sagemaker.core.utils.utils import SageMakerClient

REGION = "us-west-2"
EXPECTED = "md/createdBy#awslabs-agent-plugins-sagemaker-ai"
_METRIC_QUERY = [
    {
        "MetricName": "loss",
        "ResourceArn": "arn:aws:sagemaker:us-west-2:111122223333:training-job/example",
        "MetricStat": "Avg",
        "Period": "OneMinute",
        "XAxisType": "Timestamp",
    }
]


class _Sent(Exception):
    """Raised by the capture handler so no request leaves the process."""


@pytest.fixture(autouse=True)
def _clean_attribution():
    """Each test starts and ends with no attribution and no cached clients."""
    os.environ.pop(_CREATED_BY_ENV_VAR, None)
    SageMakerClient.reset()
    yield
    os.environ.pop(_CREATED_BY_ENV_VAR, None)
    SageMakerClient.reset()


def _boto_session(key="AKIDTESTATTRIBUTION"):
    return boto3.Session(
        aws_access_key_id=key, aws_secret_access_key="test-secret", region_name=REGION
    )


def _capture(client, operation="list_domains", **kwargs):
    """Send one request through ``client`` and return the headers it would have sent."""
    seen = {}

    def grab(request, **_):
        seen["headers"] = dict(request.headers)
        raise _Sent()

    # register_last: runs after every other before-send handler, including the SDK's.
    client.meta.events.register_last("before-send", grab)
    try:
        getattr(client, operation)(**kwargs)
    except _Sent:
        pass
    finally:
        client.meta.events.unregister("before-send", grab)
    headers = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in seen["headers"].items()}
    return headers


def _ua(client, operation="list_domains", **kwargs):
    return _capture(client, operation, **kwargs)["User-Agent"]


def _session(boto_session=None, **clients):
    from sagemaker.core.helper.session_helper import Session

    return Session(boto_session=boto_session or _boto_session(), sagemaker_config={}, **clients)


# --------------------------------------------------------------------------------------
# Component formatting
# --------------------------------------------------------------------------------------


class TestCreatedByComponent:
    def test_none_without_attribution(self):
        assert ua.get_created_by_user_agent_component() is None

    def test_empty_value_is_treated_as_unset(self):
        os.environ[_CREATED_BY_ENV_VAR] = ""
        assert ua.get_created_by_user_agent_component() is None

    def test_formats_agent_plugin_attribution(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert ua.get_created_by_user_agent_component() == EXPECTED

    def test_sanitizes_disallowed_characters(self):
        os.environ[_CREATED_BY_ENV_VAR] = "my agent/v1.0 (test)"
        assert ua.get_created_by_user_agent_component() == "md/createdBy#my-agent-v1.0--test-"

    def test_reads_environment_each_call(self):
        assert ua.get_created_by_user_agent_component() is None
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert ua.get_created_by_user_agent_component() == EXPECTED

    def test_static_suffix_still_includes_component(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert ua.get_user_agent_extra_suffix().endswith(" " + EXPECTED)

    def test_static_suffix_without_attribution(self):
        assert "createdBy" not in ua.get_user_agent_extra_suffix()


# --------------------------------------------------------------------------------------
# The before-send handler in isolation
# --------------------------------------------------------------------------------------


def _request(user_agent):
    headers = {} if user_agent is None else {"User-Agent": user_agent}
    return AWSPreparedRequest(
        method="POST", url="https://example.invalid", headers=headers, body=b"", stream_output=False
    )


class TestHandler:
    def test_appends_component(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        req = _request("Boto3/1.0 Botocore/1.0")
        assert ua._add_created_by_to_user_agent(req) is None
        assert req.headers["User-Agent"] == "Boto3/1.0 Botocore/1.0 " + EXPECTED

    def test_no_change_without_attribution(self):
        req = _request("Boto3/1.0 Botocore/1.0")
        ua._add_created_by_to_user_agent(req)
        assert req.headers["User-Agent"] == "Boto3/1.0 Botocore/1.0"

    def test_does_not_duplicate_existing_component(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        req = _request("Boto3/1.0 lib/AWS-SageMakerCore#2.0 " + EXPECTED)
        ua._add_created_by_to_user_agent(req)
        assert req.headers["User-Agent"].count("md/createdBy#") == 1

    def test_idempotent_when_invoked_repeatedly(self):
        """Running the handler again on the same request adds no second tag."""
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        req = _request("Boto3/1.0")
        for _ in range(5):
            ua._add_created_by_to_user_agent(req)
        assert req.headers["User-Agent"] == "Boto3/1.0 " + EXPECTED

    def test_handles_bytes_header(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        req = _request(b"Boto3/1.0")
        ua._add_created_by_to_user_agent(req)
        assert req.headers["User-Agent"] == "Boto3/1.0 " + EXPECTED

    def test_missing_header_gets_component(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        req = _request(None)
        ua._add_created_by_to_user_agent(req)
        assert req.headers["User-Agent"] == EXPECTED

    def test_never_raises_on_unexpected_request(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert ua._add_created_by_to_user_agent(object()) is None
        assert ua._add_created_by_to_user_agent(None) is None


class TestRegister:
    def test_returns_same_client(self):
        client = _boto_session().client("sagemaker")
        assert ua.register_created_by_user_agent(client) is client

    def test_register_twice_adds_component_once(self):
        client = _boto_session().client("sagemaker")
        ua.register_created_by_user_agent(client)
        ua.register_created_by_user_agent(client)
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert _ua(client).count("md/createdBy#") == 1

    @pytest.mark.parametrize("obj", [None, object(), type("NoEvents", (), {"meta": object()})()])
    def test_objects_without_event_system_are_returned_unchanged(self, obj):
        assert ua.register_created_by_user_agent(obj) is obj

    def test_unregistered_client_is_unaffected(self):
        """Only clients the SDK registers are tagged; a user's own client is left alone."""
        client = _boto_session().client("sagemaker")
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert "md/createdBy#" not in _ua(client)

    def test_attribution_set_after_client_creation(self):
        client = ua.register_created_by_user_agent(_boto_session().client("sagemaker"))
        assert "md/createdBy#" not in _ua(client)
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert _ua(client).endswith(EXPECTED)

    def test_user_agent_is_not_signed(self):
        """Changing User-Agent after signing is only safe because SigV4 excludes it."""
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        client = ua.register_created_by_user_agent(_boto_session().client("sagemaker"))
        headers = _capture(client)
        signed = headers["Authorization"].split("SignedHeaders=")[1].split(",")[0]
        assert "user-agent" not in signed.split(";")
        assert headers["User-Agent"].endswith(EXPECTED)


# --------------------------------------------------------------------------------------
# SageMakerClient (sagemaker-core resources path, cached per process)
# --------------------------------------------------------------------------------------


class TestSageMakerClient:
    def _all(self, smc):
        return {
            "sagemaker": _ua(smc.sagemaker_client),
            "metrics": _ua(
                smc.sagemaker_metrics_client, "batch_get_metrics", MetricQueries=_METRIC_QUERY
            ),
            "featurestore": _ua(
                smc.sagemaker_featurestore_runtime_client,
                "get_record",
                FeatureGroupName="fg",
                RecordIdentifierValueAsString="1",
            ),
            "runtime": _ua(
                smc.sagemaker_runtime_client, "invoke_endpoint", EndpointName="ep", Body=b"{}"
            ),
        }

    def test_created_before_set_attribution(self):
        """The original bug: a cached client built before set_attribution."""
        smc = SageMakerClient(session=_boto_session(), region_name=REGION)
        assert "md/createdBy#" not in _ua(smc.sagemaker_client)
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        same = SageMakerClient(session=smc.session, region_name=REGION)
        assert same is smc  # still the cached instance
        for name, value in self._all(same).items():
            assert value.count("md/createdBy#") == 1, name
            assert value.endswith(EXPECTED), name

    def test_created_after_set_attribution_has_single_component(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        smc = SageMakerClient(session=_boto_session(), region_name=REGION)
        for name, value in self._all(smc).items():
            assert value.count("md/createdBy#") == 1, name

    def test_keeps_sagemaker_core_lib_tag(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        value = _ua(SageMakerClient(session=_boto_session(), region_name=REGION).sagemaker_client)
        assert "lib/AWS-SageMakerCore#" in value

    def test_no_component_without_attribution(self):
        smc = SageMakerClient(session=_boto_session(), region_name=REGION)
        for name, value in self._all(smc).items():
            assert "md/createdBy#" not in value, name


# --------------------------------------------------------------------------------------
# Session (sagemaker_session path: trainers, ModelBuilder, processors, pipelines)
# --------------------------------------------------------------------------------------


class TestSession:
    def test_session_carries_component(self):
        """Previously never true: Session's builder had no createdBy at all."""
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        sess = _session()
        value = _ua(sess.sagemaker_client)
        assert value.endswith(EXPECTED)
        assert "lib/AWS-SageMaker-Python-SDK#" in value

    def test_session_created_before_set_attribution(self):
        sess = _session()
        assert "md/createdBy#" not in _ua(sess.sagemaker_client)
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert _ua(sess.sagemaker_client).count("md/createdBy#") == 1

    def test_runtime_metrics_and_featurestore_clients(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        sess = _session()
        assert _ua(
            sess.sagemaker_runtime_client, "invoke_endpoint", EndpointName="ep", Body=b"{}"
        ).endswith(EXPECTED)
        assert _ua(
            sess.sagemaker_metrics_client, "batch_get_metrics", MetricQueries=_METRIC_QUERY
        ).endswith(EXPECTED)
        assert _ua(
            sess.sagemaker_featurestore_runtime_client,
            "get_record",
            FeatureGroupName="fg",
            RecordIdentifierValueAsString="1",
        ).endswith(EXPECTED)

    def test_caller_supplied_client_is_covered(self):
        """JumpStart builds its Session with a ready-made sagemaker_client."""
        own = _boto_session().client("sagemaker")
        sess = _session(sagemaker_client=own)
        assert sess.sagemaker_client is own
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        assert _ua(own).endswith(EXPECTED)

    def test_no_component_without_attribution(self):
        assert "md/createdBy#" not in _ua(_session().sagemaker_client)

    def test_coexists_with_app_id(self, monkeypatch):
        monkeypatch.setenv("AWS_SDK_UA_APP_ID", "AWSSkill-SageMaker")
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        value = _ua(_session(boto_session=_boto_session()).sagemaker_client)
        assert "app/AWSSkill-SageMaker" in value
        assert value.endswith(EXPECTED)

    def test_two_sessions_share_no_state(self):
        set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
        a, b = _session(_boto_session("AKIDA")), _session(_boto_session("AKIDB"))
        assert _ua(a.sagemaker_client).count("md/createdBy#") == 1
        assert _ua(b.sagemaker_client).count("md/createdBy#") == 1


# --------------------------------------------------------------------------------------
# Concurrency
# --------------------------------------------------------------------------------------


def test_concurrent_requests_each_get_one_component():
    set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)
    client = SageMakerClient(session=_boto_session(), region_name=REGION).sagemaker_client
    results, errors, lock = [], [], threading.Lock()

    def grab(request, **_):
        value = request.headers["User-Agent"]
        with lock:
            results.append(value.decode() if isinstance(value, bytes) else value)
        raise _Sent()

    client.meta.events.register_last("before-send", grab)

    def worker():
        try:
            client.list_domains()
        except _Sent:
            pass
        except Exception as e:  # pragma: no cover - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    client.meta.events.unregister("before-send", grab)
    assert not errors
    assert len(results) == 16
    assert all(r.count("md/createdBy#") == 1 for r in results)
