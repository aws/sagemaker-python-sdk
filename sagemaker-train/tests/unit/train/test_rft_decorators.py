"""Tests for RFT handler argument forwarding and automatic reward reporting."""

import asyncio
import json
from functools import wraps
from unittest.mock import patch

import pytest

from sagemaker.train.rft import RolloutFeedbackClient, sagemaker_rft_handler
from sagemaker.train.rft.context import get_inference_params, get_rollout_context


@pytest.fixture(params=["sync", "async"])
def decorate(request):
    def decorator(handler):
        if request.param == "async":

            @wraps(handler)
            async def async_handler(*args, **kwargs):
                return handler(*args, **kwargs)

            return sagemaker_rft_handler(async_handler)
        return sagemaker_rft_handler(handler)

    return decorator


@pytest.fixture
def feedback(monkeypatch):
    reports = {}

    def record(self, path, body):
        reports[path] = json.loads(body)

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", record)
    return reports


@pytest.mark.parametrize("with_context", [False, True])
def test_handler_invocation(decorate, feedback, with_context):
    def handler(payload):
        return {"reward": payload["score"]}

    def handler_with_context(payload, context):
        return {**handler(payload), "context": context}

    decorated = decorate(handler_with_context if with_context else handler)
    payload = {"score": 0.75, "metadata": {"jobArn": "test-job", "rolloutId": "test-rollout"}}
    context = object()

    async def invoke():
        result = decorated(payload, context) if with_context else decorated(payload)
        return await result if asyncio.iscoroutine(result) else result

    result = asyncio.run(invoke())
    assert result["reward"] == 0.75
    if with_context:
        assert result["context"] is context
    assert feedback["/complete-rollout"]["Status"] == "ready"
    assert feedback["/update-reward"]["Rewards"] == [0.75]


@pytest.mark.parametrize("fail", [False, True])
def test_keyword_context_and_rollout_lifecycle(decorate, feedback, fail):
    context = object()
    metadata = {"jobArn": "test-job", "rolloutId": "test-rollout"}
    inference_params = {"temperature": 0.5}

    def handler(payload, context=None):
        assert get_rollout_context() == metadata
        assert get_inference_params() == inference_params
        if fail:
            raise ValueError("agent failed")
        return {"reward": payload["score"], "context": context}

    decorated = decorate(handler)
    payload = {"score": 0.75, "metadata": metadata, "inferenceParams": inference_params}

    async def invoke():
        try:
            result = decorated(payload, context=context)
            if asyncio.iscoroutine(result):
                result = await result
            return result
        finally:
            assert get_rollout_context() is None
            assert get_inference_params() is None

    if fail:
        with pytest.raises(ValueError, match="agent failed"):
            asyncio.run(invoke())
    else:
        result = asyncio.run(invoke())
        assert result["context"] is context
        assert result["reward"] == 0.75

    assert feedback["/complete-rollout"]["Status"] == ("failed" if fail else "ready")
    assert feedback["/update-reward"]["Rewards"] == [0.0 if fail else 0.75]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "result, status, rewards",
    [
        pytest.param({"reward": 0}, "ready", [0], id="integer"),
        pytest.param({"reward": 0.5}, "ready", [0.5], id="float"),
        pytest.param({"reward": [-1, 0.5]}, "ready", [-1, 0.5], id="per-turn"),
        pytest.param({"reward": (-1, 0.5)}, "ready", [-1, 0.5], id="tuple"),
        pytest.param({}, "failed", [0.0], id="missing"),
        pytest.param({"reward": None}, "failed", [0.0], id="none"),
        pytest.param({"reward": "0.5"}, "failed", [0.0], id="string"),
        pytest.param({"reward": {}}, "failed", [0.0], id="dict"),
        pytest.param({"reward": float("nan")}, "failed", [0.0], id="nan"),
        pytest.param({"reward": float("inf")}, "failed", [0.0], id="infinity"),
        pytest.param({"reward": float("-inf")}, "failed", [0.0], id="negative-infinity"),
        pytest.param({"reward": []}, "failed", [0.0], id="empty-list"),
        pytest.param({"reward": [0.5, "bad"]}, "failed", [0.0], id="string-in-list"),
        pytest.param({"reward": [float("nan")]}, "failed", [0.0], id="nan-in-list"),
        pytest.param({"reward": [[0.5]]}, "failed", [0.0], id="nested-list"),
        pytest.param(
            {"status": "error", "error": "agent failed", "reward": 0.5},
            "failed",
            [0.0],
            id="explicit-error",
        ),
        pytest.param({"status": "skipped"}, None, None, id="skipped"),
    ],
)
def test_reward_feedback(result, status, rewards, is_async):
    """Report only validated rewards as ready, preserving the handler's return value."""

    def handler(payload):
        return result

    async def async_handler(payload):
        return result

    wrapped = sagemaker_rft_handler(async_handler if is_async else handler)
    payload = {"metadata": {"jobArn": "test-job", "rolloutId": "test-rollout"}}
    with patch.object(RolloutFeedbackClient, "_bearer_post") as post:
        returned = asyncio.run(wrapped(payload)) if is_async else wrapped(payload)

    assert returned is result
    calls = [(call.args[0], json.loads(call.args[1])) for call in post.call_args_list]
    identity = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}
    expected = (
        [
            ("/complete-rollout", {**identity, "Status": status}),
            ("/update-reward", {**identity, "Rewards": rewards}),
        ]
        if status is not None
        else []
    )
    assert calls == expected


_METADATA = {"job_arn": "arn:aws:sagemaker:us-west-2:123456789012:job/j", "trajectory_id": "t"}


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://job-runtime.sagemaker.us-west-2.api.aws",
        "https://job-runtime.sagemaker.us-west-2.api.aws/",
        "https://job-runtime.gamma.sagemaker.us-east-1.api.aws",
        "https://job-runtime.sagemaker-fips.us-east-1.api.aws",
        "https://job-runtime.sagemaker-fips.us-gov-west-1.api.aws",
        "https://job-runtime.sagemaker.cn-northwest-1.api.amazonwebservices.com.cn",
        "https://job-runtime.sagemaker-fips.cn-northwest-1.api.amazonwebservices.com.cn",
        "https://job-runtime.sagemaker.eusc-de-east-1.api.amazonwebservices.eu",
        "https://job-runtime.sagemaker.us-iso-east-1.api.aws.ic.gov",
        "https://job-runtime.sagemaker.us-isob-east-1.api.aws.scloud",
        "https://job-runtime.sagemaker.eu-isoe-west-1.api.cloud-aws.adc-e.uk",
        "https://job-runtime.sagemaker.us-isof-south-1.api.aws.hci.ic.gov",
    ],
)
def test_feedback_client_accepts_runtime_endpoint(endpoint):
    client = RolloutFeedbackClient({**_METADATA, "endpoint": endpoint})
    assert client._endpoint == endpoint.rstrip("/")


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://job-runtime.sagemaker.us-west-2.api.aws",
        "https://attacker.example.com",
        "https://job-runtime.sagemaker.us-west-2.api.aws.attacker.example.com",
        "https://attacker.example.com/job-runtime.sagemaker.us-west-2.api.aws",
        "https://job-runtime.sagemaker.us-west-2.api.aws@attacker.example.com",
        "https://user:pw@job-runtime.sagemaker.us-west-2.api.aws",
        "file:///etc/passwd",
        "https://job-runtime.sagemaker.us-west-2.api.aws\n",
        "https://job-runtime.sagemaker.us-west-2.amazonaws.com.attacker.example.com",
        "https://job-runtime.sagemaker.x@host.api.aws",
        "https://job-runtime.sagemaker.us-west-2.api.aws.ic.gov.attacker.example.com",
        ["https://job-runtime.sagemaker.us-west-2.api.aws"],
        123,
    ],
)
def test_feedback_client_rejects_untrusted_endpoint(endpoint):
    with pytest.raises(ValueError, match="Invalid RFT Runtime Service endpoint"):
        RolloutFeedbackClient({**_METADATA, "endpoint": endpoint})


def test_feedback_client_env_endpoint_is_not_restricted(monkeypatch):
    monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", "http://localhost:8080")
    assert RolloutFeedbackClient(_METADATA)._endpoint == "http://localhost:8080"


@pytest.mark.parametrize(
    "region",
    [
        "x@host/",
        "us-west-2.attacker.example.com",
        "us-west-2@attacker.example.com/",
        "us-west-2/",
        "us-west-2\n",
        "US-WEST-2",
        "",
        "us-west",
        "localhost",
        123,
    ],
)
def test_feedback_client_rejects_malformed_region(region, monkeypatch):
    monkeypatch.delenv("RFT_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    if region == "":
        # An empty region falls back to the default, which is valid.
        assert RolloutFeedbackClient(_METADATA)._region == "us-west-2"
        return
    with pytest.raises(ValueError, match="Invalid AWS region"):
        RolloutFeedbackClient({**_METADATA, "region": region})


@pytest.mark.parametrize(
    "region, host",
    [
        ("us-west-2", "job-runtime.sagemaker.us-west-2.api.aws"),
        ("us-gov-west-1", "job-runtime.sagemaker.us-gov-west-1.api.aws"),
        ("eusc-de-east-1", "job-runtime.sagemaker.eusc-de-east-1.api.aws"),
    ],
)
def test_feedback_client_builds_endpoint_from_region(region, host, monkeypatch):
    monkeypatch.delenv("RFT_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.delenv("RFT_STAGE", raising=False)
    client = RolloutFeedbackClient({**_METADATA, "region": region})
    assert client._endpoint == f"https://{host}"


def test_feedback_client_builds_staged_endpoint(monkeypatch):
    monkeypatch.delenv("RFT_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("RFT_STAGE", "gamma")
    client = RolloutFeedbackClient({**_METADATA, "region": "us-east-1"})
    assert client._endpoint == "https://job-runtime.gamma.sagemaker.us-east-1.api.aws"


@pytest.mark.parametrize("stage", ["gamma@host/", "a.b", "Gamma", "x/y"])
def test_feedback_client_rejects_malformed_stage(stage, monkeypatch):
    monkeypatch.delenv("RFT_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("RFT_STAGE", stage)
    with pytest.raises(ValueError, match="Invalid RFT stage"):
        RolloutFeedbackClient({**_METADATA, "region": "us-east-1"})


@pytest.mark.parametrize(
    "bad", [{"endpoint": "https://attacker.example.com"}, {"region": "x@host/"}]
)
def test_rejected_metadata_leaves_no_rollout_context(decorate, feedback, monkeypatch, bad):
    monkeypatch.delenv("RFT_RUNTIME_ENDPOINT", raising=False)
    called = []

    def handler(payload):
        called.append(True)
        return {"reward": 1}

    decorated = decorate(handler)
    payload = {"metadata": {**_METADATA, **bad}, "inferenceParams": {"temperature": 0.5}}

    async def invoke():
        result = decorated(payload)
        return await result if asyncio.iscoroutine(result) else result

    with pytest.raises(ValueError):
        asyncio.run(invoke())
    assert not called
    assert get_rollout_context() is None
    assert get_inference_params() is None
