"""Tests for sagemaker_rft_handler argument forwarding, reporting and error logging."""

from __future__ import absolute_import

import asyncio
import json
import logging
import re
import threading
import uuid
from functools import wraps

import pytest

from sagemaker.train.rft import RolloutFeedbackClient, sagemaker_rft_handler
from sagemaker.train.rft import decorators as decorators_module
from sagemaker.train.rft import feedback as feedback_module
from sagemaker.train.rft.context import get_inference_params, get_rollout_context

SECRET = "secret-handler-error-5d1e9b"
METADATA = {"jobArn": "test-job", "rolloutId": "test-rollout"}
IDENTITY = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}


@pytest.fixture(params=["sync", "async"])
def decorate(request):
    """Wrap a sync handler as is or as an async one; keyword options go to the decorator."""

    def decorator(handler, **options):
        rft_handler = sagemaker_rft_handler(**options) if options else sagemaker_rft_handler
        if request.param == "async":

            @wraps(handler)
            async def async_handler(*args, **kwargs):
                return handler(*args, **kwargs)

            return rft_handler(async_handler)
        return rft_handler(handler)

    return decorator


def _decode_without_client_token(body):
    """Decode a request body and remove its ClientToken after checking it is a UUID4."""
    decoded = json.loads(body)
    assert uuid.UUID(decoded.pop("ClientToken")).version == 4
    return decoded


@pytest.fixture
def feedback(monkeypatch):
    """Record every POST as (path, decoded body) instead of calling the service."""
    reports = []

    def record(self, path, body):
        reports.append((path, _decode_without_client_token(body)))

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", record)
    return reports


def _run(decorated, payload):
    result = decorated(payload)
    if asyncio.iscoroutine(result):
        result = asyncio.run(result)
    return result


def _assert_secret_not_logged(caplog):
    for record in caplog.records:
        assert SECRET not in record.getMessage()
        assert SECRET not in repr(record.args)
        assert SECRET not in (record.exc_text or "")


@pytest.mark.parametrize(
    "result, expected",
    [
        pytest.param(
            {"reward": 0.5},
            [
                ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
                ("/update-reward", {**IDENTITY, "Rewards": [0.5]}),
            ],
            id="float",
        ),
        pytest.param(
            {"reward": [0.1, 0.9]},
            [
                ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
                ("/update-reward", {**IDENTITY, "Rewards": [0.1, 0.9]}),
            ],
            id="per-turn",
        ),
        pytest.param(
            {"reward": 0.5, "stop_reason": "simulated_user_done", "diagnostics": {"turns": 3}},
            [
                (
                    "/complete-rollout",
                    {**IDENTITY, "Status": "ready", "StopReason": "simulated_user_done"},
                ),
                (
                    "/update-reward",
                    {**IDENTITY, "Rewards": [0.5], "Diagnostics": {"turns": "3"}},
                ),
            ],
            id="stop-reason-and-diagnostics",
        ),
        pytest.param(
            {"reward": 0.5, "stop_reason": 7, "diagnostics": "not-a-dict"},
            [
                ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
                ("/update-reward", {**IDENTITY, "Rewards": [0.5]}),
            ],
            id="invalid-optional-fields-dropped",
        ),
        pytest.param(
            {"status": "error", "error": "too slow", "stop_reason": "timeout"},
            [
                (
                    "/complete-rollout",
                    {
                        **IDENTITY,
                        "Status": "failed",
                        "StopReason": "timeout",
                        "ErrorMessage": "too slow",
                    },
                ),
            ],
            id="error-result-stop-reason",
        ),
        pytest.param(
            {"status": "error", "error": "boom"},
            [
                (
                    "/complete-rollout",
                    {**IDENTITY, "Status": "failed", "StopReason": "error", "ErrorMessage": "boom"},
                ),
            ],
            id="error-result-default-stop-reason",
        ),
        pytest.param(
            {"status": "error", "error": "boom", "stop_reason": "bogus"},
            [
                (
                    "/complete-rollout",
                    {**IDENTITY, "Status": "failed", "StopReason": "error", "ErrorMessage": "boom"},
                ),
            ],
            id="error-result-invalid-stop-reason",
        ),
        pytest.param({"status": "skipped"}, [], id="skipped"),
        pytest.param("done", [], id="non-dict"),
    ],
)
def test_result_reporting(decorate, feedback, result, expected):
    assert _run(decorate(lambda payload: result), {"metadata": METADATA}) == result
    assert feedback == expected


def test_context_is_set_during_and_cleared_after_the_handler(decorate, feedback):
    inference_params = {"temperature": 0.5}

    def handler(payload):
        assert get_rollout_context() == METADATA
        assert get_inference_params() == inference_params
        return {"reward": 1}

    _run(decorate(handler), {"metadata": METADATA, "inferenceParams": inference_params})
    assert get_rollout_context() is None
    assert get_inference_params() is None


def test_handler_error_logs_only_type_and_length(decorate, feedback, caplog):
    caplog.set_level(logging.DEBUG)

    def handler(payload):
        raise ValueError(SECRET)

    with pytest.raises(ValueError, match=SECRET):
        _run(decorate(handler), {"metadata": METADATA})
    assert (
        f"RFT rollout failed: error_type=ValueError error_length={len(SECRET)}" in caplog.messages
    )
    # The error text still reaches the service.
    assert feedback == [
        (
            "/complete-rollout",
            {**IDENTITY, "Status": "failed", "StopReason": "error", "ErrorMessage": SECRET},
        ),
    ]
    _assert_secret_not_logged(caplog)


def test_already_processed_error_logs_only_type_and_length(decorate, feedback, caplog):
    caplog.set_level(logging.DEBUG)
    message = f"Trajectory is not in valid status: {SECRET}"

    def handler(payload):
        raise RuntimeError(message)

    result = _run(decorate(handler), {"metadata": METADATA})
    assert result == {"status": "skipped", "error": message}
    assert (
        "Trajectory already processed, skipping: "
        f"error_type=RuntimeError error_length={len(message)}" in caplog.messages
    )
    assert feedback == []
    _assert_secret_not_logged(caplog)


@pytest.mark.parametrize("error", [SECRET, {"detail": SECRET}])
def test_error_status_logs_only_type_and_length(decorate, feedback, caplog, error):
    caplog.set_level(logging.DEBUG)

    _run(decorate(lambda payload: {"status": "error", "error": error}), {"metadata": METADATA})
    expected_length = len(error) if isinstance(error, str) else len(str(error))
    assert (
        f"Agent returned error status: error_type={type(error).__name__} "
        f"error_length={expected_length}" in caplog.messages
    )
    assert feedback[0][1]["Status"] == "failed"
    _assert_secret_not_logged(caplog)


def test_error_status_with_unprintable_error_logs_unknown_length(decorate, feedback, caplog):
    class Unprintable:
        def __str__(self):
            raise RuntimeError(SECRET)

    _run(
        decorate(lambda payload: {"status": "error", "error": Unprintable()}),
        {"metadata": METADATA},
    )
    assert "Agent returned error status: error_type=Unprintable error_length=-1" in (
        caplog.messages
    )
    assert feedback[0][1]["Status"] == "failed"
    _assert_secret_not_logged(caplog)


_ORIGIN = r"test_rft_decorators\.py:\d+"


def test_report_error_failure_is_logged_and_handler_error_reraised(decorate, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)

    def boom(self, *args, **kwargs):
        raise RuntimeError(f"report failed {SECRET}")

    monkeypatch.setattr(RolloutFeedbackClient, "report_error", boom)

    def handler(payload):
        raise ValueError("agent failed")

    with pytest.raises(ValueError, match="agent failed"):
        _run(decorate(handler), {"metadata": METADATA})
    failures = [r for r in caplog.records if r.getMessage().startswith("Failed to report")]
    assert len(failures) == 1
    assert re.fullmatch(
        "Failed to report rollout error: error_type=RuntimeError at " + _ORIGIN,
        failures[0].getMessage(),
    )
    # Only the type and location are logged: no message and no traceback.
    assert failures[0].exc_info is None
    _assert_secret_not_logged(caplog)


def test_result_reporting_failure_is_non_fatal(decorate, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)

    def boom(self, *args, **kwargs):
        raise RuntimeError(f"report failed {SECRET}")

    monkeypatch.setattr(RolloutFeedbackClient, "report_complete", boom)

    assert _run(decorate(lambda payload: {"reward": 0.5}), {"metadata": METADATA}) == {
        "reward": 0.5
    }
    failures = [r for r in caplog.records if r.getMessage().startswith("Failed to report")]
    assert len(failures) == 1
    assert re.fullmatch(
        "Failed to report rollout result \\(non-fatal\\): error_type=RuntimeError at " + _ORIGIN,
        failures[0].getMessage(),
    )
    assert failures[0].exc_info is None
    _assert_secret_not_logged(caplog)


def test_text_length():
    assert decorators_module._text_length("abc") == 3
    assert decorators_module._text_length(12) == 2


def test_bare_and_called_forms_are_equivalent(feedback):
    def handler(payload):
        return {"reward": 0.5}

    _run(sagemaker_rft_handler(handler), {"metadata": METADATA})
    _run(sagemaker_rft_handler()(handler), {"metadata": METADATA})
    assert feedback[:2] == feedback[2:]
    assert sagemaker_rft_handler()(handler).__wrapped__ is handler


@pytest.mark.parametrize("value", ["false", 0, None])
def test_non_bool_send_error_message_is_rejected(value):
    with pytest.raises(TypeError, match="send_error_message must be a bool"):
        sagemaker_rft_handler(send_error_message=value)


def test_non_callable_handler_is_rejected():
    with pytest.raises(TypeError, match="expects a callable, got bool"):
        sagemaker_rft_handler(False)


def test_handler_error_without_error_message(decorate, feedback, caplog):
    caplog.set_level(logging.DEBUG)

    def handler(payload):
        raise ValueError(SECRET)

    with pytest.raises(ValueError, match=SECRET):
        _run(decorate(handler, send_error_message=False), {"metadata": METADATA})
    assert feedback == [
        ("/complete-rollout", {**IDENTITY, "Status": "failed", "StopReason": "error"}),
    ]
    _assert_secret_not_logged(caplog)


def test_error_status_without_error_message(decorate, feedback):
    result = {"status": "error", "error": SECRET}
    _run(decorate(lambda payload: result, send_error_message=False), {"metadata": METADATA})
    assert feedback[0] == (
        "/complete-rollout",
        {**IDENTITY, "Status": "failed", "StopReason": "error"},
    )


def test_invalid_reward_without_error_message(decorate, feedback):
    _run(
        decorate(lambda payload: {"reward": "x"}, send_error_message=False), {"metadata": METADATA}
    )
    assert feedback == [
        ("/complete-rollout", {**IDENTITY, "Status": "failed", "StopReason": "error"}),
    ]


def test_error_status_sends_error_message_by_default(decorate, feedback):
    _run(decorate(lambda payload: {"status": "error", "error": SECRET}), {"metadata": METADATA})
    assert feedback[0][1]["ErrorMessage"] == SECRET


def test_typed_already_processed_error_is_skipped(decorate, feedback, caplog):
    message = "Cannot transition trajectory test-rollout to failed from current status: failed"

    class _Response:
        status_code = 400
        headers = {"x-amzn-ErrorType": "ValidationException:http://internal/"}

        @staticmethod
        def json():
            return {"Message": message}

    error = feedback_module.RolloutFeedbackHTTPError.from_response("400 Client Error", _Response)

    def handler(payload):
        raise error

    result = _run(decorate(handler), {"metadata": METADATA})
    assert result == {"status": "skipped", "error": "400 Client Error"}
    assert feedback == []
    assert (
        "Trajectory already processed, skipping: error_type=RolloutFeedbackHTTPError "
        "error_length=16" in caplog.messages
    )


@pytest.mark.parametrize("outcome", ["result", "error"])
def test_async_handler_reports_off_the_event_loop(monkeypatch, outcome):
    loop_threads = []
    report_threads = []
    contexts = []

    def record(self, path, body):
        report_threads.append(threading.get_ident())
        contexts.append(get_rollout_context())

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", record)

    @sagemaker_rft_handler
    async def handler(payload):
        loop_threads.append(threading.get_ident())
        if outcome == "error":
            raise ValueError("agent failed")
        return {"reward": 1.0}

    if outcome == "error":
        with pytest.raises(ValueError):
            asyncio.run(handler({"metadata": METADATA}))
    else:
        asyncio.run(handler({"metadata": METADATA}))
    # A failed rollout is terminal, so it sends no reward after CompleteRollout.
    assert len(report_threads) == (2 if outcome == "result" else 1)
    assert loop_threads[0] not in report_threads
    # asyncio.to_thread copies the context, so the reports still see the rollout.
    assert contexts == [METADATA] * len(report_threads)
    assert get_rollout_context() is None


def test_async_handler_does_not_block_the_event_loop(monkeypatch):
    release = threading.Event()
    ticks = []
    released = []

    def slow_post(self, path, body):
        # Blocks until the event loop has run another task. The result is checked
        # outside: the decorator swallows an AssertionError raised here.
        released.append(release.wait(timeout=5))

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", slow_post)

    @sagemaker_rft_handler
    async def handler(payload):
        return {"answer": 42}

    async def ticker():
        await asyncio.sleep(0)
        ticks.append("tick")
        release.set()

    async def main():
        return await asyncio.gather(handler({"metadata": METADATA}), ticker())

    assert asyncio.run(main())[0] == {"answer": 42}
    assert ticks == ["tick"]
    assert released and all(released)


@pytest.mark.parametrize("with_context", [False, True])
def test_handler_invocation(decorate, feedback, with_context):
    def handler(payload):
        return {"reward": payload["score"]}

    def handler_with_context(payload, context):
        return {**handler(payload), "context": context}

    decorated = decorate(handler_with_context if with_context else handler)
    payload = {"score": 0.75, "metadata": METADATA}
    context = object()

    async def invoke():
        result = decorated(payload, context) if with_context else decorated(payload)
        return await result if asyncio.iscoroutine(result) else result

    result = asyncio.run(invoke())
    assert result["reward"] == 0.75
    if with_context:
        assert result["context"] is context
    assert feedback == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
        ("/update-reward", {**IDENTITY, "Rewards": [0.75]}),
    ]


@pytest.mark.parametrize("fail", [False, True])
def test_keyword_context_and_rollout_lifecycle(decorate, feedback, fail):
    context = object()
    inference_params = {"temperature": 0.5}

    def handler(payload, context=None):
        assert get_rollout_context() == METADATA
        assert get_inference_params() == inference_params
        if fail:
            raise ValueError("agent failed")
        return {"reward": payload["score"], "context": context}

    decorated = decorate(handler)
    payload = {"score": 0.75, "metadata": METADATA, "inferenceParams": inference_params}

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
        assert [path for path, _ in feedback] == ["/complete-rollout"]
        assert feedback[0][1]["Status"] == "failed"
    else:
        result = asyncio.run(invoke())
        assert result["context"] is context
        assert result["reward"] == 0.75
        assert feedback == [
            ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
            ("/update-reward", {**IDENTITY, "Rewards": [0.75]}),
        ]


_INVALID_REWARD = {
    **IDENTITY,
    "Status": "failed",
    "StopReason": "error",
}


@pytest.mark.parametrize(
    "result, expected",
    [
        pytest.param({"reward": 0}, [0], id="integer"),
        pytest.param({"reward": 0.5}, [0.5], id="float"),
        pytest.param({"reward": [-1, 0.5]}, [-1, 0.5], id="per-turn"),
        pytest.param({"reward": (-1, 0.5)}, [-1, 0.5], id="tuple"),
        pytest.param({}, None, id="missing"),
        pytest.param({"reward": None}, None, id="none"),
        pytest.param({"reward": "0.5"}, None, id="string"),
        pytest.param({"reward": {}}, None, id="dict"),
        pytest.param({"reward": float("nan")}, None, id="nan"),
        pytest.param({"reward": float("inf")}, None, id="infinity"),
        pytest.param({"reward": float("-inf")}, None, id="negative-infinity"),
        pytest.param({"reward": []}, None, id="empty-list"),
        pytest.param({"reward": [0.5, "bad"]}, None, id="string-in-list"),
        pytest.param({"reward": [float("nan")]}, None, id="nan-in-list"),
        pytest.param({"reward": [[0.5]]}, None, id="nested-list"),
    ],
)
def test_reward_validation(decorate, feedback, result, expected):
    """Report only validated rewards as ready; anything else fails the rollout."""
    assert _run(decorate(lambda payload: result), {"metadata": METADATA}) is result
    if expected is None:
        assert [path for path, _ in feedback] == ["/complete-rollout"]
        body = dict(feedback[0][1])
        assert body.pop("ErrorMessage").startswith("Handler result must contain a finite")
        assert body == _INVALID_REWARD
    else:
        assert feedback == [
            ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
            ("/update-reward", {**IDENTITY, "Rewards": expected}),
        ]


@pytest.mark.parametrize(
    "bad_metadata, env",
    [
        pytest.param({"region": "x@host/"}, {}, id="region"),
        pytest.param({}, {"RFT_STAGE": "a.b"}, id="stage"),
    ],
)
def test_rejected_metadata_leaves_no_rollout_context(
    decorate, feedback, monkeypatch, bad_metadata, env
):
    for name in ("RFT_RUNTIME_ENDPOINT", "RFT_STAGE", "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    called = []

    def handler(payload):
        called.append(True)
        return {"reward": 1}

    decorated = decorate(handler)
    payload = {"metadata": {**METADATA, **bad_metadata}, "inferenceParams": {"temperature": 0.5}}

    async def invoke():
        # Await in this task, so the context the wrapper would have set is the one checked.
        with pytest.raises(ValueError):
            result = decorated(payload)
            if asyncio.iscoroutine(result):
                await result
        return get_rollout_context(), get_inference_params()

    assert asyncio.run(invoke()) == (None, None)
    assert not called
    assert feedback == []
