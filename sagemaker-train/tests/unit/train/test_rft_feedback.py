"""Tests for RolloutFeedbackClient stop reason, agent error message and reward diagnostics."""

from __future__ import absolute_import

import json
import logging
import re
import sys
import uuid
from collections import OrderedDict

import pytest

from sagemaker.train.rft import RolloutFeedbackClient, RolloutMetadata
from sagemaker.train.rft import feedback as feedback_module

METADATA = {"jobArn": "test-job", "rolloutId": "test-rollout"}
IDENTITY = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}
STOP_REASONS = ["agent_done", "simulated_user_done", "max_turns", "timeout", "error"]
SECRET_ERROR = "secret-error-7f3a9c1e-do-not-log"
SECRET_KEY = "secret-key-b81d2e4f"
SECRET_VALUE = "secret-value-c94e0a6d"
# A character outside the Basic Multilingual Plane: two UTF-16 code units.
ASTRAL = "\U0001f600"


def _pop_client_token(body):
    """Remove the ClientToken from a decoded body after checking it is a UUID4."""
    token = body.pop("ClientToken")
    assert uuid.UUID(token).version == 4 and str(uuid.UUID(token)) == token
    return body


# Matches the ClientToken member exactly as json.dumps writes it after the core members.
_RAW_CLIENT_TOKEN = re.compile(r', "ClientToken": "([0-9a-f-]{36})"')


def _strip_client_token(raw):
    """Remove the ClientToken from a raw body after checking it is a UUID4."""
    match = _RAW_CLIENT_TOKEN.search(raw)
    assert match is not None
    assert uuid.UUID(match.group(1)).version == 4
    return raw[: match.start()] + raw[match.end() :]


@pytest.fixture
def posts(monkeypatch):
    """Record every POST as (path, decoded body without the checked ClientToken)."""
    calls = []

    def record(self, path, body):
        calls.append((path, _pop_client_token(json.loads(body))))

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", record)
    return calls


@pytest.fixture
def raw_posts(monkeypatch):
    """Record every POST as (path, raw body string)."""
    calls = []

    def record(self, path, body):
        calls.append((path, body))

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", record)
    return calls


@pytest.fixture
def client():
    return RolloutFeedbackClient(dict(METADATA))


@pytest.fixture
def no_trajectory_client():
    return RolloutFeedbackClient({"jobArn": "test-job"})


def _raise_with(monkeypatch, message):
    """Make _bearer_post raise an exception with the given message."""

    def fail(self, path, body):
        raise RuntimeError(message)

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", fail)


# An x-amzn-ErrorType header value in the "<code>:<namespace URL>" form the service sends.
SERVICE_ERROR_TYPE = "{}:http://example.com/rft-runtime/"
ALREADY_FAILED_MESSAGE = (
    "Cannot transition trajectory test-rollout to reward_received from current status: failed"
)


class _ErrorResponse:
    """A service error response shaped like the RuntimeService's (restJson1) responses."""

    def __init__(self, status_code, code=None, message=None, headers=None):
        self.status_code = status_code
        self.headers = dict(headers or {})
        if code is not None:
            self.headers["x-amzn-ErrorType"] = SERVICE_ERROR_TYPE.format(code)
        self.text = json.dumps({} if message is None else {"Message": message})
        self.closed = False

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise feedback_module.req_lib.HTTPError(
                f"{self.status_code} Client Error: Bad Request for url: https://x", response=self
            )

    def close(self):
        self.closed = True


def _service_error(status_code, code=None, message=None):
    """Return the RolloutFeedbackHTTPError the client raises for such a response."""
    response = _ErrorResponse(status_code, code, message)
    return feedback_module.RolloutFeedbackHTTPError.from_response(
        f"{status_code} Client Error", response
    )


def _raise_service_error(monkeypatch, status_code, code=None, message=None):
    """Make _bearer_post raise a typed service error and record each attempted path."""
    attempts = []

    def fail(self, path, body):
        attempts.append(path)
        raise _service_error(status_code, code, message)

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", fail)
    return attempts


def _assert_not_logged(caplog, *secrets):
    """Assert no secret appears in any log record's message or args."""
    for record in caplog.records:
        rendered = [record.getMessage(), str(record.msg), repr(record.args)]
        if record.exc_text:
            rendered.append(record.exc_text)
        for secret in secrets:
            for text in rendered:
                assert secret not in text, f"{secret!r} leaked in log record {record.name}"


# ---------------------------------------------------------------------------
# complete_rollout
# ---------------------------------------------------------------------------


def test_complete_rollout_sends_stop_reason_and_error_message(client, posts):
    client.complete_rollout(status="failed", stop_reason="timeout", error_message="boom")
    assert posts == [
        (
            "/complete-rollout",
            {
                **IDENTITY,
                "Status": "failed",
                "StopReason": "timeout",
                "ErrorMessage": "boom",
            },
        )
    ]


def test_complete_rollout_omits_unset_fields(client, posts):
    client.complete_rollout()
    assert posts == [("/complete-rollout", {**IDENTITY, "Status": "ready"})]


def test_complete_rollout_omits_empty_error_message(client, posts):
    client.complete_rollout(status="failed", error_message="")
    assert posts == [("/complete-rollout", {**IDENTITY, "Status": "failed"})]


def test_complete_rollout_sends_error_message_under_renamed_wire_key(client, raw_posts):
    # The service renamed the member to ErrorMessage; the old name is never sent.
    client.complete_rollout(status="failed", error_message="boom")
    body = json.loads(raw_posts[0][1])
    assert body["ErrorMessage"] == "boom"
    assert "AgentErrorMessage" not in body


def test_complete_rollout_rejects_retired_keyword(client, posts):
    # Nothing shipped with the old keyword, so no deprecated alias is kept.
    with pytest.raises(TypeError, match="unexpected keyword argument 'agent_error_message'"):
        client.complete_rollout(status="failed", agent_error_message="boom")
    assert posts == []


@pytest.mark.parametrize("stop_reason", STOP_REASONS)
def test_complete_rollout_accepts_each_stop_reason(client, posts, stop_reason):
    client.complete_rollout(stop_reason=stop_reason)
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready", "StopReason": stop_reason})
    ]


@pytest.mark.parametrize("stop_reason", ["done", "", "ERROR", "Agent_Done"])
def test_complete_rollout_rejects_invalid_stop_reason(client, posts, stop_reason):
    with pytest.raises(ValueError, match="stop_reason must be one of"):
        client.complete_rollout(stop_reason=stop_reason)
    assert posts == []


def test_invalid_stop_reason_error_names_allowed_values(client, posts):
    with pytest.raises(ValueError) as excinfo:
        client.complete_rollout(stop_reason="bogus")
    for reason in STOP_REASONS:
        assert reason in str(excinfo.value)


def test_valid_stop_reasons_match_the_service():
    assert feedback_module._VALID_STOP_REASONS == frozenset(STOP_REASONS)


def test_complete_rollout_rejects_retired_user_done(client, posts):
    # The service renamed "user_done" to "simulated_user_done"; no alias is kept.
    with pytest.raises(ValueError, match="stop_reason must be one of"):
        client.complete_rollout(stop_reason="user_done")
    assert posts == []


def test_report_complete_sends_simulated_user_done(client, posts):
    client.report_complete(0.5, stop_reason="simulated_user_done")
    assert posts == [
        (
            "/complete-rollout",
            {**IDENTITY, "Status": "ready", "StopReason": "simulated_user_done"},
        ),
        ("/update-reward", {**IDENTITY, "Rewards": [0.5]}),
    ]


def test_report_complete_drops_retired_user_done(client, posts, caplog):
    caplog.set_level(logging.WARNING, logger="sagemaker.train.rft.feedback")
    client.report_complete(0.5, stop_reason="user_done")
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
        ("/update-reward", {**IDENTITY, "Rewards": [0.5]}),
    ]
    assert any("Dropping invalid stop_reason" in r.getMessage() for r in caplog.records)


def test_report_error_drops_retired_user_done(client, posts, caplog):
    caplog.set_level(logging.WARNING, logger="sagemaker.train.rft.feedback")
    client.report_error("boom", stop_reason="user_done")
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "failed", "ErrorMessage": "boom"}),
    ]
    assert any("Dropping invalid stop_reason" in r.getMessage() for r in caplog.records)


DROP_WARNING = "Dropping error_message"


def _drop_warnings(caplog):
    return [r for r in caplog.records if DROP_WARNING in r.getMessage()]


@pytest.mark.parametrize("status", ["ready", "something"])
def test_error_message_dropped_with_non_failed_status(client, posts, debug_logs, status):
    # 32 BMP characters + one astral character: 33 code points, 34 UTF-16 units.
    message = SECRET_ERROR + ASTRAL
    assert len(message) == 33
    client.complete_rollout(status=status, stop_reason="error", error_message=message)
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": status, "StopReason": "error"}),
    ]
    assert "ErrorMessage" not in posts[0][1]
    (warning,) = _drop_warnings(debug_logs)
    assert warning.levelno == logging.WARNING
    assert warning.getMessage() == (
        "Dropping error_message (length=34 UTF-16 code units): it is only "
        f'sent with status "failed"; got status {status}'
    )
    # The info log reflects what is sent: no message.
    assert any(
        "error_message_length=0" in r.getMessage()
        for r in debug_logs.records
        if r.levelno == logging.INFO
    )
    _assert_not_logged(debug_logs, SECRET_ERROR)


def test_dropped_error_message_length_is_counted_before_truncation(client, posts, debug_logs):
    # 20000 code points, 40000 UTF-16 units: well over the 16384 limit.
    client.complete_rollout(status="ready", error_message=ASTRAL * 20000)
    assert posts == [("/complete-rollout", {**IDENTITY, "Status": "ready"})]
    (warning,) = _drop_warnings(debug_logs)
    assert "length=40000 UTF-16 code units" in warning.getMessage()


def test_dropped_error_message_length_is_counted_after_surrogate_replacement(
    client, posts, debug_logs
):
    # A split surrogate pair is joined into one astral character (2 units), and a
    # lone surrogate becomes U+FFFD (1 unit): 3 units in total.
    client.complete_rollout(status="ready", error_message="\ud83d\ude00\udc00")
    (warning,) = _drop_warnings(debug_logs)
    assert "length=3 UTF-16 code units" in warning.getMessage()


def test_error_message_with_failed_status_is_sent_without_drop_warning(client, posts, debug_logs):
    client.complete_rollout(status="failed", error_message=SECRET_ERROR)
    assert posts[0][1]["ErrorMessage"] == SECRET_ERROR
    assert not _drop_warnings(debug_logs)


@pytest.mark.parametrize("status", ["ready", "something", "failed"])
@pytest.mark.parametrize("message", ["", None])
def test_empty_error_message_omitted_without_drop_warning(
    client, posts, debug_logs, status, message
):
    client.complete_rollout(status=status, error_message=message)
    assert posts == [("/complete-rollout", {**IDENTITY, "Status": status})]
    assert not _drop_warnings(debug_logs)


def test_report_complete_sends_no_error_message_and_no_drop_warning(client, posts, debug_logs):
    client.report_complete(0.5, stop_reason="agent_done")
    assert "ErrorMessage" not in posts[0][1]
    assert not _drop_warnings(debug_logs)


def test_report_error_still_sends_error_message(client, posts, debug_logs):
    client.report_error(SECRET_ERROR)
    assert posts[0][1]["Status"] == "failed"
    assert posts[0][1]["ErrorMessage"] == SECRET_ERROR
    assert not _drop_warnings(debug_logs)


def test_empty_error_message_allowed_with_ready_status(client, posts):
    client.complete_rollout(status="ready", error_message="")
    assert posts == [("/complete-rollout", {**IDENTITY, "Status": "ready"})]


@pytest.mark.parametrize("message", [1, ["boom"], b"boom"])
def test_non_str_error_message_raises_type_error(client, posts, message):
    with pytest.raises(TypeError, match="error_message must be a str"):
        client.complete_rollout(status="failed", error_message=message)
    assert posts == []


def test_error_message_is_truncated(client, posts):
    message = "a" * 16000 + "b" * 4000
    client.complete_rollout(status="failed", error_message=message)
    sent = posts[0][1]["ErrorMessage"]
    assert len(sent) == 16384
    assert sent == message[:16384]


def test_error_message_at_limit_is_unchanged(client, posts):
    message = "x" * 16384
    client.complete_rollout(status="failed", error_message=message)
    assert posts[0][1]["ErrorMessage"] == message


def _utf16_units(text):
    return len(text.encode("utf-16-le")) // 2


@pytest.mark.parametrize(
    "message, sent",
    [
        # Fits exactly: 16382 BMP units + one astral character (2 units) = 16384.
        pytest.param("a" * 16382 + ASTRAL, "a" * 16382 + ASTRAL, id="astral-fits"),
        # All astral, exactly at the limit: 8192 characters = 16384 units.
        pytest.param(ASTRAL * 8192, ASTRAL * 8192, id="all-astral-fits"),
        # One unit over: the trailing BMP character is dropped.
        pytest.param(ASTRAL * 8192 + "b", ASTRAL * 8192, id="astral-one-over"),
        # The pair would straddle the limit (units 16384 and 16385): drop it whole.
        pytest.param("a" * 16383 + ASTRAL, "a" * 16383, id="pair-straddles-limit"),
        pytest.param("a" * 16383 + ASTRAL + "tail", "a" * 16383, id="pair-straddles-then-more"),
    ],
)
def test_error_message_truncated_in_utf16_units(client, posts, message, sent):
    client.complete_rollout(status="failed", error_message=message)
    got = posts[0][1]["ErrorMessage"]
    assert got == sent
    assert _utf16_units(got) <= 16384
    # A whole number of characters was kept: no lone surrogate.
    got.encode("utf-16-le")


def test_error_message_python_length_under_limit_but_utf16_over(client, posts):
    # 10000 code points but 20000 UTF-16 units: truncated to 8192 characters.
    client.complete_rollout(status="failed", error_message=ASTRAL * 10000)
    assert posts[0][1]["ErrorMessage"] == ASTRAL * 8192


# ---------------------------------------------------------------------------
# update_reward diagnostics
# ---------------------------------------------------------------------------


def test_update_reward_omits_unset_diagnostics(client, posts):
    client.update_reward(0.5)
    assert posts == [("/update-reward", {**IDENTITY, "Rewards": [0.5]})]


def test_update_reward_omits_empty_diagnostics(client, posts):
    client.update_reward(0.5, diagnostics={})
    assert posts == [("/update-reward", {**IDENTITY, "Rewards": [0.5]})]


def test_update_reward_coerces_diagnostics_values(client, posts):
    diagnostics = {
        "text": "plain",
        "int": 3,
        "float": 0.25,
        "bool": True,
        "none": None,
        "list": [1, "two"],
        "dict": {"a": 1},
    }
    client.update_reward(0.5, diagnostics=OrderedDict(diagnostics))
    assert posts == [
        (
            "/update-reward",
            {
                **IDENTITY,
                "Rewards": [0.5],
                "Diagnostics": {
                    "text": "plain",
                    "int": "3",
                    "float": "0.25",
                    "bool": "true",
                    "none": "null",
                    "list": '[1, "two"]',
                    "dict": '{"a": 1}',
                },
            },
        )
    ]


def test_update_reward_sends_diagnostics_under_renamed_wire_key(client, raw_posts):
    # The service renamed the member to Diagnostics; the old name is never sent.
    client.update_reward(0.5, diagnostics={"k": "v"})
    body = json.loads(raw_posts[0][1])
    assert body["Diagnostics"] == {"k": "v"}
    assert "RewardDiagnostics" not in body


def test_update_reward_does_not_mutate_diagnostics(client, posts):
    diagnostics = {"n": 1}
    client.update_reward(0.5, diagnostics=diagnostics)
    assert diagnostics == {"n": 1}


def test_non_serializable_value_raises_value_error(client, posts):
    with pytest.raises(ValueError, match="not JSON-serializable") as excinfo:
        client.update_reward(0.5, diagnostics={"obj": object()})
    assert isinstance(excinfo.value.__cause__, TypeError)
    assert posts == []


@pytest.mark.parametrize("diagnostics", [[("k", "v")], "k=v", 3])
def test_non_mapping_diagnostics_raises_type_error(client, posts, diagnostics):
    with pytest.raises(TypeError, match="diagnostics must be a mapping"):
        client.update_reward(0.5, diagnostics=diagnostics)
    assert posts == []


def test_fifty_entries_accepted(client, posts):
    diagnostics = {f"k{i}": i for i in range(50)}
    client.update_reward(0.5, diagnostics=diagnostics)
    assert len(posts[0][1]["Diagnostics"]) == 50


def test_fifty_one_entries_rejected(client, posts):
    diagnostics = {f"k{i}": i for i in range(51)}
    with pytest.raises(ValueError, match="at most 50 entries; got 51"):
        client.update_reward(0.5, diagnostics=diagnostics)
    assert posts == []


@pytest.mark.parametrize("length", [1, 128])
def test_key_length_within_limits_accepted(client, posts, length):
    client.update_reward(0.5, diagnostics={"k" * length: "v"})
    assert posts[0][1]["Diagnostics"] == {"k" * length: "v"}


@pytest.mark.parametrize("length", [0, 129])
def test_key_length_outside_limits_rejected(client, posts, length):
    with pytest.raises(ValueError, match=f"got {length}"):
        client.update_reward(0.5, diagnostics={"k" * length: "v"})
    assert posts == []


@pytest.mark.parametrize("key", [1, None, ("a",)])
def test_non_str_key_raises_type_error(client, posts, key):
    with pytest.raises(TypeError, match="key must be str"):
        client.update_reward(0.5, diagnostics={key: "v"})
    assert posts == []


def test_value_at_limit_accepted(client, posts):
    client.update_reward(0.5, diagnostics={"k": "v" * 1024})
    assert posts[0][1]["Diagnostics"] == {"k": "v" * 1024}


def test_value_over_limit_rejected_without_value_contents(client, posts):
    value = SECRET_VALUE + "v" * 1025
    with pytest.raises(ValueError, match="at most 1024 UTF-16 code units") as excinfo:
        client.update_reward(0.5, diagnostics={SECRET_KEY: value})
    assert SECRET_VALUE not in str(excinfo.value)
    assert SECRET_KEY not in str(excinfo.value)
    assert posts == []


@pytest.mark.parametrize(
    "diagnostics, match",
    [
        ({"a": 1, "b": 2, 3: "v"}, "diagnostics entry 2: key must be str"),
        ({"a": 1, "": 2}, "diagnostics entry 1: key length"),
        ({"a": 1, "b": 2, "c": object()}, "diagnostics entry 2: value is not JSON"),
        ({"a": "v" * 1025}, "diagnostics entry 0: value must be at most"),
    ],
)
def test_validation_errors_name_entry_position_not_key(client, posts, diagnostics, match):
    with pytest.raises((TypeError, ValueError), match=match) as excinfo:
        client.update_reward(0.5, diagnostics=diagnostics)
    for key in diagnostics:
        if isinstance(key, str) and key:
            assert repr(key) not in str(excinfo.value)
    assert posts == []


@pytest.mark.parametrize(
    "key, accepted",
    [
        pytest.param("k" * 126 + ASTRAL, True, id="astral-fits"),
        pytest.param(ASTRAL * 64, True, id="all-astral-fits"),
        pytest.param(ASTRAL * 64 + "k", False, id="astral-one-over"),
        pytest.param("k" * 127 + ASTRAL, False, id="pair-straddles-limit"),
    ],
)
def test_key_length_counted_in_utf16_units(client, posts, key, accepted):
    if accepted:
        client.update_reward(0.5, diagnostics={key: "v"})
        assert posts[0][1]["Diagnostics"] == {key: "v"}
    else:
        with pytest.raises(ValueError, match="got 129"):
            client.update_reward(0.5, diagnostics={key: "v"})
        assert posts == []


@pytest.mark.parametrize(
    "value, accepted",
    [
        pytest.param("v" * 1022 + ASTRAL, True, id="astral-fits"),
        pytest.param(ASTRAL * 512, True, id="all-astral-fits"),
        pytest.param(ASTRAL * 512 + "v", False, id="astral-one-over"),
        pytest.param("v" * 1023 + ASTRAL, False, id="pair-straddles-limit"),
        # Encoded values count too: ["<510 astral>"] is 4 + 1020 = 1024 units.
        pytest.param([ASTRAL * 510], True, id="encoded-astral-fits"),
        pytest.param([ASTRAL * 510 + "v"], False, id="encoded-astral-one-over"),
    ],
)
def test_value_length_counted_in_utf16_units(client, posts, value, accepted):
    if accepted:
        client.update_reward(0.5, diagnostics={"k": value})
        sent = posts[0][1]["Diagnostics"]["k"]
        assert _utf16_units(sent) == 1024
    else:
        with pytest.raises(ValueError, match="got 1025"):
            client.update_reward(0.5, diagnostics={"k": value})
        assert posts == []


def test_non_ascii_values_are_not_escaped(client, posts):
    client.update_reward(0.5, diagnostics={"k": ["caf\u00e9", ASTRAL]})
    assert posts[0][1]["Diagnostics"] == {"k": f'["caf\u00e9", "{ASTRAL}"]'}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), [float("-inf")]])
def test_non_finite_values_rejected(client, posts, value):
    with pytest.raises(ValueError, match="not JSON-serializable"):
        client.update_reward(0.5, diagnostics={"k": value})
    assert posts == []


def test_entry_count_checked_before_encoding(client, posts):
    # Entry 0 cannot be encoded, but the count is checked first.
    diagnostics = {"k0": object(), **{f"k{i}": i for i in range(1, 51)}}
    with pytest.raises(ValueError, match="at most 50 entries; got 51"):
        client.update_reward(0.5, diagnostics=diagnostics)
    assert posts == []


def test_coerced_value_over_limit_rejected(client, posts):
    # json.dumps of a one-item list of a 1021-char string adds 4 characters: 1025.
    with pytest.raises(ValueError, match="got 1025"):
        client.update_reward(0.5, diagnostics={"k": ["v" * 1021]})
    assert posts == []


# ---------------------------------------------------------------------------
# Validation happens before the missing-trajectory early return
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call, error",
    [
        (lambda c: c.complete_rollout(stop_reason="bogus"), ValueError),
        (lambda c: c.complete_rollout(error_message=1), TypeError),
        (lambda c: c.update_reward(0.5, diagnostics=[1]), TypeError),
        (lambda c: c.update_reward(0.5, diagnostics={1: "v"}), TypeError),
        (lambda c: c.update_reward(0.5, diagnostics={"": "v"}), ValueError),
    ],
)
def test_validation_runs_without_trajectory_id(no_trajectory_client, posts, call, error):
    with pytest.raises(error):
        call(no_trajectory_client)
    assert posts == []


def test_valid_calls_without_trajectory_id_make_no_post(no_trajectory_client, posts):
    no_trajectory_client.complete_rollout(
        status="failed", stop_reason="error", error_message="boom"
    )
    no_trajectory_client.update_reward(0.5, diagnostics={"k": 1})
    no_trajectory_client.report_complete(0.5, stop_reason="agent_done", diagnostics={"k": 1})
    no_trajectory_client.report_error("boom")
    assert posts == []


def test_error_message_dropped_before_trajectory_id_check(no_trajectory_client, posts, caplog):
    caplog.set_level(logging.WARNING, logger="sagemaker.train.rft.feedback")
    no_trajectory_client.complete_rollout(status="ready", error_message=SECRET_ERROR)
    assert posts == []
    assert len(_drop_warnings(caplog)) == 1
    assert any("skipping complete_rollout" in r.getMessage() for r in caplog.records)
    _assert_not_logged(caplog, SECRET_ERROR)


def test_report_methods_without_trajectory_id_do_not_raise(no_trajectory_client, posts):
    no_trajectory_client.report_complete(0.5, stop_reason="bogus", diagnostics=[1])
    no_trajectory_client.report_error("boom", stop_reason="bogus")
    assert posts == []


# ---------------------------------------------------------------------------
# report_complete / report_error
# ---------------------------------------------------------------------------


def test_report_complete_passes_through(client, posts):
    client.report_complete([0.1, 0.9], stop_reason="agent_done", diagnostics={"turns": 2})
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready", "StopReason": "agent_done"}),
        (
            "/update-reward",
            {**IDENTITY, "Rewards": [0.1, 0.9], "Diagnostics": {"turns": "2"}},
        ),
    ]


CORE_COMPLETE = [
    ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
    ("/update-reward", {**IDENTITY, "Rewards": [0.5]}),
]


@pytest.mark.parametrize(
    "diagnostics",
    [
        pytest.param([("k", "v")], id="not-a-mapping"),
        pytest.param({f"k{i}": i for i in range(51)}, id="too-many-entries"),
        pytest.param({"k": "v" * 1025}, id="value-too-long"),
        pytest.param({1: "v"}, id="non-str-key"),
        pytest.param({"k": float("nan")}, id="nan"),
    ],
)
def test_report_complete_drops_invalid_diagnostics(client, posts, caplog, diagnostics):
    caplog.set_level(logging.WARNING, logger="sagemaker.train.rft.feedback")
    client.report_complete(0.5, diagnostics=diagnostics)
    assert posts == CORE_COMPLETE
    assert any("Dropping" in record.getMessage() for record in caplog.records)


def test_report_complete_drops_only_invalid_entries(client, posts, debug_logs):
    diagnostics = {"ok": 1, SECRET_KEY: object(), "": SECRET_VALUE, "also_ok": "x", 7: "v"}
    client.report_complete(0.5, stop_reason="agent_done", diagnostics=diagnostics)
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready", "StopReason": "agent_done"}),
        (
            "/update-reward",
            {**IDENTITY, "Rewards": [0.5], "Diagnostics": {"ok": "1", "also_ok": "x"}},
        ),
    ]
    warnings = [r.getMessage() for r in debug_logs.records if "Dropping" in r.getMessage()]
    assert warnings == ["Dropping 3 of 5 invalid reward diagnostics entries at positions [1, 2, 4]"]
    _assert_not_logged(debug_logs, SECRET_KEY, SECRET_VALUE)


def test_report_complete_drops_invalid_stop_reason(client, posts, debug_logs):
    client.report_complete(0.5, stop_reason=SECRET_VALUE, diagnostics={"k": 1})
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
        ("/update-reward", {**IDENTITY, "Rewards": [0.5], "Diagnostics": {"k": "1"}}),
    ]
    assert any("Dropping invalid stop_reason" in r.getMessage() for r in debug_logs.records)
    _assert_not_logged(debug_logs, SECRET_VALUE)


def test_report_error_drops_invalid_stop_reason(client, posts, debug_logs):
    client.report_error("boom", reward=0.3, stop_reason=SECRET_VALUE)
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "failed", "ErrorMessage": "boom"}),
    ]
    _assert_not_logged(debug_logs, SECRET_VALUE)


def test_report_error_defaults(client, posts):
    client.report_error("boom")
    assert posts == [
        (
            "/complete-rollout",
            {
                **IDENTITY,
                "Status": "failed",
                "StopReason": "error",
                "ErrorMessage": "boom",
            },
        ),
    ]


def test_report_error_custom_stop_reason_and_reward(client, posts):
    client.report_error("too slow", reward=0.3, stop_reason="timeout")
    assert posts == [
        (
            "/complete-rollout",
            {
                **IDENTITY,
                "Status": "failed",
                "StopReason": "timeout",
                "ErrorMessage": "too slow",
            },
        ),
    ]


def test_report_error_without_stop_reason(client, posts):
    client.report_error("boom", stop_reason=None)
    assert posts[0] == (
        "/complete-rollout",
        {**IDENTITY, "Status": "failed", "ErrorMessage": "boom"},
    )


def test_report_error_empty_message_is_omitted(client, posts):
    client.report_error("")
    assert posts[0] == (
        "/complete-rollout",
        {**IDENTITY, "Status": "failed", "StopReason": "error"},
    )


@pytest.mark.parametrize("error, sent", [(None, None), ({"code": 7}, "{'code': 7}")])
def test_report_error_accepts_non_str_error(client, posts, error, sent):
    client.report_error(error)
    body = posts[0][1]
    assert body.get("ErrorMessage") == sent
    assert body["Status"] == "failed"


def test_report_error_truncates_message(client, posts):
    client.report_error("e" * 20000)
    assert len(posts[0][1]["ErrorMessage"]) == 16384


def test_report_error_truncates_astral_message_in_utf16_units(client, posts):
    client.report_error("e" * 16383 + ASTRAL)
    assert posts[0][1]["ErrorMessage"] == "e" * 16383


def test_report_error_with_unprintable_error_sends_no_message(client, posts, debug_logs):
    class Unprintable:
        def __str__(self):
            raise RuntimeError(SECRET_ERROR)

    client.report_error(Unprintable())
    assert posts[0] == (
        "/complete-rollout",
        {**IDENTITY, "Status": "failed", "StopReason": "error"},
    )
    _assert_not_logged(debug_logs, SECRET_ERROR)


# ---------------------------------------------------------------------------
# report_error never raises
# ---------------------------------------------------------------------------


def _fail_on(monkeypatch, failing_path, message="400 Client Error: Bad Request"):
    """Make _bearer_post raise for one path and record every attempted path."""
    attempts = []

    def post(self, path, body):
        attempts.append(path)
        if failing_path in (path, "*"):
            raise RuntimeError(message)

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", post)
    return attempts


def test_report_error_400_on_complete_rollout_sends_no_reward(client, monkeypatch, caplog):
    # A reward without the failed completion would mark the failed rollout as rewarded.
    attempts = _fail_on(monkeypatch, "/complete-rollout")
    client.report_error(SECRET_ERROR)
    assert attempts == ["/complete-rollout"]
    assert any("complete_rollout failed" in r.getMessage() for r in caplog.records)
    _assert_not_logged(caplog, SECRET_ERROR)


def test_report_error_returns_cleanly_when_completion_fails(client, monkeypatch, caplog):
    attempts = _fail_on(monkeypatch, "*", "500 Internal Server Error")
    assert client.report_error(SECRET_ERROR) is None
    assert attempts == ["/complete-rollout"]
    assert any("complete_rollout failed" in r.getMessage() for r in caplog.records)
    _assert_not_logged(caplog, SECRET_ERROR)


def test_report_error_with_invalid_reward_does_not_raise(client, posts):
    client.report_error("boom", reward=object())
    assert [path for path, _ in posts] == ["/complete-rollout"]


# ---------------------------------------------------------------------------
# Subclasses that override with the old signatures
# ---------------------------------------------------------------------------


class OldStyleClient(RolloutFeedbackClient):
    """Overrides complete_rollout and update_reward with the pre-change signatures."""

    def __init__(self, metadata):
        super().__init__(metadata)
        self.calls = []

    def complete_rollout(self, status="ready"):
        self.calls.append(("complete_rollout", status))

    def update_reward(self, reward):
        self.calls.append(("update_reward", reward))


class KwargsClient(RolloutFeedbackClient):
    """Overrides with ``**kwargs``: every new argument is forwarded."""

    def __init__(self, metadata):
        super().__init__(metadata)
        self.calls = []

    def complete_rollout(self, status="ready", **kwargs):
        self.calls.append(("complete_rollout", status, kwargs))

    def update_reward(self, reward, **kwargs):
        self.calls.append(("update_reward", reward, kwargs))


def test_old_style_subclass_report_error(posts, caplog):
    old = OldStyleClient(dict(METADATA))
    old.report_error("boom", reward=0.2)
    assert old.calls == [("complete_rollout", "failed")]
    assert any(
        "does not accept error_message, stop_reason" in r.getMessage() for r in caplog.records
    )


def test_old_style_subclass_report_error_drops_only_error_message(posts, caplog):
    old = OldStyleClient(dict(METADATA))
    old.report_error("boom", stop_reason=None)
    assert old.calls == [("complete_rollout", "failed")]
    assert (
        "Overridden method does not accept error_message; sending the report without them"
        in caplog.messages
    )
    assert posts == []


def test_old_style_subclass_report_complete(posts):
    old = OldStyleClient(dict(METADATA))
    old.report_complete(0.5)
    old.report_complete(0.7, stop_reason="agent_done", diagnostics={"k": 1})
    assert old.calls == [
        ("complete_rollout", "ready"),
        ("update_reward", 0.5),
        ("complete_rollout", "ready"),
        ("update_reward", 0.7),
    ]
    assert posts == []


def test_kwargs_subclass_receives_only_set_arguments(posts):
    new = KwargsClient(dict(METADATA))
    new.report_complete(0.5)
    new.report_complete(0.5, stop_reason="agent_done", diagnostics={"k": 1})
    new.report_error("", stop_reason=None)
    assert new.calls == [
        ("complete_rollout", "ready", {}),
        ("update_reward", 0.5, {}),
        ("complete_rollout", "ready", {"stop_reason": "agent_done"}),
        ("update_reward", 0.5, {"diagnostics": {"k": "1"}}),
        ("complete_rollout", "failed", {}),
    ]


def test_accepted_kwargs_drops_optional_for_uninspectable_callables(monkeypatch, caplog):
    def no_signature(method):
        raise ValueError("no signature found")

    # Some callables (e.g. certain builtins) have no retrievable signature: without
    # it the optional arguments cannot be known to be accepted, so none is passed.
    monkeypatch.setattr(feedback_module.inspect, "signature", no_signature)
    kwargs = {"stop_reason": "error"}
    assert feedback_module._accepted_kwargs(lambda **kw: None, kwargs) == {}
    assert (
        "Overridden method has no readable signature; sending the report without stop_reason"
        in caplog.messages
    )


# ---------------------------------------------------------------------------
# Backward compatibility: calls written for the old signatures send the old bodies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda c: c.complete_rollout(), [("/complete-rollout", {"Status": "ready"})]),
        (lambda c: c.complete_rollout("failed"), [("/complete-rollout", {"Status": "failed"})]),
        (
            lambda c: c.complete_rollout(status="failed"),
            [("/complete-rollout", {"Status": "failed"})],
        ),
        (lambda c: c.update_reward(0.5), [("/update-reward", {"Rewards": [0.5]})]),
        (lambda c: c.update_reward([1, 2]), [("/update-reward", {"Rewards": [1, 2]})]),
        (
            lambda c: c.report_complete(0.9),
            [("/complete-rollout", {"Status": "ready"}), ("/update-reward", {"Rewards": [0.9]})],
        ),
        (
            lambda c: c.report_complete(reward=0.9),
            [("/complete-rollout", {"Status": "ready"}), ("/update-reward", {"Rewards": [0.9]})],
        ),
    ],
)
def test_old_calls_send_old_bodies(client, posts, call, expected):
    call(client)
    assert posts == [(path, {**IDENTITY, **body}) for path, body in expected]


# Raw bodies the pre-change client sent (json.dumps with default separators). The
# client now also sends a ClientToken (a deliberate change), so the bodies must be
# byte-identical to these once that one member is removed.
_OLD_READY = '{"JobArn": "test-job", "TrajectoryId": "test-rollout", "Status": "ready"}'
_OLD_FAILED = '{"JobArn": "test-job", "TrajectoryId": "test-rollout", "Status": "failed"}'


def _old_reward(rewards):
    return '{"JobArn": "test-job", "TrajectoryId": "test-rollout", "Rewards": ' + rewards + "}"


@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda c: c.complete_rollout(), [("/complete-rollout", _OLD_READY)]),
        (lambda c: c.complete_rollout("failed"), [("/complete-rollout", _OLD_FAILED)]),
        (lambda c: c.update_reward(0.5), [("/update-reward", _old_reward("[0.5]"))]),
        (lambda c: c.update_reward([1, 2.5]), [("/update-reward", _old_reward("[1, 2.5]"))]),
        (
            lambda c: c.report_complete(0.9),
            [("/complete-rollout", _OLD_READY), ("/update-reward", _old_reward("[0.9]"))],
        ),
        (
            lambda c: c.report_error("x", stop_reason=None),
            [("/complete-rollout", _OLD_FAILED[:-1] + ', "ErrorMessage": "x"}')],
        ),
    ],
)
def test_old_calls_send_byte_identical_bodies(client, raw_posts, call, expected):
    call(client)
    assert [(path, _strip_client_token(body)) for path, body in raw_posts] == expected


def test_report_error_reward_is_ignored_with_a_warning(client, monkeypatch, raw_posts, caplog):
    def fail_completion(*args, **kwargs):
        raise RuntimeError("unreachable")

    monkeypatch.setattr(client, "complete_rollout", fail_completion)
    client.report_error("x", 0.3)
    assert raw_posts == []
    assert any("reward is not sent" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.report_error("x"),
        lambda c: c.report_error("x", 0.3),
        lambda c: c.report_error(error="x", reward=0.3),
    ],
)
def test_old_report_error_calls(client, posts, call):
    # report_error now also sends the default StopReason and the error text, and no
    # reward: the service rejects a reward for a trajectory that is already failed.
    call(client)
    assert posts == [
        (
            "/complete-rollout",
            {**IDENTITY, "Status": "failed", "StopReason": "error", "ErrorMessage": "x"},
        ),
    ]


# ---------------------------------------------------------------------------
# Secrets never reach the logs
# ---------------------------------------------------------------------------


@pytest.fixture
def debug_logs(caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="sagemaker.train.rft.feedback")
    return caplog


def test_report_error_does_not_log_error_text(client, posts, debug_logs):
    client.report_error(SECRET_ERROR)
    assert posts[0][1]["ErrorMessage"] == SECRET_ERROR
    assert any("error_length=%d" in str(r.msg) for r in debug_logs.records)
    _assert_not_logged(debug_logs, SECRET_ERROR)


def test_complete_rollout_does_not_log_error_text(client, posts, debug_logs):
    client.complete_rollout(status="failed", error_message=SECRET_ERROR)
    assert debug_logs.records
    _assert_not_logged(debug_logs, SECRET_ERROR)


def test_report_complete_does_not_log_diagnostics(client, posts, debug_logs):
    client.report_complete(0.5, stop_reason="agent_done", diagnostics={SECRET_KEY: SECRET_VALUE})
    assert posts[1][1]["Diagnostics"] == {SECRET_KEY: SECRET_VALUE}
    assert debug_logs.records
    _assert_not_logged(debug_logs, SECRET_KEY, SECRET_VALUE)


def test_secrets_not_logged_when_post_fails(client, monkeypatch, debug_logs):
    _raise_with(monkeypatch, "500 Internal Server Error")
    client.report_error(SECRET_ERROR)  # Never raises.
    with pytest.raises(RuntimeError):
        client.update_reward(0.5, diagnostics={SECRET_KEY: SECRET_VALUE})
    _assert_not_logged(debug_logs, SECRET_ERROR, SECRET_KEY, SECRET_VALUE)


def test_secrets_not_logged_when_post_is_swallowed(client, monkeypatch, debug_logs):
    _raise_service_error(monkeypatch, 404, "ResourceNotFoundException", SECRET_VALUE)
    client.report_error(SECRET_ERROR)
    client.report_complete(0.5, diagnostics={SECRET_KEY: SECRET_VALUE})
    _assert_not_logged(debug_logs, SECRET_ERROR, SECRET_KEY, SECRET_VALUE)


# ---------------------------------------------------------------------------
# Existing error swallowing still works with the new params
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status_code, code, message",
    [
        pytest.param(
            404,
            "ResourceNotFoundException",
            "Trajectory test-rollout not found for account 123456789012",
            id="not-found",
        ),
        pytest.param(404, None, None, id="not-found-without-body"),
        pytest.param(400, "ValidationException", ALREADY_FAILED_MESSAGE, id="already-processed"),
    ],
)
def test_swallowed_errors_with_new_params(client, monkeypatch, status_code, code, message):
    _raise_service_error(monkeypatch, status_code, code, message)
    client.complete_rollout(status="failed", stop_reason="error", error_message="boom")
    client.update_reward(0.5, diagnostics={"k": 1})
    client.report_complete(0.5, stop_reason="agent_done", diagnostics={"k": 1})
    client.report_error("boom", stop_reason="timeout")


def test_other_errors_propagate_with_new_params(client, monkeypatch):
    _raise_with(monkeypatch, "500 Internal Server Error")
    with pytest.raises(RuntimeError):
        client.complete_rollout(stop_reason="agent_done")
    with pytest.raises(RuntimeError):
        client.update_reward(0.5, diagnostics={"k": 1})
    with pytest.raises(RuntimeError):
        client.report_complete(0.5, stop_reason="agent_done")


# ---------------------------------------------------------------------------
# Construction and transport (unchanged behavior)
# ---------------------------------------------------------------------------


def test_stage_endpoint(monkeypatch):
    monkeypatch.delenv("RFT_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("RFT_STAGE", "beta")
    feedback = RolloutFeedbackClient({**METADATA, "region": "us-west-2"})
    assert feedback._endpoint == "https://job-runtime.beta.sagemaker.us-west-2.api.aws"


def test_accepts_rollout_metadata(posts):
    metadata = RolloutMetadata(
        job_arn="test-job",
        trajectory_id="test-rollout",
        endpoint="https://job-runtime.sagemaker.us-east-1.api.aws/",
        region="us-east-1",
    )
    feedback = RolloutFeedbackClient(metadata)
    assert feedback._endpoint == "https://job-runtime.sagemaker.us-east-1.api.aws"
    feedback.complete_rollout(stop_reason="max_turns")
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready", "StopReason": "max_turns"})
    ]


def test_rejects_non_dict_metadata():
    with pytest.raises(TypeError, match="metadata must be a dict or RolloutMetadata"):
        RolloutFeedbackClient(["not", "a", "dict"])


class _Response:
    def __init__(self, status_code, text="", headers=None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(f"{self.status_code} Client Error")


def _serve(monkeypatch, response):
    """Make req_lib.post return ``response`` and record what was sent."""
    sent = {}

    def post(url, headers, data, timeout, allow_redirects=True):
        sent.update(
            url=url,
            headers=headers,
            body=json.loads(data),
            timeout=timeout,
            allow_redirects=allow_redirects,
        )
        return response

    monkeypatch.setattr(feedback_module, "generate_token", lambda region: "token")
    monkeypatch.setattr(feedback_module.req_lib, "post", post)
    return sent


@pytest.mark.parametrize("status_code", [200, 400])
def test_bearer_post_sends_body_with_bearer_token(client, monkeypatch, status_code):
    sent = _serve(monkeypatch, _Response(status_code, '{"__type": "ValidationException"}'))
    if status_code == 200:
        client.complete_rollout(stop_reason="agent_done")
    else:
        with pytest.raises(RuntimeError, match="400"):
            client.complete_rollout(stop_reason="agent_done")
    assert sent["url"].endswith("/complete-rollout")
    assert sent["headers"]["Authorization"] == "Bearer token"
    assert sent["body"]["StopReason"] == "agent_done"
    assert sent["timeout"] == (5.0, 25.0)
    assert sent["allow_redirects"] is False


@pytest.mark.parametrize(
    "text, headers, code",
    [
        pytest.param(
            json.dumps({"__type": "ValidationException", "message": SECRET_VALUE}),
            {},
            "ValidationException",
            id="body-type",
        ),
        pytest.param(
            json.dumps({"__type": "com.amazon.rft#ConflictException", "message": SECRET_VALUE}),
            {},
            "ConflictException",
            id="body-namespaced-type",
        ),
        pytest.param(
            SECRET_VALUE,
            {"x-amzn-ErrorType": "ThrottlingException:http://example.com/"},
            "ThrottlingException",
            id="header",
        ),
        pytest.param(
            json.dumps({"message": SECRET_VALUE}),
            {"x-amzn-ErrorType": "ValidationException"},
            "ValidationException",
            id="body-without-type-uses-header",
        ),
        pytest.param(json.dumps([SECRET_VALUE]), {}, "unknown", id="non-object-body"),
        pytest.param(SECRET_VALUE, {}, "unknown", id="non-json-body"),
        pytest.param(json.dumps({"__type": ":"}), {}, "unknown", id="empty-code"),
        pytest.param(json.dumps({"__type": "E" * 300}), {}, "E" * 128, id="long-code-cut"),
    ],
)
def test_non_200_logs_only_error_code(client, monkeypatch, debug_logs, text, headers, code):
    _serve(monkeypatch, _Response(400, text, headers))
    with pytest.raises(RuntimeError):
        client.update_reward(0.5)
    messages = [r.getMessage() for r in debug_logs.records]
    assert f"Failed /update-reward: status=400 error_code={code}" in messages
    _assert_not_logged(debug_logs, SECRET_VALUE)


def test_failed_post_logs_only_exception_type(client, monkeypatch, debug_logs):
    def fail_token(region):
        raise RuntimeError(f"token failure {SECRET_VALUE}")

    monkeypatch.setattr(feedback_module, "generate_token", fail_token)
    with pytest.raises(RuntimeError, match=SECRET_VALUE):
        client.update_reward(0.5)
    assert "Failed /update-reward: error_type=RuntimeError" in debug_logs.messages
    _assert_not_logged(debug_logs, SECRET_VALUE)


def test_utf16_len_counts_lone_surrogate_as_one_unit():
    assert feedback_module._utf16_len("a\ud800b") == 3
    assert feedback_module._utf16_len(ASTRAL) == 2


# ---------------------------------------------------------------------------
# Non-string stop_reason (including unhashable values)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stop_reason", [[], {}, ["error"], 1], ids=["list", "dict", "list1", "int"]
)
def test_complete_rollout_rejects_non_str_stop_reason(client, posts, stop_reason):
    with pytest.raises(ValueError, match="stop_reason must be a str or None") as excinfo:
        client.complete_rollout(stop_reason=stop_reason)
    assert type(stop_reason).__name__ in str(excinfo.value)
    assert posts == []


@pytest.mark.parametrize("stop_reason", [[], {}], ids=["list", "dict"])
def test_report_error_drops_unhashable_stop_reason(client, posts, debug_logs, stop_reason):
    client.report_error("boom", reward=0.3, stop_reason=stop_reason)
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "failed", "ErrorMessage": "boom"}),
    ]
    assert any("Dropping invalid stop_reason" in r.getMessage() for r in debug_logs.records)


@pytest.mark.parametrize("stop_reason", [[], {}], ids=["list", "dict"])
def test_report_complete_drops_unhashable_stop_reason(client, posts, stop_reason):
    client.report_complete(0.5, stop_reason=stop_reason, diagnostics={"k": 1})
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "ready"}),
        ("/update-reward", {**IDENTITY, "Rewards": [0.5], "Diagnostics": {"k": "1"}}),
    ]


def test_sanitize_stop_reason_catches_type_error(monkeypatch):
    def unhashable(stop_reason):
        raise TypeError("unhashable type")

    monkeypatch.setattr(feedback_module, "_validate_stop_reason", unhashable)
    assert feedback_module._sanitize_stop_reason("error") is None


# ---------------------------------------------------------------------------
# Overrides that hide their signature behind a decorator without functools.wraps
# ---------------------------------------------------------------------------


def _no_wraps(func):
    """Decorate without functools.wraps, so the signature reads (*args, **kwargs)."""

    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper


class HiddenSignatureClient(RolloutFeedbackClient):
    """Old-style overrides whose signatures are hidden by a decorator."""

    def __init__(self, metadata):
        super().__init__(metadata)
        self.calls = []

    @_no_wraps
    def complete_rollout(self, status="ready"):
        self.calls.append(("complete_rollout", status))

    @_no_wraps
    def update_reward(self, reward):
        self.calls.append(("update_reward", reward))


_HIDDEN = "Overridden method hides its signature (no named parameters); sending the report without "


def test_hidden_signature_report_complete_drops_extras_up_front(posts, debug_logs):
    hidden = HiddenSignatureClient(dict(METADATA))
    hidden.report_complete(0.7, stop_reason="agent_done", diagnostics={SECRET_KEY: SECRET_VALUE})
    assert hidden.calls == [("complete_rollout", "ready"), ("update_reward", 0.7)]
    messages = [r.getMessage() for r in debug_logs.records]
    assert _HIDDEN + "stop_reason" in messages
    assert _HIDDEN + "diagnostics" in messages
    _assert_not_logged(debug_logs, SECRET_KEY, SECRET_VALUE)


def test_hidden_signature_report_error_drops_extras_up_front(posts, debug_logs):
    hidden = HiddenSignatureClient(dict(METADATA))
    hidden.report_error(SECRET_ERROR, reward=0.2)
    assert hidden.calls == [("complete_rollout", "failed")]
    assert _HIDDEN + "error_message, stop_reason" in debug_logs.messages
    assert not [r for r in debug_logs.records if r.levelno >= logging.ERROR and "failed" in r.msg]
    _assert_not_logged(debug_logs, SECRET_ERROR)


def test_hidden_signature_report_error_drops_error_message_up_front(posts, debug_logs):
    hidden = HiddenSignatureClient(dict(METADATA))
    hidden.report_error(SECRET_ERROR, stop_reason=None)
    assert hidden.calls == [("complete_rollout", "failed")]
    assert _HIDDEN + "error_message" in debug_logs.messages
    assert posts == []
    _assert_not_logged(debug_logs, SECRET_ERROR)


def test_hidden_signature_without_extras_is_called_once(posts):
    hidden = HiddenSignatureClient(dict(METADATA))
    hidden.report_complete(0.5)
    assert hidden.calls == [("complete_rollout", "ready"), ("update_reward", 0.5)]


def test_hidden_signature_is_called_once_and_its_type_error_propagates(posts):
    attempts = []

    @_no_wraps
    def always_rejects(*args, **kwargs):
        attempts.append(kwargs)
        raise TypeError("f() got an unexpected keyword argument 'stop_reason'")

    with pytest.raises(TypeError):
        feedback_module._call_with_optional_kwargs(
            always_rejects, {"stop_reason": "error"}, status="ready"
        )
    # The optional argument is dropped before the call, and the call is never repeated.
    assert attempts == [{"status": "ready"}]


def test_unrelated_type_error_is_not_retried(client, monkeypatch, debug_logs):
    attempts = []

    def broken(self, path, body):
        attempts.append(path)
        raise TypeError("unsupported operand type(s)")

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", broken)
    with pytest.raises(TypeError):
        client.report_complete(0.5, stop_reason="agent_done")
    assert attempts == ["/complete-rollout"]
    client.report_error("boom")
    assert attempts == ["/complete-rollout", "/complete-rollout"]


def _injects_stop_reason(func):
    """Decorate without functools.wraps, recording each call and passing stop_reason itself.

    A caller that also passes stop_reason gets a real "got multiple values for
    keyword argument 'stop_reason'" TypeError from the wrapper.
    """

    def wrapper(self, *args, **kwargs):
        self.attempts.append(kwargs)
        return func(self, *args, stop_reason="from_decorator", **kwargs)

    return wrapper


class MultipleValuesClient(RolloutFeedbackClient):
    """Override whose decorator already supplies stop_reason."""

    def __init__(self, metadata):
        super().__init__(metadata)
        self.attempts = []

    @_injects_stop_reason
    def complete_rollout(self, status="ready", stop_reason=None):
        """Never reached when the caller also passes stop_reason."""


def test_call_with_optional_kwargs_never_passes_extras_to_a_hidden_signature(debug_logs):
    attempts = []

    def target(status, stop_reason):
        attempts.append((status, stop_reason))

    def hidden(*args, **kwargs):
        return target(*args, stop_reason="from_decorator", **kwargs)

    # Passing stop_reason here would fail with "got multiple values"; it is dropped first.
    feedback_module._call_with_optional_kwargs(
        hidden, {"stop_reason": "agent_done"}, status="ready"
    )
    assert attempts == [("ready", "from_decorator")]
    assert _HIDDEN + "stop_reason" in debug_logs.messages


def test_report_complete_with_injecting_decorator_is_called_once(posts, debug_logs):
    hidden = MultipleValuesClient(dict(METADATA))
    hidden.report_complete(0.5, stop_reason="agent_done")
    assert hidden.attempts == [{"status": "ready"}]
    assert _HIDDEN + "stop_reason" in debug_logs.messages


def test_report_error_with_injecting_decorator_is_called_once(posts, debug_logs):
    hidden = MultipleValuesClient(dict(METADATA))
    hidden.report_error(SECRET_ERROR, reward=0.1)
    assert hidden.attempts == [{"status": "failed"}]
    assert not [r for r in debug_logs.records if r.levelno == logging.ERROR and "failed" in r.msg]
    _assert_not_logged(debug_logs, SECRET_ERROR)


class ForwardingClient(RolloutFeedbackClient):
    """Override that sends the completion, then fails in a helper that rejects the extras."""

    def complete_rollout(self, status="ready", **kwargs):
        super().complete_rollout(status)
        self._legacy_hook(**kwargs)

    def _legacy_hook(self):
        """Accepts no arguments, so any forwarded keyword raises TypeError."""


def test_type_error_after_a_post_does_not_send_a_duplicate(posts, debug_logs):
    forwarding = ForwardingClient(dict(METADATA))
    with pytest.raises(TypeError, match="unexpected keyword argument 'stop_reason'"):
        forwarding.report_complete(0.5, stop_reason="agent_done")
    # The completion was sent exactly once: the TypeError raised after it is not retried.
    assert posts == [("/complete-rollout", {**IDENTITY, "Status": "ready"})]
    assert not [m for m in debug_logs.messages if "retrying" in m]


def test_accepted_kwargs_drops_extras_that_do_not_bind(caplog):
    def update_reward(diagnostics, reward=None):
        """The positional reward would also bind to diagnostics."""

    assert feedback_module._accepted_kwargs(update_reward, {"diagnostics": {"k": "1"}}, 0.5) == {}
    assert (
        "Overridden method does not bind the optional arguments; sending the report without "
        "diagnostics" in caplog.messages
    )


def test_accepted_kwargs_keeps_extras_that_bind():
    def complete_rollout(status="ready", stop_reason=None):
        """New-style signature."""

    optional = {"stop_reason": "agent_done"}
    assert feedback_module._accepted_kwargs(complete_rollout, optional, status="ready") == optional


# ---------------------------------------------------------------------------
# report_error logs swallowed failures at ERROR level, by type and location only
# ---------------------------------------------------------------------------


def test_report_error_logs_swallowed_failures_at_error_level(client, monkeypatch, debug_logs):
    _raise_with(monkeypatch, f"500 {SECRET_VALUE}")
    client.report_error(SECRET_ERROR)
    errors = [
        r.getMessage()
        for r in debug_logs.records
        if r.levelno == logging.ERROR and r.getMessage().startswith("report_error:")
    ]
    assert len(errors) == 1
    pattern = r"\(RuntimeError at test_rft_feedback\.py:\d+\)"
    assert re.search(r"complete_rollout failed for trajectory test-rollout " + pattern, errors[0])
    _assert_not_logged(debug_logs, SECRET_ERROR, SECRET_VALUE)


def test_report_error_lets_keyboard_interrupt_propagate(client, monkeypatch):
    def interrupt(self, path, body):
        raise KeyboardInterrupt

    monkeypatch.setattr(RolloutFeedbackClient, "_bearer_post", interrupt)
    with pytest.raises(KeyboardInterrupt):
        client.report_error("boom")


def test_exception_origin_without_traceback():
    assert feedback_module._exception_origin(RuntimeError("never raised")) == "unknown"


# ---------------------------------------------------------------------------
# Lone surrogates are replaced before sending
# ---------------------------------------------------------------------------

HIGH_SURROGATE = "\ud83d"
LOW_SURROGATE = "\ude00"


def _assert_valid_ascii_body(raw_posts):
    """Every body is pure ASCII and decodes to valid (encodable) Unicode."""
    for _, body in raw_posts:
        assert body.isascii()
        json.dumps(json.loads(body), ensure_ascii=False).encode("utf-8")


def test_split_surrogate_pair_in_error_message_is_joined(client, raw_posts):
    client.report_error("x" + HIGH_SURROGATE + LOW_SURROGATE)
    assert json.loads(raw_posts[0][1])["ErrorMessage"] == "x" + ASTRAL
    _assert_valid_ascii_body(raw_posts)


def test_lone_surrogate_in_error_message_is_replaced(client, raw_posts):
    client.report_error("a\ud800b")
    assert json.loads(raw_posts[0][1])["ErrorMessage"] == "a\ufffdb"
    _assert_valid_ascii_body(raw_posts)


def test_split_pair_is_joined_before_truncation(client, posts):
    limit = feedback_module._MAX_ERROR_MESSAGE_LENGTH
    client.report_error("a" * (limit - 1) + HIGH_SURROGATE + LOW_SURROGATE)
    # The joined emoji needs two units but only one is left, so it is dropped whole.
    assert posts[0][1]["ErrorMessage"] == "a" * (limit - 1)


def test_surrogates_in_diagnostics_are_replaced(client, raw_posts):
    client.update_reward(
        0.5,
        diagnostics={
            "k" + HIGH_SURROGATE + LOW_SURROGATE: "v" + HIGH_SURROGATE + LOW_SURROGATE,
            "lone\ud800": "\udfff",
            "nested": {"key\ud800": ["\ud800"]},
        },
    )
    assert json.loads(raw_posts[0][1])["Diagnostics"] == {
        "k" + ASTRAL: "v" + ASTRAL,
        "lone\ufffd": "\ufffd",
        "nested": json.dumps({"key\ufffd": ["\ufffd"]}, ensure_ascii=False),
    }
    _assert_valid_ascii_body(raw_posts)


def test_report_complete_replaces_surrogates_in_diagnostics(client, posts):
    client.report_complete(0.5, diagnostics={"k\ud800": "v" + HIGH_SURROGATE + LOW_SURROGATE})
    assert posts[1][1]["Diagnostics"] == {"k\ufffd": "v" + ASTRAL}


def test_surrogate_lengths_still_limited(client, posts):
    key_limit = feedback_module._MAX_REWARD_DIAGNOSTICS_KEY_LENGTH
    value_limit = feedback_module._MAX_REWARD_DIAGNOSTICS_VALUE_LENGTH
    pair = HIGH_SURROGATE + LOW_SURROGATE
    # A joined pair counts two units, a replaced lone surrogate one.
    client.update_reward(
        0.5,
        diagnostics={pair * (key_limit // 2): "\ud800" * value_limit},
    )
    assert posts[0][1]["Diagnostics"] == {ASTRAL * (key_limit // 2): "\ufffd" * value_limit}
    with pytest.raises(ValueError, match="key length"):
        client.update_reward(0.5, diagnostics={pair * (key_limit // 2) + "\ud800": "v"})
    with pytest.raises(ValueError, match="value must be at most"):
        client.update_reward(0.5, diagnostics={"k": pair * (value_limit // 2) + "\ud800"})


def test_replace_lone_surrogates_keeps_valid_text():
    text = "plain ascii, café, " + ASTRAL
    assert feedback_module._replace_lone_surrogates(text) == text
    assert feedback_module._replace_lone_surrogates("") == ""


# ---------------------------------------------------------------------------
# Deeply nested diagnostics values
# ---------------------------------------------------------------------------


# Deeper than both sys.getrecursionlimit() and the separate C-level limit that
# Python 3.12+ applies to the C JSON encoder.
_NESTING_DEPTH = max(100_000, sys.getrecursionlimit() + 100)


def _deeply_nested_list():
    value = []
    for _ in range(_NESTING_DEPTH):
        value = [value]
    return value


def test_deeply_nested_value_raises_value_error(client, posts):
    with pytest.raises(ValueError, match="diagnostics entry 0: value is not JSON-serializable"):
        client.update_reward(0.5, diagnostics={"deep": _deeply_nested_list()})
    assert posts == []


def test_report_complete_drops_deeply_nested_value(client, posts):
    client.report_complete(0.5, diagnostics={"deep": _deeply_nested_list(), "k": 1})
    assert posts[1] == (
        "/update-reward",
        {**IDENTITY, "Rewards": [0.5], "Diagnostics": {"k": "1"}},
    )


# ---------------------------------------------------------------------------
# _bearer_post retries and ClientToken
# ---------------------------------------------------------------------------

SECRET_RESPONSE = "secret-response-5d2b7e90"
SECRET_TRANSPORT = "secret-transport-1c8f3a47"


class _HttpResponse:
    """A response whose raise_for_status() raises requests.HTTPError like requests does."""

    def __init__(self, status_code, text=SECRET_RESPONSE, headers=None):
        self.status_code = status_code
        self.text = text
        self.headers = dict(headers or {})
        self.closed = False

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code != 200:
            raise feedback_module.req_lib.HTTPError(
                f"{self.status_code} Error: {SECRET_RESPONSE}", response=self
            )

    def close(self):
        self.closed = True


class _Slow:
    """An outcome that takes ``seconds`` of the fake clock before it is served."""

    def __init__(self, outcome, seconds):
        self.outcome = outcome
        self.seconds = seconds


class _Transport:
    """Serves a scripted sequence of outcomes to req_lib.post and records each attempt.

    Each outcome is a status code (served as an _HttpResponse), a (status code,
    headers) pair, an exception instance (raised by post), or a _Slow wrapping
    one of these. Tokens are "token-1", "token-2", ... per call. With
    ``fake_clock=True``, time.monotonic reads a fake clock that only sleeps and
    _Slow outcomes advance.
    """

    def __init__(self, monkeypatch, outcomes, uniform=lambda low, high: high, fake_clock=False):
        self.outcomes = list(outcomes)
        self.requests = []
        self.responses = []
        self.sleeps = []
        self.uniform_calls = []
        self.token_calls = 0
        self.now = 1000.0
        self._uniform = uniform
        monkeypatch.setattr(feedback_module, "generate_token", self._token)
        monkeypatch.setattr(feedback_module.req_lib, "post", self._post)
        monkeypatch.setattr(feedback_module.time, "sleep", self._sleep)
        monkeypatch.setattr(feedback_module.random, "uniform", self._record_uniform)
        if fake_clock:
            monkeypatch.setattr(feedback_module.time, "monotonic", lambda: self.now)

    def _sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def _token(self, region):
        self.token_calls += 1
        return f"token-{self.token_calls}"

    def _record_uniform(self, low, high):
        self.uniform_calls.append((low, high))
        return self._uniform(low, high)

    def _post(self, url, headers, data, timeout, allow_redirects=True):
        self.requests.append(
            {
                "url": url,
                "headers": headers,
                "data": data,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, _Slow):
            self.now += outcome.seconds
            outcome = outcome.outcome
        if isinstance(outcome, BaseException):
            raise outcome
        status, response_headers = outcome if isinstance(outcome, tuple) else (outcome, None)
        response = _HttpResponse(status, headers=response_headers)
        self.responses.append(response)
        return response

    @property
    def paths(self):
        return [r["url"].rsplit("/", 1)[1] for r in self.requests]

    @property
    def client_tokens(self):
        return [json.loads(r["data"])["ClientToken"] for r in self.requests]


@pytest.fixture
def transport(monkeypatch):
    """Factory for a _Transport serving the given outcomes; time.sleep never really sleeps."""
    return lambda outcomes, **kwargs: _Transport(monkeypatch, outcomes, **kwargs)


def _retry_messages(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Retrying ")]


def test_retry_policy_constants():
    assert feedback_module._MAX_ATTEMPTS == 3
    assert feedback_module._RETRYABLE_STATUS_CODES == frozenset({429, 500, 502, 503, 504})
    assert feedback_module._REQUEST_DEADLINE_SECONDS == 60.0
    assert feedback_module._MIN_ATTEMPT_SECONDS == 1.0
    assert feedback_module._CONNECT_TIMEOUT_SECONDS == 5.0
    assert feedback_module._READ_TIMEOUT_SECONDS == 25.0


@pytest.mark.parametrize(
    "outcomes",
    [
        pytest.param([500, 200], id="500-then-200"),
        pytest.param([503, 200], id="503-then-200"),
        pytest.param([429, 200], id="429-then-200"),
        pytest.param([500, 503, 200], id="500-503-then-200"),
        pytest.param([429, 429, 200], id="429-429-then-200"),
    ],
)
def test_bearer_post_retries_then_succeeds(client, transport, debug_logs, outcomes):
    served = transport(outcomes)
    client._bearer_post("/complete-rollout", "{}")
    assert len(served.requests) == len(outcomes)
    assert served.outcomes == []
    assert len(served.sleeps) == len(outcomes) - 1
    # Every retried response is closed; the final successful one is left to the caller.
    assert [r.closed for r in served.responses] == [True] * (len(outcomes) - 1) + [False]
    assert _retry_messages(debug_logs) == [
        f"Retrying /complete-rollout: attempt={n}/3 status={status}"
        for n, status in enumerate(outcomes[:-1], start=1)
    ]


@pytest.mark.parametrize("call", ["complete_rollout", "update_reward"])
def test_public_calls_retry_then_succeed(client, transport, call):
    served = transport([503, 200])
    if call == "complete_rollout":
        client.complete_rollout(stop_reason="agent_done")
    else:
        client.update_reward(0.5)
    assert len(served.requests) == 2


def test_report_complete_retries_each_request(client, transport):
    served = transport([500, 200, 429, 200])
    client.report_complete(0.5, stop_reason="agent_done")
    assert served.paths == [
        "complete-rollout",
        "complete-rollout",
        "update-reward",
        "update-reward",
    ]


@pytest.mark.parametrize("status", [500, 502, 503, 504, 429])
def test_bearer_post_raises_http_error_after_three_attempts(client, transport, debug_logs, status):
    served = transport([status] * 3)
    with pytest.raises(feedback_module.req_lib.HTTPError) as excinfo:
        client._bearer_post("/update-reward", "{}")
    assert isinstance(excinfo.value, feedback_module.RolloutFeedbackHTTPError)
    assert excinfo.value.status_code == status
    assert excinfo.value.response is served.responses[-1]
    assert len(served.requests) == 3
    assert len(served.sleeps) == 2
    # The last response is not retried, so it is not closed by the retry path.
    assert [r.closed for r in served.responses] == [True, True, False]
    messages = [r.getMessage() for r in debug_logs.records]
    assert f"Failed /update-reward: status={status} error_code=unknown" in messages
    assert "Failed /update-reward: error_type=RolloutFeedbackHTTPError" in messages
    assert _retry_messages(debug_logs) == [
        f"Retrying /update-reward: attempt=1/3 status={status}",
        f"Retrying /update-reward: attempt=2/3 status={status}",
    ]


@pytest.mark.parametrize("call", ["complete_rollout", "update_reward"])
def test_public_calls_raise_after_retries_exhausted(client, transport, call):
    served = transport([500] * 3)
    with pytest.raises(feedback_module.req_lib.HTTPError):
        if call == "complete_rollout":
            client.complete_rollout(stop_reason="agent_done")
        else:
            client.update_reward(0.5)
    assert len(served.requests) == 3


def test_report_complete_raises_after_retries_exhausted(client, transport):
    served = transport([500] * 3)
    with pytest.raises(feedback_module.req_lib.HTTPError):
        client.report_complete(0.5, stop_reason="agent_done")
    # The completion failed, so no reward request was sent.
    assert served.paths == ["complete-rollout"] * 3


@pytest.mark.parametrize("status", [500, 429])
def test_report_error_swallows_exhausted_retries(client, transport, debug_logs, status):
    served = transport([status] * 3)
    client.report_error("boom")  # Never raises.
    assert served.paths == ["complete-rollout"] * 3
    errors = [r.getMessage() for r in debug_logs.records if r.levelno == logging.ERROR]
    assert any(
        m.startswith("report_error: complete_rollout failed") and "HTTPError" in m for m in errors
    )


def test_report_error_sends_no_reward_after_exhausted_completion(client, transport):
    served = transport([503, 503, 503])
    client.report_error("boom", reward=0.25)
    assert served.paths == ["complete-rollout"] * 3


@pytest.mark.parametrize("status", [400, 403, 404, 409, 501, 505])
def test_bearer_post_does_not_retry_other_statuses(client, transport, debug_logs, status):
    served = transport([status])
    with pytest.raises(feedback_module.req_lib.HTTPError):
        client._bearer_post("/update-reward", "{}")
    assert len(served.requests) == 1
    assert served.sleeps == []
    assert served.uniform_calls == []
    assert served.responses[0].closed is False
    assert _retry_messages(debug_logs) == []


@pytest.mark.parametrize("call", ["complete_rollout", "update_reward"])
def test_404_is_not_retried_and_still_swallowed(client, transport, debug_logs, call):
    served = transport([404])
    if call == "complete_rollout":
        client.complete_rollout(stop_reason="agent_done")
        expected = "CompleteRollout 404: trajectory test-rollout not found"
    else:
        client.update_reward(0.5)
        expected = "UpdateReward 404: trajectory test-rollout not found"
    assert len(served.requests) == 1
    assert expected in [r.getMessage() for r in debug_logs.records]


def _client_token(raw_body):
    token = json.loads(raw_body)["ClientToken"]
    parsed = uuid.UUID(token)
    assert parsed.version == 4 and str(parsed) == token
    return token


@pytest.mark.parametrize("call", ["complete_rollout", "update_reward"])
def test_client_token_reused_by_every_attempt(client, transport, call):
    served = transport([500, 503, 200])
    if call == "complete_rollout":
        client.complete_rollout(stop_reason="agent_done")
    else:
        client.update_reward(0.5, diagnostics={"k": 1})
    tokens = [_client_token(r["data"]) for r in served.requests]
    assert len(tokens) == 3 and len(set(tokens)) == 1
    # The body string itself is reused unchanged across attempts.
    assert len({r["data"] for r in served.requests}) == 1


@pytest.mark.parametrize("call", ["complete_rollout", "update_reward"])
def test_client_token_reused_after_transport_error(client, transport, call):
    served = transport([feedback_module.req_lib.exceptions.ConnectionError("reset"), 200])
    if call == "complete_rollout":
        client.complete_rollout(stop_reason="agent_done")
    else:
        client.update_reward(0.5)
    assert len(set(served.client_tokens)) == 1


def test_client_token_differs_between_logical_calls(client, transport):
    served = transport([200] * 4)
    client.complete_rollout(stop_reason="agent_done")
    client.complete_rollout(stop_reason="agent_done")
    client.update_reward(0.5)
    client.update_reward(0.5)
    tokens = [_client_token(r["data"]) for r in served.requests]
    assert len(set(tokens)) == 4


def test_report_complete_requests_have_different_client_tokens(client, transport):
    served = transport([500, 200, 200])
    client.report_complete(0.5, stop_reason="agent_done")
    tokens = [_client_token(r["data"]) for r in served.requests]
    assert tokens[0] == tokens[1] != tokens[2]


def test_report_error_requests_have_different_client_tokens(client, transport):
    served = transport([200, 200])
    client.report_error("boom")
    client.report_error("boom")
    first, second = (_client_token(r["data"]) for r in served.requests)
    assert first != second


def test_backoff_delays_are_bounded_by_three_seconds(client, transport):
    # uniform() returns its upper bound: the longest possible waits.
    served = transport([500, 500, 500])
    with pytest.raises(feedback_module.req_lib.HTTPError):
        client._bearer_post("/update-reward", "{}")
    assert served.uniform_calls == [(0, 1.0), (0, 2.0)]
    assert served.sleeps == [1.0, 2.0]
    assert sum(served.sleeps) <= 3.0


def test_backoff_uses_the_jittered_delay(client, transport):
    served = transport([503, 503, 200], uniform=lambda low, high: high / 4)
    client._bearer_post("/update-reward", "{}")
    assert served.uniform_calls == [(0, 1.0), (0, 2.0)]
    assert served.sleeps == [0.25, 0.5]


def test_no_sleep_after_final_attempt(client, transport):
    served = transport([feedback_module.req_lib.exceptions.Timeout("slow")] * 3)
    with pytest.raises(feedback_module.req_lib.exceptions.Timeout):
        client._bearer_post("/update-reward", "{}")
    # Three attempts, but only the two waits between them.
    assert len(served.requests) == 3
    assert served.sleeps == [1.0, 2.0]


def test_no_sleep_on_first_try_success(client, transport, debug_logs):
    served = transport([200])
    client._bearer_post("/update-reward", "{}")
    assert len(served.requests) == 1
    assert served.sleeps == []
    assert served.uniform_calls == []
    assert served.responses[0].closed is False
    assert _retry_messages(debug_logs) == []


@pytest.mark.parametrize(
    "attempt, cap",
    [(1, 1.0), (2, 2.0), (3, 2.0), (10, 2.0)],
)
def test_retry_delay_cap(monkeypatch, attempt, cap):
    calls = []
    monkeypatch.setattr(
        feedback_module.random, "uniform", lambda low, high: calls.append((low, high)) or high
    )
    assert feedback_module._retry_delay(attempt) == cap
    assert calls == [(0, cap)]


def test_retry_delay_stays_within_bounds():
    for attempt in (1, 2):
        cap = min(2.0, 2.0 ** (attempt - 1))
        for _ in range(50):
            assert 0 <= feedback_module._retry_delay(attempt) <= cap


_TRANSPORT_ERRORS = [
    pytest.param(feedback_module.req_lib.exceptions.ConnectionError, id="ConnectionError"),
    pytest.param(feedback_module.req_lib.exceptions.Timeout, id="Timeout"),
    pytest.param(feedback_module.req_lib.exceptions.ReadTimeout, id="ReadTimeout"),
    pytest.param(feedback_module.req_lib.exceptions.ConnectTimeout, id="ConnectTimeout"),
]


@pytest.mark.parametrize("error_type", _TRANSPORT_ERRORS)
def test_transport_error_is_retried_then_succeeds(client, transport, debug_logs, error_type):
    served = transport([error_type(SECRET_TRANSPORT), 200])
    client._bearer_post("/update-reward", "{}")
    assert len(served.requests) == 2
    assert served.sleeps == [1.0]
    assert _retry_messages(debug_logs) == [
        f"Retrying /update-reward: attempt=1/3 error_type={error_type.__name__}"
    ]


@pytest.mark.parametrize("error_type", _TRANSPORT_ERRORS)
def test_transport_error_reraised_after_three_attempts(client, transport, debug_logs, error_type):
    errors = [error_type(f"{SECRET_TRANSPORT}-{n}") for n in range(3)]
    served = transport(errors)
    with pytest.raises(error_type) as excinfo:
        client._bearer_post("/update-reward", "{}")
    # The original exception of the last attempt is re-raised, not wrapped.
    assert excinfo.value is errors[-1]
    assert len(served.requests) == 3
    assert served.sleeps == [1.0, 2.0]
    assert f"Failed /update-reward: error_type={error_type.__name__}" in debug_logs.messages


def test_mixed_transport_error_and_status_then_success(client, transport, debug_logs):
    served = transport([feedback_module.req_lib.exceptions.ConnectionError("x"), 429, 200])
    client._bearer_post("/complete-rollout", "{}")
    assert len(served.requests) == 3
    assert _retry_messages(debug_logs) == [
        "Retrying /complete-rollout: attempt=1/3 error_type=ConnectionError",
        "Retrying /complete-rollout: attempt=2/3 status=429",
    ]


def test_transport_error_on_last_attempt_after_status_retries(client, transport):
    timeout = feedback_module.req_lib.exceptions.Timeout("slow")
    served = transport([500, 503, timeout])
    with pytest.raises(feedback_module.req_lib.exceptions.Timeout) as excinfo:
        client._bearer_post("/complete-rollout", "{}")
    assert excinfo.value is timeout
    assert len(served.requests) == 3


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(ValueError(SECRET_TRANSPORT), id="ValueError"),
        pytest.param(RuntimeError(SECRET_TRANSPORT), id="RuntimeError"),
        pytest.param(
            feedback_module.req_lib.exceptions.InvalidURL(SECRET_TRANSPORT), id="InvalidURL"
        ),
        pytest.param(
            feedback_module.req_lib.exceptions.TooManyRedirects(SECRET_TRANSPORT),
            id="TooManyRedirects",
        ),
    ],
)
def test_non_transport_error_from_post_is_not_retried(client, transport, debug_logs, error):
    served = transport([error])
    with pytest.raises(type(error)) as excinfo:
        client._bearer_post("/update-reward", "{}")
    assert excinfo.value is error
    assert len(served.requests) == 1
    assert served.sleeps == []
    assert f"Failed /update-reward: error_type={type(error).__name__}" in debug_logs.messages
    assert _retry_messages(debug_logs) == []
    _assert_not_logged(debug_logs, SECRET_TRANSPORT)


def test_token_failure_is_not_retried(client, transport, monkeypatch, debug_logs):
    served = transport([200])
    token_calls = []

    def fail_token(region):
        token_calls.append(region)
        raise RuntimeError(SECRET_TRANSPORT)

    monkeypatch.setattr(feedback_module, "generate_token", fail_token)
    with pytest.raises(RuntimeError, match=SECRET_TRANSPORT):
        client._bearer_post("/update-reward", "{}")
    assert len(token_calls) == 1
    assert served.requests == []
    assert served.sleeps == []
    _assert_not_logged(debug_logs, SECRET_TRANSPORT)


def test_token_failure_on_retry_is_not_retried(client, transport, monkeypatch):
    served = transport([500, 200])
    calls = []

    def token_then_fail(region):
        calls.append(region)
        if len(calls) > 1:
            raise RuntimeError("token failure")
        return "token-1"

    monkeypatch.setattr(feedback_module, "generate_token", token_then_fail)
    with pytest.raises(RuntimeError, match="token failure"):
        client._bearer_post("/update-reward", "{}")
    assert len(calls) == 2
    assert len(served.requests) == 1
    assert served.sleeps == [1.0]


def test_fresh_token_for_every_attempt(client, transport):
    served = transport([500, feedback_module.req_lib.exceptions.ConnectionError("x"), 200])
    client._bearer_post("/update-reward", "{}")
    assert served.token_calls == 3
    assert [r["headers"]["Authorization"] for r in served.requests] == [
        "Bearer token-1",
        "Bearer token-2",
        "Bearer token-3",
    ]


def test_every_attempt_sends_the_same_request(client, transport):
    served = transport([429, 500, 200])
    client._bearer_post("/update-reward", '{"a": 1}')
    for request in served.requests:
        assert request["url"] == f"{client._endpoint}/update-reward"
        assert request["data"] == '{"a": 1}'
        assert request["timeout"] == (5.0, 25.0)
        assert request["headers"]["Content-Type"] == "application/json"


def test_token_region_is_passed_on_every_attempt(monkeypatch, transport):
    served = transport([503, 200])
    regions = []
    monkeypatch.setattr(
        feedback_module, "generate_token", lambda region: regions.append(region) or "t"
    )
    feedback = RolloutFeedbackClient({**METADATA, "region": "eu-west-1"})
    feedback._bearer_post("/update-reward", "{}")
    assert regions == ["eu-west-1", "eu-west-1"]
    assert len(served.requests) == 2


_RETRY_LOG = re.compile(
    r"^Retrying /(complete-rollout|update-reward): attempt=[12]/3 "
    r"(status=(429|500|503)|error_type=(ConnectionError|Timeout|ReadTimeout))$"
)


def _assert_transport_logs_omit(caplog, *secrets):
    """Assert no secret appears in the retry and failure records of _bearer_post."""
    transport_records = [
        r for r in caplog.records if r.getMessage().startswith(("Retrying ", "Failed "))
    ]
    assert transport_records
    for record in transport_records:
        for secret in secrets:
            assert secret not in record.getMessage()


def test_retry_logs_carry_no_body_text(client, transport, debug_logs):
    served = transport(
        [
            500,
            feedback_module.req_lib.exceptions.ReadTimeout(SECRET_TRANSPORT),
            503,
            429,
            feedback_module.req_lib.exceptions.ConnectionError(SECRET_TRANSPORT),
            500,
        ]
    )
    with pytest.raises(feedback_module.req_lib.HTTPError):
        client.complete_rollout(status="failed", stop_reason="error", error_message=SECRET_ERROR)
    with pytest.raises(feedback_module.req_lib.HTTPError):
        client.update_reward([0.123456789], diagnostics={SECRET_KEY: SECRET_VALUE})
    assert len(served.requests) == 6
    retries = _retry_messages(debug_logs)
    assert retries == [
        "Retrying /complete-rollout: attempt=1/3 status=500",
        "Retrying /complete-rollout: attempt=2/3 error_type=ReadTimeout",
        "Retrying /update-reward: attempt=1/3 status=429",
        "Retrying /update-reward: attempt=2/3 error_type=ConnectionError",
    ]
    assert all(_RETRY_LOG.match(m) for m in retries)
    _assert_not_logged(
        debug_logs,
        SECRET_RESPONSE,
        SECRET_TRANSPORT,
        SECRET_ERROR,
        SECRET_KEY,
        SECRET_VALUE,
        "token-",
    )
    # Reward values are logged by the UpdateReward summary line by design, but
    # never by the retry or failure records.
    _assert_transport_logs_omit(debug_logs, "0.123456789")


def test_report_error_retry_logs_carry_no_body_text(client, transport, debug_logs):
    transport(
        [
            feedback_module.req_lib.exceptions.ConnectionError(SECRET_TRANSPORT),
            503,
            500,
        ]
    )
    client.report_error(SECRET_ERROR, reward=0.987654321, stop_reason="timeout")
    assert len(_retry_messages(debug_logs)) == 2
    assert all(_RETRY_LOG.match(m) for m in _retry_messages(debug_logs))
    _assert_not_logged(debug_logs, SECRET_RESPONSE, SECRET_TRANSPORT, SECRET_ERROR, "token-")
    _assert_transport_logs_omit(debug_logs, "0.987654321")


def test_report_complete_retry_logs_carry_no_diagnostics(client, transport, debug_logs):
    transport([503, 200, feedback_module.req_lib.exceptions.Timeout(SECRET_TRANSPORT), 200])
    client.report_complete(0.5, stop_reason="agent_done", diagnostics={SECRET_KEY: SECRET_VALUE})
    assert _retry_messages(debug_logs) == [
        "Retrying /complete-rollout: attempt=1/3 status=503",
        "Retrying /update-reward: attempt=1/3 error_type=Timeout",
    ]
    _assert_not_logged(debug_logs, SECRET_RESPONSE, SECRET_TRANSPORT, SECRET_KEY, SECRET_VALUE)


# ---------------------------------------------------------------------------
# Request deadline, per-attempt timeouts and Retry-After
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [502, 504])
def test_502_and_504_are_retried(client, transport, debug_logs, status):
    served = transport([status, 200])
    client._bearer_post("/complete-rollout", "{}")
    assert len(served.requests) == 2
    assert _retry_messages(debug_logs) == [
        f"Retrying /complete-rollout: attempt=1/3 status={status}"
    ]


def test_attempt_timeouts_are_cut_to_the_deadline(client, transport):
    timeout = feedback_module.req_lib.exceptions.ReadTimeout
    # The first attempt takes 40 s, so the second has 60 - 40 - 1 (backoff) = 19 s left.
    served = transport([_Slow(timeout("slow"), 40), 200], fake_clock=True)
    client._bearer_post("/update-reward", "{}")
    assert [r["timeout"] for r in served.requests] == [(5.0, 25.0), (5.0, 19.0)]


def test_no_retry_once_the_deadline_is_reached(client, transport, debug_logs):
    timeout = feedback_module.req_lib.exceptions.ReadTimeout("slow")
    served = transport([_Slow(timeout, 30), _Slow(timeout, 30), 200], fake_clock=True)
    with pytest.raises(feedback_module.req_lib.exceptions.ReadTimeout):
        client._bearer_post("/update-reward", "{}")
    # 30 s + 1 s backoff + 30 s leaves no time for a third attempt.
    assert len(served.requests) == 2
    assert served.sleeps == [1.0]
    assert "Not retrying /update-reward: the 60s request deadline is reached" in (
        debug_logs.messages
    )


def test_status_is_raised_when_the_deadline_is_reached(client, transport, debug_logs):
    served = transport([_Slow(503, 59.5), 503], fake_clock=True)
    with pytest.raises(feedback_module.RolloutFeedbackHTTPError) as excinfo:
        client._bearer_post("/complete-rollout", "{}")
    assert excinfo.value.status_code == 503
    assert len(served.requests) == 1
    assert served.sleeps == []
    # The final response is not retried, so it is left open for the caller.
    assert served.responses[0].closed is False


def test_backoff_is_cut_so_the_next_attempt_has_time_left(client, transport):
    served = transport([_Slow(500, 58.5), 200], fake_clock=True)
    client._bearer_post("/complete-rollout", "{}")
    # 60 - 58.5 - 1 = 0.5 s budget, below the 1 s jittered backoff.
    assert served.sleeps == [0.5]
    assert len(served.requests) == 2


def test_attempt_timeout_never_drops_below_the_minimum(monkeypatch):
    monkeypatch.setattr(feedback_module.time, "monotonic", lambda: 100.0)
    assert feedback_module._attempt_timeout(50.0) == (1.0, 1.0)
    assert feedback_module._attempt_timeout(103.0) == (3.0, 3.0)
    assert feedback_module._attempt_timeout(200.0) == (5.0, 25.0)


@pytest.mark.parametrize("status", [429, 503])
def test_retry_after_seconds_is_honored(client, transport, status):
    served = transport([(status, {"Retry-After": "3"}), 200])
    client._bearer_post("/update-reward", "{}")
    assert served.sleeps == [3.0]
    # Retry-After replaces the jittered backoff.
    assert served.uniform_calls == []


def test_retry_after_past_the_deadline_stops_retrying(client, transport):
    served = transport([(503, {"Retry-After": "600"})], fake_clock=True)
    with pytest.raises(feedback_module.RolloutFeedbackHTTPError):
        client._bearer_post("/update-reward", "{}")
    # The server said a sooner retry fails, so none is made before the deadline.
    assert served.sleeps == []
    assert len(served.requests) == 1


def test_retry_after_that_fits_the_deadline_is_waited_in_full(client, transport):
    served = transport([(503, {"Retry-After": "59"}), 200], fake_clock=True)
    client._bearer_post("/update-reward", "{}")
    assert served.sleeps == [59.0]
    assert len(served.requests) == 2


@pytest.mark.parametrize(
    "headers, expected",
    [
        pytest.param({"Retry-After": "0"}, 0.0, id="zero"),
        pytest.param({"Retry-After": " 7 "}, 7.0, id="padded"),
        pytest.param({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, None, id="http-date"),
        pytest.param({"Retry-After": "1.5"}, None, id="fraction"),
        pytest.param({"Retry-After": "-1"}, None, id="negative"),
        pytest.param({"Retry-After": "²"}, None, id="non-ascii-digit"),
        pytest.param({"Retry-After": ""}, None, id="empty"),
        pytest.param({"Retry-After": 5}, None, id="not-a-string"),
        pytest.param({}, None, id="absent"),
        pytest.param(None, None, id="no-headers"),
    ],
)
def test_retry_after_seconds_parsing(headers, expected):
    response = _HttpResponse(503)
    response.headers = headers
    assert feedback_module._retry_after_seconds(response) == expected


def test_http_date_retry_after_uses_the_jittered_backoff(client, transport):
    served = transport([(503, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), 200])
    client._bearer_post("/update-reward", "{}")
    assert served.uniform_calls == [(0, 1.0)]
    assert served.sleeps == [1.0]


# ---------------------------------------------------------------------------
# Typed service errors and "already processed" detection
# ---------------------------------------------------------------------------


def test_service_error_is_an_http_error_with_the_raise_for_status_text(client, monkeypatch):
    response = _ErrorResponse(400, "ValidationException", ALREADY_FAILED_MESSAGE)
    _serve(monkeypatch, response)
    with pytest.raises(feedback_module.req_lib.HTTPError) as excinfo:
        client._bearer_post("/update-reward", "{}")
    error = excinfo.value
    assert isinstance(error, feedback_module.RolloutFeedbackHTTPError)
    assert str(error) == "400 Client Error: Bad Request for url: https://x"
    assert error.response is response
    assert (error.status_code, error.error_code) == (400, "ValidationException")
    assert error.error_message == ALREADY_FAILED_MESSAGE
    assert error.__cause__ is None and error.__suppress_context__


def test_service_error_is_exported():
    from sagemaker.train.rft import RolloutFeedbackHTTPError

    assert RolloutFeedbackHTTPError is feedback_module.RolloutFeedbackHTTPError
    assert issubclass(RolloutFeedbackHTTPError, feedback_module.req_lib.HTTPError)


@pytest.mark.parametrize(
    "text, expected",
    [
        pytest.param(json.dumps({"Message": "m"}), "m", id="restJson1-Message"),
        pytest.param(json.dumps({"message": "m"}), "m", id="lower-case-message"),
        pytest.param(json.dumps({"Message": 3}), "", id="non-string"),
        pytest.param(json.dumps(["m"]), "", id="non-object"),
        pytest.param("not json", "", id="non-json"),
        pytest.param(json.dumps({"Message": "x" * 5000}), "x" * 2048, id="cut"),
    ],
)
def test_error_body_message(text, expected):
    assert feedback_module._error_body_message(_HttpResponse(400, text=text)) == expected


@pytest.mark.parametrize("call", ["complete_rollout", "update_reward"])
def test_real_already_processed_response_is_skipped(client, monkeypatch, debug_logs, call):
    # The shape the service returns: 400, x-amzn-ErrorType header, {"Message": ...}.
    _serve(monkeypatch, _ErrorResponse(400, "ValidationException", ALREADY_FAILED_MESSAGE))
    if call == "complete_rollout":
        client.complete_rollout(status="failed", stop_reason="error")
        expected = "CompleteRollout: trajectory test-rollout already in terminal status, skipping"
    else:
        client.update_reward(0.5)
        expected = "UpdateReward: trajectory test-rollout already in terminal status, skipping"
    assert expected in debug_logs.messages
    _assert_not_logged(debug_logs, ALREADY_FAILED_MESSAGE)


@pytest.mark.parametrize(
    "status_code, code, message",
    [
        pytest.param(400, "ValidationException", "Reward list size (3) exceeds", id="other-400"),
        pytest.param(400, "ValidationException", None, id="400-without-message"),
        pytest.param(409, "ConflictException", ALREADY_FAILED_MESSAGE, id="409-same-text"),
        pytest.param(400, None, ALREADY_FAILED_MESSAGE, id="400-without-code"),
        pytest.param(
            400,
            "ValidationException",
            "Trajectory test-rollout was terminated by the platform.",
            id="platform-terminated",
        ),
        pytest.param(500, "InternalServiceError", None, id="500"),
    ],
)
def test_other_service_errors_propagate(client, monkeypatch, status_code, code, message):
    attempts = _raise_service_error(monkeypatch, status_code, code, message)
    # "ready" on a failed trajectory is the request the service answers this way.
    with pytest.raises(feedback_module.RolloutFeedbackHTTPError):
        client.complete_rollout(status="ready")
    with pytest.raises(feedback_module.RolloutFeedbackHTTPError):
        client.update_reward(0.5)
    assert attempts == ["/complete-rollout", "/update-reward"]


@pytest.mark.parametrize(
    "message",
    [
        "404 Client Error: Not Found",
        "HTTPSConnectionPool(host='x', port=4041): Max retries exceeded",
        "Trajectory is not in valid status for this operation",
        "Cannot transition trajectory from ready to failed",
    ],
)
def test_untyped_errors_are_not_matched_by_their_text(client, monkeypatch, message):
    _raise_with(monkeypatch, message)
    with pytest.raises(RuntimeError):
        client.complete_rollout(status="failed")
    with pytest.raises(RuntimeError):
        client.update_reward(0.5)


def test_already_processed_and_not_found_need_the_typed_error():
    assert (
        feedback_module._is_already_processed_error(RuntimeError(ALREADY_FAILED_MESSAGE)) is False
    )
    assert feedback_module._is_not_found_error(RuntimeError("404")) is False
    assert feedback_module._is_already_processed_error(
        _service_error(400, "ValidationException", ALREADY_FAILED_MESSAGE)
    )
    assert feedback_module._is_not_found_error(_service_error(404))


def test_report_error_skips_an_already_failed_trajectory(client, monkeypatch, debug_logs):
    attempts = _raise_service_error(monkeypatch, 400, "ValidationException", ALREADY_FAILED_MESSAGE)
    client.report_error(SECRET_ERROR)
    assert attempts == ["/complete-rollout"]
    assert not [r for r in debug_logs.records if r.levelno >= logging.ERROR and "failed" in r.msg]


# ---------------------------------------------------------------------------
# send_error_message opt-out
# ---------------------------------------------------------------------------


def test_report_error_without_error_message_still_marks_failed(client, posts, debug_logs):
    client.report_error(SECRET_ERROR, send_error_message=False)
    assert posts == [
        ("/complete-rollout", {**IDENTITY, "Status": "failed", "StopReason": "error"}),
    ]
    _assert_not_logged(debug_logs, SECRET_ERROR)


def test_report_error_sends_error_message_by_default(client, posts):
    client.report_error(SECRET_ERROR, send_error_message=True)
    assert posts[0][1]["ErrorMessage"] == SECRET_ERROR


@pytest.mark.parametrize("value", ["no", 1, None])
def test_report_error_non_bool_send_error_message_keeps_text_on_host(client, posts, caplog, value):
    client.report_error(SECRET_ERROR, send_error_message=value)
    assert "ErrorMessage" not in posts[0][1]
    assert posts[0][1]["Status"] == "failed"
    assert (
        f"send_error_message must be a bool, got {type(value).__name__}; "
        "not sending the error message" in caplog.messages
    )


def test_old_style_subclass_report_error_without_error_message(posts, caplog):
    old = OldStyleClient(dict(METADATA))
    old.report_error("boom", stop_reason=None, send_error_message=False)
    assert old.calls == [("complete_rollout", "failed")]
    assert not [m for m in caplog.messages if "does not accept" in m]


# ---------------------------------------------------------------------------
# Bounded surrogate replacement of error_message
# ---------------------------------------------------------------------------

LIMIT = feedback_module._MAX_ERROR_MESSAGE_LENGTH


def test_replacement_runs_on_a_bounded_prefix(client, posts, monkeypatch):
    seen = []
    original = feedback_module._replace_lone_surrogates

    def record(text):
        seen.append(len(text))
        return original(text)

    monkeypatch.setattr(feedback_module, "_replace_lone_surrogates", record)
    client.complete_rollout(status="failed", error_message="x" * 1_000_000)
    assert seen == [LIMIT + 1]
    assert posts[0][1]["ErrorMessage"] == "x" * LIMIT


def test_dropped_message_is_not_replaced(client, posts, monkeypatch, caplog):
    monkeypatch.setattr(
        feedback_module, "_replace_lone_surrogates", lambda text: pytest.fail("replaced")
    )
    client.complete_rollout(status="ready", error_message=HIGH_SURROGATE + "x")
    assert any("length=2 UTF-16 code units" in m for m in caplog.messages)


@pytest.mark.parametrize(
    "message, sent",
    [
        pytest.param(
            "a" * (LIMIT - 2) + HIGH_SURROGATE + LOW_SURROGATE + "tail",
            "a" * (LIMIT - 2) + "\U0001f600",
            id="pair-ending-at-the-limit-is-joined",
        ),
        pytest.param(
            "a" * (LIMIT - 1) + HIGH_SURROGATE + LOW_SURROGATE,
            "a" * (LIMIT - 1),
            id="pair-straddling-the-limit-is-dropped",
        ),
        pytest.param(
            "a" * (LIMIT - 1) + HIGH_SURROGATE + "b",
            "a" * (LIMIT - 1) + "\ufffd",
            id="lone-surrogate-at-the-limit",
        ),
    ],
)
def test_pre_truncation_keeps_the_boundary_exact(client, posts, message, sent):
    client.complete_rollout(status="failed", error_message=message)
    assert posts[0][1]["ErrorMessage"] == sent


def test_pre_truncation_matches_full_replacement(monkeypatch):
    import random as stdlib_random

    limit = 8
    monkeypatch.setattr(feedback_module, "_MAX_ERROR_MESSAGE_LENGTH", limit)
    alphabet = ["a", "é", ASTRAL, HIGH_SURROGATE, LOW_SURROGATE]
    rng = stdlib_random.Random(1234)
    for _ in range(2000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 20)))
        expected = feedback_module._truncate_utf16(
            feedback_module._replace_lone_surrogates(text), limit
        )
        assert feedback_module._normalize_error_message("failed", text) == expected


# ---------------------------------------------------------------------------
# Diagnostics keys that collide after surrogate replacement
# ---------------------------------------------------------------------------

COLLIDING = {
    f"{SECRET_KEY}\ud800": f"{SECRET_VALUE}-first",
    f"{SECRET_KEY}\udc00": f"{SECRET_VALUE}-second",
    "other": 1,
}
_COLLISION_WARNING = (
    "Dropping 1 reward diagnostics entries whose keys equal an earlier key after "
    "lone-surrogate replacement; keeping the first"
)


def test_update_reward_keeps_the_first_colliding_key(client, posts, debug_logs):
    client.update_reward(0.5, diagnostics=COLLIDING)
    assert posts[0][1]["Diagnostics"] == {
        f"{SECRET_KEY}\ufffd": f"{SECRET_VALUE}-first",
        "other": "1",
    }
    assert _COLLISION_WARNING in debug_logs.messages
    _assert_not_logged(debug_logs, SECRET_KEY, SECRET_VALUE)


def test_report_complete_keeps_the_first_colliding_key(client, posts, debug_logs):
    client.report_complete(0.5, diagnostics=COLLIDING)
    assert posts[1][1]["Diagnostics"] == {
        f"{SECRET_KEY}\ufffd": f"{SECRET_VALUE}-first",
        "other": "1",
    }
    assert _COLLISION_WARNING in debug_logs.messages
    _assert_not_logged(debug_logs, SECRET_KEY, SECRET_VALUE)


def test_no_collision_warning_for_distinct_keys(client, posts, caplog):
    client.update_reward(0.5, diagnostics={"a\ud800": 1, "b\ud800": 2})
    client.report_complete(0.5, diagnostics={"a\ud800": 1, "b\ud800": 2})
    assert not [m for m in caplog.messages if "equal an earlier key" in m]


def test_http_error_survives_pickle_and_copy():
    import copy
    import pickle

    error = feedback_module.RolloutFeedbackHTTPError(
        "400 Client Error", status_code=400, error_code="ValidationException", error_message="m"
    )
    for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
        assert isinstance(clone, feedback_module.RolloutFeedbackHTTPError)
        assert str(clone) == "400 Client Error"


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda c: c.complete_rollout(status="ready"), id="complete"),
        pytest.param(lambda c: c.update_reward(0.5), id="reward"),
    ],
)
def test_transition_from_registered_is_raised(client, monkeypatch, call):
    # The agent never sampled, so the trajectory is not terminal: the caller must see it.
    message = "Cannot transition trajectory test-rollout to ready from current status: registered"
    _raise_service_error(monkeypatch, 400, "ValidationException", message)
    with pytest.raises(feedback_module.RolloutFeedbackHTTPError):
        call(client)


@pytest.mark.parametrize("status", ["failed", "processed", "reward_received"])
def test_transition_from_terminal_status_is_skipped(client, monkeypatch, status):
    message = f"Cannot transition trajectory test-rollout to ready from current status: {status}"
    attempts = _raise_service_error(monkeypatch, 400, "ValidationException", message)
    client.complete_rollout(status="ready")
    assert attempts == ["/complete-rollout"]


def test_validation_error_without_the_transition_prefix_is_raised(client, monkeypatch):
    # Only the service's own transition rejection is skipped, not any message
    # that happens to end with a terminal status.
    message = "Rewards are invalid from current status: failed"
    _raise_service_error(monkeypatch, 400, "ValidationException", message)
    with pytest.raises(feedback_module.RolloutFeedbackHTTPError):
        client.update_reward(0.5)


# ---------------------------------------------------------------------------
# Runtime endpoint and region validation (ported from #6637), endpoint priority
# ---------------------------------------------------------------------------

_DEFAULT_ENDPOINT = "https://job-runtime.sagemaker.us-west-2.api.aws"
_ENV_ENDPOINT = "https://job-runtime.gamma.sagemaker.us-east-1.api.aws"


@pytest.fixture
def no_endpoint_env(monkeypatch):
    for name in ("RFT_RUNTIME_ENDPOINT", "RFT_STAGE", "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://job-runtime.sagemaker.us-west-2.api.aws",
        "https://job-runtime.sagemaker.us-west-2.api.aws/",
        "https://job-runtime.sagemaker.us-west-2.api.aws:443",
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
def test_accepts_runtime_endpoint(no_endpoint_env, endpoint):
    expected = endpoint.rstrip("/")
    region = re.search(r"sagemaker(?:-fips)?\.([a-z0-9-]+)\.", endpoint).group(1)
    metadata = {**METADATA, "region": region, "endpoint": endpoint}
    assert RolloutFeedbackClient(metadata)._endpoint == expected


def test_metadata_endpoint_for_another_region_is_ignored(no_endpoint_env, caplog):
    # The token is signed for us-west-2, so it must not go to a us-east-1 host.
    endpoint = "https://job-runtime.sagemaker.us-east-1.api.aws"
    client = RolloutFeedbackClient({**METADATA, "region": "us-west-2", "endpoint": endpoint})
    assert client._endpoint == _DEFAULT_ENDPOINT
    assert any("metadata endpoint" in r.getMessage() for r in caplog.records)


def test_validate_runtime_endpoint_checks_the_region():
    endpoint = "https://job-runtime.gamma.sagemaker-fips.us-east-1.api.aws"
    assert feedback_module._validate_runtime_endpoint(endpoint, "us-east-1") == endpoint
    with pytest.raises(ValueError, match="Invalid RFT Runtime Service endpoint"):
        feedback_module._validate_runtime_endpoint(endpoint, "us-east-2")


_UNTRUSTED_ENDPOINTS = [
    pytest.param("http://job-runtime.sagemaker.us-west-2.api.aws", id="http"),
    pytest.param("https://attacker.example.com", id="wrong-host"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws.attacker.example.com", id="sfx"),
    pytest.param("https://attacker.example.com/job-runtime.sagemaker.us-west-2.api.aws", id="p"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws@attacker.example.com", id="at"),
    pytest.param("https://user:pw@job-runtime.sagemaker.us-west-2.api.aws", id="userinfo"),
    pytest.param("https://user@job-runtime.sagemaker.us-west-2.api.aws", id="username"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws/v1", id="path"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws/?x=1", id="query"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws?", id="empty-query"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws#frag", id="fragment"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws;p", id="params"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws:abc", id="bad-port"),
    pytest.param("HTTPS://JOB-RUNTIME.SAGEMAKER.US-WEST-2.API.AWS", id="uppercase"),
    pytest.param("file:///etc/passwd", id="file"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws\n", id="newline"),
    pytest.param("https://job-runtime.sagemaker.us-west-2.api.aws\\@x.example.com", id="bslash"),
    pytest.param(
        "https://job-runtime.sagemaker.us-west-2.amazonaws.com.attacker.example.com", id="lookalike"
    ),
    pytest.param("https://job-runtime.sagemaker.x@host.api.aws", id="at-in-region"),
    pytest.param(
        "https://job-runtime.sagemaker.us-west-2.api.aws.ic.gov.attacker.example.com", id="iso-sfx"
    ),
    pytest.param(["https://job-runtime.sagemaker.us-west-2.api.aws"], id="list"),
    pytest.param(123, id="int"),
]


@pytest.mark.parametrize("endpoint", _UNTRUSTED_ENDPOINTS)
def test_validate_runtime_endpoint_rejects_untrusted_endpoint(endpoint):
    with pytest.raises(ValueError, match="Invalid RFT Runtime Service endpoint"):
        feedback_module._validate_runtime_endpoint(endpoint)


@pytest.mark.parametrize("endpoint", _UNTRUSTED_ENDPOINTS)
def test_invalid_metadata_endpoint_is_ignored(no_endpoint_env, caplog, endpoint):
    caplog.set_level(logging.WARNING, logger="sagemaker.train.rft.feedback")
    client = RolloutFeedbackClient({**METADATA, "endpoint": endpoint})
    assert client._endpoint == _DEFAULT_ENDPOINT
    (record,) = [r for r in caplog.records if "metadata endpoint" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert str(endpoint) not in record.getMessage() and not record.args


def test_invalid_metadata_endpoint_falls_back_to_staged_regional_endpoint(
    no_endpoint_env, monkeypatch
):
    monkeypatch.setenv("RFT_STAGE", "beta")
    client = RolloutFeedbackClient(
        {**METADATA, "region": "us-east-1", "endpoint": "https://attacker.example.com"}
    )
    assert client._endpoint == "https://job-runtime.beta.sagemaker.us-east-1.api.aws"


@pytest.mark.parametrize(
    "endpoint", ["http://localhost:8080", "https://job-runtime.sagemaker.us-east-1.api.aws"]
)
def test_env_endpoint_is_operator_configuration_used_as_given(
    no_endpoint_env, monkeypatch, endpoint
):
    # Set by the operator, not the payload: a local test server or another region is allowed.
    monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", endpoint + "/")
    assert RolloutFeedbackClient({**METADATA, "region": "us-west-2"})._endpoint == endpoint


def test_env_endpoint_wins_over_metadata_endpoint(no_endpoint_env, monkeypatch):
    monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", _ENV_ENDPOINT + "/")
    client = RolloutFeedbackClient({**METADATA, "endpoint": _DEFAULT_ENDPOINT})
    assert client._endpoint == _ENV_ENDPOINT


def test_env_endpoint_wins_over_invalid_metadata_endpoint(no_endpoint_env, monkeypatch, caplog):
    monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", _ENV_ENDPOINT)
    client = RolloutFeedbackClient({**METADATA, "endpoint": "https://attacker.example.com"})
    assert client._endpoint == _ENV_ENDPOINT
    assert not caplog.records


@pytest.mark.parametrize(
    "region",
    [
        "x@host/",
        "us-west-2.attacker.example.com",
        "us-west-2@attacker.example.com/",
        "us-west-2/",
        "us-west-2\n",
        "US-WEST-2",
        "us-west",
        "localhost",
        123,
    ],
)
def test_rejects_malformed_region(no_endpoint_env, monkeypatch, region):
    with pytest.raises(ValueError, match="Invalid AWS region"):
        RolloutFeedbackClient({**METADATA, "region": region})
    # The region signs the token even when the endpoint is given, so it is still checked.
    monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", _ENV_ENDPOINT)
    with pytest.raises(ValueError, match="Invalid AWS region"):
        RolloutFeedbackClient({**METADATA, "region": region})


def test_rejects_malformed_aws_region_env(no_endpoint_env, monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2.attacker.example.com")
    with pytest.raises(ValueError, match="Invalid AWS region"):
        RolloutFeedbackClient(METADATA)


def test_empty_region_falls_back_to_default(no_endpoint_env):
    assert RolloutFeedbackClient({**METADATA, "region": ""})._region == "us-west-2"


@pytest.mark.parametrize(
    "region, host",
    [
        ("us-west-2", "job-runtime.sagemaker.us-west-2.api.aws"),
        ("us-gov-west-1", "job-runtime.sagemaker.us-gov-west-1.api.aws"),
        ("eusc-de-east-1", "job-runtime.sagemaker.eusc-de-east-1.api.aws"),
    ],
)
def test_builds_endpoint_from_region(no_endpoint_env, region, host):
    client = RolloutFeedbackClient({**METADATA, "region": region})
    assert client._endpoint == f"https://{host}"


@pytest.mark.parametrize("stage", ["gamma@host/", "a.b", "Gamma", "x/y"])
def test_rejects_malformed_stage(no_endpoint_env, monkeypatch, stage):
    monkeypatch.setenv("RFT_STAGE", stage)
    with pytest.raises(ValueError, match="Invalid RFT stage"):
        RolloutFeedbackClient({**METADATA, "region": "us-east-1"})


# ---------------------------------------------------------------------------
# Redirects are errors: not followed, not retried
# ---------------------------------------------------------------------------


def _redirect_response(status_code):
    """A real requests.Response, whose raise_for_status() accepts a 3xx."""
    response = feedback_module.req_lib.models.Response()
    response.status_code = status_code
    response.headers["Location"] = "https://attacker.example.com/steal"
    response._content = b""
    response.url = f"{_DEFAULT_ENDPOINT}/complete-rollout"
    return response


@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
def test_redirect_raises_without_follow_or_retry(client, monkeypatch, debug_logs, status_code):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _redirect_response(status_code)

    monkeypatch.setattr(feedback_module, "generate_token", lambda region: "token")
    monkeypatch.setattr(feedback_module.req_lib, "post", post)
    monkeypatch.setattr(feedback_module.time, "sleep", lambda seconds: None)

    with pytest.raises(feedback_module.RolloutFeedbackHTTPError) as excinfo:
        client.complete_rollout()

    assert excinfo.value.status_code == status_code
    assert len(calls) == 1
    assert calls[0]["allow_redirects"] is False
    _assert_not_logged(debug_logs, "attacker.example.com", "Bearer")


def test_report_error_logs_a_redirect_instead_of_raising(client, monkeypatch, debug_logs):
    calls = []
    monkeypatch.setattr(feedback_module, "generate_token", lambda region: "token")
    monkeypatch.setattr(
        feedback_module.req_lib,
        "post",
        lambda url, **kwargs: calls.append(url) or _redirect_response(302),
    )
    client.report_error("boom")
    assert len(calls) == 1
    _assert_not_logged(debug_logs, "attacker.example.com")


@pytest.mark.parametrize("status_code", [201, 204])
def test_non_200_success_still_returns(client, monkeypatch, debug_logs, status_code):
    response = _redirect_response(status_code)
    monkeypatch.setattr(feedback_module, "generate_token", lambda region: "token")
    monkeypatch.setattr(feedback_module.req_lib, "post", lambda url, **kwargs: response)
    client.complete_rollout()
    assert any(f"status={status_code}" in r.getMessage() for r in debug_logs.records)
