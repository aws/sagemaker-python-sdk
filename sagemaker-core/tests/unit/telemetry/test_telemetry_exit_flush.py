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
"""Telemetry sent from daemon threads must survive a prompt interpreter exit."""

from __future__ import absolute_import

import os
import subprocess
import sys
import textwrap
import threading
from time import perf_counter
from unittest.mock import MagicMock, patch

import pytest

import sagemaker.core.telemetry.telemetry_logging as telemetry_module
from sagemaker.core.telemetry.telemetry_logging import (
    TELEMETRY_EXIT_TIMEOUT,
    TELEMETRY_EXIT_TIMEOUT_ENV_VAR,
    _exit_timeout,
    _flush_pending_telemetry,
    _send_telemetry_request,
)

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
_SRC_DIR = os.path.join(_SRC_DIR, "src")
_SUBPROCESS_TIMEOUT = 60


# --------------------------------------------------------------------------- #
# Exit timeout configuration
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, TELEMETRY_EXIT_TIMEOUT),
        ("5", 5.0),
        ("0.25", 0.25),
        ("0", 0.0),
        ("not-a-number", TELEMETRY_EXIT_TIMEOUT),
        ("-1", TELEMETRY_EXIT_TIMEOUT),
        ("nan", TELEMETRY_EXIT_TIMEOUT),
        ("", TELEMETRY_EXIT_TIMEOUT),
    ],
)
def test_exit_timeout_parsing(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(TELEMETRY_EXIT_TIMEOUT_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(TELEMETRY_EXIT_TIMEOUT_ENV_VAR, value)
    assert _exit_timeout() == expected


# --------------------------------------------------------------------------- #
# Pending-send tracking and flushing, in process
# --------------------------------------------------------------------------- #


def test_pending_send_is_tracked_until_it_finishes():
    release = threading.Event()
    entered = threading.Event()

    def blocking_send(*args, **kwargs):
        entered.set()
        release.wait(timeout=10)

    with patch.object(telemetry_module, "_send_telemetry_request_sync", side_effect=blocking_send):
        thread = _send_telemetry_request(1, [1], MagicMock())
        try:
            assert entered.wait(timeout=5)
            assert thread in telemetry_module._pending_sends
        finally:
            release.set()
            thread.join(timeout=5)
    assert thread not in telemetry_module._pending_sends


def test_failed_send_is_untracked():
    with patch.object(
        telemetry_module, "_send_telemetry_request_sync", side_effect=RuntimeError("boom")
    ):
        thread = _send_telemetry_request(1, [1], MagicMock())
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert thread not in telemetry_module._pending_sends


def test_thread_that_fails_to_start_is_untracked():
    before = set(telemetry_module._pending_sends)
    with patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start")):
        with pytest.raises(RuntimeError):
            _send_telemetry_request(1, [1], MagicMock())
    assert set(telemetry_module._pending_sends) == before


def test_flush_waits_for_a_pending_send():
    delivered = threading.Event()

    def slow_send(*args, **kwargs):
        threading.Event().wait(0.3)
        delivered.set()

    with patch.object(telemetry_module, "_send_telemetry_request_sync", side_effect=slow_send):
        _send_telemetry_request(1, [1], MagicMock())
        _flush_pending_telemetry(timeout=10)
    assert delivered.is_set()


def test_flush_waits_for_every_pending_send():
    count = 20
    delivered = []
    lock = threading.Lock()

    def slow_send(*args, **kwargs):
        threading.Event().wait(0.2)
        with lock:
            delivered.append(1)

    with patch.object(telemetry_module, "_send_telemetry_request_sync", side_effect=slow_send):
        for _ in range(count):
            _send_telemetry_request(1, [1], MagicMock())
        _flush_pending_telemetry(timeout=10)
    assert len(delivered) == count


def test_flush_is_bounded_in_total_when_sends_hang():
    """The timeout is a total budget, not a per-thread one."""
    release = threading.Event()

    def hung_send(*args, **kwargs):
        release.wait(timeout=30)

    with patch.object(telemetry_module, "_send_telemetry_request_sync", side_effect=hung_send):
        threads = [_send_telemetry_request(1, [1], MagicMock()) for _ in range(5)]
        try:
            start = perf_counter()
            _flush_pending_telemetry(timeout=0.5)
            elapsed = perf_counter() - start
            # Five hung threads at 0.5 s each would be 2.5 s if the budget were per thread.
            assert elapsed < 2.0
            assert all(t.is_alive() for t in threads)
        finally:
            release.set()
            for t in threads:
                t.join(timeout=5)


def test_flush_with_zero_timeout_does_not_wait():
    release = threading.Event()

    def hung_send(*args, **kwargs):
        release.wait(timeout=30)

    with patch.object(telemetry_module, "_send_telemetry_request_sync", side_effect=hung_send):
        thread = _send_telemetry_request(1, [1], MagicMock())
        try:
            with patch.object(threading.Thread, "join") as mock_join:
                _flush_pending_telemetry(timeout=0)
            mock_join.assert_not_called()
        finally:
            release.set()
            thread.join(timeout=5)


@pytest.mark.parametrize("value,should_wait", [("0", False), ("5", True)])
def test_flush_reads_the_timeout_from_the_environment(monkeypatch, value, should_wait):
    monkeypatch.setenv(TELEMETRY_EXIT_TIMEOUT_ENV_VAR, value)
    fake = MagicMock(spec=threading.Thread)
    with telemetry_module._pending_sends_lock:
        telemetry_module._pending_sends.add(fake)
    try:
        _flush_pending_telemetry()
    finally:
        with telemetry_module._pending_sends_lock:
            telemetry_module._pending_sends.discard(fake)
    assert fake.join.called is should_wait


def test_flush_swallows_keyboard_interrupt():
    """Ctrl-C during the exit wait should end the wait, not print a traceback."""
    fake = MagicMock(spec=threading.Thread)
    fake.join.side_effect = KeyboardInterrupt
    with telemetry_module._pending_sends_lock:
        telemetry_module._pending_sends.add(fake)
    try:
        _flush_pending_telemetry(timeout=1)
    finally:
        with telemetry_module._pending_sends_lock:
            telemetry_module._pending_sends.discard(fake)
    fake.join.assert_called_once()


def test_flush_is_bounded_when_the_lock_is_stuck():
    lock = telemetry_module._pending_sends_lock
    held, release = threading.Event(), threading.Event()

    def hold():
        with lock:
            held.set()
            release.wait(timeout=30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(timeout=5)
        start = perf_counter()
        _flush_pending_telemetry(timeout=0.3)
        assert perf_counter() - start < 5
    finally:
        release.set()
        holder.join(timeout=5)


def test_flush_with_nothing_pending_returns_immediately():
    start = perf_counter()
    _flush_pending_telemetry(timeout=10)
    assert perf_counter() - start < 1


def test_flush_never_raises():
    broken = MagicMock(spec=threading.Thread)
    broken.join.side_effect = RuntimeError("join failed")
    with telemetry_module._pending_sends_lock:
        telemetry_module._pending_sends.add(broken)
    try:
        _flush_pending_telemetry(timeout=1)
    finally:
        with telemetry_module._pending_sends_lock:
            telemetry_module._pending_sends.discard(broken)


def test_flush_is_registered_with_atexit():
    """Checked in a fresh interpreter: atexit has no public registry to inspect."""
    script = """
        import atexit
        calls = []
        _orig = atexit.register
        atexit.register = lambda f, *a, **k: (calls.append(f), _orig(f, *a, **k))[1]
        import sagemaker.core.telemetry.telemetry_logging as t
        assert t._flush_pending_telemetry in calls, calls
        print("REGISTERED")
    """
    result = _run_python(script)
    assert "REGISTERED" in result.stdout, result.stderr


# --------------------------------------------------------------------------- #
# Real interpreter exit, in a child process
# --------------------------------------------------------------------------- #

_CHILD_PREAMBLE = """
    import os, sys, time
    import sagemaker.core.telemetry.telemetry_logging as t
    from unittest.mock import MagicMock

    MARKER = sys.argv[1]
    DELAY = float(sys.argv[2])

    def fake_send(status, feature_list, session, *rest):
        time.sleep(DELAY)
        with open(MARKER, "a") as f:
            f.write("sent\\n")

    t._send_telemetry_request_sync = fake_send
"""


def _run_python(script, args=(), env_overrides=None, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = _SRC_DIR + os.pathsep + env.get("PYTHONPATH", "")
    env.pop(TELEMETRY_EXIT_TIMEOUT_ENV_VAR, None)
    env.update(env_overrides or {})
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=_SUBPROCESS_TIMEOUT,
    )


def _sent_count(marker):
    if not os.path.exists(marker):
        return 0
    with open(marker) as f:
        return sum(1 for line in f if line.strip() == "sent")


def test_event_is_delivered_when_the_script_exits_immediately(tmp_path):
    marker = str(tmp_path / "marker")
    script = _CHILD_PREAMBLE + """
    t._send_telemetry_request(1, [1], MagicMock())
    """
    result = _run_python(script, [marker, "0.3"], cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert _sent_count(marker) == 1


def test_event_is_lost_on_exit_when_the_flush_is_disabled(tmp_path):
    """Documents the failure this fix addresses: with no wait, the daemon is killed."""
    marker = str(tmp_path / "marker")
    script = _CHILD_PREAMBLE + """
    t._send_telemetry_request(1, [1], MagicMock())
    """
    result = _run_python(
        script,
        [marker, "0.3"],
        env_overrides={TELEMETRY_EXIT_TIMEOUT_ENV_VAR: "0"},
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert _sent_count(marker) == 0


def test_every_pending_event_is_delivered_at_exit(tmp_path):
    marker = str(tmp_path / "marker")
    script = _CHILD_PREAMBLE + """
    for _ in range(25):
        t._send_telemetry_request(1, [1], MagicMock())
    """
    result = _run_python(script, [marker, "0.2"], cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert _sent_count(marker) == 25


def test_a_hung_endpoint_delays_exit_by_the_configured_timeout(tmp_path):
    """The exit wait is measured inside the child, so import time is not counted."""
    marker = str(tmp_path / "marker")
    script = (
        """
    import atexit, sys, time
    END = []
    # atexit runs handlers last-in first-out, so this one runs after the flush.
    atexit.register(lambda: print("EXIT_WAIT=%.3f" % (time.perf_counter() - END[0])))
    """
        + _CHILD_PREAMBLE
        + """
    t._send_telemetry_request(1, [1], MagicMock())
    END.append(time.perf_counter())
    """
    )
    result = _run_python(
        script,
        [marker, "30"],
        env_overrides={TELEMETRY_EXIT_TIMEOUT_ENV_VAR: "0.5"},
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert _sent_count(marker) == 0
    waited = float(result.stdout.split("EXIT_WAIT=")[1].split()[0])
    # It waited for the send, then gave up near 0.5 s rather than the 2 s default.
    assert 0.4 <= waited < 1.5, waited


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork is POSIX only")
def test_forked_child_gets_a_fresh_lock_and_pending_set(tmp_path):
    """A child forked while the lock is held must not deadlock on it at exit."""
    marker = str(tmp_path / "marker")
    script = _CHILD_PREAMBLE + """
    import signal
    t._pending_sends_lock.acquire()
    t._pending_sends.add(MagicMock())
    pid = os.fork()
    if pid == 0:
        ok = t._pending_sends_lock.acquire(timeout=2)
        t._pending_sends_lock.release()
        assert ok and not t._pending_sends
        t._send_telemetry_request(1, [1], MagicMock())
        sys.exit(0)  # normal exit, so the atexit flush runs in the child
    t._pending_sends_lock.release()
    deadline = time.time() + 20
    while time.time() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            print("CHILD_EXIT=%d" % os.waitstatus_to_exitcode(status))
            break
        time.sleep(0.05)
    else:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        print("CHILD_HUNG")
    """
    result = _run_python(script, [marker, "0.2"], cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "CHILD_EXIT=0" in result.stdout, result.stdout + result.stderr
    assert _sent_count(marker) == 1


def test_decorated_call_event_is_delivered_when_the_script_exits(tmp_path):
    """End to end through @_telemetry_emitter, the path SDK users actually hit."""
    marker = str(tmp_path / "marker")
    script = _CHILD_PREAMBLE + """
    from sagemaker.core.telemetry.constants import Feature
    t.resolve_value_from_config = lambda **kwargs: False

    class Thing:
        sagemaker_session = MagicMock()

        @t._telemetry_emitter(feature=Feature.MODEL_TRAINER, func_name="Thing.run")
        def run(self):
            return "done"

    assert Thing().run() == "done"
    """
    result = _run_python(script, [marker, "0.3"], cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert _sent_count(marker) == 1
