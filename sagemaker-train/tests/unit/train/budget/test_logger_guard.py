import json

import pytest

from sagemaker.train.budget.exceptions import BudgetExceededError
from sagemaker.train.budget.guard import DETAIL_TYPE, BudgetGuard
from sagemaker.train.budget.logger import SpendLogger
from sagemaker.train.budget.usage import project_cost
from tests.unit.train.budget.conftest import describe_response
from tests.unit.train.budget.test_usage import FakeSvc, FakeTC


class Fut:
    def __init__(self, value):
        self._v = value

    def result(self, timeout=None):
        return self._v


class Saved:
    model_package_arn = "arn:aws:sagemaker:us-west-2:1:model-package/g/1"


class LoopTC(FakeTC):
    def __init__(self):
        super().__init__(0)
        self.saves = []

    def optim_step(self, params=None):
        self.current_sequence_number += 1
        return Fut("optim")

    def save_state(self, description=""):
        self.saves.append(description)
        return Fut(Saved())


class GrowingSvc(FakeSvc):
    """Each Describe returns train tokens from the schedule in order."""

    def __init__(self, train_schedule):
        super().__init__(None)
        self.schedule = list(train_schedule)

    def describe_training_session(self, TrainingSessionName):
        self.names.append(TrainingSessionName)
        n = self.schedule.pop(0) if len(self.schedule) > 1 else self.schedule[0]
        return describe_response(train=n)


def _logger(svc, lines, gpt_oss, **kw):
    return SpendLogger(
        LoopTC(), service_client=svc, prices=gpt_oss, log=lines.append, start=False, **kw
    )


def test_spend_logger_steps_only_count_and_report_logs_projection(gpt_oss):
    lines = []
    cl = _logger(GrowingSvc([1_000_000, 2_000_000]), lines, gpt_oss, planned_steps=10)
    assert cl.step() is None and cl.step() is None and lines == []
    u = cl.report()
    assert u.total_usd == pytest.approx(0.36)
    assert lines == [
        "step 2 | 1.0M tokens, $0.36 at list price | projected 5.0M tokens, $1.80 for 10 steps"
    ]
    cl.optim_step()
    cl.optim_step()
    cl.report()
    assert (
        lines[-1]
        == "step 4 | 2.0M tokens, $0.72 at list price | projected 5.0M tokens, $1.80 for 10 steps"
    )
    p = project_cost(cl, planned_steps=20)
    assert (
        p.steps_done == 4
        and p.steps_source == "SpendLogger"
        and p.projected_total_usd == pytest.approx(3.6)
    )


def test_spend_logger_without_steps_logs_spend_only(gpt_oss):
    lines = []
    cl = _logger(GrowingSvc([10]), lines, gpt_oss, planned_steps=10)
    cl.report()
    assert lines == ["10 tokens, $0.00 at list price"]
    with pytest.raises(ValueError):
        _logger(GrowingSvc([10]), lines, gpt_oss, interval_seconds=0)


def test_spend_logger_compares_projection_to_estimate_and_warns_once(gpt_oss):
    from sagemaker.train.budget.estimate import estimate_cost

    est = estimate_cost("m", {"prefill": 0, "sample": 0, "train": 3_000_000}, prices=gpt_oss)
    lines = []
    cl = _logger(GrowingSvc([500_000, 1_200_000]), lines, gpt_oss, planned_steps=10, estimate=est)
    cl.step()
    cl.report()
    cl.step()
    cl.report()
    assert (
        lines[0]
        == "step 1 | 500.0k tokens, $0.18 at list price | projected 5.0M tokens, $1.80 for 10 steps | +67% vs estimate"
    )
    assert lines[1].startswith("warning: projected $1.80 is 67% above the estimate of $1.08")
    assert lines[2].endswith("| +100% vs estimate")
    assert sum(line.startswith("warning:") for line in lines) == 1


def test_spend_logger_estimate_within_a_quarter_does_not_warn(gpt_oss):
    from sagemaker.train.budget.estimate import estimate_cost

    est = estimate_cost("m", {"prefill": 0, "sample": 0, "train": 4_500_000}, prices=gpt_oss)
    lines = []
    cl = _logger(GrowingSvc([500_000]), lines, gpt_oss, planned_steps=10, estimate=est)
    cl.step()
    cl.report()
    assert lines == [
        "step 1 | 500.0k tokens, $0.18 at list price | projected 5.0M tokens, $1.80 for 10 steps | +11% vs estimate"
    ]


def test_spend_logger_compares_to_token_estimate_total_once(gpt_oss, fake_tokenizer):
    from sagemaker.train.budget.estimate import estimate_max_cost

    # the ceiling is 3M tokens (prefill 1M, sample 0.5M, train 1.5M); the projection is 5M, so +67% over it,
    # which only happens when the loop does not match the ceiling's shape (an agent loop estimated as single-turn)
    est = estimate_max_cost(
        "m",
        [{"prompt": " ".join(["w"] * 100)}],
        prompts_per_step=10,
        rollouts_per_prompt=10,
        steps=100,
        max_tokens=50,
        tokenizer=fake_tokenizer,
    )
    assert est.tokens["total"] == 3_000_000
    lines = []
    cl = _logger(GrowingSvc([500_000]), lines, gpt_oss, planned_steps=10, estimate=est)
    cl.step()
    cl.report()
    assert lines[0].endswith("| +67% vs max")
    assert lines[1].startswith("warning: projected 5.0M tokens is 67% above the max of 3.0M tokens")


def _wait_for(pred, timeout=2.0):
    import time

    end = time.time() + timeout
    while time.time() < end and not pred():
        time.sleep(0.005)
    return pred()


def test_spend_logger_polls_in_background_without_any_step(gpt_oss):
    lines = []
    cl = SpendLogger(
        LoopTC(),
        service_client=GrowingSvc([10, 20, 30]),
        prices=gpt_oss,
        log=lines.append,
        interval_seconds=0.01,
    )
    try:
        assert cl._thread.name == "budget.SpendLogger"
        assert _wait_for(lambda: len(lines) >= 2)
    finally:
        cl.stop()
    assert lines[0] == "10 tokens, $0.00 at list price"
    assert not cl.running


def test_spend_logger_is_the_packages_only_logger_name():
    import sagemaker.train.budget as budget

    assert budget.SpendLogger is SpendLogger and "SpendLogger" in budget.__all__
    assert not hasattr(budget, "CostLogger")  # renamed before anything shipped: no alias


def test_spend_logger_stops_polling_when_session_ends(gpt_oss):
    from tests.unit.train.budget.conftest import describe_response

    class EndingSvc(GrowingSvc):
        def describe_training_session(self, TrainingSessionName):
            self.names.append(TrainingSessionName)
            return describe_response(train=10, status="Stopped")

    lines = []
    cl = SpendLogger(
        LoopTC(),
        service_client=EndingSvc([0]),
        prices=gpt_oss,
        log=lines.append,
        interval_seconds=0.01,
    )
    assert _wait_for(lambda: not cl.running)
    assert lines == ["10 tokens, $0.00 at list price", "session is Stopped, stopped polling"]


def test_spend_logger_keeps_polling_after_describe_error(gpt_oss):
    class FlakySvc(GrowingSvc):
        def __init__(self):
            super().__init__([10])
            self.calls = 0

        def describe_training_session(self, TrainingSessionName):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("throttled")
            return super().describe_training_session(TrainingSessionName)

    lines = []
    cl = SpendLogger(
        LoopTC(), service_client=FlakySvc(), prices=gpt_oss, log=lines.append, interval_seconds=0.01
    )
    try:
        assert _wait_for(lambda: any(line.startswith("10 tokens") for line in lines))
    finally:
        cl.stop()
    assert lines[0] == "could not read usage (RuntimeError: throttled), retrying in 0.01 s"


class FakeEvents:
    def __init__(self):
        self.entries = []

    def put_events(self, Entries):
        self.entries.extend(Entries)
        return {"FailedEntryCount": 0, "Entries": [{"EventId": "e"}]}


def test_budget_guard_warns_once_then_saves_stops_and_raises(gpt_oss):
    lines, ev = [], FakeEvents()
    # $0.36/1M train tokens; budget $0.05 -> 80% at 111,111 tokens, 100% at 138,889
    svc = GrowingSvc([50_000, 115_000, 120_000, 140_000])
    tc = LoopTC()
    g = BudgetGuard(
        svc,
        tc,
        max_budget_usd=0.05,
        eventbridge_bus="bus",
        events_client=ev,
        prices=gpt_oss,
        log=lines.append,
    )
    g.check()
    assert lines == [] and ev.entries == []
    g.check()
    assert len(lines) == 1 and lines[0].startswith("budget 80% reached: step 2 | spent $0.0414")
    g.check()
    assert len(lines) == 1, "80% is warned once"
    with pytest.raises(BudgetExceededError) as ei:
        g.optim_step()
    err = ei.value
    assert err.last_saved_state_path == Saved.model_package_arn
    assert err.spent_usd == pytest.approx(0.0504)
    assert "BudgetExceeded" in err.stop_reason and "session stopped" in err.stop_reason
    assert svc.stopped == ["sess"] and tc.saves and "BudgetExceeded" in tc.saves[0]
    assert any(line.startswith("budget 100% reached: step 4") for line in lines)
    kinds = [json.loads(e["Detail"])["kind"] for e in ev.entries]
    assert kinds == ["Warning", "Breach"]
    assert [json.loads(e["Detail"])["thresholdPercent"] for e in ev.entries] == [80, 100]
    assert all(e["DetailType"] == DETAIL_TYPE and e["EventBusName"] == "bus" for e in ev.entries)
    assert json.loads(ev.entries[1]["Detail"])["spentUsd"] == pytest.approx(0.0504)


def test_budget_guard_stop_without_save_and_raise_only(gpt_oss):
    svc = GrowingSvc([1_000_000])
    tc = LoopTC()
    g = BudgetGuard(
        svc, tc, max_budget_usd=0.01, on_breach="stop", prices=gpt_oss, log=lambda m: None
    )
    with pytest.raises(BudgetExceededError) as ei:
        g.check()
    assert ei.value.last_saved_state_path is None and svc.stopped == ["sess"] and tc.saves == []
    svc2 = GrowingSvc([1_000_000])
    g2 = BudgetGuard(
        svc2, LoopTC(), max_budget_usd=0.01, on_breach="raise", prices=gpt_oss, log=lambda m: None
    )
    with pytest.raises(BudgetExceededError):
        g2.check()
    assert svc2.stopped == []
    g3 = BudgetGuard(
        GrowingSvc([1_000_000]),
        LoopTC(),
        max_budget_usd=0.01,
        on_breach="warn",
        prices=gpt_oss,
        log=lambda m: None,
    )
    assert g3.check().total_usd == pytest.approx(0.36) and g3.breached


def test_budget_guard_save_failure_still_stops(gpt_oss):
    class BadSave(LoopTC):
        def save_state(self, description=""):
            raise RuntimeError("boom")

    svc = GrowingSvc([1_000_000])
    with pytest.raises(BudgetExceededError) as ei:
        BudgetGuard(svc, BadSave(), max_budget_usd=0.01, prices=gpt_oss, log=lambda m: None).check()
    assert ei.value.last_saved_state_path is None and svc.stopped == ["sess"]


def test_budget_guard_token_budget_without_prices():
    lines = []
    svc = GrowingSvc([500, 1500])
    g = BudgetGuard(
        svc,
        LoopTC(),
        max_billed_tokens=1000,
        warn_at_percent=(50, 100),
        on_breach="raise",
        log=lines.append,
    )
    g.check()
    assert g.warned == {50} and g.percent_used(g.last) == pytest.approx(50)
    with pytest.raises(BudgetExceededError) as ei:
        g.check()
    assert ei.value.spent_usd == 0.0 and "1,000 tokens" in ei.value.stop_reason
    # no price loaded: the lines report tokens, never "$0.0000"
    assert lines and all("$" not in line for line in lines)
    assert lines[0].startswith(
        "budget 50% reached: step 1 | spent 500 tokens (50% of 1,000 tokens)"
    )
    assert ei.value.stop_reason.startswith(
        "BudgetExceeded: spent 1,500 tokens (150%) >= 1,000 tokens"
    )


def test_budget_guard_validation(gpt_oss):
    with pytest.raises(ValueError) as err:
        BudgetGuard(GrowingSvc([0]), LoopTC(), prices=gpt_oss)
    assert str(err.value) == (
        "Set a budget to stop at: pass max_budget_usd (USD at list price), max_billed_tokens, or both."
    )
    with pytest.raises(ValueError):
        BudgetGuard(GrowingSvc([0]), LoopTC(), max_budget_usd=1, on_breach="nuke", prices=gpt_oss)


def test_budget_guard_eventbridge_failure_does_not_block_stop(gpt_oss):
    class BadEvents:
        def put_events(self, Entries):
            raise RuntimeError("no bus")

    svc = GrowingSvc([1_000_000])
    with pytest.raises(BudgetExceededError):
        BudgetGuard(
            svc,
            LoopTC(),
            max_budget_usd=0.01,
            eventbridge_bus="b",
            events_client=BadEvents(),
            prices=gpt_oss,
            log=lambda m: None,
        ).check()
    assert svc.stopped == ["sess"]


def test_budget_guard_saves_and_stops_in_background_when_loop_is_not_stepping(gpt_oss):
    lines = []
    svc, tc = GrowingSvc([1_000_000]), LoopTC()
    g = BudgetGuard(
        svc, tc, max_budget_usd=0.01, prices=gpt_oss, log=lines.append, interval_seconds=0.01
    )
    try:
        assert _wait_for(lambda: svc.stopped == ["sess"])
        assert _wait_for(lambda: not g.running)
    finally:
        g.stop()
    assert len(tc.saves) == 1 and g.exception is not None
    assert g.exception.last_saved_state_path == Saved.model_package_arn
    assert any(line.startswith("budget breach handled in the background") for line in lines)
    seq = tc.current_sequence_number
    with pytest.raises(BudgetExceededError) as ei:
        g.optim_step()
    assert (
        ei.value is g.exception and tc.current_sequence_number == seq
    ), "nothing is submitted after the stop"
    with pytest.raises(BudgetExceededError):
        g.step()
    assert len(tc.saves) == 1 and svc.stopped == ["sess"], "the breach is handled once"


def test_budget_guard_background_read_error_is_logged_and_retried(gpt_oss):
    class FlakySvc(GrowingSvc):
        def __init__(self):
            super().__init__([10])
            self.calls = 0

        def describe_training_session(self, TrainingSessionName):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("throttled")
            return super().describe_training_session(TrainingSessionName)

    lines = []
    svc = FlakySvc()
    g = BudgetGuard(
        svc, LoopTC(), max_budget_usd=1.0, prices=gpt_oss, log=lines.append, interval_seconds=0.01
    )
    try:
        assert _wait_for(lambda: svc.calls >= 2)
    finally:
        g.stop()
    assert (
        lines[0]
        == "budget check could not read usage (RuntimeError: throttled), retrying in 0.01 s"
    )
    assert g.exception is None and svc.stopped == []


def test_budget_guard_background_stops_when_session_ends(gpt_oss):
    from tests.unit.train.budget.conftest import describe_response

    class EndingSvc(GrowingSvc):
        def describe_training_session(self, TrainingSessionName):
            self.names.append(TrainingSessionName)
            return describe_response(train=10, status="Stopped")

    g = BudgetGuard(
        EndingSvc([0]),
        LoopTC(),
        max_budget_usd=1.0,
        prices=gpt_oss,
        log=lambda m: None,
        interval_seconds=0.01,
    )
    assert _wait_for(lambda: not g.running)


def test_budget_guard_start_false_runs_no_thread(gpt_oss):
    g = BudgetGuard(GrowingSvc([0]), LoopTC(), max_budget_usd=1.0, prices=gpt_oss, start=False)
    assert not g.running


class BlockingSvc(GrowingSvc):
    """Describe blocks until ``release`` is set, so a test can look at the guard mid-read."""

    def __init__(self, train_schedule):
        super().__init__(train_schedule)
        import threading

        self.entered, self.release = threading.Event(), threading.Event()

    def describe_training_session(self, TrainingSessionName):
        self.entered.set()
        assert self.release.wait(2), "test never released the Describe"
        return super().describe_training_session(TrainingSessionName)


def test_budget_guard_check_does_not_hold_the_lock_during_describe(gpt_oss):
    import threading

    svc = BlockingSvc([10])
    g = BudgetGuard(
        svc, LoopTC(), max_budget_usd=5.0, prices=gpt_oss, log=lambda m: None, start=False
    )
    t = threading.Thread(target=g.check)
    t.start()
    try:
        assert svc.entered.wait(2)
        assert g._lock.acquire(blocking=False), "check() holds the lock across the Describe call"
        g._lock.release()
    finally:
        svc.release.set()
        t.join(2)
    assert g.steps_done == 1 and g.last is not None


class BlockingSaveTC(LoopTC):
    def __init__(self):
        super().__init__()
        import threading

        self.saving, self.release = threading.Event(), threading.Event()

    def save_state(self, description=""):
        self.saving.set()
        assert self.release.wait(2), "test never released the save"
        return super().save_state(description)


def test_budget_guard_loop_waits_for_a_background_breach_without_the_lock_held(gpt_oss):
    import threading

    svc, tc = GrowingSvc([1_000_000]), BlockingSaveTC()
    g = BudgetGuard(
        svc, tc, max_budget_usd=0.01, prices=gpt_oss, log=lambda m: None, interval_seconds=0.01
    )
    raised = []

    def loop_step():
        try:
            g.check()
        except BudgetExceededError as e:
            raised.append(e)

    try:
        assert tc.saving.wait(2), "the background breach never started saving"
        assert g._lock.acquire(
            blocking=False
        ), "the background breach holds the lock across save_state"
        g._lock.release()
        t = threading.Thread(target=loop_step)
        t.start()
        t.join(0.2)
        assert t.is_alive(), "the loop must not run another step while the breach is saving"
        tc.release.set()
        t.join(2)
    finally:
        tc.release.set()
        g.stop()
    assert len(raised) == 1 and raised[0] is g.exception
    assert len(tc.saves) == 1 and svc.stopped == ["sess"], "the breach is handled once"


def test_budget_guard_creates_the_events_client_once_under_concurrent_first_use(
    gpt_oss, monkeypatch
):
    import threading
    import time

    import boto3

    made = []

    def slow_client(service, region_name=None):
        time.sleep(0.05)
        made.append(service)
        return FakeEvents()

    monkeypatch.setattr(boto3, "client", slow_client)
    g = BudgetGuard(
        GrowingSvc([10]),
        LoopTC(),
        max_budget_usd=5.0,
        eventbridge_bus="bus",
        prices=gpt_oss,
        start=False,
    )
    got, barrier = [], threading.Barrier(2)

    def first_use():
        barrier.wait()
        got.append(g._events_client())

    threads = [threading.Thread(target=first_use) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(2)
    assert made == ["events"] and got[0] is got[1]
