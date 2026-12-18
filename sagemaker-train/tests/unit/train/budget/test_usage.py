import re

import pytest

from sagemaker.train.budget.usage import SessionMeter, project, project_cost, read_usage
from tests.unit.train.budget.conftest import describe_response


def _projected_usd(line: str) -> str:
    return re.search(r"projected .*?\$([\d.]+) for", line).group(1)


def test_read_usage_prices_each_dimension(gpt_oss):
    u = read_usage(
        describe_response(1_000_000, 1_000_000, 1_000_000), gpt_oss, sequence_number=7, step=3
    )
    assert u.tokens == {"prefill": 1_000_000, "sample": 1_000_000, "train": 1_000_000}
    assert u.total_usd == pytest.approx(0.78)
    assert u.total_tokens == 3_000_000 and u.status == "Running"
    assert u.describe_step() == "usage read after step 3"
    assert read_usage({}, gpt_oss).total_usd == 0.0


def test_project_scales_linearly(gpt_oss):
    u = read_usage(describe_response(100, 200, 300), gpt_oss)
    p = project(u, steps_done=10, planned_steps=100)
    assert p.projected_tokens == {"prefill": 1000, "sample": 2000, "train": 3000}
    assert p.projected_total_usd == pytest.approx(u.total_usd * 10)
    assert "aggregated" in p.note
    with pytest.raises(ValueError):
        project(u, 0, 10)
    with pytest.raises(ValueError):
        project(u, 20, 10)


class FakeTC:
    training_session_name = "sess"
    _base_model = (
        "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"
        "openai-reasoning-gpt-oss-20b/3.43.2"
    )

    def __init__(self, seq=0):
        self.current_sequence_number = seq


class FakeSvc:
    _region = "us-west-2"

    def __init__(self, resp):
        self._sagemaker_client = self
        self.resp, self.names, self.stopped = resp, [], []

    def describe_training_session(self, TrainingSessionName):
        self.names.append(TrainingSessionName)
        return self.resp

    def stop_session(self, name):
        self.stopped.append(name)


def test_session_meter_uses_service_client_private_boto_client(gpt_oss):
    svc = FakeSvc(describe_response(train=10))
    m = SessionMeter(svc, FakeTC(seq=4), prices=gpt_oss)
    u = m.read(step=2)
    assert svc.names == ["sess"] and u.sequence_number == 4 and u.step == 2
    assert m.base_model.endswith("/3.43.2") and m.region == "us-west-2"


def test_session_meter_needs_a_describe_path(gpt_oss):
    with pytest.raises(ValueError):
        SessionMeter(None, FakeTC(), prices=gpt_oss)
    with pytest.raises(ValueError):
        SessionMeter(FakeSvc({}), None)


def test_project_cost_from_training_client_sequence_counter(gpt_oss):
    svc = FakeSvc(describe_response(train=1_000_000))
    p = project_cost(FakeTC(seq=20), planned_steps=100, service_client=svc, prices=gpt_oss)
    assert p.steps_done == 10 and p.steps_source == "current_sequence_number//2"
    assert p.projected_total_usd == pytest.approx(3.6)
    assert "step 10" in p.summary()


def test_project_cost_requires_steps_done_for_name_or_fresh_client(gpt_oss):
    svc = FakeSvc(describe_response(train=10))
    with pytest.raises(ValueError):
        project_cost("sess", 100, service_client=svc, prices=gpt_oss)
    with pytest.raises(ValueError):
        project_cost(FakeTC(seq=0), 100, service_client=svc, prices=gpt_oss)
    p = project_cost("sess", 100, steps_done=5, service_client=svc, prices=gpt_oss)
    assert p.steps_done == 5 and p.steps_source == "caller"


def test_project_uses_the_step_the_lagging_counters_reflect(gpt_oss):
    # Loop is on step 13 but the aggregation sweep has only folded in 11 steps of 8192 train tokens.
    u = read_usage(describe_response(0, 0, 11 * 8192), gpt_oss)
    naive = project(u, steps_done=13, planned_steps=40)
    fixed = project(u, steps_done=13, planned_steps=40, tokens_per_step=8192)
    assert naive.projected_tokens["train"] == int(round(11 * 8192 * 40 / 13))
    assert fixed.projected_tokens["train"] == 40 * 8192  # flat, equals the true full-run cost
    assert "usage reflects 11 of 13 steps" in fixed.steps_source
    # Never divides by more than the live step count, and never by zero.
    assert project(u, 13, 40, tokens_per_step=1).projected_tokens["train"] == int(
        round(11 * 8192 * 40 / 13)
    )
    assert (
        project(
            read_usage(describe_response(0, 0, 0), gpt_oss), 3, 40, tokens_per_step=8192
        ).projected_total_usd
        == 0
    )


def test_spend_logger_with_tokens_per_step_projects_flat(gpt_oss):
    from sagemaker.train.budget.logger import SpendLogger

    # Loop costs 8192 train tokens per step; the aggregation sweep lands every ~2-3 steps and lags the loop.
    totals = [0, 0, 8192, 8192, 8192, 16384, 16384, 24576, 24576, 32768]
    reads = iter(totals + totals[-1:])  # one extra read for project_cost's own Describe
    lines = []
    cl = SpendLogger(
        FakeTC(),
        planned_steps=40,
        prices=gpt_oss,
        tokens_per_step=8192,
        start=False,
        describe_fn=lambda name: describe_response(0, 0, next(reads)),
        log=lines.append,
    )
    for _ in totals:
        cl.step()
        cl.report()
    assert cl.projection().projected_total_usd == pytest.approx(40 * 8192 * 0.36 / 1e6)
    # Every line after the first non-zero read shows the same flat projection (the true full-run cost).
    flat = {_projected_usd(line) for line in lines[2:]}
    assert flat == {f"{40 * 8192 * 0.36 / 1e6:.2f}"}
    # Without the loop shape the same reads oscillate as the sweep catches up.
    reads2 = iter(totals)
    naive = []
    cl2 = SpendLogger(
        FakeTC(),
        planned_steps=40,
        prices=gpt_oss,
        start=False,
        describe_fn=lambda name: describe_response(0, 0, next(reads2)),
        log=naive.append,
    )
    for _ in totals:
        cl2.step()
        cl2.report()
    assert len({_projected_usd(line) for line in naive[2:]}) > 1
    # project_cost on the logger inherits its tokens_per_step.
    assert project_cost(cl, planned_steps=40).projected_total_usd == pytest.approx(
        40 * 8192 * 0.36 / 1e6
    )
