import json
from unittest.mock import patch

import pytest

from sagemaker.train.agent_rft_job import AgentRFTJob
from sagemaker.train.budget.exceptions import BudgetExceededError
from sagemaker.train.budget.job import wait_with_budget
from sagemaker.train.budget.pricing import Prices

PER_M = Prices(prefill=1.0, sample=1.0, train=1.0)
OUTPUT = "arn:aws:sagemaker:us-west-2:111122223333:model-package/j-output-mpg/1"


def _doc(tokens, step, output=None):
    service_output = {
        "BillableTokenUsage": {
            "PrefillTokenCount": tokens,
            "SampleTokenCount": 0,
            "TrainTokenCount": 0,
        },
        "ProgressInfo": {"CurrentStep": step},
    }
    if output:
        service_output["OutputModelPackageArn"] = output
    return json.dumps(
        {
            "TrainingConfig": {
                "BaseModelArn": "arn:aws:sagemaker:us-west-2:aws:hub-content/x/Model/m/1"
            },
            "ServiceOutput": service_output,
        }
    )


class FakeJob:
    """Each refresh advances to the next (status, tokens) state; stop() turns the next refresh Stopped.

    On Stopped, the job's OutputModelPackageArn is ``output``, as the RFT terminator copies it before then.
    """

    def __init__(self, states, output=OUTPUT):
        self.states, self.output, self.stops, self.i = list(states), output, 0, -1
        self.job_name = "j"
        self.job_arn = "arn:aws:sagemaker:us-west-2:111122223333:job/j"
        self.creation_time = "2026-11-19T20:00:00Z"
        self.last_modified_time = None
        self.refresh()

    def refresh(self):
        if self.stops and self.job_status == "Stopping":
            self.job_status = "Stopped"
            tokens = self.states[self.i][1]
            self.job_config_document = _doc(tokens, self.i, self.output)
            return
        self.i = min(self.i + 1, len(self.states) - 1)
        self.job_status, tokens = self.states[self.i]
        self.job_config_document = _doc(tokens, self.i)

    def stop(self):
        self.stops += 1
        self.job_status = "Stopping"


def _wait(job, lines=None, **kw):
    kw.setdefault("prices", PER_M)
    return wait_with_budget(
        job,
        log=(lines if lines is not None else []).append,
        sleep=lambda s: None,
        **kw,
    )


def test_job_under_the_cap_completes_without_a_stop():
    job = FakeJob([("InProgress", 100_000), ("InProgress", 200_000), ("Completed", 300_000)])
    usage = _wait(job, max_budget_usd=1.0)
    assert job.stops == 0
    assert usage.status == "Completed"
    assert usage.total_usd == pytest.approx(0.30)


def test_crossing_the_cap_stops_the_job_and_raises_with_its_output_model_package():
    job = FakeJob([("InProgress", 500_000), ("InProgress", 1_200_000), ("InProgress", 1_500_000)])
    with pytest.raises(BudgetExceededError) as e:
        _wait(job, max_budget_usd=1.0)
    assert job.stops == 1
    assert job.job_status == "Stopped"
    assert e.value.last_saved_state_path == OUTPUT
    assert e.value.spent_usd == pytest.approx(1.2)
    assert "job stopped" in e.value.stop_reason


def test_warns_once_at_each_threshold_below_the_cap():
    lines = []
    job = FakeJob([("InProgress", 850_000), ("InProgress", 900_000), ("Completed", 950_000)])
    _wait(job, lines=lines, max_budget_usd=1.0)
    assert sum("80% reached" in line for line in lines) == 1


def test_token_cap_needs_no_prices():
    job = FakeJob([("InProgress", 5_000), ("InProgress", 12_000)])
    with patch("sagemaker.train.budget.job.get_prices") as gp:
        with pytest.raises(BudgetExceededError):
            _wait(job, max_billed_tokens=10_000, prices=None)
    gp.assert_not_called()


def test_a_token_budget_logs_tokens_not_dollars():
    # Found live on 11-23: "spent $0.0000 (819,476 tokens, 82% of 1,000,000 tokens)" with no price loaded.
    job = FakeJob([("InProgress", 8_500), ("InProgress", 12_000)])
    lines = []
    with pytest.raises(BudgetExceededError):
        _wait(job, lines=lines, max_billed_tokens=10_000, prices=None)
    assert lines and all("$" not in line for line in lines)
    assert any("spent 12,000 tokens (120% of 10,000 tokens)" in line for line in lines)


def test_a_stopped_job_with_no_output_model_package_gives_none():
    job = FakeJob([("InProgress", 2_000_000)], output=None)
    with pytest.raises(BudgetExceededError) as e:
        _wait(job, max_budget_usd=1.0)
    assert e.value.last_saved_state_path is None


def test_dollar_cap_prices_from_the_job_base_model_at_the_job_sku():
    job = FakeJob([("Completed", 1_000)])
    with patch("sagemaker.train.budget.job.get_prices", return_value=PER_M) as gp:
        _wait(job, max_budget_usd=1.0, prices=None)
    args, kwargs = gp.call_args
    assert args[0].endswith("/Model/m/1")
    assert kwargs["kind"] == "mtrl_job"
    assert kwargs["region"] == "us-west-2"


def test_dollar_cap_without_a_list_price_also_offers_the_token_cap():
    from sagemaker.train.budget.exceptions import PricingUnavailableError
    from tests.unit.train.budget.conftest import FakePricing

    with pytest.raises(PricingUnavailableError) as err:
        _wait(
            FakeJob([("InProgress", 0)]),
            max_budget_usd=1.0,
            prices=None,
            pricing_client=FakePricing({}),
        )
    assert str(err.value) == (
        "The AWS Price List has no list price for m in us-west-2 yet, which can happen for a newly launched "
        "model. Pass your own prices with price_per_1m={'prefill': .., 'sample': .., 'train': ..} (USD per 1M "
        "tokens). To cap on billed tokens instead, pass max_billed_tokens=N."
    )


def test_needs_a_cap():
    with pytest.raises(ValueError) as err:
        _wait(FakeJob([("InProgress", 0)]))
    assert str(err.value) == (
        "Set a budget to stop at: pass max_budget_usd (USD at list price), max_billed_tokens, or both."
    )


def test_timeout_stops_waiting_without_stopping_the_job():
    from sagemaker.core.utils.exceptions import TimeoutExceededError

    clock = iter(range(0, 10_000, 60))
    job = FakeJob([("InProgress", 1_000)])
    with pytest.raises(TimeoutExceededError):
        _wait(job, max_budget_usd=1.0, timeout=120, now=lambda: next(clock))
    assert job.stops == 0


def test_agent_rft_job_wait_routes_budget_args_to_the_budget_loop():
    rft = AgentRFTJob(FakeJob([("Completed", 0)]))
    with (
        patch("sagemaker.train.budget.job.wait_with_budget") as wb,
        patch("sagemaker.train.common_utils.job_wait.wait") as plain,
    ):
        rft.wait(max_budget_usd=5.0, poll=30, timeout=600)
    plain.assert_not_called()
    assert wb.call_args.kwargs["max_budget_usd"] == 5.0
    assert wb.call_args.kwargs["poll"] == 30
    assert wb.call_args.kwargs["timeout"] == 600


class StuckStoppingJob(FakeJob):
    """stop() moves the job to Stopping, and it never reaches a terminal state."""

    def refresh(self):
        if self.stops:
            self.job_status = "Stopping"
            return
        super().refresh()


def test_a_job_that_never_finishes_stopping_still_raises_after_stop_timeout():
    clock = iter(range(0, 100_000, 60))
    job = StuckStoppingJob([("InProgress", 500_000), ("InProgress", 1_200_000)])
    with pytest.raises(BudgetExceededError) as e:
        _wait(job, max_budget_usd=1.0, stop_timeout=300, now=lambda: next(clock))
    assert job.stops == 1
    assert "job still Stopping after 300 s" in e.value.stop_reason
    assert e.value.last_saved_state_path is None
