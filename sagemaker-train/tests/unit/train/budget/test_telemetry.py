"""Telemetry events from the training session clients, the budget controls and AgentRFTJob.wait."""

import threading
from unittest.mock import patch

import pytest

from sagemaker.core.telemetry.telemetry_logging import FEATURE_TO_CODE
from sagemaker.train.agent_rft_job import AgentRFTJob
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.budget.guard import BudgetGuard
from sagemaker.train.budget.logger import SpendLogger
from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer
from sagemaker.train.training_session.service_client import ServiceClient
from sagemaker.train.training_session.training_client import TrainingClient


class FakeSMSession:
    boto_region_name = "us-west-2"
    sagemaker_config = None
    local_mode = False


class Stub:
    """Holds only a SageMaker session, so the wrapped body fails on its first other attribute."""

    def __init__(self):
        self._sagemaker_session = FakeSMSession()

    def __getattr__(self, name):
        raise AttributeError(name)


@pytest.fixture
def send():
    with (
        patch(
            "sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config",
            return_value=False,
        ),
        patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send,
        patch(
            "sagemaker.core.telemetry.telemetry_logging._get_default_sagemaker_session",
            return_value=FakeSMSession(),
        ),
    ):
        yield send


ENTRY_POINTS = [
    (
        ServiceClient.create_lora_training_client,
        ("m",),
        "ServiceClient.create_lora_training_client",
    ),
    (
        ServiceClient.create_training_client_from_state,
        ("arn",),
        "ServiceClient.create_training_client_from_state",
    ),
    (
        ServiceClient.create_training_client_from_state_with_optimizer,
        ("arn",),
        "ServiceClient.create_training_client_from_state_with_optimizer",
    ),
    (ServiceClient.create_sampling_client, (), "ServiceClient.create_sampling_client"),
    (ServiceClient.estimate_cost, ("m",), "ServiceClient.estimate_cost"),
    (TrainingClient.run_pilot, ([],), "TrainingClient.run_pilot"),
    (TrainingClient.estimate_cost, (), "TrainingClient.estimate_cost"),
    (BaseTrainer.estimate_cost, (), "BaseTrainer.estimate_cost"),
    (AgentRFTJob.wait, (), "AgentRFTJob.wait"),
    (AgentRFTJob.stream_logs, (), "AgentRFTJob.stream_logs"),
    (AgentRFTJob.stop, (), "AgentRFTJob.stop"),
    (AgentRFTJob.delete, (), "AgentRFTJob.delete"),
    (AgentRFTJob.get_mlflow_url, (), "AgentRFTJob.get_mlflow_url"),
    (MultiTurnRLTrainer.stream_logs, (), "MultiTurnRLTrainer.stream_logs"),
]


@pytest.mark.parametrize("method, args, func_name", ENTRY_POINTS, ids=[e[2] for e in ENTRY_POINTS])
def test_entry_point_sends_a_model_customization_event_with_its_name(send, method, args, func_name):
    with pytest.raises(Exception):
        method(Stub(), *args)
    status, features, *_, extra = send.call_args.args
    assert status == 0
    assert features[0] == FEATURE_TO_CODE["MODEL_CUSTOMIZATION"]
    assert extra.startswith(func_name + "&")


def test_agent_rft_job_get_sends_an_event(send):
    with patch("sagemaker.train.agent_rft_job.Job") as job:
        job.get.side_effect = RuntimeError("no AWS in unit tests")
        with pytest.raises(RuntimeError):
            AgentRFTJob.get("j")
    assert send.call_args.args[-1].startswith("AgentRFTJob.get&")


def test_agent_rft_job_get_all_counts_the_call_and_stays_lazy(send):
    class Listing:
        pages_read = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.pages_read += 1
            raise StopIteration

    listing = Listing()
    with patch("sagemaker.train.agent_rft_job.Job") as job:
        job.get_all.return_value = listing
        jobs = AgentRFTJob.get_all()
        assert send.call_args.args[-1].startswith("AgentRFTJob.get_all&")
        assert listing.pages_read == 0
        assert list(jobs) == []
    assert listing.pages_read == 1


@pytest.mark.parametrize("cls", [BudgetGuard, SpendLogger])
def test_budget_controls_send_an_event_only_when_start_starts_polling(send, cls):
    controller = object.__new__(cls)
    controller.service_client = Stub()
    controller.training_client = None
    controller._stop = threading.Event()
    controller._thread = None
    with patch(f"{cls.__module__}.threading.Thread") as thread:
        thread.return_value.is_alive.return_value = True
        controller.start()
        assert send.call_count == 1
        assert send.call_args.args[0] == 1
        assert send.call_args.args[-1].startswith(f"{cls.__name__}.start&")
        controller.start()
    assert send.call_count == 1
    thread.assert_called_once()


@pytest.mark.parametrize(
    "kwargs, flags",
    [
        ({}, ("x-hasMaxBudgetUsd=false", "x-hasMaxBilledTokens=false")),
        ({"max_budget_usd": 5.0}, ("x-hasMaxBudgetUsd=true", "x-hasMaxBilledTokens=false")),
        ({"max_billed_tokens": 1000}, ("x-hasMaxBudgetUsd=false", "x-hasMaxBilledTokens=true")),
    ],
)
def test_agent_rft_job_wait_says_whether_a_budget_was_set(send, kwargs, flags):
    with pytest.raises(Exception):
        AgentRFTJob.wait(Stub(), **kwargs)
    extra = send.call_args.args[-1]
    for flag in flags:
        assert "&" + flag in extra


def test_session_clients_and_budget_controls_report_the_service_clients_session():
    svc = object.__new__(ServiceClient)
    svc._sagemaker_session = FakeSMSession()
    tc = object.__new__(TrainingClient)
    tc._service_client = svc
    guard = object.__new__(BudgetGuard)
    guard.service_client = svc
    spend = object.__new__(SpendLogger)
    spend.service_client = None
    spend.training_client = tc
    for holder in (tc, guard, spend):
        assert holder._sagemaker_session is svc._sagemaker_session


@pytest.mark.parametrize(
    "method",
    ["create_training_client_from_state", "create_training_client_from_state_with_optimizer"],
)
def test_a_restore_from_state_sends_one_event(send, method):
    svc = object.__new__(ServiceClient)
    svc._sagemaker_session = FakeSMSession()
    with pytest.raises(Exception):
        getattr(svc, method)("arn:mp", base_model="m")
    assert [c.args[-1].split("&")[0] for c in send.call_args_list] == [f"ServiceClient.{method}"]
