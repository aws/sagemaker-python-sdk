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
"""optimize_step="container": a real Bedrock APO job run from the optimize step."""

from __future__ import absolute_import

import pytest

from sagemaker.train.prompt_optimization import job_runner
from sagemaker.train.prompt_optimization.apo_backend import apo_client_token
from sagemaker.train.prompt_optimization.pipeline_layout import (
    CONTAINER_APO_MARGIN_S,
    CONTAINER_OPTIMIZE_CAP_S,
)

from .test_pipeline_build import _ctx as _build_ctx
from .test_pipeline_build import _definition, _orch, _steps
from .test_pipeline_groups import _ctx

INPUT = "s3://bucket/proj/prompt-optimization/r1/apo/input.jsonl"


@pytest.fixture
def session(monkeypatch):
    import boto3
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    return PipelineSession(
        boto_session=boto3.Session(region_name="us-west-2"), default_bucket="bucket"
    )


JOB = "arn:aws:bedrock:us-west-2:000000000000:advanced-prompt-optimization-job/%s"


class _Bedrock:
    """Fake Bedrock APO: one job per clientToken, with a scripted status per job."""

    def __init__(self, statuses_by_job=None, final="Completed"):
        self.by_token = {}
        self.statuses = dict(statuses_by_job or {})
        self.final = final
        self.creates = []
        self.stopped = []
        self.names = set()

    def create_advanced_prompt_optimization_job(self, **req):
        self.creates.append(req)
        token, name = req["clientToken"], req["jobName"]
        if token not in self.by_token:
            # Like the real service: a job name can't be reused with a new token.
            if name in self.names:
                from botocore.exceptions import ClientError

                raise ClientError(
                    {"Error": {"Code": "ConflictException", "Message": "already exists"}},
                    "CreateAdvancedPromptOptimizationJob",
                )
            self.by_token[token] = JOB % ("j%d" % (len(self.by_token) + 1))
            self.names.add(name)
        return {"jobArn": self.by_token[token]}

    def get_advanced_prompt_optimization_job(self, jobIdentifier):
        return {"jobStatus": self.statuses.get(jobIdentifier, self.final)}

    def stop_advanced_prompt_optimization_job(self, jobIdentifier):
        self.stopped.append(jobIdentifier)


@pytest.fixture(autouse=True)
def _no_stoppers(monkeypatch):
    monkeypatch.setattr(job_runner, "_STOPPERS", [])


def _run(bedrock, **inputs):
    inputs = dict({"apo_input_s3": INPUT, "apo_mode": "container"}, **inputs)
    return job_runner.group_optimize(_ctx(), inputs, bedrock=bedrock)


def test_container_runs_one_real_apo_job_and_returns_its_output():
    bedrock = _Bedrock()
    state = _run(bedrock, target_identifier="us.amazon.nova-micro-v1:0")
    assert len(bedrock.creates) == 1
    req = bedrock.creates[0]
    assert req["inputConfig"] == {"s3Uri": INPUT}
    assert req["outputConfig"]["s3Uri"].endswith("/prompt-optimization/r1/apo/out/")
    assert req["modelConfigurations"][0]["modelId"] == "us.amazon.nova-micro-v1:0"
    assert req["clientToken"] == apo_client_token("r1")
    assert state["apo_job_arn"] == JOB % "j1"
    assert state["job_status"] == "Completed"
    assert state["apo_output_s3"] == req["outputConfig"]["s3Uri"]


def test_a_retried_step_gets_the_same_job_back():
    bedrock = _Bedrock()
    first = _run(bedrock)["apo_job_arn"]
    second = _run(bedrock)["apo_job_arn"]
    assert first == second
    assert len({c["clientToken"] for c in bedrock.creates}) == 1


def test_a_resume_after_a_failed_job_submits_a_new_job():
    """RetryPipelineExecution reruns optimize with the same RunId (fix 3)."""
    bedrock = _Bedrock(statuses_by_job={JOB % "j1": "Failed"})
    state = _run(bedrock)
    assert state["apo_job_arn"] == JOB % "j2"
    tokens = [c["clientToken"] for c in bedrock.creates]
    assert tokens == [apo_client_token("r1"), apo_client_token("r1", JOB % "j1")]
    names = [c["jobName"] for c in bedrock.creates]
    assert names[1] == names[0] + "-rj1"


def test_a_crash_after_a_resubmit_gets_the_resubmitted_job_back():
    bedrock = _Bedrock(statuses_by_job={JOB % "j1": "Failed"})
    assert _run(bedrock)["apo_job_arn"] == JOB % "j2"
    assert _run(bedrock)["apo_job_arn"] == JOB % "j2"
    assert len(bedrock.by_token) == 2


def test_a_second_resume_after_two_failures_submits_a_third_job():
    bedrock = _Bedrock(statuses_by_job={JOB % "j1": "Failed", JOB % "j2": "Stopped"})
    assert _run(bedrock)["apo_job_arn"] == JOB % "j3"


def test_endless_failures_stop_after_the_resubmit_limit():
    class _AlwaysFailed(_Bedrock):
        def get_advanced_prompt_optimization_job(self, jobIdentifier):
            return {"jobStatus": "Failed"}

    with pytest.raises(RuntimeError, match="start a new run"):
        _run(_AlwaysFailed())


def test_sigterm_stops_the_apo_job():
    """Fix 2: the stop handler holds a stopper for the job once it exists."""
    bedrock = _Bedrock()
    _run(bedrock)
    assert len(job_runner._STOPPERS) == 1
    label, stop = job_runner._STOPPERS[0]
    stop()
    assert bedrock.stopped == [JOB % "j1"]


def test_a_failed_apo_job_fails_the_step():
    class _FailsWhileWaiting(_Bedrock):
        calls = 0

        def get_advanced_prompt_optimization_job(self, jobIdentifier):
            _FailsWhileWaiting.calls += 1
            # The submit check sees InProgress; the wait then sees Failed.
            return {"jobStatus": "InProgress" if _FailsWhileWaiting.calls == 1 else "Failed"}

    with pytest.raises(RuntimeError, match="ended Failed"):
        _run(_FailsWhileWaiting())


def test_the_wait_ends_before_the_step_cap():
    """Fix 1: the step has a 6 h cap and the wait stops the job before it."""
    captured = {}

    from sagemaker.train.prompt_optimization import apo_backend

    original = apo_backend.BedrockAPOBackend.__init__

    def _spy(self, *args, **kwargs):
        captured.update(kwargs)
        original(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(apo_backend.BedrockAPOBackend, "__init__", _spy)
        _run(_Bedrock())
    assert captured["timeout_s"] == CONTAINER_OPTIMIZE_CAP_S - CONTAINER_APO_MARGIN_S
    assert CONTAINER_OPTIMIZE_CAP_S == 6 * 3600


def test_the_mock_still_makes_no_bedrock_call(monkeypatch):
    from .test_pipeline_groups import _ctx as ctx_

    called = []
    monkeypatch.setattr(job_runner, "_run_container_apo", lambda *a, **k: called.append(1))
    with pytest.raises(Exception):
        job_runner.group_optimize(ctx_(), {})  # no input -> the mock's own error
    assert called == []


# --- graph ---------------------------------------------------------------- #


def test_container_graph_differs_from_mock_only_at_optimize(session):
    _p, mock_def = _definition(_orch(), _build_ctx(), session)
    _p, cont_def = _definition(_orch(optimize_step="container"), _build_ctx(), session)
    mock_steps, cont_steps = _steps(mock_def), _steps(cont_def)
    assert set(mock_steps) == set(cont_steps)
    for name in mock_steps:
        if name != "PromptOptimization":
            assert mock_steps[name] == cont_steps[name], name
    opt = cont_steps["PromptOptimization"]
    assert opt["Type"] == "Processing"
    assert opt["Arguments"]["StoppingCondition"]["MaxRuntimeInSeconds"] == CONTAINER_OPTIMIZE_CAP_S
    args = opt["Arguments"]["AppSpecification"]["ContainerArguments"]
    assert args[args.index("--in-apo-mode") + 1] == "container"
    assert "--in-target-identifier" in args
    mock_args = mock_steps["PromptOptimization"]["Arguments"]
    mock_cap = mock_args["StoppingCondition"]["MaxRuntimeInSeconds"]
    assert mock_cap == 30 * 60


def test_container_needs_a_pipeline_orchestrator():
    from sagemaker.train.prompt_optimization.api import optimize_prompt
    from sagemaker.train.prompt_optimization.orchestrator import Orchestrator

    class _Other(Orchestrator):
        def execute(self, ctx, manifest, resume=False):  # pragma: no cover
            raise AssertionError("not started")

    with pytest.raises(ValueError, match="needs a PipelineOrchestrator"):
        optimize_prompt(
            project_name="p",
            model="m",
            offline=True,
            optimize_step="container",
            orchestrator=_Other(),
        )


def _client_error(code, message):
    from botocore.exceptions import ClientError

    return ClientError(
        {"Error": {"Code": code, "Message": message}}, "CreateAdvancedPromptOptimizationJob"
    )


def test_a_target_validation_timeout_is_retried(monkeypatch):
    """Seen live: APO re-validates a busy endpoint on create and times out."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    errors = [
        _client_error("ValidationException", "Validation of SageMaker target 'x' timed out."),
        _client_error(
            "ValidationException", "SageMaker target 'x' rejected the chat completions probe."
        ),
        _client_error("ThrottlingException", "slow down"),
    ]

    class _Flaky(_Bedrock):
        def create_advanced_prompt_optimization_job(self, **req):
            if errors:
                raise errors.pop(0)
            return super().create_advanced_prompt_optimization_job(**req)

    assert _run(_Flaky())["apo_job_arn"] == JOB % "j1"
    assert errors == []


def test_a_real_validation_error_is_not_retried(monkeypatch):
    from botocore.exceptions import ClientError

    calls = []

    class _Bad(_Bedrock):
        def create_advanced_prompt_optimization_job(self, **req):
            calls.append(1)
            raise _client_error(
                "ValidationException", "evaluationMetricLambdaArn is not accessible"
            )

    with pytest.raises(ClientError):
        _run(_Bad())
    assert len(calls) == 1
