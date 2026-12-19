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
"""Pipeline-mode run state, wait/results/attach, resume and optimize_step (2.19-2.22)."""

from __future__ import absolute_import

import json
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization.api import optimize_prompt
from sagemaker.train.prompt_optimization.manifest import RunStatus
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator
from sagemaker.train.prompt_optimization.pipeline_state import PipelineRunState
from sagemaker.train.prompt_optimization.run import PromptOptimizationRun

from .test_pipeline_phases import FakeS3

EXEC = "arn:aws:sagemaker:us-west-2:000000000000:pipeline/apo-proj/execution/e1"
SUMMARY = {
    "apo_job_arn": "arn:aws:bedrock:us-west-2:000000000000:advanced-prompt-optimization-job/echo-r1",
    "initial_prompt_version_arn": "arn:aws:bedrock:us-west-2:000000000000:prompt/I:1",
    "optimized_prompt_version_arn": "arn:aws:bedrock:us-west-2:000000000000:prompt/O:1",
    "initial_dataset_s3": "s3://bucket/proj/prompt-optimization/r1/eval/initial.jsonl",
    "optimized_dataset_s3": "s3://bucket/proj/prompt-optimization/r1/eval/optimized.jsonl",
    "optimized_template_sha256": "0" * 64,
}


def _steps_page(steps, token=None):
    page = {"PipelineExecutionSteps": steps}
    if token:
        page["NextToken"] = token
    return page


def _sm(status="Succeeded", steps=None):
    sm = mock.MagicMock()
    sm.describe_pipeline_execution.return_value = {
        "PipelineExecutionStatus": status,
        "PipelineVersionId": 3,
        "LastModifiedTime": "2026-11-03T00:00:00Z",
    }
    steps = (
        steps
        if steps is not None
        else [
            {
                "StepName": "EvaluateInitial",
                "StepStatus": "Succeeded",
                "Metadata": {"Job": {"Arn": "arn:aws:sagemaker:us-west-2:0:job/ei"}},
            },
            {
                "StepName": "EvaluateOptimized",
                "StepStatus": "Succeeded",
                "Metadata": {"Job": {"Arn": "arn:aws:sagemaker:us-west-2:0:job/eo"}},
            },
        ]
    )
    rest = [
        {
            "StepName": "Finalize",
            "StepStatus": "Succeeded",
            "Metadata": {
                "ProcessingJob": {"Arn": "arn:aws:sagemaker:us-west-2:0:processing-job/pf"}
            },
        },
        {"StepName": "Finalize", "StepStatus": "Failed", "FailureReason": "older attempt"},
    ]
    sm.list_pipeline_execution_steps.side_effect = [
        _steps_page(steps, "t1"),
        _steps_page(rest),
    ] * 20
    sm.describe_processing_job.return_value = {
        "ProcessingOutputConfig": {
            "Outputs": [
                {
                    "OutputName": "state",
                    "S3Output": {"S3Uri": "s3://bucket/proj/prompt-optimization/r1/state/finalize"},
                }
            ]
        }
    }
    sm.list_pipeline_parameters_for_execution.return_value = {"PipelineParameters": []}
    sm.describe_job.side_effect = lambda JobName, JobCategory: {
        "JobConfigDocument": json.dumps(
            {"OutputDataConfig": {"S3OutputPath": "s3://bucket/proj/eval/r1/%s/x" % JobName}}
        )
    }
    return sm


def _s3():
    s3 = FakeS3()
    s3.put_object(
        Bucket="bucket",
        Key="proj/prompt-optimization/r1/state/finalize/summary.json",
        Body=json.dumps(SUMMARY),
    )
    return s3


def _state(sm=None):
    return PipelineRunState(EXEC, sagemaker_client=sm or _sm(), s3_client=_s3())


# --- 2.19 pipeline_state ---------------------------------------------------- #


def test_status_reads_describe_pipeline_execution():
    assert _state(_sm("Executing")).status() == "Executing"


def test_steps_pages_and_keeps_the_newest_attempt():
    steps = _state().steps()
    assert sorted(steps) == ["EvaluateInitial", "EvaluateOptimized", "Finalize"]
    assert steps["Finalize"]["status"] == "Succeeded"


def test_summary_reads_finalizes_state_output():
    assert _state().summary() == SUMMARY


def test_eval_job_arns_come_from_job_step_metadata():
    assert _state().eval_job_arns() == {
        "initial": "arn:aws:sagemaker:us-west-2:0:job/ei",
        "optimized": "arn:aws:sagemaker:us-west-2:0:job/eo",
    }


def test_failed_steps_report_name_and_reason():
    sm = _sm(
        "Failed",
        steps=[{"StepName": "Prepare", "StepStatus": "Failed", "FailureReason": "split missing"}],
    )
    assert _state(sm).failed_steps() == [("Prepare", "split missing")]


_BARE = "ClientError: AlgorithmError: , exit code: 1"
_JOB = {"ProcessingJob": {"Arn": "arn:aws:sagemaker:us-west-2:0:processing-job/apo-optimize-x"}}


def test_failed_steps_use_the_processing_jobs_exit_message():
    sm = _sm(
        "Failed",
        steps=[
            {
                "StepName": "PromptOptimization",
                "StepStatus": "Failed",
                "FailureReason": _BARE,
                "Metadata": _JOB,
            }
        ],
    )
    sm.describe_processing_job.return_value = {"ExitMessage": "ValidationException: no model"}
    assert _state(sm).failed_steps() == [
        ("PromptOptimization", "ValidationException: no model (%s)" % _BARE)
    ]
    sm.describe_processing_job.assert_called_once_with(ProcessingJobName="apo-optimize-x")


def test_failed_steps_keep_the_step_reason_without_an_exit_message():
    sm = _sm(
        "Failed",
        steps=[
            {
                "StepName": "PromptOptimization",
                "StepStatus": "Failed",
                "FailureReason": _BARE,
                "Metadata": _JOB,
            }
        ],
    )
    sm.describe_processing_job.return_value = {"ExitMessage": ""}
    assert _state(sm).failed_steps() == [("PromptOptimization", _BARE)]
    sm.describe_processing_job.side_effect = RuntimeError("AccessDenied")
    assert _state(sm).failed_steps() == [("PromptOptimization", _BARE)]


@pytest.mark.parametrize(
    "execution,running,expected",
    [
        ("Succeeded", None, RunStatus.COMPLETED),
        ("Failed", None, RunStatus.FAILED),
        ("Stopped", None, RunStatus.FAILED),
        ("Executing", "PromptOptimization", RunStatus.OPTIMIZING),
        ("Executing", "EvaluateInitial", RunStatus.EVALUATING),
        ("Executing", "Endpoint", RunStatus.PROVISIONING_TARGET),
    ],
)
def test_run_status_maps_the_execution(execution, running, expected):
    steps = {running: {"status": "Executing"}} if running else {}
    assert _state().run_status(execution, steps) == expected


def test_eval_scores_read_each_jobs_scores_file():
    state = _state()
    with (
        mock.patch(
            "sagemaker.train.prompt_optimization.evaluation.GenAIEvaluationJob.scores",
            return_value={"accuracy": 0.5},
        ),
        mock.patch(
            "sagemaker.train.prompt_optimization.evaluation.GenAIEvaluationJob.criteria",
            return_value=None,
        ),
        mock.patch(
            "sagemaker.train.prompt_optimization.evaluation.normalize_scores",
            side_effect=lambda scores, criteria, metric: {"quality": scores["accuracy"]},
        ),
    ):
        assert state.eval_scores() == {"initial": {"quality": 0.5}, "optimized": {"quality": 0.5}}


# --- 2.20 run: wait / results / status / attach ----------------------------- #


def _attached(sm=None):
    run = PromptOptimizationRun.attach(EXEC)
    run._orchestrator._state = PipelineRunState(EXEC, sagemaker_client=sm or _sm(), s3_client=_s3())
    return run


def test_attach_rebuilds_a_run_from_the_execution_arn():
    run = _attached()
    assert run.execution_arn == EXEC
    assert run.status == "Succeeded"  # the service's string (contract)
    assert run.run_status == RunStatus.COMPLETED
    assert run.execution_status == "Succeeded"
    assert run.context.region == "us-west-2"


def test_wait_polls_until_terminal():
    sm = _sm()
    sm.describe_pipeline_execution.side_effect = [
        {"PipelineExecutionStatus": "Executing"},
    ] + [{"PipelineExecutionStatus": "Succeeded"}] * 5
    run = _attached(sm)
    with (
        mock.patch("time.sleep") as sleep,
        mock.patch.object(PipelineRunState, "eval_scores", return_value={}),
    ):
        results = run.wait()
    sleep.assert_called_once_with(30)
    assert results.apo_job_arn == SUMMARY["apo_job_arn"]


def test_wait_raises_with_the_failed_step():
    sm = _sm(
        "Failed",
        steps=[{"StepName": "Prepare", "StepStatus": "Failed", "FailureReason": "split missing"}],
    )
    with pytest.raises(RuntimeError, match="Prepare: split missing"):
        _attached(sm).wait()


def test_results_come_from_the_summary_and_the_eval_jobs():
    run = _attached()
    with mock.patch.object(
        PipelineRunState,
        "eval_scores",
        return_value={"initial": {"quality": 0.4}, "optimized": {"quality": 0.7}},
    ):
        results = run.results
    ctx = run.context
    assert ctx.apo_job_arn == SUMMARY["apo_job_arn"]
    assert ctx.initial_prompt_version_arn == SUMMARY["initial_prompt_version_arn"]
    assert ctx.optimized_prompt_version_arn == SUMMARY["optimized_prompt_version_arn"]
    assert ctx.eval_job_arns["optimized"].endswith("job/eo")
    assert ctx.responses_s3["optimized"] == SUMMARY["optimized_dataset_s3"]
    assert results.scores["optimized"]["quality"] == 0.7


def test_the_default_orchestrator_is_the_pipeline_one():
    run = optimize_prompt(project_name="proj", model="m", prompt="Answer: {{query}}", offline=True)
    assert isinstance(run._orchestrator, PipelineOrchestrator)
    assert run.status is None and run.run_status == RunStatus.CREATED
    assert run.execution_arn is None


# --- 2.21 resume ------------------------------------------------------------ #


def test_resume_retries_a_failed_execution_once_with_a_stable_token():
    sm = _sm("Failed")
    run = _attached(sm)
    with mock.patch.object(run._orchestrator, "_start_pipeline") as start:
        run.resume()
    start.assert_not_called()
    sm.retry_pipeline_execution.assert_called_once()
    kwargs = sm.retry_pipeline_execution.call_args.kwargs
    assert kwargs["PipelineExecutionArn"] == EXEC
    token = kwargs["ClientRequestToken"]
    _attached(sm).resume()
    assert sm.retry_pipeline_execution.call_args.kwargs["ClientRequestToken"] == token
    sm.start_pipeline_execution.assert_not_called()


@pytest.mark.parametrize("status", ["Executing", "Succeeded", "Stopped", "Stopping"])
def test_resume_of_a_non_failed_execution_raises_naming_the_status(status):
    sm = _sm(status)
    with pytest.raises(ValueError, match="is %s" % status):
        _attached(sm).resume()
    sm.retry_pipeline_execution.assert_not_called()


def test_resume_without_an_execution_raises():
    orch = PipelineOrchestrator(mode="pipeline")
    with pytest.raises(ValueError, match="started"):
        orch.resume()


def _no_aws(monkeypatch):
    """These tests build real backends without calling AWS: pin region and account."""
    import sagemaker.train.prompt_optimization.api as api_mod

    monkeypatch.setattr(
        api_mod,
        "_resolve_region_account",
        lambda region, *_: (region or "us-west-2", "111111111111"),
    )


# --- 2.22 optimize_step ----------------------------------------------------- #


def test_optimize_step_none_keeps_the_orchestrators_container_default(monkeypatch):
    _no_aws(monkeypatch)
    orch = PipelineOrchestrator(mode="pipeline")
    optimize_prompt(
        project_name="proj", model="m", prompt="{{query}}", s3_base="s3://b/p", orchestrator=orch
    )
    assert orch.optimize_step == "container"


def test_optimize_step_none_with_apo_mock_or_offline_picks_mock(monkeypatch):
    _no_aws(monkeypatch)
    for flag in ("apo_mock", "offline"):
        orch = PipelineOrchestrator(mode="pipeline")
        optimize_prompt(
            project_name="proj", model="m", prompt="{{query}}", orchestrator=orch, **{flag: True}
        )
        assert orch.optimize_step == "mock", flag


def test_optimize_step_none_keeps_an_orchestrator_built_with_mock(monkeypatch):
    _no_aws(monkeypatch)
    orch = PipelineOrchestrator(mode="pipeline", optimize_step="mock")
    optimize_prompt(
        project_name="proj", model="m", prompt="{{query}}", s3_base="s3://b/p", orchestrator=orch
    )
    assert orch.optimize_step == "mock"


def test_optimize_step_rejects_native_and_other_values_and_needs_a_pipeline_orchestrator():
    from sagemaker.train.prompt_optimization.orchestrator import Orchestrator

    class _Other(Orchestrator):
        def execute(self, ctx, manifest, resume=False):  # pragma: no cover
            raise AssertionError("not started")

    for value in ("native", "real"):
        with pytest.raises(ValueError, match="'container' or 'mock'"):
            optimize_prompt(project_name="proj", model="m", offline=True, optimize_step=value)
    with pytest.raises(ValueError, match="needs a PipelineOrchestrator"):
        optimize_prompt(
            project_name="proj",
            model="m",
            offline=True,
            optimize_step="container",
            orchestrator=_Other(),
        )


# --- D9 renames: executions started before them still read (S11) ------------ #


def test_pre_d9_step_names_are_read_under_their_new_names():
    old = [
        {
            "StepName": "eval-initial",
            "StepStatus": "Succeeded",
            "Metadata": {"Job": {"Arn": "arn:aws:sagemaker:us-west-2:0:job/ei"}},
        },
        {"StepName": "target-model-1", "StepStatus": "Succeeded"},
        {"StepName": "prep", "StepStatus": "Failed", "FailureReason": "split missing"},
    ]
    state = _state(_sm(steps=old))
    steps = state.steps()
    assert {"EvaluateInitial", "Model2", "Prepare", "Finalize"} <= set(steps)
    assert state.eval_job_arns(steps) == {"initial": "arn:aws:sagemaker:us-west-2:0:job/ei"}
    assert state.failed_steps(steps) == [("Prepare", "split missing")]


@pytest.mark.parametrize(
    "running, phase",
    [
        ("Model2", RunStatus.PROVISIONING_TARGET),
        ("target-endpoint", RunStatus.PROVISIONING_TARGET),
        ("Prepare", RunStatus.PREPARING_DATA),
        ("PromptOptimization", RunStatus.OPTIMIZING),
        ("Finalize", RunStatus.PUBLISHING),
        ("EvaluateOptimized", RunStatus.EVALUATING),
        ("delete", RunStatus.CLEANING_UP),
    ],
)
def test_running_step_maps_to_its_phase(running, phase):
    sm = _sm("Executing", steps=[{"StepName": running, "StepStatus": "Executing"}])
    assert _state(sm).run_status() == phase


# --- results.json (S12) ------------------------------------------------------ #


def _with_results(sm, s3, config_uri="s3://bucket/proj/prompt-optimization/r1/config"):
    sm.list_pipeline_parameters_for_execution.return_value = {
        "PipelineParameters": [{"Name": "ConfigUri", "Value": config_uri}]
    }
    doc = {
        "run_id": "r1",
        "pipeline_execution_arn": EXEC,
        "apo_job_arn": SUMMARY["apo_job_arn"],
        "initial_prompt_version_arn": SUMMARY["initial_prompt_version_arn"],
        "initial_prompt": "Q {{query}}",
        "optimized_prompt": {"text": "Better {{query}}", "parts": {"user": "Better {{query}}"}},
        "evaluated": ["initial", "optimized"],
    }
    s3.put_object(
        Bucket="bucket", Key="proj/prompt-optimization/r1/results.json", Body=json.dumps(doc)
    )
    return doc


def test_results_document_reads_results_json_and_adds_the_eval_part():
    sm, s3 = _sm(), _s3()
    _with_results(sm, s3)
    state = PipelineRunState(EXEC, sagemaker_client=sm, s3_client=s3)
    assert state.run_prefix() == "s3://bucket/proj/prompt-optimization/r1/"
    with mock.patch.object(state, "eval_scores", return_value={}):
        doc = state.results_document()
    assert doc["run_id"] == "r1" and doc["optimized_prompt"]["text"] == "Better {{query}}"
    assert doc["eval_job_arns"] == {
        "initial": "arn:aws:sagemaker:us-west-2:0:job/ei",
        "optimized": "arn:aws:sagemaker:us-west-2:0:job/eo",
    }
    assert doc["winner"] is None  # no scores read


def test_results_document_falls_back_to_summary_for_an_older_run():
    sm = _sm()
    sm.list_pipeline_parameters_for_execution.return_value = {
        "PipelineParameters": [{"Name": "ConfigUri", "Value": "s3://b/apo-pipeline/runs/r/config"}]
    }
    state = PipelineRunState(EXEC, sagemaker_client=sm, s3_client=_s3())
    assert state.run_prefix() is None
    with mock.patch.object(state, "eval_scores", return_value={}):
        doc = state.results_document()
    assert doc["apo_job_arn"] == SUMMARY["apo_job_arn"]
    assert doc["optimized_prompt"]["prompt_version_arn"] == SUMMARY["optimized_prompt_version_arn"]
