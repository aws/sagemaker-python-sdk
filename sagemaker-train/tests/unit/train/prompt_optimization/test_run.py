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
"""PromptOptimizationRun, the contract handle (S13). No AWS: every client is a fake."""

from __future__ import absolute_import

import json
from unittest import mock

import pytest
from botocore.exceptions import ClientError

from sagemaker.train.prompt_optimization import PromptOptimizationFailed
from sagemaker.train.prompt_optimization.pipeline_state import PipelineRunState
from sagemaker.train.prompt_optimization.run import (
    PromptOptimizationRun,
    apo_job_name_prefix,
)

from .not_found import not_found_error
from .test_pipeline_phases import FakeS3

EXEC = "arn:aws:sagemaker:us-west-2:000000000000:pipeline/apo-proj/execution/e1"
RUN_ID = "po-20261104-0123abcd"
PREFIX = "s3://bucket/proj/prompt-optimization/%s/" % RUN_ID
ARN = "arn:aws:sagemaker:us-west-2:000000000000:%s/%s"
EVAL_JOB = "arn:aws:sagemaker:us-west-2:000000000000:job/apo-eval-%s-optimized" % RUN_ID


def _deploy_steps(status="Succeeded"):
    return [
        {"StepName": "Model", "StepStatus": "Succeeded",
         "Metadata": {"Model": {"Arn": ARN % ("model", RUN_ID)}}},
        {"StepName": "EndpointConfig", "StepStatus": "Succeeded",
         "Metadata": {"EndpointConfig": {"Arn": ARN % ("endpoint-config", RUN_ID)}}},
        {"StepName": "Endpoint", "StepStatus": "Succeeded",
         "Metadata": {"Endpoint": {"Arn": ARN % ("endpoint", RUN_ID)}}},
        {"StepName": "EvaluateOptimized", "StepStatus": status,
         "Metadata": {"Job": {"Arn": EVAL_JOB}}, "StartTime": "t0", "EndTime": "t1"},
    ]  # fmt: skip


class _SM:
    """A fake SageMaker client: one execution, its steps, tags and deletes."""

    def __init__(self, statuses, steps=None, tags=None, job_statuses=None):
        self.statuses = list(statuses)
        self.steps = _deploy_steps() if steps is None else steps
        self.tags = tags if tags is not None else {
            "apo-skeleton-owned": "true", "apo-run-id": RUN_ID
        }  # fmt: skip
        self.job_statuses = list(job_statuses or ["Completed"])
        self.calls = []
        self.gone = set()

    def _status(self):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def describe_pipeline_execution(self, PipelineExecutionArn):
        return {"PipelineExecutionStatus": self._status(), "PipelineExecutionArn": EXEC}

    def list_pipeline_execution_steps(self, **kw):
        return {"PipelineExecutionSteps": self.steps}

    def list_pipeline_parameters_for_execution(self, **kw):
        return {
            "PipelineParameters": [
                {"Name": "RunId", "Value": RUN_ID},
                {"Name": "ConfigUri", "Value": PREFIX + "config"},
            ]
        }

    def describe_processing_job(self, **kw):
        raise RuntimeError("no state output yet")

    def describe_job(self, JobName, JobCategory):
        status = self.job_statuses.pop(0) if len(self.job_statuses) > 1 else self.job_statuses[0]
        return {"JobStatus": status}

    def __getattr__(self, name):
        def call(**kw):
            self.calls.append((name, kw))
            if name.startswith("describe_"):
                key = (list(kw)[0], list(kw.values())[0])
                if key in self.gone:
                    raise not_found_error()
                arn = ARN % ("x", key[1])
                return {k: arn for k in ("EndpointArn", "EndpointConfigArn", "ModelArn")}
            if name == "list_tags":
                return {"Tags": [{"Key": k, "Value": v} for k, v in self.tags.items()]}
            if name.startswith("delete_"):
                self.gone.add((list(kw)[0], list(kw.values())[0]))
            return {}

        return call

    def called(self, name):
        return [kw for n, kw in self.calls if n == name]


class _Bedrock:
    def __init__(self, jobs=()):
        self.jobs = list(jobs)
        self.stopped = []

    def list_advanced_prompt_optimization_jobs(self, **kw):
        return {"jobSummaries": self.jobs}

    def stop_advanced_prompt_optimization_job(self, jobIdentifier):
        self.stopped.append(jobIdentifier)


def _s3():
    s3 = FakeS3()
    config = {
        "project_name": "proj", "model": "m", "prompt_template": "Q {{q}}",
        "run_id": RUN_ID, "region": "us-west-2", "s3_base": "s3://bucket/proj", "cleanup_after_run": True,
        "eval_keys": ["optimized"],
    }  # fmt: skip
    s3.put_object(
        Bucket="bucket",
        Key="proj/prompt-optimization/%s/config/config.json" % RUN_ID,
        Body=json.dumps(config),
    )
    doc = {
        "run_id": RUN_ID,
        "pipeline_execution_arn": EXEC,
        "apo_job_arn": "arn:aws:bedrock:us-west-2:0:advanced-prompt-optimization-job/j1",
        "initial_prompt_version_arn": "arn:i:1",
        "optimized_prompt": {"text": "Better {{q}}", "parts": {"user": "Better {{q}}"}},
        "evaluated": ["optimized"],
    }
    s3.put_object(
        Bucket="bucket", Key="proj/prompt-optimization/%s/results.json" % RUN_ID,
        Body=json.dumps(doc),
    )  # fmt: skip
    return s3


def _run(sm, s3=None):
    run = PromptOptimizationRun.attach(EXEC)
    run._orchestrator._state = PipelineRunState(EXEC, sagemaker_client=sm, s3_client=s3 or _s3())
    run._restore_config()
    return run


@pytest.fixture(autouse=True)
def _no_scores():
    with mock.patch.object(PipelineRunState, "eval_scores", return_value={}):
        yield


# --- properties ---------------------------------------------------------------- #


def test_properties_come_from_the_execution_and_its_config():
    sm = _SM(["Executing"], steps=[{"StepName": "Prepare", "StepStatus": "Executing"}])
    run = _run(sm)
    assert (run.arn, run.run_id, run.run_prefix) == (EXEC, RUN_ID, PREFIX)
    assert run.status == "Executing" and run.current_step == "Prepare"
    assert run.results is None  # not finished
    assert run.context.eval_keys == ["optimized"] and run.context.project_name == "proj"


def test_from_arn_takes_the_plane_from_the_session():
    session = mock.MagicMock()
    session.sagemaker_client.meta.endpoint_url = "https://beta.example/sagemaker"
    session.sagemaker_client.meta.region_name = "us-west-2"
    with mock.patch.object(PromptOptimizationRun, "_restore_config") as restore:
        run = PromptOptimizationRun.from_arn(EXEC, sagemaker_session=session)
    restore.assert_called_once()
    assert run._orchestrator.pipeline_endpoint_url == "https://beta.example/sagemaker"
    session.sagemaker_client.meta.endpoint_url = "https://api.sagemaker.us-west-2.amazonaws.com"
    from sagemaker.train.prompt_optimization.aws_clients import session_plane

    assert session_plane(session) is None and session_plane(None) is None


_CONFIGURED = {
    "project_name": "proj-id-1", "project_id": "proj-id-1", "model": "m",
    "evaluation_criteria": "arn:aws:sagemaker:us-west-2:0:hub-content/c/criteria/1",
    "eval_role_arn": "arn:aws:iam::0:role/eval", "role": "arn:aws:iam::0:role/run",
    "mlflow_resource_arn": "arn:aws:sagemaker:us-west-2:0:mlflow-app/a",
    "leaderboard_arn": "arn:aws:sagemaker:us-west-2:0:leaderboard/l",
    "max_tokens": 256, "temperature": 0.2, "endpoint_name": "ep-1",
    "cleanup_after_run": False, "eval_keys": ["optimized"],
    "run_id": RUN_ID, "region": "us-west-2", "s3_base": "s3://bucket/proj",
}  # fmt: skip


def _config_s3():
    """S3 with the run's config.json as the SDK itself serializes it."""
    from sagemaker.train.prompt_optimization.context import RunContext
    from sagemaker.train.prompt_optimization.job_mode import RunConfig
    from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate

    ctx = RunContext(prompt=PromptTemplate("Q {{query}}"), **_CONFIGURED)
    s3 = _s3()
    s3.put_object(
        Bucket="bucket",
        Key="proj/prompt-optimization/%s/config/config.json" % RUN_ID,
        Body=RunConfig.from_ctx(ctx).to_json(),
    )
    return s3


def test_from_arn_restores_every_setting_of_the_runs_config():
    real = PipelineRunState
    sm, s3 = _SM(["Succeeded"]), _config_s3()
    with mock.patch(
        "sagemaker.train.prompt_optimization.pipeline_state.PipelineRunState",
        lambda arn, **kw: real(arn, sagemaker_client=sm, s3_client=s3),
    ):
        run = PromptOptimizationRun.from_arn(EXEC)
        results = run.results
    ctx = run.context
    for name, value in _CONFIGURED.items():
        assert getattr(ctx, name) == value, name
    assert ctx.prompt.template == "Q {{query}}"
    # Step state still fills the run-level fields.
    assert results.apo_job_arn.endswith("/j1") and results.optimized_prompt is not None


def test_restoring_the_config_keeps_values_already_on_the_context():
    from sagemaker.train.prompt_optimization.context import RunContext
    from sagemaker.train.prompt_optimization.job_mode import RunConfig
    from sagemaker.train.prompt_optimization.run import apply_run_config

    config = RunConfig.from_ctx(RunContext(prompt=None, **_CONFIGURED))
    ctx = RunContext(project_name="", model="", eval_role_arn="arn:aws:iam::0:role/step")
    apply_run_config(ctx, config)
    assert ctx.eval_role_arn == "arn:aws:iam::0:role/step"
    assert ctx.project_id == "proj-id-1" and ctx.cleanup_after_run is False


def test_from_arn_of_an_old_run_without_config_uri_restores_only_the_run_id():
    sm = _SM(["Succeeded"])
    sm.list_pipeline_parameters_for_execution = lambda **kw: {
        "PipelineParameters": [{"Name": "RunId", "Value": RUN_ID}]
    }
    run = _run(sm)
    assert run.run_id == RUN_ID and run.context.project_id is None


# --- wait ----------------------------------------------------------------------- #


def test_wait_returns_the_results_read_from_results_json():
    sm = _SM(["Executing", "Succeeded"])
    sleeps = []
    results = _run(sm).wait(sleep=sleeps.append)
    assert sleeps == [30]
    assert results.run_id == RUN_ID and results.optimized_prompt.text == "Better {{q}}"
    assert results.eval_job_arns == {"optimized": EVAL_JOB} and results.winner is None


def test_wait_raises_prompt_optimization_failed_and_keeps_the_endpoint():
    steps = [{"StepName": "EvaluateOptimized", "StepStatus": "Failed", "FailureReason": "boom"}]
    sm = _SM(["Failed"], steps=_deploy_steps("Failed")[:3] + steps)
    with pytest.raises(PromptOptimizationFailed) as err:
        _run(sm).wait()
    assert (err.value.step, err.value.reason) == ("EvaluateOptimized", "boom")
    assert isinstance(err.value, RuntimeError)
    assert not sm.called("delete_endpoint")  # D7: retry() can reuse it


def test_wait_release_on_failure_deletes_the_runs_endpoint():
    sm = _SM(["Failed"])
    with pytest.raises(PromptOptimizationFailed):
        _run(sm).wait(release_on_failure=True)
    assert sm.called("delete_endpoint") == [{"EndpointName": RUN_ID}]


def test_wait_on_a_stopped_run_with_no_failed_step_names_the_execution():
    sm = _SM(["Stopped"])  # every step Succeeded: no step to name
    with pytest.raises(PromptOptimizationFailed) as err:
        _run(sm).wait()
    assert err.value.step is None and err.value.reason == "execution Stopped"
    assert not sm.called("delete_endpoint")


_GOOD_EXEC = "arn:aws:sagemaker:us-west-2:111122223333:pipeline/apo-p/execution/abc123"


def test_from_arn_refuses_a_malformed_arn():
    with pytest.raises(ValueError, match="needs a pipeline execution ARN"):
        PromptOptimizationRun.from_arn("not-an-arn")


def test_from_arn_refuses_a_missing_execution_and_logs_other_errors(caplog):
    def fake_state(error):
        class _SM:
            def __getattr__(self, name):
                def call(**kw):
                    raise error

                return call

        real = PipelineRunState
        return mock.patch(
            "sagemaker.train.prompt_optimization.pipeline_state.PipelineRunState",
            lambda arn, **kw: real(arn, sagemaker_client=_SM(), s3_client=FakeS3()),
        )

    missing = ClientError(
        {"Error": {"Code": "ResourceNotFound", "Message": "Pipeline execution does not exist"}},
        "DescribePipelineExecution",
    )
    with fake_state(missing):
        with pytest.raises(ValueError, match="no pipeline execution"):
            PromptOptimizationRun.from_arn(_GOOD_EXEC)
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "Describe")
    with fake_state(denied):
        run = PromptOptimizationRun.from_arn(_GOOD_EXEC)  # logged, not refused
    assert run.arn == _GOOD_EXEC and "not checked" in caplog.text


def test_wait_timeout_raises_and_leaves_the_run_running():
    sm = _SM(["Executing"])
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    with pytest.raises(TimeoutError, match="still Executing"):
        _run(sm).wait(timeout=100, sleep=sleep, clock=lambda: now[0])
    assert now[0] == pytest.approx(100)
    assert not sm.called("stop_pipeline_execution") and not sm.called("delete_endpoint")


# --- retry ---------------------------------------------------------------------- #


def test_retry_and_its_resume_alias():
    sm = _SM(["Failed"])
    run = _run(sm)
    assert run.retry() is run
    assert len(sm.called("retry_pipeline_execution")) == 1
    run.resume()
    tokens = [kw["ClientRequestToken"] for kw in sm.called("retry_pipeline_execution")]
    assert len(tokens) == 2 and tokens[0] == tokens[1]  # same failure: one retry
    with pytest.raises(ValueError, match="is Succeeded"):
        _run(_SM(["Succeeded"])).retry()


# --- release -------------------------------------------------------------------- #


def test_release_deletes_only_what_the_run_deployed_and_is_idempotent():
    sm = _SM(["Succeeded"])
    run = _run(sm)
    run.release()
    assert sm.called("delete_endpoint") == [{"EndpointName": RUN_ID}]
    assert sm.called("delete_endpoint_config") == [{"EndpointConfigName": RUN_ID}]
    assert sm.called("delete_model") == [{"ModelName": RUN_ID}]
    run.release()  # already gone: no error, nothing deleted twice
    assert len(sm.called("delete_endpoint")) == 1
    assert not [n for n, _ in sm.calls if "lambda" in n]  # never the grader Lambda (D2)


def test_release_leaves_a_resource_that_is_not_the_runs():
    sm = _SM(["Succeeded"], tags={"apo-skeleton-owned": "true", "apo-run-id": "other"})
    _run(sm).release()
    assert not sm.called("delete_endpoint")


def test_release_of_a_run_that_deployed_nothing_deletes_nothing():
    sm = _SM(["Succeeded"], steps=[{"StepName": "Prepare", "StepStatus": "Succeeded"}])
    _run(sm).release()
    assert not [n for n, _ in sm.calls if n.startswith("delete_")]


@pytest.mark.parametrize("status", ["Executing", "Stopping"])
def test_release_is_refused_while_the_run_is_active(status):
    sm = _SM([status])
    with pytest.raises(ValueError, match="is %s" % status):
        _run(sm).release()
    assert not sm.called("delete_endpoint")


# --- stop ----------------------------------------------------------------------- #


def test_stop_stops_the_execution_eval_and_apo_jobs_waits_then_releases():
    sm = _SM(
        ["Executing", "Stopping", "Stopped"],
        steps=_deploy_steps("Executing"),
        job_statuses=["InProgress", "Stopping", "Stopped"],
    )
    run = _run(sm)
    name = apo_job_name_prefix("proj", RUN_ID) + "-rabc123"
    bedrock = _Bedrock(
        [
            {"jobArn": "arn:apo/1", "jobName": name, "jobStatus": "InProgress"},
            {"jobArn": "arn:apo/2", "jobName": "apo-other-run", "jobStatus": "InProgress"},
        ]
    )
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        bedrock.jobs = []  # the APO job ended after its stop

    run.stop(sleep=sleep, bedrock_client=bedrock)
    assert len(sm.called("stop_pipeline_execution")) == 1
    assert sm.called("stop_job") == [
        {"JobName": EVAL_JOB.rsplit("/", 1)[1], "JobCategory": "GenAIEvaluation"}
    ]
    assert bedrock.stopped == ["arn:apo/1"]
    assert sleeps  # waited for the jobs before releasing
    assert sm.called("delete_endpoint") == [{"EndpointName": RUN_ID}]


def test_stop_is_idempotent_on_a_stopped_run():
    sm = _SM(["Stopped"])
    run = _run(sm)
    run.stop(bedrock_client=_Bedrock())
    run.stop(bedrock_client=_Bedrock())
    assert not sm.called("stop_pipeline_execution") and not sm.called("stop_job")
    assert len(sm.called("delete_endpoint")) == 1


def test_stop_keeps_the_endpoint_when_cleanup_after_run_is_false():
    sm = _SM(["Stopped"])
    run = _run(sm)
    run.context.cleanup_after_run = False
    run.stop(bedrock_client=_Bedrock())
    assert not sm.called("delete_endpoint")


def test_stop_does_not_release_while_a_job_is_still_running():
    sm = _SM(["Executing", "Stopping"], job_statuses=["InProgress"])
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    _run(sm).stop(wait_s=60, sleep=sleep, clock=lambda: now[0], bedrock_client=_Bedrock())
    assert not sm.called("delete_endpoint")


# --- describe ------------------------------------------------------------------- #


def test_describe_has_the_execution_steps_and_results():
    out = _run(_SM(["Succeeded"])).describe()
    assert out["execution"]["PipelineExecutionStatus"] == "Succeeded"
    assert out["steps"]["EvaluateOptimized"] == {
        "status": "Succeeded", "start": "t0", "end": "t1", "failure_reason": None
    }  # fmt: skip
    assert out["results"]["run_id"] == RUN_ID
    assert _run(_SM(["Executing"])).describe()["results"] is None
