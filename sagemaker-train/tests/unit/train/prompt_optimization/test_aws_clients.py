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
"""D10: the plane and the client-side boto3 clients come from the caller's session."""

from types import SimpleNamespace
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import aws_clients, target_deploy
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.job_mode import RunConfig
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator
from sagemaker.train.prompt_optimization.pipeline_state import PipelineRunState
from sagemaker.train.prompt_optimization.run import PromptOptimizationRun

PLANE = "https://beta.example/sagemaker"
DEFAULT = "https://api.sagemaker.us-west-2.amazonaws.com"
EXEC = "arn:aws:sagemaker:us-west-2:111111111111:pipeline/apo-p/execution/abc"


def _session(url=DEFAULT):
    session = mock.MagicMock()
    session.sagemaker_client.meta.endpoint_url = url
    session.sagemaker_client.meta.region_name = "us-west-2"
    session.boto_region_name = "us-west-2"
    return session


def _env(**values):
    """Patch only aws_clients' view of the environment (no AWS_* var is set)."""
    return mock.patch.object(aws_clients, "os", SimpleNamespace(environ=dict(values)))


# --- the helper -------------------------------------------------------------- #


def test_client_uses_the_callers_boto_session():
    session = _session()
    got = aws_clients.client(session, "s3", "us-west-2", endpoint_url=None)
    session.boto_session.client.assert_called_once_with("s3", region_name="us-west-2")
    assert got is session.boto_session.client.return_value


def test_client_reads_the_session_off_a_run_context():
    session = _session()
    ctx = RunContext(project_name="p", model="m", sagemaker_session=session)
    aws_clients.client(ctx, "sagemaker", "us-west-2", endpoint_url=PLANE)
    session.boto_session.client.assert_called_once_with(
        "sagemaker", region_name="us-west-2", endpoint_url=PLANE
    )


@pytest.mark.parametrize("source", [None, RunContext(project_name="p", model="m")])
def test_client_without_a_session_uses_the_default_session(source):
    with mock.patch("boto3.client") as default:
        aws_clients.client(source, "sts", "us-east-1")
    default.assert_called_once_with("sts", region_name="us-east-1")


def test_run_plane_prefers_the_env_var_then_a_custom_session_url():
    with _env(AWS_ENDPOINT_URL_SAGEMAKER="https://env.example"):
        assert aws_clients.run_plane(_session(PLANE)) == "https://env.example"
    with _env():
        assert aws_clients.run_plane(_session(PLANE)) == PLANE
        assert aws_clients.run_plane(_session(DEFAULT)) is None
        assert aws_clients.run_plane(None) is None


def test_the_session_never_reaches_the_step_config():
    ctx = RunContext(project_name="p", model="m", sagemaker_session=_session())
    config = RunConfig.from_ctx(ctx, "s3://b/m.json")
    assert "sagemaker_session" not in config.to_json()


# --- call sites ---------------------------------------------------------------- #


def test_optimize_takes_the_plane_and_session_from_the_callers_session():
    from .test_optimizer import _optimizer

    seen = {}

    def fake_start(orch, ctx):
        seen["orch"], seen["ctx"] = orch, ctx
        orch._execution_arn = EXEC

    session = _session(PLANE)
    session.default_bucket.return_value = "bucket"
    session.default_bucket_prefix = None
    session.account_id.return_value = "111111111111"
    with (
        _env(),
        mock.patch.object(
            PipelineOrchestrator, "_start_pipeline", autospec=True, side_effect=fake_start
        ),
    ):
        _optimizer(sagemaker_session=session, _offline=False).optimize()
    orch, ctx = seen["orch"], seen["ctx"]
    assert orch.pipeline_endpoint_url == PLANE
    assert orch.sagemaker_session is session and ctx.sagemaker_session is session
    assert ctx.dataset_source.sagemaker_session is session
    assert ctx.target_probe.sagemaker_session is session


def test_optimize_on_the_default_regional_url_passes_no_plane():
    from .test_optimizer import _optimizer

    seen = {}

    def fake_start(orch, ctx):
        seen["orch"] = orch
        orch._execution_arn = EXEC

    session = _session(DEFAULT)
    session.default_bucket.return_value = "bucket"
    session.default_bucket_prefix = None
    session.account_id.return_value = "111111111111"
    with (
        _env(),
        mock.patch.object(
            PipelineOrchestrator, "_start_pipeline", autospec=True, side_effect=fake_start
        ),
    ):
        _optimizer(sagemaker_session=session, _offline=False).optimize()
    assert seen["orch"].pipeline_endpoint_url is None


def test_pipeline_session_is_built_from_the_callers_boto_session():
    session = _session()
    orch = PipelineOrchestrator(
        mode="pipeline", pipeline_endpoint_url=PLANE, sagemaker_session=session
    )
    with (
        mock.patch("boto3.session.Session") as default_cls,
        mock.patch("sagemaker.core.workflow.pipeline_context.PipelineSession") as pipeline,
    ):
        orch._pipeline_session("bucket", "us-west-2")
    default_cls.assert_not_called()
    session.boto_session.client.assert_called_once_with(
        "sagemaker", endpoint_url=PLANE, region_name="us-west-2"
    )
    assert pipeline.call_args.kwargs["boto_session"] is session.boto_session


def test_sweep_lookup_and_run_state_use_the_callers_session():
    session = _session()
    orch = PipelineOrchestrator(mode="pipeline", sagemaker_session=session)
    sm = session.boto_session.client.return_value
    sm.list_pipeline_executions.return_value = {"PipelineExecutionSummaries": []}
    assert orch._run_is_active({"apo-pipeline": "apo-p"}) is False
    orch.attach(EXEC)
    state = orch._run_state(RunContext(project_name="p", model="m", region="us-west-2"))
    assert state.sagemaker_session is session
    state.s3
    services = [c.args[0] for c in session.boto_session.client.call_args_list]
    assert services == ["sagemaker", "s3"]


def test_run_state_without_a_session_keeps_the_default_clients():
    state = PipelineRunState(EXEC)
    with mock.patch("boto3.client") as default:
        state.s3
        state.sm
    assert [c.args[0] for c in default.call_args_list] == ["s3", "sagemaker"]


def test_from_arn_binds_the_session_and_the_same_plane_rule():
    session = _session(PLANE)
    with _env(), mock.patch.object(PromptOptimizationRun, "_restore_config"):
        run = PromptOptimizationRun.from_arn(EXEC, sagemaker_session=session)
    assert run._orchestrator.pipeline_endpoint_url == PLANE
    assert run._orchestrator.sagemaker_session is session
    assert run.context.sagemaker_session is session
    with (
        _env(AWS_ENDPOINT_URL_SAGEMAKER="https://env.example"),
        mock.patch.object(PromptOptimizationRun, "_restore_config"),
    ):
        run = PromptOptimizationRun.from_arn(EXEC, sagemaker_session=session)
    assert run._orchestrator.pipeline_endpoint_url == "https://env.example"


def test_stop_looks_up_the_apo_job_with_the_callers_session():
    session = _session()
    with mock.patch.object(PromptOptimizationRun, "_restore_config"):
        run = PromptOptimizationRun.from_arn(EXEC, sagemaker_session=session)
    session.boto_session.client.reset_mock()  # from_arn read the execution (sagemaker)
    run._bedrock_client()
    session.boto_session.client.assert_called_once_with("bedrock", region_name="us-west-2")


def test_target_deploy_clients_come_from_the_run_context():
    session = _session()
    ctx = RunContext(
        project_name="p",
        model="m",
        region="us-west-2",
        sagemaker_endpoint_url=PLANE,
        sagemaker_session=session,
    )
    target_deploy._ctx_client(ctx)
    session.boto_session.client.assert_called_once_with(
        "sagemaker", region_name="us-west-2", endpoint_url=PLANE
    )
    assert target_deploy._session_kwargs(ctx) == {"sagemaker_session": session}
    assert target_deploy._session_kwargs(RunContext(project_name="p", model="m")) == {}


def test_presplit_s3_reads_use_the_callers_session():
    from sagemaker.train.prompt_optimization.dataset_source import PreSplitDatasetSource

    session = _session()
    body = mock.MagicMock()
    body.read.return_value = b'{"query": "a", "response": "b"}\n'
    session.boto_session.client.return_value.get_object.return_value = {"Body": body}
    source = PreSplitDatasetSource(
        train="s3://b/train.jsonl", heldout=[], require_heldout=False, sagemaker_session=session
    )
    source.prepare()
    session.boto_session.client.assert_called_once_with("s3")
    assert "sagemaker_session" not in source.to_config()
