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
"""Every SageMaker resource of a run goes on the run's one plane (Req 9, design 4)."""

from __future__ import absolute_import

from unittest import mock

from sagemaker.train.prompt_optimization import target_deploy
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator

from .not_found import not_found_error

PLANE = "https://sagemaker.plane.example"


def _ctx(**kw):
    base = dict(project_name="proj", model="m", region="us-west-2", run_id="r1")
    base.update(kw)
    return RunContext(**base)


def test_target_deploy_has_no_prod_pin():
    assert not hasattr(target_deploy, "prod_sagemaker_client")
    assert not hasattr(target_deploy, "_env_points_at_beta")


def test_plane_client_uses_the_given_url_else_the_default_client():
    with mock.patch("sagemaker.core.utils.utils.SageMakerClient") as make:
        target_deploy.plane_sagemaker_client("us-west-2", PLANE)
        target_deploy.plane_sagemaker_client("us-west-2")
    assert make.call_args_list[0] == mock.call(
        session=None, region_name="us-west-2", endpoint_url=PLANE
    )
    assert make.call_args_list[1] == mock.call(session=None, region_name="us-west-2")


def test_plane_client_ignores_a_beta_env_and_does_not_pin_prod(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", "https://api.sagemaker.beta.example")
    with mock.patch("sagemaker.core.utils.utils.SageMakerClient") as make:
        target_deploy.plane_sagemaker_client("us-west-2")
    assert "endpoint_url" not in make.call_args.kwargs


def test_delete_and_sweep_use_the_runs_plane():
    ctx = _ctx(sagemaker_endpoint_url=PLANE, deploy_spec={"name": "po-r1"})
    sm = mock.MagicMock()
    sm.describe_endpoint_config.side_effect = not_found_error("endpoint config")
    sm.describe_endpoint.side_effect = not_found_error()
    sm.describe_model.side_effect = not_found_error("model")
    sm.get_paginator.return_value.paginate.return_value = []
    with mock.patch.object(target_deploy, "plane_sagemaker_client", return_value=sm) as plane:
        target_deploy.delete_deployed(ctx)
        target_deploy.sweep_stale(ctx, pipeline_name="apo-p")
    assert plane.call_args_list == [mock.call("us-west-2", PLANE, ctx)] * 2


def test_describe_model_tries_only_the_runs_plane():
    sm = mock.MagicMock()
    sm.describe_model.return_value = {"PrimaryContainer": {}}
    with mock.patch.object(target_deploy, "plane_sagemaker_client", return_value=sm) as plane:
        target_deploy._describe_model("x", "us-west-2", endpoint_url=PLANE)
    plane.assert_called_once_with("us-west-2", PLANE)


def test_pipeline_session_is_built_on_the_callers_plane():
    orch = PipelineOrchestrator(mode="pipeline", pipeline_endpoint_url=PLANE)
    with (
        mock.patch("boto3.session.Session") as session_cls,
        mock.patch("sagemaker.core.utils.utils.SageMakerClient") as make,
        mock.patch("sagemaker.core.workflow.pipeline_context.PipelineSession") as pipeline_session,
    ):
        orch._pipeline_session("bucket", "us-west-2")
    session_cls.assert_called_once_with(region_name="us-west-2")
    make.assert_called_once_with(session=session_cls.return_value, endpoint_url=PLANE)
    kwargs = pipeline_session.call_args.kwargs
    assert kwargs["sagemaker_client"] is make.return_value.sagemaker_client
    assert kwargs["default_bucket"] == "bucket"


def test_pipeline_session_without_a_url_keeps_the_default_client():
    orch = PipelineOrchestrator(mode="pipeline")
    with (
        mock.patch("boto3.session.Session") as session_cls,
        mock.patch("sagemaker.core.utils.utils.SageMakerClient") as make,
        mock.patch("sagemaker.core.workflow.pipeline_context.PipelineSession"),
    ):
        orch._pipeline_session("bucket", "us-west-2")
    make.assert_called_once_with(session=session_cls.return_value)


def test_step_environment_carries_the_plane():
    from sagemaker.train.prompt_optimization.job_mode import step_environment

    assert step_environment("us-west-2", PLANE)["AWS_ENDPOINT_URL_SAGEMAKER"] == PLANE
