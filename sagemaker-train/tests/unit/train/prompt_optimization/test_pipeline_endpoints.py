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
"""Native endpoint deploy steps and the execution-keyed sweep (2.13, 2.14)."""

from __future__ import absolute_import

import json
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import pipeline_graph as pg
from sagemaker.train.prompt_optimization import target_deploy
from sagemaker.train.prompt_optimization.context import RunContext

# Ended runs older than the sweep's 24 h retry window (SWEEP_FAILED_RUN_TTL_S).
LONG_AGO = "2026-01-01T00:00:00Z"

ROLE = "arn:aws:iam::000000000000:role/r"


def _spec(fallbacks=()):
    return {
        "name": "po-r1",
        "instance_type": "ml.g5.xlarge",
        "execution_role_arn": ROLE,
        "primary_container": {"Image": "img", "Environment": {"A": "1"}},
        "fallbacks": list(fallbacks),
        "variant": {"ContainerStartupHealthCheckTimeoutInSeconds": 600},
        "provision_timeout_s": 900,
    }


POOLED = [
    {
        "instance_type": "ml.g5.2xlarge",
        "model_name": "po-r1-g5-2xlarge",
        "primary_container": {"Image": "img2"},
    },
    {"instance_type": "ml.g6.xlarge", "model_name": None, "primary_container": None},
]


@pytest.fixture
def session(monkeypatch):
    import boto3
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    return PipelineSession(boto_session=boto3.Session(region_name="us-west-2"), default_bucket="b")


def _definition(steps, session):
    from sagemaker.mlops.workflow.pipeline import Pipeline

    params = pg.pipeline_parameters()
    pipeline = Pipeline(
        name="p", parameters=list(params.values()), steps=steps, sagemaker_session=session
    )
    return {s["Name"]: s for s in json.loads(pipeline.definition())["Steps"]}


def _ctx(spec):
    return RunContext(project_name="proj", model="m", run_id="r1", deploy_spec=spec)


def test_endpoint_steps_single_instance_shape(session):
    params = pg.pipeline_parameters()
    models, config, endpoint = pg.endpoint_steps(_ctx(_spec()), session, params["RunId"])
    steps = _definition(models + [config, endpoint], session)
    assert list(steps) == ["Model", "EndpointConfig", "Endpoint"]
    assert [s["Type"] for s in steps.values()] == ["Model", "EndpointConfig", "Endpoint"]
    cfg = steps["EndpointConfig"]["Arguments"]
    assert cfg["EndpointConfigName"] == {
        "Std:Join": {"On": "", "Values": ["po-", {"Get": "Parameters.RunId"}]}
    }
    assert cfg["ProductionVariants"][0]["ModelName"] == {"Get": "Steps.Model.ModelName"}
    ep = steps["Endpoint"]["Arguments"]
    assert ep["EndpointConfigName"] == {"Get": "Steps.EndpointConfig.EndpointConfigName"}
    assert "RetryPolicies" not in steps["Endpoint"]
    assert steps["Model"]["RetryPolicies"][0]["ExceptionType"] == [
        "Step.SERVICE_FAULT",
        "Step.THROTTLING",
    ]
    tags = {t["Key"]: t["Value"] for t in ep["Tags"]}
    assert tags["apo-skeleton-owned"] == "true" and tags["apo-run-id"] == "r1"
    assert tags["apo-execution-arn"] == {"Get": "Execution.PipelineExecutionArn"}


def test_endpoint_steps_pooled_shape_keeps_instance_pools(session):
    params = pg.pipeline_parameters()
    models, config, endpoint = pg.endpoint_steps(_ctx(_spec(POOLED)), session, params["RunId"])
    steps = _definition(models + [config, endpoint], session)
    assert list(steps) == ["Model", "Model2", "EndpointConfig", "Endpoint"]
    variant = steps["EndpointConfig"]["Arguments"]["ProductionVariants"][0]
    assert "InstanceType" not in variant
    assert variant["InstancePools"] == [
        {"InstanceType": "ml.g5.xlarge", "Priority": 1},
        {
            "InstanceType": "ml.g5.2xlarge",
            "Priority": 2,
            "ModelNameOverride": {"Get": "Steps.Model2.ModelName"},
        },
        {"InstanceType": "ml.g6.xlarge", "Priority": 3},
    ]
    assert variant["VariantInstanceProvisionTimeoutInSeconds"] == 900
    assert variant["ContainerStartupHealthCheckTimeoutInSeconds"] == 600


def test_deploy_steps_need_a_deploy_spec(session):
    with pytest.raises(ValueError, match="deploy_spec"):
        target_deploy.deploy_model_step_args(_ctx(None), session)


# --- 2.14 sweep keyed on execution status ---------------------------------- #

FOREIGN = "po-foreign"


def _sweep_client(endpoints, tags, executions):
    sm = mock.MagicMock()
    sm.get_paginator.return_value.paginate.return_value = [
        {
            "Endpoints": [
                {
                    "EndpointName": n,
                    "EndpointArn": "arn:" + n,
                    "EndpointStatus": s,
                    "LastModifiedTime": LONG_AGO,
                }
                for n, s in endpoints
            ]
        }
    ]
    sm.list_tags.side_effect = lambda ResourceArn: {
        "Tags": [{"Key": k, "Value": v} for k, v in tags[ResourceArn[4:]].items()]
    }

    def describe(PipelineExecutionArn):
        status = executions[PipelineExecutionArn]
        if isinstance(status, Exception):
            raise status
        status, ended = status if isinstance(status, tuple) else (status, LONG_AGO)
        return {"PipelineExecutionStatus": status, "LastModifiedTime": ended}

    sm.describe_pipeline_execution.side_effect = describe
    sm.describe_endpoint.side_effect = lambda EndpointName: {"EndpointArn": "arn:" + EndpointName}
    sm.describe_endpoint_config.side_effect = lambda EndpointConfigName: {
        "EndpointConfigArn": "arn:" + EndpointConfigName,
        "ProductionVariants": [],
    }
    return sm


PIPE = "apo-proj"  # the pipeline the sweeping run belongs to (S4)


def _owned(run, execution=None, service=False):
    tags = {"apo-skeleton-owned": "true", "apo-run-id": run, "apo-pipeline": PIPE}
    if execution:
        tags["sagemaker:pipeline-execution-arn" if service else "apo-execution-arn"] = execution
    return tags


def test_sweep_deletes_finished_keeps_active_and_unknown_and_never_foreign():
    endpoints = [
        ("po-done", "InService"),
        ("po-stopped", "InService"),
        ("po-active", "InService"),
        ("po-stopping", "InService"),
        ("po-unknown", "InService"),
        ("po-untagged-exec", "InService"),
        (FOREIGN, "InService"),
        ("po-creating", "Creating"),
        ("po-r1", "InService"),
    ]
    tags = {
        "po-done": _owned("a", "exec-done", service=True),
        "po-stopped": _owned("b", "exec-stopped"),
        "po-active": _owned("c", "exec-active"),
        "po-stopping": _owned("d", "exec-stopping"),
        "po-unknown": _owned("e", "exec-gone"),
        "po-untagged-exec": _owned("f"),
        FOREIGN: {"team": "other"},
        "po-creating": _owned("g", "exec-done"),
        "po-r1": _owned("r1", "exec-done"),
    }
    executions = {
        "exec-done": "Succeeded",
        "exec-stopped": "Stopped",
        "exec-active": "Executing",
        "exec-stopping": "Stopping",
        "exec-gone": Exception("ResourceNotFound"),
    }
    sm = _sweep_client(endpoints, tags, executions)
    ctx = RunContext(project_name="proj", model="m", run_id="r1", region="us-west-2")
    deleted = target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE)
    assert deleted == ["po-done", "po-stopped"]
    deleted_endpoints = [c.kwargs["EndpointName"] for c in sm.delete_endpoint.call_args_list]
    assert deleted_endpoints == ["po-done", "po-stopped"]


def test_sweep_deletes_step_made_models_only_when_tagged_for_that_run():
    sm = _sweep_client(
        [("po-done", "InService")],
        {"po-done": _owned("a", "exec-done")},
        {"exec-done": "Failed"},
    )
    sm.describe_endpoint_config.side_effect = lambda EndpointConfigName: {
        "EndpointConfigArn": "arn:" + EndpointConfigName,
        "ProductionVariants": [{"ModelName": "pipelines-x-target-model"}],
    }
    sm.describe_model.return_value = {"ModelArn": "arn:model"}
    model_tags = {
        "Tags": [
            {"Key": "apo-skeleton-owned", "Value": "true"},
            {"Key": "apo-run-id", "Value": "a"},
        ]
    }
    endpoint_tags = sm.list_tags.side_effect
    sm.list_tags.side_effect = lambda ResourceArn: (
        model_tags if ResourceArn == "arn:model" else endpoint_tags(ResourceArn)
    )
    ctx = RunContext(project_name="proj", model="m", run_id="r1", region="us-west-2")
    assert target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE) == ["po-done"]
    models = [c.kwargs["ModelName"] for c in sm.delete_model.call_args_list]
    assert "pipelines-x-target-model" in models


def test_sweep_leaves_a_model_that_is_not_tagged_for_that_run():
    sm = _sweep_client(
        [("po-done", "InService")],
        {"po-done": _owned("a", "exec-done")},
        {"exec-done": "Failed"},
    )
    sm.describe_endpoint_config.side_effect = lambda EndpointConfigName: {
        "EndpointConfigArn": "arn:" + EndpointConfigName,
        "ProductionVariants": [{"ModelName": "po-someone-elses-model"}],
    }
    sm.describe_model.return_value = {"ModelArn": "arn:model"}
    endpoint_tags = sm.list_tags.side_effect
    sm.list_tags.side_effect = lambda ResourceArn: (
        {"Tags": [{"Key": "team", "Value": "x"}]}
        if ResourceArn == "arn:model"
        else endpoint_tags(ResourceArn)
    )
    ctx = RunContext(project_name="proj", model="m", run_id="r1", region="us-west-2")
    target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE)
    models = [c.kwargs["ModelName"] for c in sm.delete_model.call_args_list]
    assert "po-someone-elses-model" not in models


def test_sweep_keeps_a_failed_endpoint_whose_run_is_still_active():
    sm = _sweep_client(
        [("po-retrying", "Failed"), ("po-dead", "Failed")],
        {
            "po-retrying": _owned("a", "exec-active"),
            "po-dead": _owned("b", "exec-done"),
        },
        {"exec-active": "Executing", "exec-done": "Failed"},
    )
    ctx = RunContext(project_name="proj", model="m", run_id="r1", region="us-west-2")
    assert target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE) == ["po-dead"]


def test_sweep_never_raises():
    sm = mock.MagicMock()
    sm.get_paginator.side_effect = RuntimeError("boom")
    ctx = RunContext(project_name="proj", model="m", run_id="r1", region="us-west-2")
    assert target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE) == []


def test_sweep_keeps_a_run_that_ended_inside_the_retry_window_or_is_kept():
    import datetime

    now = datetime.datetime(2026, 11, 4, 12, tzinfo=datetime.timezone.utc)
    recent = (now - datetime.timedelta(hours=2)).isoformat()
    old = now - datetime.timedelta(seconds=target_deploy.SWEEP_FAILED_RUN_TTL_S + 60)
    keep = dict(_owned("k", "exec-old"), **{target_deploy.KEEP_TAG: "true"})
    sm = _sweep_client(
        [("po-recent", "InService"), ("po-old", "InService"), ("po-kept", "InService")],
        {"po-recent": _owned("a", "exec-recent"), "po-old": _owned("b", "exec-old"),
         "po-kept": keep},
        {"exec-recent": ("Failed", recent), "exec-old": ("Failed", old)},
    )  # fmt: skip
    ctx = RunContext(project_name="proj", model="m", run_id="r1", region="us-west-2")
    deleted = target_deploy.sweep_stale(ctx, sagemaker_client=sm, now=now, pipeline_name=PIPE)
    assert deleted == ["po-old"]


# --- S4: only this project's pipeline, never an endpoint a run still targets ---- #


def _arn(execution, pipeline=PIPE):
    return "arn:aws:sagemaker:us-west-2:1:pipeline/%s/execution/%s" % (pipeline, execution)


def test_sweep_never_touches_other_projects_or_pipelines():
    project = {"sagemaker:project-id": "p-mine"}
    other = {"sagemaker:project-id": "p-other"}
    ours = dict(_owned("a"), **project)
    ours["sagemaker:pipeline-execution-arn"] = _arn("e1")
    foreign_pipeline = dict(ours, **{"sagemaker:pipeline-execution-arn": _arn("e2", "apo-x")})
    foreign_project = dict(ours, **other)
    no_project = dict(ours)
    del no_project["sagemaker:project-id"]
    sm = _sweep_client(
        [("po-ours", "InService"), ("po-pipe", "InService"), ("po-proj", "InService"),
         ("po-none", "InService")],
        {"po-ours": ours, "po-pipe": foreign_pipeline, "po-proj": foreign_project,
         "po-none": no_project},
        {_arn("e1"): "Succeeded", _arn("e2", "apo-x"): "Succeeded"},
    )  # fmt: skip
    ctx = RunContext(project_name="proj", model="m", run_id="r1", project_id="p-mine")
    assert target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE) == ["po-ours"]


def test_sweep_without_a_pipeline_name_deletes_nothing():
    sm = _sweep_client([("po-done", "InService")], {"po-done": _owned("a", "x")}, {"x": "Failed"})
    ctx = RunContext(project_name="proj", model="m", run_id="r1")
    assert target_deploy.sweep_stale(ctx, sagemaker_client=sm) == []
    sm.get_paginator.assert_not_called()


def _with_targets(sm, executions, targets):
    """executions: [(arn, status)]; targets: {arn: TargetModel}."""
    sm.list_pipeline_executions.return_value = {
        "PipelineExecutionSummaries": [
            {"PipelineExecutionArn": a, "PipelineExecutionStatus": st} for a, st in executions
        ]
    }
    sm.list_pipeline_parameters_for_execution.side_effect = lambda PipelineExecutionArn: {
        "PipelineParameters": [
            {"Name": "TargetModel", "Value": targets.get(PipelineExecutionArn, "")}
        ]
    }


def test_sweep_keeps_an_endpoint_a_running_or_recent_run_targets():
    sm = _sweep_client(
        [("po-used", "InService"), ("po-retry", "InService"), ("po-free", "InService")],
        {"po-used": _owned("a", "old1"), "po-retry": _owned("b", "old2"),
         "po-free": _owned("c", "old3")},
        {"old1": "Succeeded", "old2": "Succeeded", "old3": "Succeeded",
         "live": "Executing", "recent": ("Failed", "2999-01-01T00:00:00+00:00")},
    )  # fmt: skip
    endpoint = "arn:aws:sagemaker:us-west-2:1:endpoint/"
    _with_targets(
        sm,
        [("live", "Executing"), ("recent", "Failed")],
        {"live": endpoint + "po-used", "recent": endpoint + "po-retry"},
    )
    ctx = RunContext(project_name="proj", model="m", run_id="r1")
    assert target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE) == ["po-free"]
    sm.list_pipeline_executions.assert_called_once()
    assert sm.list_pipeline_executions.call_args.kwargs["PipelineName"] == PIPE


def test_sweep_keeps_everything_when_the_targets_cannot_be_read():
    sm = _sweep_client([("po-done", "InService")], {"po-done": _owned("a", "x")}, {"x": "Failed"})
    sm.list_pipeline_executions.side_effect = RuntimeError("AccessDenied")
    ctx = RunContext(project_name="proj", model="m", run_id="r1")
    assert target_deploy.sweep_stale(ctx, sagemaker_client=sm, pipeline_name=PIPE) == []
    sm.delete_endpoint.assert_not_called()
