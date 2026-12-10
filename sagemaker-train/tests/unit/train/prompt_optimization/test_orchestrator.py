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
"""Tests for PipelineOrchestrator endpoint pinning and provenance tagging."""

from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator

BETA = "https://api.sagemaker.beta.us-west-2.ml-platform.aws.a2z.com"


def _ctx(**over):
    base = dict(project_name="p", model="amazon.nova-lite-v1:0")
    base.update(over)
    return RunContext(**base)


# --- endpoint pinning --------------------------------------------------------


def test_pipeline_endpoint_url_defaults_to_none():
    assert PipelineOrchestrator(mode="pipeline").pipeline_endpoint_url is None


def test_pipeline_endpoint_url_is_stored():
    orch = PipelineOrchestrator(mode="pipeline", pipeline_endpoint_url=BETA)
    assert orch.pipeline_endpoint_url == BETA


# --- provenance tags ---------------------------------------------------------


def test_provenance_tags_include_set_identifiers():
    ctx = _ctx(project_id="p-123", leaderboard_arn="arn:aws:sagemaker:us-west-2:1:leaderboard/lb")
    tags = PipelineOrchestrator._provenance_tags(ctx)
    assert {"Key": "sagemaker:project-id", "Value": "p-123"} in tags
    assert {
        "Key": "sagemaker:leaderboard-arn",
        "Value": "arn:aws:sagemaker:us-west-2:1:leaderboard/lb",
    } in tags


def test_provenance_tags_omit_missing_identifiers():
    tags = PipelineOrchestrator._provenance_tags(_ctx(project_id="p-123"))
    keys = [t["Key"] for t in tags]
    assert keys == ["sagemaker:project-id"]


def test_provenance_tags_empty_when_no_identifiers():
    assert PipelineOrchestrator._provenance_tags(_ctx()) == []


# --- step tags (every step's ProcessingJob) ----------------------------------


def test_step_tags_include_owned_marker_and_provenance():
    ctx = _ctx(project_id="p-123", leaderboard_arn="arn:aws:sagemaker:us-west-2:1:leaderboard/lb")
    tags = PipelineOrchestrator._step_tags(ctx)
    assert {"Key": "apo-skeleton-owned", "Value": "true"} in tags
    assert {"Key": "sagemaker:project-id", "Value": "p-123"} in tags
    assert {
        "Key": "sagemaker:leaderboard-arn",
        "Value": "arn:aws:sagemaker:us-west-2:1:leaderboard/lb",
    } in tags


def test_step_tags_owned_marker_only_without_identifiers():
    assert PipelineOrchestrator._step_tags(_ctx()) == [
        {"Key": "apo-skeleton-owned", "Value": "true"}
    ]


# --- the pipeline is tagged at upsert ----------------------------------------


class _Exec:
    arn = "arn:aws:sagemaker:us-west-2:1:pipeline/p/execution/x"

    def describe(self):
        return {"PipelineVersionId": 1}


class _RecordingPipeline:
    def __init__(self):
        self.calls = []

    def upsert(self, **kwargs):
        self.calls.append(("upsert", kwargs))
        return {"PipelineArn": "arn:pipeline", "PipelineVersionId": 1}

    def start(self, **kwargs):
        self.calls.append(("start", kwargs))
        return _Exec()


def _run_pipeline(monkeypatch, ctx):
    from unittest import mock

    from sagemaker.train.prompt_optimization import pipeline_graph, target_deploy

    ctx.s3_base = "s3://bucket/p"
    monkeypatch.setattr(target_deploy, "prepare_deploy", lambda ctx: None)
    monkeypatch.setattr(pipeline_graph, "stage_code_once", lambda layout, s3: "s3://bucket/code")
    monkeypatch.setattr(
        pipeline_graph, "stage_config", lambda layout, s3, run_id, text: "s3://bucket/config"
    )
    pipeline = _RecordingPipeline()
    orch = PipelineOrchestrator(mode="pipeline")
    monkeypatch.setattr(orch, "_build_pipeline", lambda ctx, bucket, code_uri: pipeline)
    with mock.patch("boto3.client"):
        orch._start_pipeline(ctx)
    return pipeline.calls


def test_run_pipeline_tags_the_pipeline_at_upsert(monkeypatch):
    ctx = _ctx(project_id="p-123", leaderboard_arn="arn:aws:sagemaker:us-west-2:1:leaderboard/lb")
    calls = _run_pipeline(monkeypatch, ctx)
    assert [name for name, _ in calls] == ["upsert", "start"]
    # Only the project id on the shared pipeline (S3); the rest is per run.
    assert calls[0][1]["tags"] == [{"Key": "sagemaker:project-id", "Value": "p-123"}]


def test_run_pipeline_passes_no_tags_without_identifiers(monkeypatch):
    calls = _run_pipeline(monkeypatch, _ctx())
    assert calls[0][1]["tags"] is None
