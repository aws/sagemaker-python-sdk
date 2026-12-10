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
"""S17: project_id + tags on the SageMaker resources the run creates; the managed
policy's tags on the Bedrock prompts, APO jobs and grader Lambda; the pipeline name."""

from __future__ import absolute_import

from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import job_runner, target_deploy
from sagemaker.train.prompt_optimization.apo_backend import create_apo_job
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.job_mode import RunConfig
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator
from sagemaker.train.prompt_optimization.prompt_store import BedrockPromptStore
from sagemaker.train.prompt_optimization.tags import (
    MANAGED_TAG,
    PROJECT_TAG,
    RUN_ID_TAG,
    check_tags,
    policy_tags,
    run_tags,
)

from .test_pipeline_build import _ctx as _build_ctx
from .test_pipeline_build import _definition, _orch, _steps
from .test_pipeline_build import session  # noqa: F401 -- fixture

TEAM = [{"Key": "team", "Value": "support"}]
PROJECT = {"Key": "sagemaker:project-id", "Value": "p-123"}
MANAGED = {"Key": "sagemaker:prompt-optimization-managed", "Value": "true"}
RUN = {"Key": "sagemaker:prompt-optimization-run-id", "Value": "r1"}


# --- validation -------------------------------------------------------------- #


def test_valid_tags_are_copied():
    tags = [{"Key": "team", "Value": "support"}, {"Key": "cost center/x", "Value": ""}]
    assert check_tags(tags) == tags and check_tags(None) == []


@pytest.mark.parametrize(
    "tags, match",
    [
        ({"team": "x"}, "list of"),
        ([{"Key": "a"}], "list of"),
        ([{"Key": "", "Value": "v"}], "tag key ''"),
        ([{"Key": "k" * 129, "Value": "v"}], "1-128"),
        ([{"Key": "k", "Value": "v" * 257}], "at most 256"),
        ([{"Key": "bad#key", "Value": "v"}], "tag key 'bad#key'"),
        ([{"Key": "k", "Value": "semi;colon"}], "tag value"),
        ([{"Key": "AWS:owner", "Value": "v"}], "aws: prefix is reserved"),
        ([{"Key": "sagemaker:project-id", "Value": "p"}], "comes from project_id"),
        ([{"Key": "apo-run-id", "Value": "r"}], "set by the run itself"),
        ([{"Key": "sagemaker:prompt-optimization-managed", "Value": "true"}], "set by the run"),
        ([{"Key": "sagemaker:prompt-optimization-run-id", "Value": "r"}], "set by the run"),
        ([{"Key": "sagemaker:prompt-optimization-anything", "Value": "x"}], "set by the run"),
        ([{"Key": "a", "Value": "1"}, {"Key": "a", "Value": "2"}], "given twice"),
        ([{"Key": "k%d" % i, "Value": "v"} for i in range(41)], "at most 40 tags"),
    ],
)
def test_tag_rules(tags, match):
    with pytest.raises(ValueError, match=match):
        check_tags(tags)


def test_the_optimizer_checks_tags_at_construction():
    from .test_optimizer import _optimizer

    with pytest.raises(ValueError, match="aws: prefix"):
        _optimizer(tags=[{"Key": "aws:x", "Value": "v"}])


def test_run_tags_are_the_project_tag_then_the_callers():
    ctx = RunContext(project_name="p", model="m", project_id="p-123", tags=TEAM)
    assert run_tags(ctx) == [PROJECT] + TEAM
    assert run_tags(RunContext(project_name="p", model="m")) == []


def test_tags_survive_the_step_config():
    ctx = RunContext(project_name="p", model="m", tags=TEAM)
    assert RunConfig.from_json(RunConfig.from_ctx(ctx).to_json()).tags == TEAM


# --- the managed policy's tags ------------------------------------------------------ #


def test_policy_tags_are_the_marker_the_run_id_and_the_project_never_the_callers():
    """The policy admits sagemaker:prompt-optimization-* and sagemaker:project-id only,
    and pins sagemaker:prompt-optimization-managed = true on every create."""
    ctx = RunContext(project_name="p", model="m", run_id="r1", project_id="p-123", tags=TEAM)
    assert policy_tags(ctx) == [MANAGED, RUN, PROJECT]
    # The marker is always there, even for a run with no project and no run id yet.
    assert policy_tags(RunContext(project_name="p", model="m")) == [MANAGED]
    assert MANAGED_TAG == "sagemaker:prompt-optimization-managed"
    assert RUN_ID_TAG == "sagemaker:prompt-optimization-run-id"
    assert PROJECT_TAG == "sagemaker:project-id"


def test_every_policy_tag_key_is_in_the_policys_allowlist():
    ctx = RunContext(project_name="p", model="m", run_id="r1", project_id="p-123", tags=TEAM)
    for tag in policy_tags(ctx):
        key = tag["Key"]
        assert key.startswith("sagemaker:prompt-optimization-") or key == "sagemaker:project-id"


# --- where they go ---------------------------------------------------------------- #


def test_the_deployed_resources_carry_the_project_and_caller_tags():
    ctx = RunContext(project_name="p", model="m", run_id="r1", project_id="p-123", tags=TEAM)
    tags = target_deploy.owned_tags(ctx)
    assert tags[:2] == [
        {"Key": "apo-skeleton-owned", "Value": "true"},
        {"Key": "apo-run-id", "Value": "r1"},
    ]
    assert tags[2:] == [PROJECT] + TEAM


def test_the_pipeline_steps_and_evals_carry_the_callers_tags(session):  # noqa: F811
    ctx = _build_ctx(tags=TEAM)
    _pipeline, definition = _definition(_orch(), ctx, session)
    steps = _steps(definition)
    prep = {t["Key"]: t["Value"] for t in steps["Prepare"]["Arguments"]["Tags"]}
    assert prep["team"] == "support" and prep["sagemaker:project-id"] == "p-123"
    evaluation = {t["Key"]: t["Value"] for t in steps["EvaluateInitial"]["Arguments"]["Tags"]}
    assert evaluation["team"] == "support"
    # The shared pipeline gets the project id only, never per-run tags (S3).
    assert PipelineOrchestrator._pipeline_tags(ctx) == [PROJECT]


def test_repeated_starts_never_grow_the_pipeline_tags():
    """S3: 60 runs with distinct caller tags leave the pipeline at one tag."""
    keys = set()
    for i in range(60):
        ctx = RunContext(
            project_name="p",
            model="m",
            project_id="p-123",
            tags=[{"Key": "caller-run-id-%d" % i, "Value": "r%d" % i}],
        )
        keys |= {t["Key"] for t in PipelineOrchestrator._pipeline_tags(ctx)}
    assert keys == {"sagemaker:project-id"}


def _bedrock_agent():
    client = mock.MagicMock()
    client.exceptions.ConflictException = type("ConflictException", (Exception,), {})
    calls = []

    def create_prompt(**kw):
        calls.append(("create_prompt", kw))
        return {"id": "pid", "arn": "arn:aws:bedrock:us-west-2:0:prompt/pid"}

    def create_prompt_version(**kw):
        calls.append(("create_prompt_version", kw))
        return {"arn": "arn:aws:bedrock:us-west-2:0:prompt/pid:1"}

    client.create_prompt.side_effect = create_prompt
    client.create_prompt_version.side_effect = create_prompt_version
    return client, calls


def test_the_prompt_and_its_version_carry_the_same_tags():
    """Both creates are tag-capable and the policy requires the tags on each."""
    client, calls = _bedrock_agent()
    with mock.patch("boto3.client", return_value=client):
        BedrockPromptStore("us-west-2").publish("n", "T {{x}}", ["x"], tags=[MANAGED, PROJECT])
    expected = {"sagemaker:prompt-optimization-managed": "true", "sagemaker:project-id": "p-123"}
    assert [c[0] for c in calls] == ["create_prompt", "create_prompt_version"]
    assert calls[0][1]["tags"] == expected and calls[1][1]["tags"] == expected


def test_prompt_tags_are_sent_once_with_no_fallback():
    """A rejected tag fails the create: the policy requires the tags, so a retry
    without them could only be denied too."""
    client, calls = _bedrock_agent()
    client.create_prompt.side_effect = RuntimeError("Tag key rejected")
    with mock.patch("boto3.client", return_value=client):
        with pytest.raises(RuntimeError, match="Tag key rejected"):
            BedrockPromptStore("us-west-2").publish("n", "T {{x}}", ["x"], tags=[MANAGED])
    assert client.create_prompt.call_count == 1


def test_the_store_sends_no_tags_only_when_given_none():
    client, calls = _bedrock_agent()
    with mock.patch("boto3.client", return_value=client):
        BedrockPromptStore("us-west-2").publish("n", "T {{x}}", ["x"])
    assert "tags" not in calls[0][1] and "tags" not in calls[1][1]


def test_publish_prompt_hands_the_policy_tags_to_the_store_not_the_callers():
    from sagemaker.train.prompt_optimization.phases import publish_prompt

    store = mock.MagicMock()
    ctx = RunContext(
        project_name="p", model="m", run_id="r1", project_id="p-123", tags=TEAM, prompt_store=store
    )
    publish_prompt(ctx, "initial", "T {{x}}", "r1")
    assert store.publish.call_args.kwargs["tags"] == [MANAGED, RUN, PROJECT]
    # Always tagged: the policy denies an untagged CreatePrompt.
    publish_prompt(RunContext(project_name="p", model="m", prompt_store=store), "i", "T", "r1")
    assert store.publish.call_args.kwargs["tags"] == [MANAGED]


def test_the_apo_job_is_tagged_in_bedrocks_form_with_the_policy_tags():
    create = mock.MagicMock(return_value={"jobArn": "j"})
    ctx = RunContext(project_name="p", model="m", run_id="r1", project_id="p-123", tags=TEAM)
    create_apo_job(create, ctx, jobName="apo-p-r1")
    assert create.call_args.kwargs["tags"] == [
        {"key": "sagemaker:prompt-optimization-managed", "value": "true"},
        {"key": "sagemaker:prompt-optimization-run-id", "value": "r1"},
        {"key": "sagemaker:project-id", "value": "p-123"},
    ]
    assert create.call_args.kwargs["jobName"] == "apo-p-r1"
    # The caller's tags never reach the job, and the job is always tagged.
    create = mock.MagicMock(return_value={"jobArn": "j"})
    create_apo_job(create, RunContext(project_name="p", model="m"), jobName="x")
    assert create.call_args.kwargs["tags"] == [
        {"key": "sagemaker:prompt-optimization-managed", "value": "true"}
    ]


def test_a_rejected_apo_tag_fails_the_job_create():
    create = mock.MagicMock(side_effect=RuntimeError("Tag key rejected"))
    with pytest.raises(RuntimeError, match="Tag key rejected"):
        create_apo_job(create, RunContext(project_name="p", model="m"), jobName="x")
    assert create.call_count == 1


def test_the_container_apo_step_tags_its_job():
    from .test_pipeline_container import _Bedrock, _ctx

    bedrock = _Bedrock()
    ctx = _ctx()
    ctx.project_id, ctx.tags = "p-123", TEAM
    job_runner._submit_apo(bedrock, ctx, "s3://b/in.jsonl", "s3://b/out/", "model")
    keys = [t["key"] for t in bedrock.creates[0]["tags"]]
    assert keys[0] == "sagemaker:prompt-optimization-managed"
    assert "sagemaker:project-id" in keys and "team" not in keys
