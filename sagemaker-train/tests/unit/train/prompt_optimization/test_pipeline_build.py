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
"""The assembled pipeline: both shapes, start(), preview() (2.16-2.18, 2.23)."""

from __future__ import absolute_import

import json
import re
from types import SimpleNamespace
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import pipeline_graph as pg
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator, _safe_name

ACCOUNT = "000000000000"
PLANE = "https://sagemaker.plane.example"
HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/m-id/1.0.0"
CODE_URI = "s3://bucket/proj/apo-pipeline/code/abc123"
SPEC = {
    "name": "verse-apo-r1",
    "instance_type": "ml.g5.xlarge",
    "execution_role_arn": "arn:aws:iam::%s:role/model" % ACCOUNT,
    "primary_container": {"Image": "img"},
    "fallbacks": [],
    "variant": {},
}


def _ctx(**kw):
    base = dict(
        project_name="my proj",
        model="us.example.model-v1:0",
        region="us-west-2",
        account=ACCOUNT,
        run_id="r1",
        s3_base="s3://bucket/proj",
        role="arn:aws:iam::%s:role/pipe" % ACCOUNT,
        evaluation_criteria="arn:aws:sagemaker:us-west-2:%s:hub-content/H/JsonDoc/c/1.0.0"
        % ACCOUNT,
        eval_role_arn="arn:aws:iam::%s:role/eval" % ACCOUNT,
        project_id="p-123",
        leaderboard_arn="arn:aws:sagemaker:us-west-2:%s:leaderboard/lb" % ACCOUNT,
    )
    base.update(kw)
    return RunContext(**base)


@pytest.fixture
def session(monkeypatch):
    import boto3
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    return PipelineSession(
        boto_session=boto3.Session(region_name="us-west-2"), default_bucket="bucket"
    )


def _orch(**kw):
    # Graph tests use the mock optimize step unless they name another.
    kw.setdefault("optimize_step", "mock")
    return PipelineOrchestrator(
        mode="pipeline", image_uri="img:1", pipeline_endpoint_url=PLANE, **kw
    )


def _definition(orch, ctx, session):
    with mock.patch.object(orch, "_pipeline_session", return_value=session):
        pipeline = orch._build_pipeline(ctx, "bucket", CODE_URI)
    return pipeline, json.loads(pipeline.definition())


def _steps(definition):
    return {s["Name"]: s for s in definition["Steps"]}


def _graph(definition):
    return {r["name"]: (r["type"], r["depends_on"]) for r in pg.describe_graph(definition)}


def _scrub(definition):
    text = json.dumps(definition, sort_keys=True)
    assert ACCOUNT in text  # placeholders only; no real ids
    return json.loads(text.replace(ACCOUNT, "<account>"))


# --- shapes ----------------------------------------------------------------- #


def test_bedrock_target_shape(session):
    pipeline, definition = _definition(_orch(), _ctx(), session)
    assert pipeline.name == "apo-p-123"  # named by project_id (S17)
    assert _graph(definition) == {
        "Prepare": ("Processing", []),
        "PromptOptimization": ("Processing", ["Prepare"]),
        "Finalize": ("Processing", ["PromptOptimization", "Prepare"]),
        "EvaluateInitial": ("Job", ["Finalize", "Prepare"]),
        "EvaluateOptimized": ("Job", ["Finalize"]),
    }
    assert [p["Name"] for p in definition["Parameters"]] == ["RunId", "ConfigUri", "TargetModel"]


def test_jumpstart_target_shape_has_deploy_and_delete_steps(session):
    _pipeline, definition = _definition(_orch(), _ctx(model=HUB, deploy_spec=dict(SPEC)), session)
    graph = _graph(definition)
    assert list(graph) == [
        "Model",
        "EndpointConfig",
        "Endpoint",
        "Prepare",
        "PromptOptimization",
        "Finalize",
        "EvaluateInitial",
        "EvaluateOptimized",
        "Release",
    ]
    assert graph["EndpointConfig"] == ("EndpointConfig", ["Model"])
    assert graph["Endpoint"] == ("Endpoint", ["EndpointConfig"])
    assert graph["Prepare"] == ("Processing", ["Endpoint"])
    steps = _steps(definition)
    # D7: a normal dependency, so Release runs only when both evals succeeded.
    assert steps["Release"]["DependsOn"] == ["EvaluateInitial", "EvaluateOptimized"]
    delete_args = steps["Release"]["Arguments"]["AppSpecification"]["ContainerArguments"]
    assert {"Get": "Steps.Endpoint.EndpointName"} in delete_args
    assert {"Get": "Steps.EndpointConfig.EndpointConfigName"} in delete_args
    assert {"Get": "Steps.Model.ModelName"} in delete_args
    # The evals score the endpoint the run deployed (Req 4.9).
    document = json.dumps(steps["EvaluateInitial"]["Arguments"])
    assert "Steps.Endpoint.EndpointArn" in document


def _container_flags(step):
    args = step["Arguments"]["AppSpecification"]["ContainerArguments"]
    return args[4::2], args[5::2]


def test_only_release_gets_the_names_to_delete(session):
    # D7: no failed step deletes the endpoint, so retry() can reuse it.
    from sagemaker.train.prompt_optimization.grader_bridge import GraderSpec

    per_run = GraderSpec(kind="code", name="m", source="def score(p, g):\n    return 1.0\n")
    ctx = _ctx(model=HUB, deploy_spec=dict(SPEC), grader_spec=per_run)
    _pipeline, definition = _definition(_orch(), ctx, session)
    steps = _steps(definition)
    expected = [
        ("--in-endpoint-name", {"Get": "Steps.Endpoint.EndpointName"}),
        ("--in-endpoint-config-name", {"Get": "Steps.EndpointConfig.EndpointConfigName"}),
        ("--in-model-name", {"Get": "Steps.Model.ModelName"}),
    ]
    for name in ("Prepare", "PromptOptimization", "Finalize"):
        flags = _container_flags(steps[name])[0]
        assert not {"--in-endpoint-name", "--in-model-name", "--in-grader-lambda-arn"} & set(
            flags
        ), name
    # Release gets exactly the names plus the grader Lambda prep made.
    delete_args = steps["Release"]["Arguments"]["AppSpecification"]["ContainerArguments"]
    grader = delete_args[-2:]
    assert grader[0] == "--in-grader-lambda-arn"
    assert "Prepare" in json.dumps(grader[1]) and "grader_lambda_arn" in json.dumps(grader[1])
    assert delete_args[4:-2] == [item for pair in expected for item in pair]


def test_non_jumpstart_steps_get_no_cleanup_names(session):
    _pipeline, definition = _definition(_orch(), _ctx(), session)
    steps = _steps(definition)
    assert _container_flags(steps["Prepare"])[0] == []
    assert _container_flags(steps["PromptOptimization"])[0] == ["--in-apo-input-s3"]
    assert _container_flags(steps["Finalize"])[0] == [
        "--in-apo-job-arn",
        "--in-apo-output-s3",
        "--in-initial-prompt-version-arn",
        "--in-initial-dataset-s3",
        "--in-target-identifier",
        "--in-pipeline-execution-arn",
    ]
    args = steps["Finalize"]["Arguments"]["AppSpecification"]["ContainerArguments"]
    flag = args.index("--in-pipeline-execution-arn")
    assert args[flag + 1] == {"Get": "Execution.PipelineExecutionArn"}
    assert "--in-endpoint-name" not in json.dumps(definition)


def test_processing_steps_caps_retries_plane_code_and_parameters(session):
    _pipeline, definition = _definition(_orch(), _ctx(model=HUB, deploy_spec=dict(SPEC)), session)
    steps = _steps(definition)
    for name in ("Prepare", "PromptOptimization", "Finalize", "Release"):
        args = steps[name]["Arguments"]
        assert args["StoppingCondition"] == {"MaxRuntimeInSeconds": 1800}
        assert args["Environment"]["AWS_ENDPOINT_URL_SAGEMAKER"] == PLANE
        assert args["AppSpecification"]["ContainerEntrypoint"] == [
            "python3",
            "/opt/ml/processing/code/bootstrap.py",
        ]
        container_args = args["AppSpecification"]["ContainerArguments"]
        assert container_args[:4] == [
            "--config",
            "/opt/ml/processing/config/config.json",
            "--phases",
            pg.STEP_GROUPS[name],  # the job_runner group; the step has its D9 name
        ]
        assert args["ProcessingJobName"].startswith("apo-%s" % pg.STEP_GROUPS[name])
        inputs = {i["InputName"]: i["S3Input"]["S3Uri"] for i in args["ProcessingInputs"]}
        assert inputs == {"code": CODE_URI, "config": {"Get": "Parameters.ConfigUri"}}
        assert [type_["ExceptionType"][0] for type_ in steps[name]["RetryPolicies"]] == [
            "Step.SERVICE_FAULT",
        ]
        assert "ManifestUri" not in json.dumps(args)
    for name, file_name in (
        ("Prepare", "prep.json"),
        ("PromptOptimization", "optimize.json"),
        ("Finalize", "summary.json"),
    ):
        assert steps[name]["PropertyFiles"] == [
            {"PropertyFileName": "%s-state" % name, "OutputName": "state", "FilePath": file_name}
        ]
        output = steps[name]["Arguments"]["ProcessingOutputConfig"]["Outputs"][0]
        assert output["S3Output"]["S3Uri"]["Std:Join"]["Values"][2] == {"Get": "Parameters.RunId"}
    assert "PropertyFiles" not in steps["Release"]


def test_values_travel_only_as_pipeline_expressions(session):
    _pipeline, definition = _definition(_orch(), _ctx(), session)
    steps = _steps(definition)
    finalize = steps["Finalize"]["Arguments"]["AppSpecification"]["ContainerArguments"]
    flags = dict(zip(finalize[4::2], finalize[5::2]))
    assert flags["--in-apo-job-arn"] == {
        "Std:JsonGet": {
            "PropertyFile": {
                "Get": "Steps.PromptOptimization.PropertyFiles.PromptOptimization-state"
            },
            "Path": "apo_job_arn",
        }
    }
    assert flags["--in-initial-prompt-version-arn"]["Std:JsonGet"]["Path"] == (
        "initial_prompt_version_arn"
    )
    optimize = steps["PromptOptimization"]["Arguments"]["AppSpecification"]["ContainerArguments"]
    assert optimize[4] == "--in-apo-input-s3"


def test_ic_endpoint_eval_jobs_name_the_inference_component(session):
    ctx = _ctx(endpoint_name="ep", inference_component="ic-1")
    _pipeline, definition = _definition(_orch(), ctx, session)
    steps = _steps(definition)
    for name in ("EvaluateInitial", "EvaluateOptimized"):
        text = json.dumps(steps[name]["Arguments"])
        # ModelIdentity sits inside the job's config document (a JSON string).
        assert re.search(r'InferenceComponentName\\*"?:\s*\\*"ic-1', text), text


def test_plain_endpoint_eval_jobs_carry_no_inference_component(session):
    _pipeline, definition = _definition(_orch(), _ctx(endpoint_name="ep"), session)
    steps = _steps(definition)
    for name in ("EvaluateInitial", "EvaluateOptimized"):
        assert "InferenceComponentName" not in json.dumps(steps[name]["Arguments"])


def test_eval_steps_carry_the_provenance_tags_and_no_retry_policy(session):
    _pipeline, definition = _definition(_orch(), _ctx(), session)
    steps = _steps(definition)
    initial = {t["Key"]: t["Value"] for t in steps["EvaluateInitial"]["Arguments"]["Tags"]}
    assert initial["sagemaker:project-id"] == "p-123"
    assert initial["sagemaker:leaderboard-arn"].endswith(":leaderboard/lb")
    assert initial["sagemaker:prompt-template-arn"]["Std:JsonGet"]["Path"] == (
        "initial_prompt_version_arn"
    )
    optimized = {t["Key"]: t["Value"] for t in steps["EvaluateOptimized"]["Arguments"]["Tags"]}
    assert optimized["sagemaker:prompt-template-arn"]["Std:JsonGet"]["Path"] == (
        "optimized_prompt_version_arn"
    )
    for name in ("EvaluateInitial", "EvaluateOptimized"):
        assert steps[name]["DependsOn"] == ["Finalize"]
        # Live check C1b: the beta Pipelines service rejects RetryPolicies on a Job step.
        assert "RetryPolicies" not in steps[name]
        assert steps[name]["Arguments"]["JobCategory"] == "GenAIEvaluation"


def test_a_hub_target_labels_each_eval_row_with_its_prompt(session):
    """Both evals test one endpoint, so the leaderboard names both rows after it; the
    base-model label is what tells them apart."""
    _pipeline, definition = _definition(_orch(), _ctx(model=HUB, deploy_spec=dict(SPEC)), session)
    steps = _steps(definition)
    base = HUB.split("/Model/", 1)[1].split("/", 1)[0]
    for name, prompt in (("EvaluateInitial", "initial"), ("EvaluateOptimized", "optimized")):
        tags = [
            t for t in steps[name]["Arguments"]["Tags"] if t["Key"] == "sagemaker:base-model-id"
        ]
        assert tags == [
            {"Key": "sagemaker:base-model-id", "Value": "%s - %s prompt" % (base, prompt)}
        ]


def _eval_inference_params(definition, name):
    """``Models[].InferenceParams`` of one eval step's job config, or None."""
    doc = _steps(definition)[name]["Arguments"]["JobConfigDocument"]
    head = doc["Std:Join"]["Values"][0]  # the literal text before the first expression
    model = head.split('"Models": [', 1)[1].split("}]}", 1)[0] + "}"
    return json.loads(model).get("InferenceParams")


def test_eval_steps_send_the_callers_decoding_as_inference_params(session):
    ctx = _ctx(max_tokens=2048, temperature=0.0)
    _pipeline, definition = _definition(_orch(), ctx, session)
    for name in ("EvaluateInitial", "EvaluateOptimized"):
        assert _eval_inference_params(definition, name) == {
            "max_tokens": "2048",
            "temperature": "0.0",
        }


def test_eval_steps_send_only_the_decoding_the_caller_set(session):
    _pipeline, definition = _definition(_orch(), _ctx(temperature=0.5), session)
    assert _eval_inference_params(definition, "EvaluateInitial") == {"temperature": "0.5"}
    _pipeline, definition = _definition(_orch(), _ctx(), session)
    assert _eval_inference_params(definition, "EvaluateInitial") is None


def test_scrubbed_snapshots_are_stable(session):
    for ctx in (_ctx(), _ctx(model=HUB, deploy_spec=dict(SPEC))):
        _p, first = _definition(_orch(), ctx, session)
        _p, second = _definition(_orch(), ctx, session)
        assert _scrub(first) == _scrub(second)


def test_eval_steps_need_criteria_and_role(session):
    with pytest.raises(ValueError, match="evaluation_criteria"):
        _definition(_orch(), _ctx(evaluation_criteria=None), session)


def test_eval_sample_record_count_is_sent_as_sampling_max_records(session):
    _pipeline, definition = _definition(_orch(), _ctx(eval_sample_record_count=5), session)
    for name in ("EvaluateInitial", "EvaluateOptimized"):
        document = json.dumps(_steps(definition)[name]["Arguments"]["JobConfigDocument"])
        assert '\\"SamplingConfig\\": {\\"MaxRecords\\": 5}' in document
        assert "SampleRecordCount" not in document
    _pipeline, definition = _definition(_orch(), _ctx(), session)
    document = json.dumps(_steps(definition)["EvaluateInitial"]["Arguments"]["JobConfigDocument"])
    assert "SamplingConfig" not in document


@pytest.mark.parametrize("count", [0, 51])
def test_eval_sample_record_count_is_1_to_50(session, count):
    with pytest.raises(ValueError, match="'eval_sample_record_count' must be 1-50"):
        _definition(_orch(), _ctx(eval_sample_record_count=count), session)


# --- names ------------------------------------------------------------------ #


def test_pipeline_name_is_per_project_and_safe():
    orch = _orch()
    assert orch._pipeline_name(_ctx(project_id="Support Triage_2")) == "apo-Support-Triage-2"
    assert orch._pipeline_name(_ctx(project_id=None, project_name="My Proj_2")) == ("apo-My-Proj-2")
    assert orch._pipeline_name(_ctx(run_id="other")) == orch._pipeline_name(_ctx())
    assert len(orch._pipeline_name(_ctx(project_id="x" * 400))) == 82
    assert len(orch._pipeline_name(_ctx(project_id=None, project_name="x" * 400))) == 256
    assert _orch(pipeline_name="apo-explicit")._pipeline_name(_ctx()) == "apo-explicit"
    # The managed policy scopes pipeline-execution control to pipeline/apo-*.
    with pytest.raises(ValueError, match="must start with 'apo-'"):
        _orch(pipeline_name="explicit")


def test_display_name_is_title_and_run_id():
    assert _orch(run_title="Better answers!")._pipeline_name(_ctx()) == "apo-p-123"
    assert _orch(run_title="Better answers!").display_name(_ctx()) == "Better-answers-r1"
    assert _orch().display_name(_ctx()) == "run-r1"
    assert len(_orch(run_title="t" * 200).display_name(_ctx())) <= 82
    assert _safe_name("--a__b--", 82) == "a-b"


def test_optimize_step_must_be_container_or_mock():
    with pytest.raises(ValueError, match="optimize_step"):
        PipelineOrchestrator(mode="pipeline", optimize_step="real")


# --- start() ---------------------------------------------------------------- #


class _Execution:
    arn = "arn:aws:sagemaker:us-west-2:%s:pipeline/apo-my-proj/execution/e1" % ACCOUNT

    def describe(self):
        return {"PipelineVersionId": 7}


class _Pipeline:
    def __init__(self, calls):
        self.calls = calls

    upsert_response = {"PipelineArn": "arn:pipeline", "PipelineVersionId": 7}

    def upsert(self, **kwargs):
        self.calls.append(("upsert", kwargs))
        return self.upsert_response

    def start(self, **kwargs):
        self.calls.append(("start", kwargs))
        return _Execution()


def _start(monkeypatch, ctx, orch=None):
    from sagemaker.train.prompt_optimization import target_deploy

    calls = []
    orch = orch or _orch(run_title="t")
    monkeypatch.setattr(
        target_deploy, "sweep_stale", lambda ctx, **kw: calls.append(("sweep", {})) or []
    )
    monkeypatch.setattr(
        target_deploy, "prepare_deploy", lambda ctx: calls.append(("prepare", {})) or None
    )
    monkeypatch.setattr(
        pg, "stage_code_once", lambda layout, s3: calls.append(("code", {})) or CODE_URI
    )
    monkeypatch.setattr(
        pg,
        "stage_config",
        lambda layout, s3, run_id, text: calls.append(("config", json.loads(text)))
        or "s3://bucket/proj/prompt-optimization/r1/config",
    )
    monkeypatch.setattr(
        orch,
        "_build_pipeline",
        lambda ctx, bucket, code_uri: calls.append(("build", {"code": code_uri}))
        or _Pipeline(calls),
    )
    with mock.patch("boto3.client"):
        orch.execute(ctx, manifest=None)
    return orch, calls


def test_start_call_order_and_parameters(monkeypatch):
    ctx = _ctx(model=HUB)
    orch, calls = _start(monkeypatch, ctx)
    assert [c[0] for c in calls] == [
        "sweep",
        "prepare",
        "code",
        "config",
        "build",
        "upsert",
        "start",
    ]
    upsert = calls[5][1]
    assert upsert["tags"] == [{"Key": "sagemaker:project-id", "Value": "p-123"}]
    start = calls[6][1]
    assert start["parameters"] == {
        "RunId": "r1",
        "ConfigUri": "s3://bucket/proj/prompt-optimization/r1/config",
        # Never '': StartPipelineExecution rejects an empty parameter value.
        "TargetModel": HUB,
    }
    assert start["execution_display_name"] == "t-r1"
    # The execution starts on the version this upsert wrote, not "latest".
    assert start["pipeline_version_id"] == 7
    assert ctx.execution_arn == _Execution.arn and ctx.pipeline_version_id == 7
    assert orch.execution_arn == _Execution.arn
    assert calls[3][1]["manifest_s3"] is None
    assert calls[3][1]["sagemaker_endpoint_url"] == PLANE


def test_start_without_a_deploy_skips_the_sweep_and_passes_the_model(monkeypatch):
    _orch_, calls = _start(monkeypatch, _ctx(project_id=None, leaderboard_arn=None))
    assert "sweep" not in [c[0] for c in calls]
    assert calls[-2][1]["tags"] is None
    assert calls[-1][1]["parameters"]["TargetModel"] == "us.example.model-v1:0"


@pytest.mark.parametrize(
    "model",
    [
        HUB,
        "arn:aws:sagemaker:us-west-2:%s:model-package/pkg-group/3" % ACCOUNT,
    ],
)
def test_deploying_target_model_is_never_empty(model):
    # StartPipelineExecution rejects '' ("string \"\" is too short"), which made every
    # JumpStart and model-package run fail at launch.
    ctx = _ctx(model=model, endpoint_name=None)
    value = PipelineOrchestrator._target_model(ctx)
    assert value == model
    assert ":endpoint/" not in value  # the sweep must not treat it as an in-use endpoint


def test_existing_endpoint_target_model_is_its_arn():
    ctx = _ctx(endpoint_name="my-endpoint")
    assert PipelineOrchestrator._target_model(ctx) == (
        "arn:aws:sagemaker:us-west-2:%s:endpoint/my-endpoint" % ACCOUNT
    )


# --- preview ---------------------------------------------------------------- #


def test_preview_prints_the_step_graph(session, capsys):
    from sagemaker.train.prompt_optimization.api import optimize_prompt

    orch = _orch()
    run = optimize_prompt(
        project_name="my proj",
        model=HUB,
        prompt="Answer: {{query}}",
        offline=True,
        region="us-west-2",
        account=ACCOUNT,
        s3_base="s3://bucket/proj",
        role="arn:aws:iam::%s:role/pipe" % ACCOUNT,
        evaluation_criteria="arn:aws:sagemaker:us-west-2:%s:hub-content/H/JsonDoc/c/1.0.0"
        % ACCOUNT,
        eval_role_arn="arn:aws:iam::%s:role/eval" % ACCOUNT,
        run_id="r1",
        orchestrator=orch,
    )
    with mock.patch.object(orch, "_pipeline_session", return_value=session):
        rows = run.preview()
    out = capsys.readouterr().out
    assert [r["name"] for r in rows][0] == "Model"
    assert "Release" in out and "Trigger: Any" not in out
    assert out.splitlines()[0].split()[:2] == ["Model", "Model"]
    assert run.context.deploy_spec is None  # the placeholder spec is not kept


def test_eval_job_names_are_readable_prefixes(session):
    """The leaderboard row name is the eval job's name (live run po-3fac6940 showed
    ``pipelines-<id>-eval-initial-<rand>`` without this)."""
    _pipeline, definition = _definition(_orch(), _ctx(), session)
    steps = _steps(definition)
    run_id = _ctx().run_id
    assert steps["EvaluateInitial"]["Arguments"]["JobName"] == "apo-eval-%s-initial" % run_id
    assert steps["EvaluateOptimized"]["Arguments"]["JobName"] == "apo-eval-%s-optimized" % run_id
    assert steps["Prepare"]["Arguments"]["ProcessingJobName"].startswith("apo-prep")


def test_eval_job_base_name_keeps_the_key_when_cut():
    from sagemaker.train.prompt_optimization.pipeline_graph import eval_job_base_name

    name = eval_job_base_name("po-" + "x" * 60, "EvaluateOptimized")
    assert len(name) <= 39 and name.endswith("-optimized")
    assert eval_job_base_name("po_1", "EvaluateInitial") == "apo-eval-po-1-initial"


class _VersionsClient:
    """ListPipelineVersions / DescribePipeline over {version: definition}."""

    def __init__(self, versions, fail=False):
        self.versions, self.fail = versions, fail

    def list_pipeline_versions(self, **kwargs):
        if self.fail:
            raise RuntimeError("AccessDenied")
        ids = sorted(self.versions, reverse=True)
        return {"PipelineVersionSummaries": [{"PipelineVersionId": v} for v in ids]}

    def describe_pipeline(self, PipelineName, PipelineVersionId):
        return {"PipelineDefinition": json.dumps(self.versions[PipelineVersionId])}


OURS = {"Steps": [{"Name": "Prepare", "Arguments": {"run": "r1"}}]}
OTHER = {"Steps": [{"Name": "Prepare", "Arguments": {"run": "r0"}}]}


def _no_version_upsert(monkeypatch, client):
    monkeypatch.setattr(_Pipeline, "upsert_response", {"PipelineArn": "arn:pipeline"})
    monkeypatch.setattr(_Pipeline, "name", "apo-p-123", raising=False)
    monkeypatch.setattr(_Pipeline, "definition", lambda self: json.dumps(OURS), raising=False)
    monkeypatch.setattr(
        _Pipeline,
        "sagemaker_session",
        SimpleNamespace(sagemaker_client=client),
        raising=False,
    )


def test_start_on_a_new_pipeline_uses_version_1(monkeypatch):
    """CreatePipeline returns no PipelineVersionId; a new pipeline's version 1 holds
    this run's graph."""
    _no_version_upsert(monkeypatch, _VersionsClient({1: OURS}))
    _orch_, calls = _start(monkeypatch, _ctx(model=HUB))
    start = [c for c in calls if c[0] == "start"][0][1]
    assert start["pipeline_version_id"] == 1


def test_an_update_without_a_version_starts_on_this_runs_version(monkeypatch):
    """S2: never fall back to version 1 (another run's graph)."""
    _no_version_upsert(monkeypatch, _VersionsClient({1: OTHER, 4: OURS, 5: OTHER}))
    _orch_, calls = _start(monkeypatch, _ctx(model=HUB))
    start = [c for c in calls if c[0] == "start"][0][1]
    assert start["pipeline_version_id"] == 4


@pytest.mark.parametrize(
    "client, match",
    [
        (_VersionsClient({1: OTHER, 2: OTHER}), "none of its 10 newest versions"),
        (_VersionsClient({}, fail=True), "could not be read"),
    ],
)
def test_no_matching_version_fails_before_starting(monkeypatch, client, match):
    _no_version_upsert(monkeypatch, client)
    with pytest.raises(RuntimeError, match=match):
        _start(monkeypatch, _ctx(model=HUB))


def _conflict():
    from botocore.exceptions import ClientError

    return ClientError(
        {"Error": {"Code": "ConflictException", "Message": "modified since your last read"}},
        "UpdatePipeline",
    )


def test_upsert_retries_on_a_concurrent_update_conflict():
    """Two runs of one project starting together race on UpdatePipeline (seen live)."""
    from sagemaker.train.prompt_optimization.orchestrator import _upsert_with_retry

    outcomes = [_conflict(), _conflict(), {"PipelineVersionId": 9}]
    slept = []

    class _P:
        def upsert(self, **kwargs):
            item = outcomes.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    assert _upsert_with_retry(_P(), sleep=slept.append, role_arn="r") == {"PipelineVersionId": 9}
    assert len(slept) == 2


def test_upsert_gives_up_after_the_last_attempt_and_never_retries_other_errors():
    from botocore.exceptions import ClientError

    from sagemaker.train.prompt_optimization import orchestrator

    class _Always:
        calls = 0

        def upsert(self, **kwargs):
            _Always.calls += 1
            raise _conflict()

    with pytest.raises(ClientError):
        orchestrator._upsert_with_retry(_Always(), sleep=lambda s: None)
    assert _Always.calls == orchestrator._UPSERT_ATTEMPTS

    class _Other:
        calls = 0

        def upsert(self, **kwargs):
            _Other.calls += 1
            raise ClientError({"Error": {"Code": "ValidationException"}}, "UpdatePipeline")

    with pytest.raises(ClientError):
        orchestrator._upsert_with_retry(_Other(), sleep=lambda s: None)
    assert _Other.calls == 1


def test_optimize_step_defaults_to_container():
    assert PipelineOrchestrator(mode="pipeline").optimize_step == "container"
    with pytest.raises(ValueError, match="'container' or 'mock'"):
        PipelineOrchestrator(mode="pipeline", optimize_step="native")


# --- optional evaluation (S10) ---------------------------------------------- #


def test_no_evaluation_has_no_eval_steps(session):
    _pipeline, definition = _definition(_orch(), _ctx(eval_keys=[]), session)
    assert list(_graph(definition)) == ["Prepare", "PromptOptimization", "Finalize"]
    _pipeline, definition = _definition(
        _orch(), _ctx(model=HUB, deploy_spec=dict(SPEC), eval_keys=[]), session
    )
    graph = _graph(definition)
    assert not [n for n in graph if n.startswith("Evaluate")]
    assert graph["Release"][1][0].startswith("Finalize")


def test_compare_false_has_only_the_optimized_eval(session):
    _pipeline, definition = _definition(_orch(), _ctx(eval_keys=["optimized"]), session)
    assert list(_graph(definition)) == [
        "Prepare",
        "PromptOptimization",
        "Finalize",
        "EvaluateOptimized",
    ]
    _pipeline, definition = _definition(
        _orch(), _ctx(model=HUB, deploy_spec=dict(SPEC), eval_keys=["optimized"]), session
    )
    deps = _graph(definition)["Release"][1]
    assert [d.split(" ")[0] for d in deps if d.startswith("Evaluate")] == ["EvaluateOptimized"]


def test_cleanup_after_run_false_has_no_release_step(session):
    ctx = _ctx(model=HUB, deploy_spec=dict(SPEC), cleanup_after_run=False)
    _pipeline, definition = _definition(_orch(), ctx, session)
    assert "Release" not in _graph(definition)
    from sagemaker.train.prompt_optimization import target_deploy

    tags = {t["Key"]: t["Value"] for t in target_deploy.owned_tags(ctx)}
    assert tags[target_deploy.KEEP_TAG] == "true"


# --- L1: no container argument from a state value that may be "" -------------- #


def _maybe_empty_args(definition, keys):
    """(step, flag, state step, path) for each container argument that reads a
    possibly-empty state value (the pipeline would send it as null). The initial
    dataset is set exactly when there is an initial eval."""
    maybe_empty = set(pg.MAYBE_EMPTY_STATE)
    if "initial" in keys:
        maybe_empty -= {(pg.PREP, "initial_dataset_s3"), (pg.FINALIZE, "initial_dataset_s3")}
    found = []
    for step in definition["Steps"]:
        app = (step.get("Arguments") or {}).get("AppSpecification") or {}
        args = app.get("ContainerArguments") or []
        for flag, value in zip(args, args[1:]):
            get = value.get("Std:JsonGet") if isinstance(value, dict) else None
            if not get:
                continue
            source = get["PropertyFile"]["Get"].split(".")[1]
            if (source, get["Path"]) in maybe_empty:
                found.append((step["Name"], flag, source, get["Path"]))
    return found


def _caller_lambda():
    from sagemaker.train.prompt_optimization.grader_bridge import GraderSpec

    arn = "arn:aws:lambda:us-west-2:%s:function:caller-scorer" % ACCOUNT
    return GraderSpec(kind="lambda", name="m", lambda_arn=arn)


@pytest.mark.parametrize(
    "overrides",
    [
        {"eval_keys": []},  # no evaluation (live 69webs0eaodx)
        {"eval_keys": ["optimized"]},  # optimized only
        {"model": HUB, "deploy_spec": dict(SPEC), "grader_spec": _caller_lambda()},
        {"model": HUB, "deploy_spec": dict(SPEC), "eval_keys": [], "grader_spec": None},
    ],
    ids=["no-eval", "optimized-only", "deploy-caller-lambda", "deploy-no-eval"],
)
def test_no_container_argument_reads_a_possibly_empty_state_value(session, overrides):
    ctx = _ctx(**overrides)
    _pipeline, definition = _definition(_orch(), ctx, session)
    assert _maybe_empty_args(definition, ctx.eval_keys) == []
    flags = _container_flags(_steps(definition)["Finalize"])[0]
    assert ("--in-initial-dataset-s3" in flags) == ("initial" in ctx.eval_keys)
    if "Release" in _steps(definition):
        assert "--in-grader-lambda-arn" not in _container_flags(_steps(definition)["Release"])[0]


def test_the_initial_dataset_reaches_finalize_with_an_initial_eval(session):
    _pipeline, definition = _definition(_orch(), _ctx(), session)
    assert "--in-initial-dataset-s3" in _container_flags(_steps(definition)["Finalize"])[0]


def test_frozen_definition_lets_the_version_lookup_find_this_runs_graph():
    """Each render names the eval jobs with a new suffix; the lookup must see the
    text the upsert wrote (seen live on beta: CreatePipeline gives no version id)."""
    from sagemaker.train.prompt_optimization import orchestrator

    class _Client:
        def __init__(self):
            self.written = None

        def list_pipeline_versions(self, **kwargs):
            return {"PipelineVersionSummaries": [{"PipelineVersionId": 1}]}

        def describe_pipeline(self, PipelineName, PipelineVersionId):
            return {"PipelineDefinition": self.written}

    class _Pipeline:
        name = "apo-p-1"

        def __init__(self):
            self.renders = 0
            self.sagemaker_session = mock.Mock(sagemaker_client=_Client())

        def definition(self):
            self.renders += 1
            return json.dumps({"Steps": [{"JobName": "apo-eval-r1-optimized-%d" % self.renders}]})

        def upsert(self, **kwargs):
            self.sagemaker_session.sagemaker_client.written = self.definition()
            return {"PipelineArn": "arn"}

    unfrozen = _Pipeline()
    upserted = unfrozen.upsert()
    with pytest.raises(RuntimeError, match="none of its 10 newest versions"):
        orchestrator._written_version(unfrozen, upserted)

    frozen = _Pipeline()
    orchestrator._freeze_definition(frozen)
    upserted = frozen.upsert()
    assert orchestrator._written_version(frozen, upserted) == 1
    assert frozen.renders == 1


def test_rendering_the_eval_steps_sends_no_telemetry_event(session):
    # The eval steps' requests are rendered by GenAIEvaluator.evaluate(); that is
    # not a real evaluation, so its MODEL_CUSTOMIZATION event must not be sent.
    with (
        mock.patch(
            "sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config",
            return_value=False,
        ),
        mock.patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send,
    ):
        _pipeline, definition = _definition(_orch(), _ctx(endpoint_name="ep"), session)
    assert {"EvaluateInitial", "EvaluateOptimized"} <= set(_steps(definition))
    send.assert_not_called()
