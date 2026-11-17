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
"""The pipeline step groups prep/optimize/finalize/delete and the SIGTERM handler (2.10-2.12)."""

from __future__ import absolute_import

import json
import signal
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import job_runner
from sagemaker.train.prompt_optimization.job_mode import RunConfig
from sagemaker.train.prompt_optimization.target_probe import (
    PreflightReason,
    ProbeResult,
    StubTargetProbe,
)

from .not_found import not_found_error
from .test_pipeline_phases import FakeS3

HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/m-id/1.0.0"
RUN = "s3://bucket/proj/prompt-optimization/r1"
ROWS = [{"query": "q%d" % i, "response": "a%d" % i} for i in range(10)]


def _config(**kw):
    base = dict(
        project_name="proj",
        model="us.example.model-v1:0",
        prompt_template="Answer: {{query}}",
        dataset={"kind": "inline", "rows": ROWS},
        region="us-west-2",
        s3_base="s3://bucket/proj",
        account="000000000000",
        run_id="r1",
        offline=True,
    )
    base.update(kw)
    return RunConfig(**base)


@pytest.fixture
def s3():
    fake = FakeS3()
    with mock.patch("boto3.client", return_value=fake):
        yield fake


def _ctx(config=None):
    return job_runner._pipeline_context(config or _config(), offline=True)


# --- prep ------------------------------------------------------------------ #


def test_prep_writes_apo_input_publishes_initial_and_writes_its_dataset(s3):
    state = job_runner.group_prep(_ctx(), {})
    assert set(state) == {
        "apo_input_s3",
        "initial_prompt_version_arn",
        "initial_dataset_s3",
        "target_identifier",
        "grader_lambda_arn",
    }
    assert state["apo_input_s3"] == "s3://bucket/proj/prompt-optimization/r1/apo/input.jsonl"
    assert state["initial_dataset_s3"] == RUN + "/eval/initial.jsonl"
    assert state["initial_prompt_version_arn"].endswith("prompt/proj-initial-r1:1")
    assert state["target_identifier"] == "us.example.model-v1:0"
    assert state["grader_lambda_arn"] == ""
    doc = json.loads(s3.objects[("bucket", "proj/prompt-optimization/r1/apo/input.jsonl")])
    assert doc["evaluationSamples"]


def test_prep_is_idempotent_on_a_second_run(s3):
    first = job_runner.group_prep(_ctx(), {})
    keys = set(s3.objects)
    assert job_runner.group_prep(_ctx(), {}) == first
    assert set(s3.objects) == keys


def test_prep_preflights_the_endpoint_the_deploy_steps_made(s3):
    state = job_runner.group_prep(
        _ctx(_config(model=HUB)), {"target_endpoint_name": "verse-apo-r1"}
    )
    assert state["target_identifier"].endswith(":endpoint/verse-apo-r1")


def test_prep_refuses_a_jumpstart_target_without_its_endpoint(s3):
    with pytest.raises(ValueError, match="target-endpoint-name"):
        job_runner.group_prep(_ctx(_config(model=HUB)), {})


class _FailingProbe(StubTargetProbe):
    """The pre-flight comes back with ``reason``."""

    def __init__(self, reason):
        self.reason = reason

    def probe(self, endpoint_name, component_name, region, account, **kw):
        return ProbeResult(ok=False, reason=self.reason, detail="from the fake probe")


@pytest.mark.parametrize(
    "reason",
    [
        PreflightReason.ENDPOINT_NOT_FOUND,
        PreflightReason.ENDPOINT_NOT_IN_SERVICE,
        PreflightReason.INVOCATION_FAILED,
        PreflightReason.BAD_RESPONSE,
    ],
)
def test_prep_fails_with_the_preflight_reason(s3, reason):
    ctx = _ctx(_config(model=HUB))
    ctx.target_probe = _FailingProbe(reason)
    match = r"endpoint pre-flight failed \[%s\]: from the fake probe" % reason.value
    with pytest.raises(RuntimeError, match=match):
        job_runner.group_prep(ctx, {"target_endpoint_name": "verse-apo-r1"})
    assert ("bucket", "proj/prompt-optimization/r1/apo/input.jsonl") not in s3.objects


TASK_ROWS_URI = "s3://bucket/caller/opt.jsonl"
EVAL_ROWS_URI = "s3://bucket/caller/eval.jsonl"


def _s3_rows_config(s3, train, heldout):
    """An object task whose rows are S3 refs (the caller could not read them)."""
    for uri, rows in ((TASK_ROWS_URI, train), (EVAL_ROWS_URI, heldout)):
        key = uri[len("s3://bucket/") :]
        s3.objects[("bucket", key)] = "\n".join(json.dumps(r) for r in rows).encode()
    dataset = {"kind": "presplit", "train": TASK_ROWS_URI, "heldout": EVAL_ROWS_URI}
    return _config(dataset=dataset)


@pytest.mark.parametrize(
    "train, heldout",
    [
        (ROWS, ROWS[:1]),  # a row in both datasets
        ([{"query": "q%d" % i, "response": "a"} for i in range(101)], ROWS[:1]),  # > 100
    ],
)
def test_prep_does_not_recheck_the_rules_on_s3_rows_of_an_object_task(s3, train, heldout):
    # Pins today's behaviour (gap P16): CONTRACTS 2.9 says a rule skipped at
    # optimize() (rows the caller cannot read) is checked in Prepare, but Prepare
    # only logs an overlap and caps the train rows at 100; it raises neither.
    state = job_runner.group_prep(_ctx(_s3_rows_config(s3, train, heldout)), {})
    doc = json.loads(s3.objects[("bucket", "proj/prompt-optimization/r1/apo/input.jsonl")])
    assert len(doc["evaluationSamples"]) == min(len(train), 100)
    assert state["apo_input_s3"] == RUN + "/apo/input.jsonl"


# --- optimize (mock) -------------------------------------------------------- #


def test_optimize_echoes_the_initial_prompt_as_apo_output(s3):
    prep = job_runner.group_prep(_ctx(), {})
    state = job_runner.group_optimize(_ctx(), {"apo_input_s3": prep["apo_input_s3"]}, s3=s3)
    assert state == {
        "apo_job_arn": "arn:aws:bedrock:us-west-2:000000000000:"
        "advanced-prompt-optimization-job/echo-r1",
        "apo_output_s3": "s3://bucket/proj/prompt-optimization/r1/apo/out/",
        "job_status": "Completed",
    }
    assert (
        "bucket",
        "proj/prompt-optimization/r1/apo/out/echo-r1/advanced_prompt_optimization_results.jsonl",
    ) in s3.objects


def test_optimize_needs_the_apo_input(s3):
    with pytest.raises(ValueError, match="apo-input-s3"):
        job_runner.group_optimize(_ctx(), {})


# --- finalize --------------------------------------------------------------- #


def _through_optimize():
    prep = job_runner.group_prep(_ctx(), {})
    opt = job_runner.group_optimize(_ctx(), {"apo_input_s3": prep["apo_input_s3"]})
    return prep, opt


def test_finalize_reads_the_apo_output_and_writes_the_summary(s3):
    prep, opt = _through_optimize()
    inputs = {
        "apo_job_arn": opt["apo_job_arn"],
        "apo_output_s3": opt["apo_output_s3"],
        "initial_prompt_version_arn": prep["initial_prompt_version_arn"],
        "initial_dataset_s3": prep["initial_dataset_s3"],
        "target_identifier": prep["target_identifier"],
    }
    summary = job_runner.group_finalize(_ctx(), inputs)
    assert summary["apo_job_arn"] == opt["apo_job_arn"]
    assert summary["initial_prompt_version_arn"] == prep["initial_prompt_version_arn"]
    assert summary["optimized_prompt_version_arn"].endswith("prompt/proj-optimized-r1:1")
    assert summary["initial_dataset_s3"] == prep["initial_dataset_s3"]
    assert summary["optimized_dataset_s3"] == RUN + "/eval/optimized.jsonl"
    assert len(summary["optimized_template_sha256"]) == 64
    assert job_runner.group_finalize(_ctx(), inputs) == summary  # idempotent


def test_finalize_writes_results_json_at_the_run_prefix(s3):
    from sagemaker.train.prompt_optimization.results import PromptOptimizationResults

    prep, opt = _through_optimize()
    inputs = {
        "apo_job_arn": opt["apo_job_arn"],
        "apo_output_s3": opt["apo_output_s3"],
        "initial_prompt_version_arn": prep["initial_prompt_version_arn"],
        "target_identifier": prep["target_identifier"],
        "pipeline_execution_arn": "arn:aws:sagemaker:us-west-2:0:pipeline/p/execution/e1",
    }
    summary = job_runner.group_finalize(_ctx(), inputs)
    doc = json.loads(s3.objects[("bucket", "proj/prompt-optimization/r1/results.json")])
    assert doc["run_id"] == "r1"
    assert doc["pipeline_execution_arn"].endswith("/execution/e1")
    assert doc["apo_job_arn"] == opt["apo_job_arn"]
    assert doc["initial_prompt_version_arn"] == prep["initial_prompt_version_arn"]
    assert doc["evaluated"] == ["initial", "optimized"]
    prompt = doc["optimized_prompt"]
    assert set(prompt) == {
        "text",
        "parts",
        "variables",
        "prompt_version_arn",
        "target_model",
        "apo_train_score",
        "apo_initial_score",
    }
    assert prompt["prompt_version_arn"] == summary["optimized_prompt_version_arn"]
    assert prompt["variables"] == ["query"] and prompt["target_model"] == "us.example.model-v1:0"
    results = PromptOptimizationResults.from_document(doc)
    assert results.optimized_prompt.text == prompt["text"]
    assert results.run_id == "r1" and results.winner is None
    assert (
        results.target
        == doc["target"]
        == {
            "kind": "bedrock",
            "identifier": "us.example.model-v1:0",
            "endpoint_name": None,
            "inference_component": None,
            "endpoint_kept": None,
        }
    )


def test_without_evaluation_no_eval_dataset_is_written(s3):
    config = _config(eval_keys=[])
    prep = job_runner.group_prep(_ctx(config), {})
    assert prep["initial_dataset_s3"] == ""
    opt = job_runner.group_optimize(_ctx(config), {"apo_input_s3": prep["apo_input_s3"]})
    inputs = {"apo_job_arn": opt["apo_job_arn"], "apo_output_s3": opt["apo_output_s3"]}
    assert job_runner.group_finalize(_ctx(config), inputs)["optimized_dataset_s3"] == ""
    assert not [k for _b, k in s3.objects if "/eval/" in k]


def test_finalize_needs_the_apo_job_and_output(s3):
    with pytest.raises(ValueError, match="apo-job-arn"):
        job_runner.group_finalize(_ctx(), {"apo_output_s3": "s3://b/o/"})


# --- delete ----------------------------------------------------------------- #


def _sm(owned=True, endpoint_delete_error=None):
    sm = mock.MagicMock()
    sm.describe_endpoint.return_value = {"EndpointArn": "arn:endpoint"}
    sm.describe_endpoint_config.return_value = {"EndpointConfigArn": "arn:config"}
    sm.describe_model.return_value = {"ModelArn": "arn:model"}
    tags = [{"Key": "apo-skeleton-owned", "Value": "true"}, {"Key": "apo-run-id", "Value": "r1"}]
    sm.list_tags.return_value = {"Tags": tags if owned else [{"Key": "team", "Value": "x"}]}
    if endpoint_delete_error:
        sm.delete_endpoint.side_effect = endpoint_delete_error
    return sm


DELETE_INPUTS = {
    "endpoint_name": "verse-apo-r1",
    "endpoint_config_name": "verse-apo-r1",
    "model_name": ["pipelines-abc-target-model"],
}


def test_delete_removes_the_runs_endpoint_config_and_models():
    sm = _sm()
    job_runner.group_delete(_ctx(), DELETE_INPUTS, sagemaker_client=sm)
    sm.delete_endpoint.assert_called_once_with(EndpointName="verse-apo-r1")
    sm.delete_endpoint_config.assert_called_once_with(EndpointConfigName="verse-apo-r1")
    sm.delete_model.assert_called_once_with(ModelName="pipelines-abc-target-model")


def test_delete_never_touches_a_resource_the_run_did_not_create():
    sm = _sm(owned=False)
    job_runner.group_delete(_ctx(), DELETE_INPUTS, sagemaker_client=sm)
    sm.delete_endpoint.assert_not_called()
    sm.delete_endpoint_config.assert_not_called()
    sm.delete_model.assert_not_called()


def test_delete_fails_only_when_the_endpoint_delete_fails():
    sm = _sm()
    sm.delete_model.side_effect = Exception("throttled")
    job_runner.group_delete(_ctx(), DELETE_INPUTS, sagemaker_client=sm)  # model: logged only
    sm = _sm(endpoint_delete_error=Exception("AccessDenied"))
    with pytest.raises(RuntimeError, match="verse-apo-r1"):
        job_runner.group_delete(_ctx(), DELETE_INPUTS, sagemaker_client=sm)
    sm.delete_model.assert_called_once()  # still kept deleting the rest


def test_delete_skips_resources_already_gone():
    sm = _sm()
    sm.describe_endpoint.side_effect = not_found_error()
    job_runner.group_delete(_ctx(), DELETE_INPUTS, sagemaker_client=sm)
    sm.delete_endpoint.assert_not_called()
    sm.delete_model.assert_called_once()


GRADER_ARN = "arn:aws:lambda:us-west-2:000000000000:function:SageMakerPromptOptimization-r1"
MANAGED = "sagemaker:prompt-optimization-managed"


def _lam(tags=None):
    lam = mock.MagicMock()
    lam.list_tags.return_value = {"Tags": {MANAGED: "true"} if tags is None else tags}
    return lam


def test_delete_removes_the_grader_lambda_the_run_made():
    lam = _lam()
    job_runner.group_delete(
        _ctx(), {"grader_lambda_arn": GRADER_ARN}, sagemaker_client=_sm(), lambda_client=lam
    )
    lam.delete_function.assert_called_once_with(FunctionName=GRADER_ARN)


@pytest.mark.parametrize(
    "arn,tags",
    [
        ("arn:aws:lambda:us-west-2:000000000000:function:someone-elses-grader", None),
        (GRADER_ARN, {"team": "x"}),
        # A pre-policy grader (old name, old marker) is never adopted or deleted.
        ("arn:aws:lambda:us-west-2:000000000000:function:apo-grader-r1", None),
        (GRADER_ARN, {"apo-skeleton-owned": "true"}),
        ("not-an-arn", None),
    ],
)
def test_delete_never_removes_a_lambda_the_run_did_not_make(arn, tags):
    lam = _lam(tags)
    job_runner.group_delete(
        _ctx(), {"grader_lambda_arn": arn}, sagemaker_client=_sm(), lambda_client=lam
    )
    lam.delete_function.assert_not_called()


# --- state file, CLI, SIGTERM ----------------------------------------------- #


def test_run_pipeline_group_writes_the_state_file(s3, tmp_path):
    state = job_runner.run_pipeline_group(_config(), "prep", {}, state_dir=str(tmp_path))
    assert json.loads((tmp_path / "prep.json").read_text()) == state


def test_delete_writes_no_state_file(tmp_path):
    with mock.patch.object(job_runner, "group_delete", return_value=None):
        job_runner.run_pipeline_group(_config(), "delete", {}, state_dir=str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_unknown_pipeline_group_is_rejected():
    with pytest.raises(ValueError, match="unknown pipeline group"):
        job_runner.run_pipeline_group(_config(), "evaluate")


def test_cli_parses_the_in_flags():
    _args, inputs = job_runner.parse_cli(
        [
            "--config",
            "c.json",
            "--phases",
            "delete",
            "--in-endpoint-name",
            "e",
            "--in-model-name",
            "m1",
            "--in-model-name",
            "",
            "--in-grader-lambda-arn",
            "",
        ]
    )
    assert inputs == {"endpoint_name": "e", "model_name": ["m1"]}


def test_cli_runs_a_pipeline_group_from_the_config_file(s3, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(_config().to_json())
    state_dir = tmp_path / "state"
    assert (
        job_runner.cli(["--config", str(path), "--phases", "prep", "--state-dir", str(state_dir)])
        == 0
    )
    assert (state_dir / "prep.json").exists()


def test_cli_writes_the_error_as_the_exit_message(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(_config().to_json())
    message = tmp_path / "output" / "message"
    monkeypatch.setattr(job_runner, "EXIT_MESSAGE_PATH", str(message))

    def boom(*_a, **_k):
        raise ValueError("No inference API is accessible for model 'x'")

    monkeypatch.setattr(job_runner, "run_pipeline_group", boom)
    with pytest.raises(ValueError):
        job_runner.cli(["--config", str(path), "--phases", "prep"])
    assert message.read_text() == "ValueError: No inference API is accessible for model 'x'"


def test_write_exit_message_keeps_the_first_kilobyte(tmp_path):
    message = tmp_path / "message"
    job_runner.write_exit_message("é" * 2000, path=str(message))
    assert len(message.read_text().encode("utf-8")) <= job_runner.EXIT_MESSAGE_MAX_BYTES
    job_runner.write_exit_message("x", path=str(tmp_path))  # a directory: logged, no raise


def test_sigterm_calls_every_stopper_once_and_exits_143():
    calls = []

    def bad():
        calls.append("bad")
        raise RuntimeError("stop failed")

    stoppers = [("job-a", bad), ("job-b", lambda: calls.append("good"))]
    previous = signal.getsignal(signal.SIGTERM)
    try:
        handler = job_runner.install_stop_handler(stoppers)
        assert signal.getsignal(signal.SIGTERM) is handler
        with pytest.raises(SystemExit) as exit_info:
            handler(signal.SIGTERM, None)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert calls == ["bad", "good"]
    assert exit_info.value.code == 143


def test_every_group_installs_the_stop_handler(s3, tmp_path):
    with mock.patch.object(job_runner, "install_stop_handler") as install:
        job_runner.run_pipeline_group(_config(), "prep", {}, state_dir=str(tmp_path))
    install.assert_called_once_with()


# --- D7: a failed step deletes nothing, so retry() reuses the endpoint ------ #


def _fail_group(group, inputs, sm, offline=False):
    """Run ``group`` with its function raising; return the raised error."""
    boom = RuntimeError("%s blew up" % group)
    with (
        mock.patch.dict(job_runner._GROUP_FUNCS, {group: mock.MagicMock(side_effect=boom)}),
        mock.patch.object(job_runner, "install_stop_handler"),
        mock.patch.object(job_runner, "_pipeline_context", return_value=mock.MagicMock()),
        mock.patch(
            "sagemaker.train.prompt_optimization.target_deploy.plane_sagemaker_client",
            return_value=sm,
        ),
    ):
        with pytest.raises(RuntimeError) as info:
            job_runner.run_pipeline_group(_config(), group, inputs, offline=offline)
    assert info.value is boom
    return info.value


@pytest.mark.parametrize("group", ["prep", "optimize", "finalize"])
def test_a_failed_step_keeps_the_runs_endpoint_and_grader(group):
    lam = _lam()
    sm = _sm()
    inputs = dict(DELETE_INPUTS, grader_lambda_arn=GRADER_ARN)
    with mock.patch("boto3.client", return_value=lam):
        _fail_group(group, inputs, sm)
    sm.describe_endpoint.assert_not_called()
    sm.delete_endpoint.assert_not_called()
    sm.delete_endpoint_config.assert_not_called()
    sm.delete_model.assert_not_called()
    lam.delete_function.assert_not_called()
    assert not hasattr(job_runner, "delete_target_on_failure")


def test_pipeline_config_has_no_manifest():
    assert _config().manifest_s3 is None


@pytest.mark.parametrize(
    "name, group",
    [
        ("Prepare", "prep"),
        ("prep", "prep"),
        ("PromptOptimization", "optimize"),
        ("Finalize", "finalize"),
        ("Release", "delete"),
        ("delete", "delete"),
    ],
)
def test_phases_accepts_the_step_name_or_its_group(name, group):
    assert job_runner._group_of(name) == group


# --- S15: task as a caller-built APO input file --------------------------------- #

APO_FILE = "s3://caller/in/apo-input.jsonl"
FILE_DOC = {
    "version": "bedrock-2026-05-14",
    "templateId": "caller-apo",
    "promptTemplate": "Route this: {{ticket}}",
    "evaluationSamples": [
        {"inputVariables": [{"ticket": "t%d" % i}], "referenceResponse": "a"} for i in range(3)
    ],
    "customLLMJConfig": {"modelId": "us.anthropic.claude-sonnet-4-6", "rubric": "r"},
}
FILE_HELDOUT = [{"ticket": "h%d" % i, "response": "a"} for i in range(2)]


def _file_config(**kw):
    base = dict(
        prompt_template=None,
        dataset={
            "kind": "presplit",
            "train": [],
            "heldout": FILE_HELDOUT,
            "require_heldout": True,
        },
        apo_input_file=APO_FILE,
    )
    base.update(kw)
    return _config(**base)


def _put_file(s3, doc=FILE_DOC):
    text = json.dumps(doc) + "\n"
    s3.objects[("caller", "in/apo-input.jsonl")] = text.encode()
    return text


def test_prep_copies_the_apo_file_as_is_and_publishes_its_prompt(s3):
    text = _put_file(s3)
    ctx = _ctx(_file_config())
    state = job_runner.group_prep(ctx, {})
    assert state["apo_input_s3"] == RUN + "/apo/input.jsonl"
    assert s3.objects[("bucket", "proj/prompt-optimization/r1/apo/input.jsonl")] == text.encode()
    assert ctx.prompt.template == "Route this: {{ticket}}" and ctx.prompt_variable == "ticket"
    assert ctx.grader_fields == {"customLLMJConfig": FILE_DOC["customLLMJConfig"]}
    assert state["initial_prompt_version_arn"].endswith("prompt/proj-initial-r1:1")
    assert state["grader_lambda_arn"] == ""
    rows = s3.objects[("bucket", "proj/prompt-optimization/r1/eval/initial.jsonl")]
    first = json.loads(rows.decode().splitlines()[0])
    assert first["query"] == "h0" and first["system"] == "Route this:"


def test_prep_rejects_a_bad_apo_file(s3):
    _put_file(s3, dict(FILE_DOC, steeringCriteria=["x"]))
    with pytest.raises(ValueError, match="steeringCriteria"):
        job_runner.group_prep(_ctx(_file_config()), {})
    assert ("bucket", "proj/prompt-optimization/r1/apo/input.jsonl") not in s3.objects


def test_prep_checks_the_eval_rows_against_the_file_template(s3):
    _put_file(s3)
    dataset = {"kind": "presplit", "train": [], "heldout": [{"ticket": "x"}]}
    with pytest.raises(ValueError, match="lacks response"):
        job_runner.group_prep(_ctx(_file_config(dataset=dataset)), {})


def test_prep_without_evaluation_reads_no_eval_rows(s3):
    _put_file(s3)
    dataset = {"kind": "presplit", "train": [], "heldout": [], "require_heldout": False}
    state = job_runner.group_prep(_ctx(_file_config(dataset=dataset, eval_keys=[])), {})
    assert state["initial_dataset_s3"] == ""


def test_finalize_on_a_file_run_reads_the_prompt_from_the_runs_copy(s3):
    _put_file(s3)
    prep = job_runner.group_prep(_ctx(_file_config()), {})
    opt = job_runner.group_optimize(_ctx(_file_config()), {"apo_input_s3": prep["apo_input_s3"]})
    inputs = {
        "apo_job_arn": opt["apo_job_arn"],
        "apo_output_s3": opt["apo_output_s3"],
        "initial_prompt_version_arn": prep["initial_prompt_version_arn"],
    }
    summary = job_runner.group_finalize(_ctx(_file_config()), inputs)
    assert summary["optimized_dataset_s3"] == RUN + "/eval/optimized.jsonl"
    doc = json.loads(s3.objects[("bucket", "proj/prompt-optimization/r1/results.json")])
    assert doc["optimized_prompt"]["variables"] == ["ticket"]


def test_finalize_with_no_evaluation_needs_no_initial_dataset_and_writes_none(s3):
    """L1 (live 69webs0eaodx): a no-eval run sends Finalize no --in-initial-dataset-s3."""
    ctx = lambda: _ctx(_config(eval_keys=[]))  # noqa: E731
    prep = job_runner.group_prep(ctx(), {})
    assert prep["initial_dataset_s3"] == ""
    opt = job_runner.group_optimize(ctx(), {"apo_input_s3": prep["apo_input_s3"]})
    inputs = {
        "apo_job_arn": opt["apo_job_arn"],
        "apo_output_s3": opt["apo_output_s3"],
        "initial_prompt_version_arn": prep["initial_prompt_version_arn"],
        "target_identifier": prep["target_identifier"],
        "pipeline_execution_arn": "arn:aws:sagemaker:us-west-2:0:pipeline/p/execution/e1",
    }
    summary = job_runner.group_finalize(ctx(), inputs)
    assert summary["initial_dataset_s3"] == "" and summary["optimized_dataset_s3"] == ""
    assert not [key for (_bucket, key) in s3.objects if "/eval/" in key]
    doc = json.loads(s3.objects[("bucket", "proj/prompt-optimization/r1/results.json")])
    assert doc["evaluated"] == []


def test_the_finalize_flag_parser_treats_the_initial_dataset_as_optional():
    _args, inputs = job_runner.parse_cli(["--config", "c.json", "--phases", "finalize"])
    assert "initial_dataset_s3" not in inputs and "grader_lambda_arn" not in inputs
