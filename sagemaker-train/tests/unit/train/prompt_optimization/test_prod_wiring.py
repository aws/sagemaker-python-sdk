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
"""Prod wiring: the SageMaker plane, the step image, idempotent APO submit, the
terminal manifest status, and the held-out eval."""

from __future__ import absolute_import

import json
import re
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization.apo_backend import BedrockAPOBackend, apo_client_token
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.evaluation import GenAIEvaluationJob, normalize_scores
from sagemaker.train.prompt_optimization.job_mode import default_step_image, step_environment
from sagemaker.train.prompt_optimization.manifest import RunManifest
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate
from sagemaker.train.prompt_optimization.run import PromptOptimizationRun

ACCOUNT = "012345678901"
ENDPOINT_ARN = "arn:aws:sagemaker:us-west-2:%s:endpoint/qwen" % ACCOUNT
COMPONENT_ARN = "arn:aws:sagemaker:us-west-2:%s:inference-component/qwen-ic" % ACCOUNT
PLANE = "https://sagemaker-plane.example"
APO_JOB_ARN = "arn:aws:bedrock:us-west-2:%s:advanced-prompt-optimization-job/j1" % ACCOUNT
_TOKEN = re.compile(r"^[a-zA-Z0-9]([-a-zA-Z0-9]{0,254}[a-zA-Z0-9])?$")


def _ctx(**over):
    base = dict(
        project_name="p",
        model=ENDPOINT_ARN,
        prompt=PromptTemplate("Solve it.\n\n{{input}}"),
        region="us-west-2",
        account=ACCOUNT,
        run_id="po-1234abcd",
        apo_samples=[{"inputVariables": [{"input": "1+1"}], "referenceResponse": "#### 2"}],
    )
    base.update(over)
    return RunContext(**base)


# --- SageMaker plane -----------------------------------------------------------


def test_step_environment_adds_nothing_on_the_default_plane(monkeypatch):
    monkeypatch.delenv("AWS_ENDPOINT_URL_SAGEMAKER", raising=False)
    assert step_environment("us-west-2") == {"AWS_DEFAULT_REGION": "us-west-2"}


def test_step_environment_passes_the_callers_plane(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", PLANE)
    assert step_environment("us-west-2")["AWS_ENDPOINT_URL_SAGEMAKER"] == PLANE


def test_step_environment_prefers_the_explicit_plane(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", "https://other.example")
    assert step_environment("us-west-2", PLANE)["AWS_ENDPOINT_URL_SAGEMAKER"] == PLANE


def test_eval_job_sends_sample_record_count_as_sampling_max_records():
    job = GenAIEvaluationJob(
        role_arn="r",
        criteria_arn="c",
        dataset_s3uri="s3://b/d.jsonl",
        output_s3_base="s3://b/out",
        endpoint_arn=ENDPOINT_ARN,
        sample_record_count=3,
    )
    job.output_s3 = "s3://b/out/j"
    config = job.build_config()
    assert config["SamplingConfig"] == {"MaxRecords": 3}
    assert "SampleRecordCount" not in config["EvaluationDataset"]


def test_eval_job_uses_the_default_sagemaker_client():
    job = GenAIEvaluationJob(
        role_arn="r",
        criteria_arn="c",
        dataset_s3uri="s3://b/d.jsonl",
        output_s3_base="s3://b/out",
        endpoint_arn=ENDPOINT_ARN,
    )
    with mock.patch("sagemaker.core.utils.utils.SageMakerClient") as make:
        job.describe("apo-eval-x")
    make.assert_called_once_with(region_name="us-west-2")


# --- step image ----------------------------------------------------------------


def test_default_step_image_is_the_regional_sagemaker_sklearn_image():
    with mock.patch("sagemaker.core.image_uris.retrieve", return_value="img") as retrieve:
        assert default_step_image("eu-west-1", "ml.m5.large") == "img"
    args, kwargs = retrieve.call_args
    assert args[0] == "sklearn"
    assert kwargs["region"] == "eu-west-1"
    assert kwargs["version"] == "1.4-2-py312"


def test_default_step_image_names_the_override_when_it_cannot_resolve():
    with mock.patch("sagemaker.core.image_uris.retrieve", side_effect=ValueError("nope")):
        with pytest.raises(ValueError, match="image_uri="):
            default_step_image("xx-test-1")


def test_every_processing_step_runs_on_the_callers_plane(monkeypatch):
    # Replaces the old setup -> evaluate -> cleanup check: the graph is now
    # prep -> optimize -> finalize -> eval-initial | eval-optimized.
    import boto3
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", PLANE)
    ctx = _ctx(
        model="us.example.model-v1:0",
        role="arn:aws:iam::%s:role/r" % ACCOUNT,
        s3_base="s3://b/p",
        evaluation_criteria="arn:aws:sagemaker:us-west-2:%s:hub-content/H/JsonDoc/c/1" % ACCOUNT,
        eval_role_arn="arn:aws:iam::%s:role/e" % ACCOUNT,
    )
    orch = PipelineOrchestrator(mode="pipeline", image_uri="img:1")
    session = PipelineSession(
        boto_session=boto3.Session(region_name="us-west-2"), default_bucket="b"
    )
    with mock.patch.object(orch, "_pipeline_session", return_value=session):
        definition = json.loads(orch._build_pipeline(ctx, "b", "s3://b/code").definition())
    steps = {s["Name"]: s for s in definition["Steps"]}
    assert list(steps) == [
        "Prepare",
        "PromptOptimization",
        "Finalize",
        "EvaluateInitial",
        "EvaluateOptimized",
    ]
    for name in ("Prepare", "PromptOptimization", "Finalize"):
        assert steps[name]["Arguments"]["Environment"]["AWS_ENDPOINT_URL_SAGEMAKER"] == PLANE


# --- idempotent APO submit -------------------------------------------------------


def test_client_token_is_stable_per_run_and_fits_the_api_pattern():
    token = apo_client_token("po-1234abcd")
    assert token == apo_client_token("po-1234abcd")
    assert token != apo_client_token("po-other")
    assert _TOKEN.match(token)
    salted = apo_client_token(
        "po-1234abcd", "arn:aws:bedrock:us-west-2:1:advanced-prompt-optimization-job/j0"
    )
    assert salted != token and salted.endswith("j0") and _TOKEN.match(salted)
    assert _TOKEN.match(apo_client_token("x" * 400 + "_"))


def _bedrock_clients(prior_status=None):
    import io

    bedrock = mock.MagicMock()
    bedrock.create_advanced_prompt_optimization_job.return_value = {
        "jobArn": "arn:aws:bedrock:us-west-2:%s:advanced-prompt-optimization-job/j1" % ACCOUNT
    }
    statuses = ([{"jobStatus": prior_status}] if prior_status else []) + [
        {"jobStatus": "Completed"}
    ]
    bedrock.get_advanced_prompt_optimization_job.side_effect = statuses
    body = json.dumps(
        {
            "promptOptimizationResults": [
                {
                    "status": "SUCCESS",
                    "optimizedPromptTemplate": "better {{input}}",
                    "originalPromptMetrics": {"averageScore": 0.5},
                    "optimizedPromptMetrics": {"averageScore": 0.7},
                }
            ]
        }
    )
    s3 = mock.MagicMock()
    s3.get_object.return_value = {"Body": io.BytesIO(body.encode())}
    sts = mock.MagicMock()
    sts.get_caller_identity.return_value = {"Account": ACCOUNT}

    def client(name, **_):
        return {"bedrock": bedrock, "s3": s3, "sts": sts}[name]

    return client, bedrock


def test_backend_submits_with_the_runs_client_token():
    client, bedrock = _bedrock_clients()
    with mock.patch("boto3.client", side_effect=client):
        BedrockAPOBackend(bucket="b", interval_s=0).optimize(_ctx())
    kwargs = bedrock.create_advanced_prompt_optimization_job.call_args.kwargs
    assert kwargs["clientToken"] == apo_client_token("po-1234abcd")


def test_backend_writes_the_apo_files_under_the_run_prefix():
    client, bedrock = _bedrock_clients()
    with mock.patch("boto3.client", side_effect=client):
        BedrockAPOBackend(bucket="b", prefix="proj/po/", interval_s=0).optimize(_ctx())
    kwargs = bedrock.create_advanced_prompt_optimization_job.call_args.kwargs
    assert kwargs["inputConfig"]["s3Uri"] == "s3://b/proj/po/apo/po-1234abcd/input.jsonl"
    assert kwargs["outputConfig"]["s3Uri"] == "s3://b/proj/po/apo/po-1234abcd/out/"


def test_backend_resubmit_after_a_failed_job_uses_a_new_token():
    client, bedrock = _bedrock_clients(prior_status="Failed")
    prior = "arn:aws:bedrock:us-west-2:%s:advanced-prompt-optimization-job/j0" % ACCOUNT
    with mock.patch("boto3.client", side_effect=client):
        BedrockAPOBackend(bucket="b", interval_s=0).optimize(_ctx(apo_job_arn=prior))
    kwargs = bedrock.create_advanced_prompt_optimization_job.call_args.kwargs
    assert kwargs["clientToken"] == apo_client_token("po-1234abcd", prior)


# --- held-out eval ---------------------------------------------------------------


def test_eval_candidate_for_an_inference_component_is_its_endpoint():
    from sagemaker.train.prompt_optimization.pipeline_graph import eval_candidate

    ctx = _ctx(endpoint_name="qwen", inference_component="qwen-ic")
    assert eval_candidate(ctx) == {
        "inference_provider": "SAGEMAKER",
        "endpoint_arn": ENDPOINT_ARN,
        "inference_component_name": "qwen-ic",
    }


def test_eval_candidate_for_a_bedrock_model_is_the_model_id():
    from sagemaker.train.prompt_optimization.pipeline_graph import eval_candidate

    ctx = _ctx(model="us.amazon.nova-lite-v1:0")
    assert eval_candidate(ctx) == {"model": "us.amazon.nova-lite-v1:0"}


def test_pass_rate_falls_back_to_the_passed_count_when_the_service_leaves_it_null():
    criteria = {
        "passRate": None,
        "passed": False,
        "rowCounts": {"total": 264, "passed": 146, "failed": 117, "unevaluable": 1},
        "jobMetrics": {"answer_correct": 0.79, "format_valid": 0.79},
    }
    out = normalize_scores({"custom_scorer": {"mean": 0.698}}, criteria)
    assert out["pass_rate"] == pytest.approx(146 / 264)
    assert out["unevaluable"] == 1
    assert out["criteria_metrics"] == {"answer_correct": 0.79, "format_valid": 0.79}
    assert out["quality"] == 0.698


def test_pass_rate_from_the_service_is_kept():
    out = normalize_scores({"m": {"mean": 1.0}}, {"passRate": 0.4, "rowCounts": {"total": 5}})
    assert out["pass_rate"] == 0.4


def _run_summary_record(**attributes):
    return {
        "eventName": "aws.sagemaker.evaluation.run_result",
        "attributes": {"aws.sagemaker.evaluation." + k: v for k, v in attributes.items()},
    }


def test_a_run_summary_record_maps_onto_the_verdict_fields():
    record = _run_summary_record(
        verdict="PASS",
        explanation="",
        **{
            "samples.total": 20,
            "samples.passed": 19,
            "samples.failed": 1,
            "samples.not_evaluable": 0,
            "metric.correctness.mean": 1.8,
            "metric.correctness.scored": 20,
            "aggregation.not_wrong_rate": 0.95,
            "benchmark_pass_condition.quality_bar": "PASS",
        },
    )
    out = normalize_scores({"correctness": {"mean": 1.8}}, record)
    assert out["passed"] is True
    assert out["verdict"] == "PASS"
    assert out["pass_rate"] == pytest.approx(19 / 20)
    assert out["n"] == 20
    assert out["unevaluable"] == 0
    assert out["criteria_metrics"] == {"correctness": 1.8, "not_wrong_rate": 0.95}
    assert "explanation" not in out


@pytest.mark.parametrize(
    "verdict, passed", [("FAIL", False), ("NOT_EVALUABLE", None), ("NONE", None)]
)
def test_a_run_summary_verdict_other_than_pass(verdict, passed):
    out = normalize_scores(
        {"m": {"mean": 0.1}},
        _run_summary_record(
            verdict=verdict, explanation="Failed: mean_bar", **{"samples.total": 3}
        ),
    )
    assert out["passed"] is passed
    assert out["explanation"] == "Failed: mean_bar"
    # No PerSamplePassConditions: the record has no passed count, so no pass rate.
    assert out["pass_rate"] is None


def test_run_summary_pass_rate_leaves_out_samples_that_could_not_be_decided():
    """The criteria's pass rate counts only decided samples (passed + failed), as the
    service's v2 passRate does; a not-evaluable sample counts toward n only."""
    out = normalize_scores(
        {"m": {"mean": 0.5}},
        _run_summary_record(
            verdict="FAIL",
            **{
                "samples.total": 10,
                "samples.passed": 6,
                "samples.failed": 2,
                "samples.not_evaluable": 2,
            },
        ),
    )
    assert out["pass_rate"] == pytest.approx(6 / 8)
    assert out["n"] == 10
    assert out["unevaluable"] == 2


def test_run_summary_pass_rate_is_none_when_no_sample_was_decided():
    out = normalize_scores(
        {"m": {"mean": 0.0}},
        _run_summary_record(
            verdict="NOT_EVALUABLE",
            **{
                "samples.total": 3,
                "samples.passed": 0,
                "samples.failed": 0,
                "samples.not_evaluable": 3,
            },
        ),
    )
    assert out["pass_rate"] is None


def test_criteria_falls_back_to_the_run_summary_record():
    job = GenAIEvaluationJob.__new__(GenAIEvaluationJob)
    record = _run_summary_record(verdict="PASS")
    reads = {"_criteria.json": None, "_run_summary_record.json": record}
    with mock.patch.object(
        GenAIEvaluationJob, "_read_json", side_effect=lambda suffix: reads[suffix]
    ):
        assert job.criteria() == record


def test_criteria_prefers_the_v2_verdict_file():
    job = GenAIEvaluationJob.__new__(GenAIEvaluationJob)
    reads = {"_criteria.json": {"passRate": 0.5}, "_run_summary_record.json": {"x": 1}}
    with mock.patch.object(
        GenAIEvaluationJob, "_read_json", side_effect=lambda suffix: reads[suffix]
    ):
        assert job.criteria() == {"passRate": 0.5}


# --- public surface for the skill --------------------------------------------------


def test_presplit_source_is_exported():
    from sagemaker.train import prompt_optimization

    assert "PreSplitDatasetSource" in prompt_optimization.__all__
    assert prompt_optimization.PreSplitDatasetSource is not None


def test_run_exposes_the_pipeline_execution_arn(tmp_path):
    run = PromptOptimizationRun(_ctx(), RunManifest(str(tmp_path / "m.json")))
    assert run.execution_arn is None
    run._orchestrator._execution = mock.MagicMock(arn="arn:aws:sagemaker:x:pipeline/p/execution/e")
    assert run.execution_arn.endswith("/execution/e")
