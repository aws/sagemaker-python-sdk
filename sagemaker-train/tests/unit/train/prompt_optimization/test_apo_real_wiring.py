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
"""Real-APO wiring: Bedrock control-plane seam, terminal states, existing-Lambda grader."""

import io
import json
from dataclasses import asdict
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import api
from sagemaker.train.prompt_optimization.apo_backend import (
    DEFAULT_APO_TIMEOUT_S,
    BedrockAPOBackend,
    _canonical_status,
)
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.grader_bridge import GraderBridge, GraderSpec
from sagemaker.train.prompt_optimization.job_mode import RunConfig
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate

BETA = "https://beta.us-west-2.controlplane.bedrock.aws.dev"
LAMBDA = "arn:aws:lambda:us-west-2:012345678901:function:demo-apo-scorer"
ENDPOINT = "arn:aws:sagemaker:us-west-2:012345678901:endpoint/qwen"


def _ctx(**over):
    base = dict(
        project_name="p",
        model=ENDPOINT,
        prompt=PromptTemplate("Solve it.\n\n{{input}}"),
        region="us-west-2",
        account="012345678901",
        run_id="run-1",
        apo_samples=[{"inputVariables": [{"input": "1+1"}], "referenceResponse": "#### 2"}],
    )
    base.update(over)
    return RunContext(**base)


# --- Bedrock control-plane seam ---------------------------------------------


def _fake_clients(statuses, results_body):
    bedrock = mock.MagicMock()
    bedrock.create_advanced_prompt_optimization_job.return_value = {
        "jobArn": "arn:aws:bedrock:us-west-2:012345678901:advanced-prompt-optimization-job/j1"
    }
    bedrock.get_advanced_prompt_optimization_job.side_effect = [{"jobStatus": s} for s in statuses]
    s3 = mock.MagicMock()
    s3.get_object.return_value = {"Body": io.BytesIO(results_body.encode())}
    sts = mock.MagicMock()
    sts.get_caller_identity.return_value = {"Account": "012345678901"}
    calls = []

    def client(name, **kwargs):
        calls.append((name, kwargs))
        return {"bedrock": bedrock, "s3": s3, "sts": sts}[name]

    return client, calls, bedrock


def _results(*entries):
    return json.dumps(
        {"customEvaluationMetricLabel": "accuracy", "promptOptimizationResults": list(entries)}
    )


OK = {
    "status": "SUCCESS",
    "optimizedPromptTemplate": "Better.\n\n{{input}}",
    "originalPromptMetrics": {"averageScore": 0.2},
    "optimizedPromptMetrics": {"averageScore": 0.8},
}


def test_backend_uses_the_given_bedrock_endpoint_url():
    client, calls, _ = _fake_clients(["Completed"], _results(OK))
    backend = BedrockAPOBackend(bucket="b", endpoint_url=BETA, interval_s=0)
    with mock.patch("boto3.client", side_effect=client):
        backend.optimize(_ctx())
    assert ("bedrock", {"region_name": "us-west-2", "endpoint_url": BETA}) in calls


def test_backend_defaults_to_the_prod_bedrock_endpoint():
    client, calls, _ = _fake_clients(["Completed"], _results(OK))
    with mock.patch("boto3.client", side_effect=client):
        BedrockAPOBackend(bucket="b", interval_s=0).optimize(_ctx())
    assert ("bedrock", {"region_name": "us-west-2"}) in calls


def test_backend_submits_the_endpoint_as_model_id_and_grader_fields():
    client, _, bedrock = _fake_clients(["Completed"], _results(OK))
    grader = {"evaluationMetricLambdaArn": LAMBDA, "customEvaluationMetricLabel": "accuracy"}
    with mock.patch("boto3.client", side_effect=client):
        BedrockAPOBackend(bucket="b", interval_s=0).optimize(
            _ctx(grader_fields=grader, target_ref=None)
        )
    kwargs = bedrock.create_advanced_prompt_optimization_job.call_args.kwargs
    assert kwargs["modelConfigurations"][0]["modelId"] == ENDPOINT


def _submitted_inference_config(**ctx_over):
    client, _, bedrock = _fake_clients(["Completed"], _results(OK))
    with mock.patch("boto3.client", side_effect=client):
        BedrockAPOBackend(bucket="b", interval_s=0).optimize(_ctx(**ctx_over))
    kwargs = bedrock.create_advanced_prompt_optimization_job.call_args.kwargs
    return kwargs["modelConfigurations"][0]["inferenceConfig"]


def test_backend_sends_max_tokens_when_the_caller_set_it():
    config = _submitted_inference_config(max_tokens=700, temperature=0.4)
    assert config == {"maxTokens": 700, "temperature": 0.4}


def test_backend_omits_unset_max_tokens_but_keeps_temperature_zero():
    # APO applies maxTokens to its optimizer model too; a target-sized cap truncates
    # every rewrite, so an unset max_tokens is left out.
    assert _submitted_inference_config(max_tokens=None, temperature=None) == {"temperature": 0.0}


def test_run_config_round_trips_set_and_unset_decoding():
    cfg = RunConfig.from_ctx(_ctx(max_tokens=700, temperature=0.4), "s3://b/m.json")
    back = RunConfig.from_json(cfg.to_json())
    assert (back.max_tokens, back.temperature) == (700, 0.4)
    unset = RunConfig.from_ctx(_ctx(max_tokens=None, temperature=None), "s3://b/m.json")
    back = RunConfig.from_json(unset.to_json())
    assert (back.max_tokens, back.temperature) == (None, None)
    assert not hasattr(back, "apo_send_max_tokens")


def test_optimize_prompt_leaves_decoding_unset_by_default():
    run = api.optimize_prompt(
        project_name="p", model=ENDPOINT, prompt="Solve it.\n\n{{input}}", offline=True
    )
    assert (run.context.max_tokens, run.context.temperature) == (None, None)
    assert not hasattr(run.context, "apo_send_max_tokens")


def test_optimize_prompt_rejects_the_retired_apo_send_max_tokens():
    with pytest.raises(TypeError):
        api.optimize_prompt(
            project_name="p",
            model=ENDPOINT,
            prompt="Solve it.\n\n{{input}}",
            offline=True,
            apo_send_max_tokens=True,
        )


def test_default_timeout_covers_a_long_apo_job():
    assert BedrockAPOBackend(bucket="b").timeout_s == DEFAULT_APO_TIMEOUT_S >= 3600


# --- terminal states ----------------------------------------------------------


def test_partially_completed_is_a_success_and_reported():
    client, _, _ = _fake_clients(
        ["InProgress", "PartiallyCompleted"],
        _results({"status": "FAILED", "failureReason": "x"}, OK),
    )
    with mock.patch("boto3.client", side_effect=client), mock.patch("time.sleep"):
        result = BedrockAPOBackend(bucket="b", interval_s=0).optimize(_ctx())
    assert result.job_status == "PartiallyCompleted"
    assert result.optimized_template == OK["optimizedPromptTemplate"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Completed", "Completed"),
        ("COMPLETED", "Completed"),
        ("PARTIALLY_COMPLETED", "PartiallyCompleted"),
        ("partiallycompleted", "PartiallyCompleted"),
        ("InProgress", "InProgress"),
        (None, "InProgress"),
    ],
)
def test_status_is_canonicalized_case_insensitively(raw, expected):
    assert _canonical_status(raw) == expected


def test_failed_job_still_raises():
    client, _, _ = _fake_clients(["Failed"], _results(OK))
    with mock.patch("boto3.client", side_effect=client), pytest.raises(RuntimeError):
        BedrockAPOBackend(bucket="b", interval_s=0).optimize(_ctx())


def test_all_entries_failed_raises():
    client, _, _ = _fake_clients(
        ["PartiallyCompleted"], _results({"status": "FAILED", "failureReason": "boom"})
    )
    with mock.patch("boto3.client", side_effect=client), pytest.raises(RuntimeError, match="boom"):
        BedrockAPOBackend(bucket="b", interval_s=0).optimize(_ctx())


# --- existing-Lambda grader ---------------------------------------------------


def test_lambda_grader_passes_the_arn_without_deploying():
    deployer = mock.MagicMock()
    config = GraderBridge(deployer).build(
        GraderSpec(kind="lambda", name="accuracy", lambda_arn=LAMBDA)
    )
    assert config.fields == {
        "evaluationMetricLambdaArn": LAMBDA,
        "customEvaluationMetricLabel": "accuracy",
    }
    assert config.lambda_arn == LAMBDA and config.lambda_owned is False
    deployer.deploy_wrapper.assert_not_called()


@pytest.mark.parametrize("arn", [None, "", "arn:aws:sagemaker:us-west-2:1:endpoint/x"])
def test_lambda_grader_rejects_a_missing_or_non_lambda_arn(arn):
    with pytest.raises(ValueError, match="lambda_arn"):
        GraderBridge().build(GraderSpec(kind="lambda", lambda_arn=arn))


# --- the new fields survive into a pipeline step's config.json ----------------


def test_run_config_round_trips_apo_endpoint_and_lambda_grader():
    spec = GraderSpec(kind="lambda", name="accuracy", lambda_arn=LAMBDA)
    cfg = RunConfig.from_ctx(_ctx(apo_endpoint_url=BETA, grader_spec=spec), "s3://b/m.json")
    back = RunConfig.from_json(cfg.to_json())
    assert back.apo_endpoint_url == BETA
    assert asdict(back.grader_spec()) == asdict(spec)


def test_run_config_defaults_apo_endpoint_to_none():
    assert RunConfig.from_ctx(_ctx(), "s3://b/m.json").apo_endpoint_url is None


@pytest.mark.parametrize(
    "over, expected",
    [({}, (16, 0.0)), ({"max_tokens": 2048, "temperature": 0.7}, (2048, 0.7))],
)
def test_preflight_uses_the_callers_decoding_else_16_and_zero(over, expected):
    from sagemaker.train.prompt_optimization import phases

    probe = mock.Mock()
    probe.probe.return_value = mock.Mock(ok=True)
    phases._preflight(_ctx(target_probe=probe, **over), "ep", None)
    kwargs = probe.probe.call_args.kwargs
    assert (kwargs["max_tokens"], kwargs["temperature"]) == expected
