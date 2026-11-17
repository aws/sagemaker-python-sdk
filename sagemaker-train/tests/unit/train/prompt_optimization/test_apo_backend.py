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
"""Tests for EchoAPOBackend (apo_mock) and its serialization into RunConfig."""

from sagemaker.train.prompt_optimization.apo_backend import EchoAPOBackend
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.job_mode import RunConfig
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate

INITIAL = "Answer the question concisely.\n\nQ: {{query}}\nA:"


def _ctx(**over):
    base = dict(
        project_name="p",
        model="amazon.nova-lite-v1:0",
        prompt=PromptTemplate(INITIAL),
        region="us-west-2",
        account="012345678901",
        run_id="run-abc123",
    )
    base.update(over)
    return RunContext(**base)


# --- EchoAPOBackend ----------------------------------------------------------


def test_echo_backend_optimized_equals_initial():
    result = EchoAPOBackend().optimize(_ctx())
    assert result.optimized_template == INITIAL
    assert result.job_status == "Completed"
    assert result.scores == {}


def test_echo_backend_emits_echo_job_arn_scoped_to_run():
    result = EchoAPOBackend().optimize(_ctx())
    assert result.apo_job_arn == (
        "arn:aws:bedrock:us-west-2:012345678901:" "advanced-prompt-optimization-job/echo-run-abc123"
    )
    # No real APO job: no input/output prefixes are produced.
    assert result.apo_input_s3 is None
    assert result.apo_output_s3 is None


def test_echo_backend_persists_arn_via_on_submit():
    seen = []
    result = EchoAPOBackend().optimize(_ctx(), on_submit=seen.append)
    assert seen == [result.apo_job_arn]


# --- apo_mock survives serialization into a step's config.json ---------------


def test_run_config_round_trips_apo_mock():
    cfg = RunConfig(
        project_name="p",
        model="m",
        prompt_template=INITIAL,
        manifest_s3="s3://b/m.json",
        apo_mock=True,
    )
    assert RunConfig.from_json(cfg.to_json()).apo_mock is True


def test_run_config_from_ctx_reads_apo_mock():
    cfg = RunConfig.from_ctx(_ctx(apo_mock=True), "s3://b/m.json")
    assert cfg.apo_mock is True


def test_run_config_defaults_apo_mock_false():
    cfg = RunConfig.from_ctx(_ctx(), "s3://b/m.json")
    assert cfg.apo_mock is False
