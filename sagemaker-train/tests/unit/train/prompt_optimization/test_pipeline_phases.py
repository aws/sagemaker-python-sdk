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
"""Phase halves for prep/finalize, the shared APO I/O and idempotent publish (2.7-2.9)."""

from __future__ import absolute_import

import io
import json
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import apo_backend, phases
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.prompt_store import BedrockPromptStore
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate

OUT_KEY = "proj/prompt-optimization/r1/apo/out/"
OUT_URI = "s3://bucket/" + OUT_KEY
INPUT_URI = "s3://bucket/proj/prompt-optimization/r1/apo/input.jsonl"


class FakeS3:
    """In-memory S3: put_object / get_object / head_object."""

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, **_kw):
        self.objects[(Bucket, Key)] = Body if isinstance(Body, bytes) else Body.encode()

    def get_object(self, Bucket, Key, **_kw):
        if (Bucket, Key) not in self.objects:
            raise Exception("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise Exception("404")
        return {}


def _ctx(**kw):
    base = dict(
        project_name="proj",
        model="m",
        region="us-west-2",
        run_id="r1",
        account="000000000000",
        s3_base="s3://bucket/proj",
        prompt=PromptTemplate("Answer: {{query}}"),
        apo_samples=[{"inputVariables": [{"query": "q"}], "referenceResponse": "a"}],
    )
    base.update(kw)
    return RunContext(**base)


# --- shared APO input / output --------------------------------------------- #


def test_write_apo_input_writes_the_apo_document():
    s3 = FakeS3()
    ctx = _ctx(grader_fields={"steeringCriteria": ["be brief"]})
    uri = apo_backend.write_apo_input(ctx, s3, INPUT_URI)
    doc = json.loads(s3.objects[("bucket", "proj/prompt-optimization/r1/apo/input.jsonl")])
    assert uri == INPUT_URI
    assert doc["promptTemplate"] == ctx.prompt.to_apo_template("v1")
    assert doc["evaluationSamples"] == ctx.apo_samples
    assert doc["steeringCriteria"] == ["be brief"]


def test_write_apo_input_needs_samples():
    with pytest.raises(ValueError, match="no evaluation samples"):
        apo_backend.write_apo_input(_ctx(apo_samples=[]), FakeS3(), "s3://b/k")


def _real_output(s3, job_arn, out, template):
    bucket, key = apo_backend.apo_results_key(out, job_arn)
    doc = {
        "promptOptimizationResults": [
            {
                "status": "SUCCESS",
                "optimizedPromptTemplate": template,
                "originalPromptMetrics": {"averageScore": 0.4},
                "optimizedPromptMetrics": {"averageScore": 0.6},
            }
        ]
    }
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(doc) + "\n")


def test_read_apo_output_reads_the_real_layout():
    s3 = FakeS3()
    arn = "arn:aws:bedrock:us-west-2:000000000000:advanced-prompt-optimization-job/abc"
    _real_output(s3, arn, OUT_URI, "better {{query}}")
    template, scores = apo_backend.read_apo_output(s3, arn, OUT_URI)
    assert template == "better {{query}}"
    assert scores["optimized"]["quality"] == 0.6
    assert ("bucket", OUT_KEY + "abc/advanced_prompt_optimization_results.jsonl") in (s3.objects)


@pytest.mark.parametrize(
    "body, match",
    [
        (None, "APO output not found at s3://bucket/"),
        ("", "APO output is empty"),
        ("\n  \n", "APO output is empty"),
        (json.dumps({"promptOptimizationResults": []}), "APO output has no results"),
    ],
)
def test_read_apo_output_raises_on_missing_empty_or_resultless_output(body, match):
    s3 = FakeS3()
    arn = "arn:aws:bedrock:us-west-2:000000000000:advanced-prompt-optimization-job/abc"
    if body is not None:  # None: no object (FakeS3 raises NoSuchKey)
        s3.put_object(
            Bucket="bucket",
            Key=OUT_KEY + "abc/advanced_prompt_optimization_results.jsonl",
            Body=body,
        )
    with pytest.raises(RuntimeError, match=match):
        apo_backend.read_apo_output(s3, arn, OUT_URI)


def test_echo_writes_output_that_read_apo_output_reads_like_real_output():
    s3 = FakeS3()
    ctx = _ctx()
    input_uri = apo_backend.write_apo_input(ctx, s3, INPUT_URI)
    out = OUT_URI
    result = apo_backend.EchoAPOBackend(output_s3=out, input_s3=input_uri, s3=s3).optimize(ctx)
    assert result.apo_job_arn.endswith("advanced-prompt-optimization-job/echo-r1")
    assert result.apo_output_s3 == out and result.job_status == "Completed"
    template, scores = apo_backend.read_apo_output(s3, result.apo_job_arn, out)
    assert template == ctx.prompt.to_apo_template("v1")
    assert scores["optimized"] == {"quality": None}
    # A retry overwrites the same key.
    apo_backend.EchoAPOBackend(output_s3=out, input_s3=input_uri, s3=s3).optimize(ctx)
    assert len([k for k in s3.objects if k[1].endswith("results.jsonl")]) == 1


def test_echo_without_an_output_prefix_writes_nothing():
    result = apo_backend.EchoAPOBackend().optimize(_ctx())
    assert result.apo_output_s3 is None


def test_bedrock_backend_reads_through_the_shared_reader():
    s3 = FakeS3()
    arn = "arn:aws:bedrock:us-west-2:000000000000:advanced-prompt-optimization-job/xyz"
    _real_output(s3, arn, "s3://bucket/p/prompt-optimization/r1/apo/out/", "t")
    backend = apo_backend.BedrockAPOBackend(bucket="bucket")
    template, _ = backend._read_output(s3, arn, "p/prompt-optimization/r1/apo/out/", None)
    assert template == "t"


# --- prep / finalize halves ------------------------------------------------- #


class _Store:
    def __init__(self):
        self.calls = []

    def publish(self, name, text, variables, model_id=None, metadata=None, tags=None):
        self.calls.append((name, text, variables, model_id))
        self.tags = tags
        return "arn:aws:bedrock:us-west-2:000000000000:prompt/%s:1" % name


def test_publish_halves_each_publish_one_prompt():
    store = _Store()
    ctx = _ctx(prompt_store=store, optimized_template="Better: {{query}}")
    assert phases.publish_initial(ctx, "r1").endswith("prompt/proj-initial-r1:1")
    assert [c[0] for c in store.calls] == ["proj-initial-r1"]
    assert phases.publish_optimized(ctx, "r1").endswith("prompt/proj-optimized-r1:1")
    assert store.calls[1][1:3] == ("Better: {{query}}", ["query"])
    assert ctx.initial_prompt_version_arn and ctx.optimized_prompt_version_arn


def test_write_eval_dataset_writes_each_prompt_to_its_fixed_key():
    ctx = _ctx(
        optimized_template="Better: {{query}}",
        heldout_rows=[{"query": "q", "response": "a"}],
    )
    s3 = FakeS3()
    with mock.patch("boto3.client", return_value=s3):
        initial = phases.write_eval_dataset(ctx, "initial")
        optimized = phases.write_eval_dataset(ctx, "optimized")
    assert initial == "s3://bucket/proj/prompt-optimization/r1/eval/initial.jsonl"
    assert optimized == "s3://bucket/proj/prompt-optimization/r1/eval/optimized.jsonl"
    row = json.loads(s3.objects[("bucket", "proj/prompt-optimization/r1/eval/optimized.jsonl")])
    assert row["system"] == "Better:" and row["query"] == "q"


# --- 2.9 idempotent Prompt Management publish ------------------------------ #


class _Conflict(Exception):
    pass


def _agent(existing_text=None):
    client = mock.MagicMock()
    client.exceptions.ConflictException = _Conflict
    if existing_text is None:
        client.create_prompt.return_value = {"id": "P1", "arn": "arn:prompt/P1"}
    else:
        client.create_prompt.side_effect = _Conflict("exists")

    def list_prompts(**kw):
        if "promptIdentifier" in kw:
            return {
                "promptSummaries": [
                    {"version": "DRAFT", "arn": "arn:prompt/P1"},
                    {"version": "1", "arn": "arn:prompt/P1:1"},
                ]
            }
        return {
            "promptSummaries": [{"name": "proj-initial-r1", "id": "P1", "arn": "arn:prompt/P1"}]
        }

    client.list_prompts.side_effect = list_prompts
    client.get_prompt.return_value = {
        "variants": [{"templateConfiguration": {"text": {"text": existing_text}}}]
    }
    client.create_prompt_version.return_value = {"arn": "arn:prompt/P1:2"}
    return client


def test_a_second_publish_of_the_same_text_creates_nothing():
    client = _agent(existing_text="Answer: {{query}}")
    with mock.patch("boto3.client", return_value=client):
        arn = BedrockPromptStore("us-west-2").publish(
            "proj-initial-r1", "Answer: {{query}}", ["query"]
        )
    assert arn == "arn:prompt/P1:1"
    client.create_prompt_version.assert_not_called()
    client.update_prompt.assert_not_called()


def test_a_publish_with_new_text_updates_the_draft_then_versions_it():
    client = _agent(existing_text="old text")
    with mock.patch("boto3.client", return_value=client):
        arn = BedrockPromptStore("us-west-2").publish("proj-initial-r1", "new {{query}}", ["query"])
    assert arn == "arn:prompt/P1:2"
    client.update_prompt.assert_called_once()
    client.create_prompt_version.assert_called_once_with(promptIdentifier="P1")


def test_a_first_publish_creates_the_prompt_and_one_version():
    client = _agent()
    with mock.patch("boto3.client", return_value=client):
        arn = BedrockPromptStore("us-west-2").publish("proj-initial-r1", "t", [])
    assert arn == "arn:prompt/P1:2"
    client.get_prompt.assert_not_called()


# --- variant modelId per target kind ---------------------------------------- #

ENDPOINT_ARN = "arn:aws:sagemaker:us-west-2:000000000000:endpoint/ep"
COMPONENT_ARN = "arn:aws:sagemaker:us-west-2:000000000000:inference-component/ic"


def test_a_bedrock_target_publishes_its_model_id_and_no_metadata():
    ctx = _ctx(model="us.amazon.nova-micro-v1:0")
    assert phases._publish_target(ctx) == ("us.amazon.nova-micro-v1:0", None)


@pytest.mark.parametrize("arn", [ENDPOINT_ARN, COMPONENT_ARN])
def test_a_sagemaker_target_publishes_its_arn_as_the_model_id(arn):
    from sagemaker.train.prompt_optimization.target import TargetRef

    ctx = _ctx(model="ep", target_ref=TargetRef(identifier=arn))
    assert phases._publish_target(ctx) == (arn, {"targetArn": arn})


def test_the_store_puts_the_endpoint_arn_on_the_variant():
    client = _agent()
    with mock.patch("boto3.client", return_value=client):
        BedrockPromptStore("us-west-2").publish(
            "proj-initial-r1",
            "t",
            [],
            model_id=ENDPOINT_ARN,
            metadata={"targetArn": ENDPOINT_ARN},
        )
    variant = client.create_prompt.call_args.kwargs["variants"][0]
    assert variant["modelId"] == ENDPOINT_ARN
    assert variant["metadata"] == [{"key": "targetArn", "value": ENDPOINT_ARN}]


def test_a_retry_does_not_reuse_a_version_published_without_the_model():
    client = _agent(existing_text="Answer: {{query}}")  # version 1 has no modelId
    with mock.patch("boto3.client", return_value=client):
        arn = BedrockPromptStore("us-west-2").publish(
            "proj-initial-r1", "Answer: {{query}}", ["query"], model_id=ENDPOINT_ARN
        )
    assert arn == "arn:prompt/P1:2"
    assert client.update_prompt.call_args.kwargs["variants"][0]["modelId"] == ENDPOINT_ARN
    client.create_prompt_version.assert_called_once_with(promptIdentifier="P1")


def test_a_retry_reuses_a_version_with_the_same_text_and_model():
    client = _agent(existing_text="Answer: {{query}}")
    client.get_prompt.return_value["variants"][0]["modelId"] = ENDPOINT_ARN
    with mock.patch("boto3.client", return_value=client):
        arn = BedrockPromptStore("us-west-2").publish(
            "proj-initial-r1", "Answer: {{query}}", ["query"], model_id=ENDPOINT_ARN
        )
    assert arn == "arn:prompt/P1:1"
    client.create_prompt_version.assert_not_called()
