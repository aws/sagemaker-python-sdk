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
"""Tests for BaseTrainer.from_prompt (Processing-job dispatch, S3/DataSet only)."""

import pytest

from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate


class _FakeTrainer(BaseTrainer):
    _customization_technique = "SFT"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def train(self, *args, **kwargs):
        return None


class _FakeCPT(_FakeTrainer):
    _customization_technique = "CPT"


class _FakeDataSet:
    def __init__(self, source):
        self.source = source


_NOVA_PROMPT = PromptTemplate(
    "Classify: {{review}}", system="You are a classifier.", target_model="amazon.nova-lite-v1"
)


# --- input resolution (S3 / DataSet only; local + list rejected) -------------------


def test_resolve_s3_uri_passthrough():
    assert BaseTrainer._resolve_input_s3_uri("s3://b/k.jsonl") == "s3://b/k.jsonl"


def test_resolve_dataset_source():
    ds = _FakeDataSet("s3://b/dataset/train.jsonl")
    assert BaseTrainer._resolve_input_s3_uri(ds) == "s3://b/dataset/train.jsonl"


def test_local_path_rejected():
    with pytest.raises(ValueError, match="requires an s3:// dataset URI or a DataSet"):
        BaseTrainer._resolve_input_s3_uri("/tmp/train.jsonl")


def test_list_rejected():
    with pytest.raises(ValueError, match="requires an s3:// dataset URI or a DataSet"):
        BaseTrainer._resolve_input_s3_uri([{"query": "x", "response": "y"}])


def test_dataset_without_source_rejected():
    with pytest.raises(ValueError, match="no usable 'source'"):
        BaseTrainer._resolve_input_s3_uri(_FakeDataSet(None))


# --- guards -------------------------------------------------------------------------


def test_cpt_is_unsupported():
    with pytest.raises(ValueError, match="CPT"):
        _FakeCPT.from_prompt(_NOVA_PROMPT, "s3://b/train.jsonl")


def test_requires_resolvable_model():
    no_target = PromptTemplate("Classify: {{review}}")
    with pytest.raises(ValueError, match="model is required"):
        _FakeTrainer.from_prompt(no_target, "s3://b/train.jsonl")


def test_output_path_must_be_s3():
    with pytest.raises(ValueError, match="output_path must be an s3:// URI"):
        _FakeTrainer.from_prompt(_NOVA_PROMPT, "s3://b/train.jsonl", output_path="/tmp/out.jsonl")


def test_from_prompt_defaults_model_and_forwards_kwargs(monkeypatch):
    captured = {}

    def _fake_run(cls, **kw):
        captured.update(kw)
        return "s3://default-bucket/from_prompt/abc123/output/from_prompt.jsonl"

    monkeypatch.setattr(BaseTrainer, "_run_transform_job", classmethod(_fake_run))
    trainer = _FakeTrainer.from_prompt(
        _NOVA_PROMPT,
        "s3://b/train.jsonl",
        sagemaker_session=_FakeSession(),
        model_package_group="g",
        extra="x",
    )
    # Concrete trainer built, model defaulted from prompt.target_model, wired to output.
    assert isinstance(trainer, _FakeTrainer)
    assert trainer.kwargs["model"] == "amazon.nova-lite-v1"
    assert trainer.kwargs["training_dataset"].endswith(".jsonl")
    # Extra kwargs forwarded to the trainer constructor.
    assert trainer.kwargs["model_package_group"] == "g"
    assert trainer.kwargs["extra"] == "x"
    # Input resolved and format derived (nova SFT -> nova) before dispatch.
    assert captured["input_uri"] == "s3://b/train.jsonl"
    assert captured["prompt_cfg"]["output_format"] == "nova"


# --- format determined by trainer from model + technique (not a caller input) ------


class _FakeRLVR(_FakeTrainer):
    _customization_technique = "RLVR"


def test_format_nova_model_sft_uses_nova():
    from sagemaker.train.prompt_optimization.prompt_finetune import NOVA

    assert _FakeTrainer._resolve_output_format("amazon.nova-lite-v1") == NOVA


def test_format_non_nova_model_uses_oss():
    from sagemaker.train.prompt_optimization.prompt_finetune import OSS

    assert _FakeTrainer._resolve_output_format("deepseek-llm-r1-distill-qwen-1-5b") == OSS


def test_format_nova_rlvr_uses_oss_not_converse():
    from sagemaker.train.prompt_optimization.prompt_finetune import OSS

    # Nova on RLVR must NOT use converse (matches the trainer's data-channel rule).
    assert _FakeRLVR._resolve_output_format("amazon.nova-lite-v1") == OSS


# --- dispatch orchestration (injected fake clients, no AWS) ------------------------


class _FakeSm:
    def __init__(self):
        self.created = None

    def create_processing_job(self, **kw):
        self.created = kw
        return {"ProcessingJobArn": "arn:aws:sagemaker:us-west-2:0:processing-job/x"}

    def describe_processing_job(self, ProcessingJobName):
        return {"ProcessingJobStatus": "Completed"}


class _FakeS3:
    def __init__(self):
        self.puts = []
        self.run_sh = ""

    def put_object(self, Bucket, Key, Body):
        self.puts.append((Bucket, Key))
        if Key.endswith("run.sh"):
            self.run_sh = Body.decode() if isinstance(Body, bytes) else Body


def test_run_transform_job_submits_and_returns_output_uri():
    sm, s3 = _FakeSm(), _FakeS3()
    out = BaseTrainer._run_transform_job(
        input_uri="s3://in/train.jsonl",
        prompt_cfg={"template": "Classify: {{review}}", "system": "S", "output_format": "nova"},
        output_path=None,
        role="arn:aws:iam::0:role/R",
        instance_type="ml.m5.xlarge",
        instance_count=1,
        volume_size_in_gb=30,
        image_uri="img:latest",
        wait=True,
        session=_FakeSession(),
        sm_client=sm,
        s3_client=s3,
    )
    # A Processing job was submitted; the entrypoint is short (runs the staged run.sh).
    assert sm.created is not None
    assert sm.created["AppSpecification"]["ContainerEntrypoint"] == [
        "bash",
        "/opt/ml/processing/code/run.sh",
    ]
    # The input/output and job module are threaded into the staged run.sh.
    assert "--input s3://in/train.jsonl" in s3.run_sh
    assert "prompt_finetune_job" in s3.run_sh
    assert sm.created["ProcessingResources"]["ClusterConfig"]["InstanceType"] == "ml.m5.xlarge"
    # Default output URI normalised to a concrete object under the run prefix.
    assert out.startswith("s3://default-bucket/from_prompt/")
    assert out.endswith(".jsonl")
    # code + config were staged.
    assert any(key.endswith("prompt_config.json") for _, key in s3.puts)
    assert any(key.endswith("source.tar.gz") for _, key in s3.puts)
    assert any(key.endswith("run.sh") for _, key in s3.puts)


def test_run_transform_job_raises_on_failed_job():
    class _FailSm(_FakeSm):
        def describe_processing_job(self, ProcessingJobName):
            return {"ProcessingJobStatus": "Failed"}

    with pytest.raises(RuntimeError, match="ended with status Failed"):
        BaseTrainer._run_transform_job(
            input_uri="s3://in/train.jsonl",
            prompt_cfg={"template": "t", "system": None, "output_format": "oss"},
            output_path=None,
            role="arn:aws:iam::0:role/R",
            instance_type="ml.m5.xlarge",
            instance_count=1,
            volume_size_in_gb=30,
            image_uri="img",
            wait=True,
            session=_FakeSession(),
            sm_client=_FailSm(),
            s3_client=_FakeS3(),
        )


def test_default_transform_image_resolves_per_region():
    img = BaseTrainer._default_transform_image("us-west-2")
    assert img == "246618743249.dkr.ecr.us-west-2.amazonaws.com/sagemaker-scikit-learn:1.2-1"
    assert BaseTrainer._default_transform_image("us-east-1").startswith("683313688378.dkr.ecr")


def test_default_transform_image_unknown_region_errors():
    with pytest.raises(ValueError, match="no built-in transform image for region"):
        BaseTrainer._default_transform_image("mars-west-1")


class _FakeSession:
    boto_region_name = "us-west-2"

    def default_bucket(self):
        return "default-bucket"

    @property
    def boto_session(self):
        raise AssertionError("boto_session should not be used when clients are injected")
