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
"""A customer KMS key and VPC reach the request and every object the SDK writes (opt-in).

With ``kms_key_id`` the request carries ``OutputDataConfig.KmsKeyId`` and each upload is
SSE-KMS under that key; with ``vpc_config`` it carries the top-level ``VpcConfig``. With
neither, the request and every S3 call are as they were before the options existed.
"""

from __future__ import absolute_import

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest, _s3
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import client as J
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import register
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R

from .test_round import ROLE, _Fake, _Proj, _shim
from . import test_round_image_options as IO

KEY = "arn:aws:kms:us-west-2:123456789012:key/1234abcd-12ab-34cd-56ef-1234567890ab"
VPC = {"Subnets": ["subnet-0a1b"], "SecurityGroupIds": ["sg-0c2d", "sg-0e3f"]}
ENC = {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": KEY}


class _S3Stub:
    def __init__(self):
        self.calls = []

    def put_object(self, **kw):
        self.calls.append(("put_object", kw))

    def upload_file(self, *args, **kw):
        self.calls.append(("upload_file", args, kw))


@pytest.fixture
def s3(monkeypatch):
    stub = _S3Stub()
    monkeypatch.setattr(_s3, "s3_client", lambda region: stub)
    return stub


def _request(**extra):
    return LR.build_labeling_request(**{**IO._BASE, **IO._IMAGE_CORPUS, **extra})


# ---- the request ----------------------------------------------------------------------------------


def test_neither_option_leaves_the_request_and_its_digest_as_before():
    for args, digest in IO.PINNED.values():
        doc = LR.build_labeling_request(**{**IO._BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest
        assert "VpcConfig" not in doc and "KmsKeyId" not in doc["OutputDataConfig"]
        assert "vpc_config" not in LR.to_job_config_kwargs(doc)


def test_the_key_and_vpc_reach_the_request_and_the_job_config():
    doc = _request(kms_key_id=KEY, vpc_config=VPC)
    assert doc["OutputDataConfig"]["KmsKeyId"] == KEY and doc["VpcConfig"] == VPC
    kwargs = LR.to_job_config_kwargs(doc)
    assert kwargs["vpc_config"] == VPC and kwargs["output_data_config"]["KmsKeyId"] == KEY
    cfg = LR.to_dataset_job_config(doc)
    assert cfg.model_extra["vpc_config"] == VPC
    assert cfg.model_extra["output_data_config"]["KmsKeyId"] == KEY


_SCHEMA_PROPS = {
    "DatasetName": {"type": "string"},
    "GenerationConfig": {"type": "object"},
    "OutputDataConfig": {
        "type": "object",
        "properties": {"S3OutputPath": {"type": "string"}, "KmsKeyId": {"type": "string"}},
    },
}
_VPC_PROP = {
    "type": "object",
    "properties": {
        "Subnets": {"type": "array", "items": {"type": "string"}},
        "SecurityGroupIds": {"type": "array", "items": {"type": "string"}},
    },
}


@pytest.mark.parametrize("schema_has_vpc", [False, True])
def test_the_key_and_vpc_reach_the_serialized_create_job_document(schema_has_vpc):
    """VpcConfig and KmsKeyId survive validation and key normalization into the wire document."""
    import json
    from unittest.mock import MagicMock, patch

    props = dict(_SCHEMA_PROPS, **({"VpcConfig": _VPC_PROP} if schema_has_vpc else {}))
    schema = {"properties": props, "required": ["DatasetName"]}
    from sagemaker.ai_registry.data_preparer.constants import JobCategory

    cfg = LR.to_dataset_job_config(_request(kms_key_id=KEY, vpc_config=VPC))
    cfg.job_category = JobCategory.SYNTHETIC_DATA_GENERATION  # DataPreparer.generate sets this
    session = MagicMock()
    session.boto_region_name = "us-west-2"
    configs = "sagemaker.ai_registry.data_preparer.configs"
    with (
        patch(f"{configs}._SchemaResolver.get_schema", return_value=("2.0.0", schema)),
        patch(
            f"{configs}.DataPreparerDefaults.resolve_into_payload", side_effect=lambda p, *a, **k: p
        ),
        patch(f"{configs}.AIRHub.get_hub_name", return_value="hub"),
    ):
        cfg._resolve_and_validate(sagemaker_session=session, config_mgr=MagicMock())
    document = json.loads(cfg._serialized_document)
    assert document["VpcConfig"] == VPC
    assert document["OutputDataConfig"]["KmsKeyId"] == KEY
    assert "vpc_config" not in document


def test_the_key_and_vpc_reach_the_create_job_call():
    """From the request builder through DataPreparer.generate to the boto CreateJob call.

    DatasetJobConfig declares no vpc_config field: it carries the value as an extra, and the
    service reads VpcConfig at the top level of JobConfigDocument.
    """
    import json
    from unittest.mock import MagicMock, patch

    from sagemaker.ai_registry.data_preparer.configs import DatasetJobConfig
    from sagemaker.ai_registry.data_preparer.preparer import DataPreparer
    from sagemaker.core.helper.session_helper import Session

    cfg = LR.to_dataset_job_config(_request(kms_key_id=KEY, vpc_config=VPC))
    assert isinstance(cfg, DatasetJobConfig) and "vpc_config" not in DatasetJobConfig.model_fields
    schema = {"properties": dict(_SCHEMA_PROPS, VpcConfig=_VPC_PROP), "required": ["DatasetName"]}
    client = MagicMock()
    client.create_job.return_value = {"JobArn": "arn:aws:sagemaker:us-west-2:123456789012:job/j"}
    client.meta.service_model.operation_model.side_effect = RuntimeError("no service model")
    session = MagicMock(spec=Session)
    session.boto_region_name = "us-west-2"
    session.account_id.return_value = "123456789012"
    session.sagemaker_config = None
    session.sagemaker_client = client
    configs = "sagemaker.ai_registry.data_preparer.configs"
    with (
        patch(f"{configs}._SchemaResolver.get_schema", return_value=("2.0.0", schema)),
        patch(
            f"{configs}.DataPreparerDefaults.resolve_into_payload", side_effect=lambda p, *a, **k: p
        ),
        patch(f"{configs}.AIRHub.get_hub_name", return_value="hub"),
    ):
        DataPreparer(sagemaker_session=session, role=ROLE).generate(
            cfg, job_name="autolabel-vpc", wait=False
        )
    sent = client.create_job.call_args.kwargs
    document = json.loads(sent["JobConfigDocument"])
    assert document["VpcConfig"] == VPC
    assert document["OutputDataConfig"]["KmsKeyId"] == KEY
    assert "vpc_config" not in document and "VpcConfig" not in sent


@pytest.mark.parametrize("key", ["", "has space", "x" * 2049, 7])
def test_a_bad_key_is_refused_by_name(key):
    with pytest.raises(LR.LabelingRequestError, match="KmsKeyId"):
        _request(kms_key_id=key)


@pytest.mark.parametrize(
    "vpc",
    [
        {"Subnets": ["subnet-1"]},
        {"Subnets": [], "SecurityGroupIds": ["sg-1"]},
        {"Subnets": ["subnet-1"], "SecurityGroupIds": ["sg 1"]},
        {"Subnets": [f"subnet-{i}" for i in range(17)], "SecurityGroupIds": ["sg-1"]},
        {"Subnets": ["subnet-1"], "SecurityGroupIds": [f"sg-{i}" for i in range(6)]},
        {"Subnets": ["subnet-1"], "SecurityGroupIds": ["sg-1"], "Extra": 1},
        "subnet-1",
    ],
)
def test_a_bad_vpc_config_is_refused_by_name(vpc):
    with pytest.raises(LR.LabelingRequestError, match="VpcConfig"):
        _request(vpc_config=vpc)


# ---- the S3 calls ---------------------------------------------------------------------------------


def test_every_s3_write_carries_sse_kms_when_a_key_is_given(s3):
    _s3.put_object("s3://b/k", "x", "r", kms_key_id=KEY)
    _s3.upload_file("/tmp/f", "s3://b/k", "r", kms_key_id=KEY)
    J.upload_text("abc", "s3://b/k2", "r", field="F", kms_key_id=KEY)
    assert s3.calls[0] == ("put_object", {"Bucket": "b", "Key": "k", "Body": b"x", **ENC})
    assert s3.calls[1] == ("upload_file", ("/tmp/f", "b", "k"), {"ExtraArgs": ENC})
    assert s3.calls[2] == ("put_object", {"Bucket": "b", "Key": "k2", "Body": b"abc", **ENC})


def test_without_a_key_the_s3_calls_are_as_before(s3):
    _s3.put_object("s3://b/k", "x", "r")
    _s3.upload_file("/tmp/f", "s3://b/k", "r")
    J.upload_text("abc", "s3://b/k2", "r", field="F")
    assert s3.calls == [
        ("put_object", {"Bucket": "b", "Key": "k", "Body": b"x"}),
        ("upload_file", ("/tmp/f", "b", "k"), {}),
        ("put_object", {"Bucket": "b", "Key": "k2", "Body": b"abc"}),
    ]


def test_register_uploads_labels_and_reports_under_the_key(tmp_path, monkeypatch):
    files = []
    monkeypatch.setattr(_s3, "upload_file", lambda *a, **kw: files.append((a[1], kw)))
    monkeypatch.setattr(register, "_sm_client", lambda region: (_ for _ in ()).throw(OSError("no")))
    for name in ("l", "r.json", "r.html"):
        (tmp_path / name).write_text("{}")
    for key, want in ((KEY, {"kms_key_id": KEY}), (None, {})):
        files.clear()
        register.register_labeled_output(
            labels_path=str(tmp_path / "l"),
            name="n",
            s3_prefix="s3://b/p",
            region="us-west-2",
            report_path=str(tmp_path / "r.json"),
            report_html_path=str(tmp_path / "r.html"),
            kms_key_id=key,
            run_id="x",
        )
        assert len(files) == 3 and all(kw == want for _, kw in files)


# ---- the round --------------------------------------------------------------------------------------


class _KmsFake(_Fake):
    """Records the key each upload carries."""

    def upload_text(self, text, s3_uri, region, *, field, max_bytes=None, kms_key_id=None):
        self.keys = getattr(self, "keys", {})
        self.keys[field.split(" ")[0]] = kms_key_id
        return super().upload_text(text, s3_uri, region, field=field, max_bytes=max_bytes)

    def upload_file(self, path, s3_uri, region, kms_key_id=None):
        self.keys = getattr(self, "keys", {})
        self.keys["file"] = kms_key_id
        return super().upload_file(path, s3_uri, region)


def test_a_round_sends_the_key_and_vpc_and_writes_every_upload_under_the_key(tmp_path, monkeypatch):
    proj = _Proj(tmp_path)
    fake = _KmsFake().install(monkeypatch)
    plan = R.prepare_round(
        **proj.dev_kw(demos=proj.dev, demos_per_class=1, kms_key_id=KEY, vpc_config=VPC)
    )
    assert (
        plan.document["OutputDataConfig"]["KmsKeyId"] == KEY and plan.document["VpcConfig"] == VPC
    )
    assert plan.invocation["kms_key_id"] == KEY and plan.invocation["vpc_config"] == VPC
    R.submit_round(plan, **_shim(plan))
    assert fake.submits[0]["document"]["VpcConfig"] == VPC
    assert set(fake.keys) == {
        "DatasetSpecification.SpecS3Uri",
        "Demos",
        "EvaluationData",
        "InputDataS3Uri",
    }
    assert set(fake.keys.values()) == {KEY}


def test_a_round_uploads_a_local_corpus_file_under_the_key(tmp_path, monkeypatch):
    proj = _Proj(tmp_path)
    fake = _KmsFake().install(monkeypatch)
    plan = R.prepare_round(**proj.corpus_kw(kms_key_id=KEY))
    R.submit_round(plan, **_shim(plan))
    assert fake.keys["file"] == KEY and set(fake.keys.values()) == {KEY}


def test_a_round_without_either_option_is_unchanged(tmp_path, monkeypatch):
    proj = _Proj(tmp_path)
    fake = _Fake().install(monkeypatch)  # its upload stubs take no key argument
    plan = R.prepare_round(**proj.dev_kw())
    R.submit_round(plan, **_shim(plan))
    assert "VpcConfig" not in plan.document and "KmsKeyId" not in plan.document["OutputDataConfig"]
    assert "kms_key_id" not in plan.invocation and "vpc_config" not in plan.invocation
    assert fake.uploads and ROLE
