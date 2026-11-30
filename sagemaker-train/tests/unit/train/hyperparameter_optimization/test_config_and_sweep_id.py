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
"""validate() for Meta models, the sweep id pointer, and the sweep job's base name."""

import copy
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from sagemaker.train.hyperparameter_optimization import _config, _manifest
from sagemaker.train.hyperparameter_optimization.optimizer import (
    MAX_SWEEP_JOB_BASE_NAME,
    resolve_remote_sweep_id,
    sweep_job_base_name,
)

# A job config as optimize() writes it.
JOB_CONFIG = {
    "aws": {
        "region": "us-west-2",
        "endpoint_url": "",
        "account_id": "123456789012",
        "role_arn": "arn:aws:iam::123456789012:role/SageMakerExecutionRole",
    },
    "project": {"name": "custsupport", "sweep_label": "custsupport-sft"},
    "finetune": {
        "technique": "sft",
        "base_model": "huggingface-llm-qwen2-5-7b-instruct",
        "training_dataset": "s3://my-sagemaker-bucket/datasets/train.jsonl",
        "s3_output_path": "s3://my-sagemaker-bucket/hpo-finetune/",
    },
    "objective": {"source": "ft_loss"},
    "budget": {"n_trials": 2, "max_concurrent_trials": 1, "max_retries_per_trial": 0},
}

BUCKET = "sagemaker-us-west-2-123456789012"
KEY_PREFIX = "custsupport/tuning/hpo/"


def _meta_config(accept_eula):
    data = copy.deepcopy(JOB_CONFIG)
    data["finetune"]["base_model"] = "meta-textgeneration-llama-3-2-1b-instruct"
    data["objective"] = {"source": "ft_loss"}
    if accept_eula is None:
        data["finetune"].pop("accept_eula", None)
    else:
        data["finetune"]["accept_eula"] = accept_eula
    return data


def test_meta_model_without_accept_eula_is_refused():
    rules = [problem.rule for problem in _config.validate(_meta_config(None))]
    assert rules == ["meta_needs_accept_eula"]


def test_meta_model_with_accept_eula_passes():
    assert _config.validate(_meta_config(True)) == []


def _client_error(code):
    return ClientError({"Error": {"Code": code, "Message": code}}, "HeadObject")


def _s3(stored=None, error=None):
    """A stub S3 client: the pointer holds ``stored``, or the read raises ``error``."""
    s3 = MagicMock()

    def download_file(bucket, key, path):
        if error is not None:
            raise error
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(stored)

    s3.download_file.side_effect = download_file
    session = MagicMock()
    session.client.return_value = s3
    return session, s3


def test_missing_pointer_mints_an_id_and_uploads_it():
    session, s3 = _s3(error=_client_error("404"))
    sweep_id = resolve_remote_sweep_id(session, BUCKET, KEY_PREFIX, "custsupport-sft")
    assert sweep_id.startswith("custsupport-sft-")
    s3.upload_file.assert_called_once()
    _, bucket, key = s3.upload_file.call_args.args
    assert (bucket, key) == (BUCKET, KEY_PREFIX + "sweep_id")


def test_stored_pointer_is_returned_and_nothing_is_uploaded():
    session, s3 = _s3(stored="custsupport-sft-1a2b3c4d\n")
    sweep_id = resolve_remote_sweep_id(session, BUCKET, KEY_PREFIX, "custsupport-sft")
    assert sweep_id == "custsupport-sft-1a2b3c4d"
    s3.upload_file.assert_not_called()


def test_empty_pointer_raises_and_uploads_nothing():
    session, s3 = _s3(stored="  \n")
    with pytest.raises(RuntimeError, match="is empty"):
        resolve_remote_sweep_id(session, BUCKET, KEY_PREFIX, "custsupport-sft")
    s3.upload_file.assert_not_called()


def test_other_read_error_raises_and_uploads_nothing():
    session, s3 = _s3(error=_client_error("403"))
    with pytest.raises(RuntimeError, match="cannot read the sweep id"):
        resolve_remote_sweep_id(session, BUCKET, KEY_PREFIX, "custsupport-sft")
    s3.upload_file.assert_not_called()


def test_longest_minted_id_keeps_its_suffix_in_the_job_base_name():
    sweep_id = _manifest._mint_sweep_id("x" * 100)
    label, _, suffix = sweep_id.rpartition("-")
    assert (len(label), len(suffix)) == (29, 8)
    name = sweep_job_base_name(sweep_id)
    assert len(name) <= MAX_SWEEP_JOB_BASE_NAME == 39
    assert name.startswith("hpo-sweep-")
    assert name.endswith("-" + suffix)
