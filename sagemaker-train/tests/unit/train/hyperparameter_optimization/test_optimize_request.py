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
"""The request optimize() sends, and report() on a job it did not start."""

import hashlib
import json
import os
from unittest.mock import MagicMock, patch

import pytest

from sagemaker.train.hyperparameter_optimization import ConfigInvalid, HyperparameterOptimizationRun
from sagemaker.train.hyperparameter_optimization import optimizer as optimizer_module

from .helpers import MLFLOW_ARN, ROLE, aws_checks, fake_session, optimizer

# The five wheels of a preview build, with the long dev version names.
WHEEL_NAMES = [
    "sagemaker-3.27.1.dev4-py3-none-any.whl",
    "sagemaker_core-2.27.1.dev4-py3-none-any.whl",
    "sagemaker_train-1.27.1.dev4-py3-none-any.whl",
    "sagemaker_serve-1.27.1.dev4-py3-none-any.whl",
    "sagemaker_mlops-1.27.1.dev4-py3-none-any.whl",
]


@pytest.fixture(autouse=True)
def _keep_env_and_no_telemetry(monkeypatch):
    # The optimizer sets region and endpoint variables; monkeypatch restores them.
    for key in (
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_ENDPOINT_URL_SAGEMAKER",
        "AWS_STS_REGIONAL_ENDPOINTS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        "sagemaker.core.telemetry.telemetry_logging._send_telemetry_request",
        lambda *args, **kwargs: None,
    )


def _launch(tmp_path, wheel_names, hpo=None, mlflow_arn=MLFLOW_ARN):
    wheels = []
    for name in wheel_names:
        path = tmp_path / name
        path.write_bytes(name.encode("utf-8"))
        wheels.append(str(path))

    staged = {}

    def upload(local_dir, s3_prefix, sagemaker_session=None):
        # The staged dir is removed after upload, so read what the job would get here.
        with open(os.path.join(local_dir, "install_sha256.json"), "rb") as handle:
            staged["install_manifest"] = handle.read()
        with open(os.path.join(local_dir, "sweep_config.json"), "rb") as handle:
            staged["config"] = handle.read()
        staged["files"] = sorted(os.listdir(local_dir))
        return s3_prefix

    processor = MagicMock()
    processor.latest_job.processing_job_name = "hpo-sweep-custsupport-sft-abc"
    processor.latest_job.processing_job_arn = (
        "arn:aws:sagemaker:us-west-2:123456789012:processing-job/hpo-sweep-custsupport-sft-abc"
    )

    hpo = hpo or optimizer()
    with (
        aws_checks(mlflow_arn) as (resolve, build),
        patch.object(optimizer_module, "refuse_if_sweep_running"),
        patch.object(
            optimizer_module, "resolve_remote_sweep_id", return_value="custsupport-sft-abc"
        ),
        patch("sagemaker.core.s3.S3Uploader.upload", side_effect=upload),
        patch("sagemaker.core.image_uris.retrieve", return_value="image-uri"),
        patch("sagemaker.core.processing.Processor", return_value=processor) as processor_cls,
    ):
        run = hpo.optimize(sdk_wheels=wheels)
    staged.update(resolve=resolve, build=build)
    return run, processor_cls.call_args.kwargs, staged


def test_every_env_value_fits_the_processing_job_limit(tmp_path):
    _, kwargs, _ = _launch(tmp_path, WHEEL_NAMES)
    too_long = {key: len(value) for key, value in kwargs["env"].items() if len(value) > 256}
    assert too_long == {}


def test_install_hashes_are_staged_and_the_env_holds_their_digest(tmp_path):
    _, kwargs, staged = _launch(tmp_path, WHEEL_NAMES)
    manifest = staged["install_manifest"]
    assert kwargs["env"]["HPO_INSTALL_SHA256"] == hashlib.sha256(manifest).hexdigest()
    listed = json.loads(manifest)
    assert sorted(listed) == sorted(f"wheels/{name}" for name in WHEEL_NAMES)
    assert (
        listed["wheels/" + WHEEL_NAMES[0]]
        == hashlib.sha256(WHEEL_NAMES[0].encode("utf-8")).hexdigest()
    )


def test_the_run_carries_the_job_arn(tmp_path):
    run, _, _ = _launch(tmp_path, WHEEL_NAMES[:2])
    assert run.job_arn.endswith(":processing-job/hpo-sweep-custsupport-sft-abc")


def test_the_staged_config_is_the_job_config_and_its_hash_is_in_the_env(tmp_path):
    run, kwargs, staged = _launch(tmp_path, WHEEL_NAMES[:2])
    config = json.loads(staged["config"])
    assert hashlib.sha256(staged["config"]).hexdigest() == kwargs["env"]["HPO_CONFIG_SHA256"]
    assert run.config_sha256 == kwargs["env"]["HPO_CONFIG_SHA256"]
    assert "schema_version" not in config and "job" not in config
    # Values only AWS knows come from the session.
    assert config["aws"] == {
        "region": "us-west-2",
        "endpoint_url": "",
        "account_id": "123456789012",
        "role_arn": ROLE,
    }
    # One MLflow app and one experiment for every trial.
    assert config["project"]["mlflow_app_arn"] == MLFLOW_ARN
    assert config["project"]["mlflow_experiment_name"] == "custsupport"
    assert config["finetune"]["base_model"] == "huggingface-llm-qwen2-5-7b-instruct"
    assert config["objective"]["source"] == "eval_score"
    assert config["objective"]["eval"]["objective_metric"] == "accuracy"


def test_the_sweep_job_settings_are_fixed(tmp_path):
    _, kwargs, _ = _launch(tmp_path, WHEEL_NAMES[:2])
    assert kwargs["instance_type"] == "ml.m5.large"
    assert kwargs["max_runtime_in_seconds"] == 432_000
    assert kwargs["role"] == ROLE


def test_optimize_creates_the_mlflow_app_and_builds_the_trainer_once(tmp_path):
    _, _, staged = _launch(tmp_path, WHEEL_NAMES[:2])
    assert staged["resolve"].call_args.kwargs == {"dry_run": False}
    assert staged["build"].call_count == 1


def test_a_given_mlflow_app_is_used_without_a_lookup(tmp_path):
    hpo = optimizer(mlflow_resource_arn=MLFLOW_ARN.replace("app-abc", "mine"))
    _, _, staged = _launch(tmp_path, WHEEL_NAMES[:2], hpo=hpo)
    staged["resolve"].assert_not_called()
    assert json.loads(staged["config"])["project"]["mlflow_app_arn"].endswith("/mine")


def test_validate_does_not_create_an_mlflow_app():
    hpo = optimizer()
    with aws_checks(mlflow_arn=None) as (resolve, build):
        hpo.validate()
    assert resolve.call_args.kwargs == {"dry_run": True}
    assert build.call_count == 1


def test_validate_sets_the_session_region_before_building_the_trainer():
    # Some SDK modules the trainer imports build a boto3 client at import time, so
    # the session's region must be in the environment by then.
    seen = {}

    def build(*args, **kwargs):
        seen["region"] = os.environ.get("AWS_DEFAULT_REGION")
        seen["endpoint"] = os.environ.get("AWS_ENDPOINT_URL_SAGEMAKER")

    hpo = optimizer(session=fake_session(endpoint_url="https://sagemaker.custom.example.com/"))
    with aws_checks(trainer_error=build):
        hpo.validate()
    assert seen == {"region": "us-west-2", "endpoint": "https://sagemaker.custom.example.com"}


def test_a_trainer_refusal_stops_optimize_before_any_upload(tmp_path):
    hpo = optimizer()
    with (
        aws_checks(trainer_error=ValueError("model not found in the hub")),
        patch.object(optimizer_module, "pypi_sdk_requirements", return_value=[]),
        patch("sagemaker.core.s3.S3Uploader.upload") as upload,
    ):
        with pytest.raises(ConfigInvalid, match="model not found in the hub") as caught:
            hpo.optimize(sdk_wheels=[])
    upload.assert_not_called()
    assert caught.value.problems[0].rule == "trainer"


def test_a_custom_session_endpoint_goes_to_the_job():
    hpo = optimizer(session=fake_session(endpoint_url="https://sagemaker.custom.example.com"))
    with aws_checks():
        data, _, _ = hpo._prepare(create_mlflow_app=False)
    assert data["aws"]["endpoint_url"] == "https://sagemaker.custom.example.com"


CUSTOM = "https://sagemaker.custom.example.com"


@pytest.mark.parametrize("url", [CUSTOM, CUSTOM + "/"])
def test_an_endpoint_with_or_without_a_trailing_slash_is_accepted(monkeypatch, url):
    # From the session client.
    hpo = optimizer(session=fake_session(endpoint_url=url))
    with aws_checks():
        data, _, _ = hpo._prepare(create_mlflow_app=False)
    assert data["aws"]["endpoint_url"] == CUSTOM
    # From the environment, which wins over the session.
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", url)
    hpo = optimizer()
    with aws_checks():
        data, _, _ = hpo._prepare(create_mlflow_app=False)
    assert data["aws"]["endpoint_url"] == CUSTOM


def test_report_on_a_job_without_a_manifest_prefix():
    job = MagicMock()
    job.processing_job_name = "some-other-job"
    job.processing_job_status = "InProgress"
    job.environment = {}
    run = HyperparameterOptimizationRun(job_name="some-other-job", region="us-west-2")
    run._sagemaker_session = fake_session()
    with (
        patch.object(HyperparameterOptimizationRun, "_job", return_value=job),
        patch("sagemaker.train.hyperparameter_optimization.run.read_object") as read_object,
    ):
        report = run.report()
        results = run.results()
    read_object.assert_not_called()
    assert "No trials recorded yet" in report
    assert results == []
