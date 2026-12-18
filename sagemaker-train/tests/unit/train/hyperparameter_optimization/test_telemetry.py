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
"""The telemetry events optimize() sends on success and on failure."""

from unittest.mock import MagicMock, patch

import pytest

from sagemaker.core.telemetry.telemetry_logging import FEATURE_TO_CODE
from sagemaker.train.hyperparameter_optimization import optimizer as optimizer_module

from .helpers import aws_checks, optimizer

JOB_ARN = "arn:aws:sagemaker:us-west-2:123456789012:processing-job/hpo-sweep-custsupport-sft-abc"


@pytest.fixture
def online(monkeypatch, tmp_path):
    # The optimizer sets region and endpoint variables; monkeypatch restores them.
    for key in (
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_ENDPOINT_URL_SAGEMAKER",
        "AWS_STS_REGIONAL_ENDPOINTS",
    ):
        monkeypatch.delenv(key, raising=False)
    wheel = tmp_path / "sagemaker_train-1.0.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    processor = MagicMock()
    processor.latest_job.processing_job_name = "hpo-sweep-custsupport-sft-abc"
    processor.latest_job.processing_job_arn = JOB_ARN
    hpo = optimizer()
    with (
        aws_checks(),
        patch(
            "sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config",
            return_value=False,
        ),
        patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send,
        patch.object(
            optimizer_module, "resolve_remote_sweep_id", return_value="custsupport-sft-abc"
        ),
        patch("sagemaker.core.s3.S3Uploader.upload", side_effect=lambda d, p, **_: p),
        patch("sagemaker.core.image_uris.retrieve", return_value="image-uri"),
        patch("sagemaker.core.processing.Processor", return_value=processor),
    ):
        yield hpo, [str(wheel)], send


def test_optimize_success_event_carries_the_job_arn(online):
    hpo, wheels, send = online
    with patch.object(optimizer_module, "refuse_if_sweep_running"):
        run = hpo.optimize(sdk_wheels=wheels)
    assert run.job_arn == JOB_ARN
    status, features, _, reason, _, extra = send.call_args.args
    assert status == 1
    assert features[0] == FEATURE_TO_CODE["HYPERPARAMETER_OPTIMIZATION"] == 26
    assert reason is None
    assert extra.startswith("HyperparameterOptimizer.optimize&")
    assert "&x-resourceArn=" + JOB_ARN in extra


def test_optimize_failure_sends_the_class_name_not_the_message(online):
    hpo, wheels, send = online
    message = "a sweep job already writes s3://my-sagemaker-bucket/custsupport/tuning/hpo/"
    with patch.object(
        optimizer_module,
        "refuse_if_sweep_running",
        side_effect=optimizer_module.SweepAlreadyRunning(message),
    ):
        with pytest.raises(optimizer_module.SweepAlreadyRunning, match="already writes"):
            hpo.optimize(sdk_wheels=wheels)
    status, features, _, reason, failure_type, extra = send.call_args.args
    assert status == 0
    assert features[0] == 26
    assert reason == failure_type == "SweepAlreadyRunning"
    assert "my-sagemaker-bucket" not in reason + extra
