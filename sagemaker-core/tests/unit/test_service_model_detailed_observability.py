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
"""Pin the DetailedObservabilityConfig contract in the bundled SageMaker service model.

The bundled ``sample/sagemaker/2017-07-24/service-2.json`` is the codegen input for
``shapes.py``, ``resources.py`` and ``shape_dag.py``. These tests fail if the shapes
drift from the service model, or if a generated file is not regenerated with them.
"""

from __future__ import absolute_import

import datetime
import json
import os
from unittest.mock import MagicMock, patch

import pytest

from sagemaker.core.resources import TrainingJob
from sagemaker.core.shapes import DetailedObservabilityConfig, HostMetrics
from sagemaker.core.utils.code_injection.shape_dag import SHAPE_DAG
from sagemaker.core.utils.utils import Unassigned

SERVICE_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "sample",
    "sagemaker",
    "2017-07-24",
    "service-2.json",
)

METRIC_GROUPS = {
    "DcgmMetrics": ("DcgmMetricLevel", ["DISABLED", "BASIC", "ADVANCED"]),
    "HostMetrics": ("HostMetricLevel", ["DISABLED", "BASIC", "ADVANCED"]),
    "NcclMetrics": ("NcclMetricLevel", ["DISABLED", "ENABLED"]),
    "NetworkMetrics": ("NetworkMetricLevel", ["DISABLED", "ENABLED"]),
}
TRAINING_JOB_OPERATIONS = ["CreateTrainingJobRequest", "DescribeTrainingJobResponse"]
TRAINING_JOB_ARN = "arn:aws:sagemaker:us-west-2:000000000000:training-job/job"


@pytest.fixture(scope="module")
def shapes():
    with open(SERVICE_JSON) as f:
        return json.load(f)["shapes"]


class TestDetailedObservabilityConfigModel:
    """Tests for the DetailedObservabilityConfig shapes in the bundled service model."""

    def test_detailed_observability_config_shape(self, shapes):
        shape = shapes["DetailedObservabilityConfig"]
        assert shape["type"] == "structure"
        assert "required" not in shape
        assert {name: member["shape"] for name, member in shape["members"].items()} == {
            name: name for name in METRIC_GROUPS
        }

    @pytest.mark.parametrize("group", sorted(METRIC_GROUPS))
    def test_metric_group_shapes(self, shapes, group):
        level_shape, levels = METRIC_GROUPS[group]
        shape = shapes[group]
        assert shape["required"] == ["MetricLevel"]
        assert shape["members"]["MetricLevel"]["shape"] == level_shape
        assert shapes[level_shape] == {"type": "string", "enum": levels}

    @pytest.mark.parametrize("operation", TRAINING_JOB_OPERATIONS)
    def test_training_job_operations_carry_config(self, shapes, operation):
        member = shapes[operation]["members"]["DetailedObservabilityConfig"]
        assert member["shape"] == "DetailedObservabilityConfig"

    @pytest.mark.parametrize("operation", TRAINING_JOB_OPERATIONS)
    def test_shape_dag_carries_config(self, operation):
        assert {
            "name": "DetailedObservabilityConfig",
            "shape": "DetailedObservabilityConfig",
            "type": "structure",
        } in SHAPE_DAG[operation]["members"]


class TestTrainingJobDetailedObservabilityConfig:
    """Tests for DetailedObservabilityConfig on the TrainingJob resource."""

    @patch("sagemaker.core.resources.Base.get_sagemaker_client")
    def test_create_sends_and_describe_returns_config(self, mock_get_client):
        """Test that create sends the config and the described job carries it."""
        mock_client = MagicMock()
        mock_client.create_training_job.return_value = {"TrainingJobArn": TRAINING_JOB_ARN}
        mock_client.describe_training_job.return_value = {
            "TrainingJobName": "job",
            "TrainingJobArn": TRAINING_JOB_ARN,
            "TrainingJobStatus": "InProgress",
            "SecondaryStatus": "Starting",
            "AlgorithmSpecification": {"TrainingImage": "image", "TrainingInputMode": "File"},
            "ResourceConfig": {
                "InstanceType": "ml.m5.large",
                "InstanceCount": 1,
                "VolumeSizeInGB": 30,
            },
            "StoppingCondition": {"MaxRuntimeInSeconds": 600},
            "CreationTime": datetime.datetime(2026, 1, 1),
            "ModelArtifacts": {"S3ModelArtifacts": "s3://bucket/model"},
            "DetailedObservabilityConfig": {"HostMetrics": {"MetricLevel": "BASIC"}},
        }
        mock_get_client.return_value = mock_client

        training_job = TrainingJob.create(
            training_job_name="job",
            role_arn="arn:aws:iam::000000000000:role/role",
            algorithm_specification={"training_image": "image", "training_input_mode": "File"},
            output_data_config={"s3_output_path": "s3://bucket/output"},
            resource_config={
                "instance_type": "ml.m5.large",
                "instance_count": 1,
                "volume_size_in_gb": 30,
            },
            stopping_condition={"max_runtime_in_seconds": 600},
            detailed_observability_config=DetailedObservabilityConfig(
                host_metrics=HostMetrics(metric_level="BASIC")
            ),
        )

        call_kwargs = mock_client.create_training_job.call_args[1]
        assert call_kwargs["DetailedObservabilityConfig"] == {
            "HostMetrics": {"MetricLevel": "BASIC"}
        }
        config = training_job.detailed_observability_config
        assert config.host_metrics.metric_level == "BASIC"
        assert isinstance(config.dcgm_metrics, Unassigned)
