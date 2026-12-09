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
"""Unit tests for the bedrock service-model shapes loaded by Properties."""

from __future__ import absolute_import

from unittest.mock import patch

from sagemaker.core.workflow.properties import Properties


def test_bedrock_apo_response_resolves_paths():
    props = Properties(
        step_name="opt",
        shape_name="GetAdvancedPromptOptimizationJobResponse",
        service_name="bedrock",
    )
    assert props.jobArn.expr == {"Get": "Steps.opt.jobArn"}
    assert props.outputConfig.s3Uri.expr == {"Get": "Steps.opt.outputConfig.s3Uri"}


def test_sagemaker_shapes_still_load():
    props = Properties(step_name="t", shape_name="DescribeTrainingJobResponse")
    assert props.TrainingJobArn.expr == {"Get": "Steps.t.TrainingJobArn"}


def _without_bedrock():
    """A copy of the shapes map with the bedrock entry removed (cache cold)."""
    return {k: v for k, v in Properties._shapes_map.items() if k != "bedrock"}


def test_bedrock_model_not_loaded_for_other_services():
    import botocore.loaders

    real = botocore.loaders.Loader.load_service_model
    requested = []

    def spy(self, name, *args, **kwargs):
        requested.append(name)
        return real(self, name, *args, **kwargs)

    with patch.dict(Properties._shapes_map, _without_bedrock(), clear=True):
        with patch.object(botocore.loaders.Loader, "load_service_model", spy):
            Properties(step_name="t", shape_name="DescribeTrainingJobResponse")
            assert "bedrock" not in requested
            assert "bedrock" not in Properties._shapes_map
            Properties(step_name="b", shape_name="X", service_name="bedrock")
    assert requested == ["bedrock"]


def test_unknown_bedrock_service_falls_back_to_empty_shapes():
    import botocore.loaders
    from botocore.exceptions import UnknownServiceError

    real = botocore.loaders.Loader.load_service_model

    def fake(self, name, *args, **kwargs):
        if name == "bedrock":
            raise UnknownServiceError(service_name="bedrock", known_service_names=[])
        return real(self, name, *args, **kwargs)

    with patch.dict(Properties._shapes_map, _without_bedrock(), clear=True):
        with patch.object(botocore.loaders.Loader, "load_service_model", fake):
            props = Properties(step_name="b", shape_name="X", service_name="bedrock")
            assert Properties._shapes_map["bedrock"] == {}
            assert "jobArn" not in props.__dict__
            sm = Properties(step_name="t", shape_name="DescribeTrainingJobResponse")
            assert sm.TrainingJobArn.expr == {"Get": "Steps.t.TrainingJobArn"}
