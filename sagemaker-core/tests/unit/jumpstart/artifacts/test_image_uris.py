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
"""Unit tests for JumpStart image URI retrieval."""

from __future__ import absolute_import

from unittest.mock import Mock, patch

import pytest

from sagemaker.core.jumpstart.artifacts.image_uris import _retrieve_image_uri
from sagemaker.core.jumpstart.enums import JumpStartScriptScope


@patch("sagemaker.core.jumpstart.artifacts.image_uris.verify_model_region_and_return_specs")
def test_hub_model_without_an_image_raises(mock_specs):
    specs = Mock(hosting_instance_type_variants=None, supported_inference_instance_types=[])
    specs.hosting_ecr_uri = None
    mock_specs.return_value = specs
    kwargs = dict(
        model_id="my-model",
        model_version="1.0.0",
        image_scope=JumpStartScriptScope.INFERENCE,
        hub_arn="arn:aws:sagemaker:us-east-1:123456789012:hub/my-hub",
        region="us-east-1",
        instance_type="ml.g7.12xlarge",
    )

    with pytest.raises(ValueError, match="No inference ECR configuration found"):
        _retrieve_image_uri(**kwargs)

    specs.hosting_ecr_uri = "hub-image:1"
    assert _retrieve_image_uri(**kwargs) == "hub-image:1"


@patch("sagemaker.core.jumpstart.artifacts.image_uris.verify_model_region_and_return_specs")
def test_training_error_names_config_and_types_with_an_image(mock_specs):
    variants = Mock()
    variants.get_image_uri.side_effect = lambda instance_type, region: (
        "train-image:1" if instance_type == "ml.p5.48xlarge" else None
    )
    mock_specs.return_value = Mock(
        training_instance_type_variants=variants,
        supported_training_instance_types=["ml.p5.48xlarge", "ml.g7.12xlarge"],
        training_ecr_uri=None,
    )

    with pytest.raises(ValueError) as error:
        _retrieve_image_uri(
            model_id="my-model",
            model_version="1.0.0",
            image_scope=JumpStartScriptScope.TRAINING,
            hub_arn="arn:aws:sagemaker:us-east-1:123456789012:hub/my-hub",
            region="us-east-1",
            instance_type="ml.g7.12xlarge",
            config_name="my-config",
        )

    assert str(error.value) == (
        "No training ECR configuration found for JumpStart model ID 'my-model' with "
        "ml.g7.12xlarge instance type in us-east-1 (config 'my-config'). "
        "Training instance types with an image: ['ml.p5.48xlarge']. "
        "Please try another instance type or region."
    )
