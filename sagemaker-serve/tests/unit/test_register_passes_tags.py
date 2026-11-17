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
"""Tests that ModelBuilder.register forwards tags onto the model package."""
from __future__ import absolute_import

import pytest
from unittest.mock import Mock, patch

from sagemaker.serve.model_builder import ModelBuilder

PROJECT_TAG = {"Key": "project", "Value": "my-project"}
OWNER_TAG = {"Key": "owner", "Value": "team"}


@pytest.fixture
def builder():
    """A ModelBuilder wired with mocks so register() needs no AWS calls."""
    session = Mock()
    session.boto_region_name = "us-west-2"
    session.sagemaker_config = {}

    model_builder = ModelBuilder(
        model=Mock(),
        sagemaker_session=session,
        role_arn="arn:aws:iam::123:role/test",
    )
    model_builder.image_uri = "test-image:latest"
    return model_builder


def _register(model_builder, **kwargs):
    """Run register() with the container def stubbed, returning the captured call kwargs."""
    with patch.object(
        ModelBuilder, "_prepare_container_def", return_value={"Image": "test-image:latest"}
    ), patch(
        "sagemaker.serve.model_builder.create_model_package_from_containers"
    ) as mock_create:
        mock_create.return_value = {
            "ModelPackageArn": "arn:aws:sagemaker:us-west-2:123:model-package/test/1"
        }
        model_builder.register(
            model_package_group_name="test-group",
            content_types=["text/csv"],
            response_types=["application/json"],
            inference_instances=["ml.m5.xlarge"],
            transform_instances=["ml.m5.xlarge"],
            **kwargs,
        )
    return mock_create.call_args.kwargs


class TestRegisterPassesTags:
    """Test cases for tag forwarding on the register path"""

    def test_register_forwards_tags_kwarg(self, builder):
        """Test tags passed to register() reach the model package args"""
        call_kwargs = _register(builder, tags=[PROJECT_TAG])

        assert call_kwargs["tags"] == [PROJECT_TAG]

    def test_register_forwards_tags_dict(self, builder):
        """Test a dict of tags is normalized before it reaches the model package args"""
        call_kwargs = _register(builder, tags={"project": "my-project"})

        assert call_kwargs["tags"] == [PROJECT_TAG]

    def test_register_forwards_tags_set_by_add_tags(self, builder):
        """Test tags applied with add_tags() before register() reach the model package args"""
        builder.add_tags([PROJECT_TAG])

        call_kwargs = _register(builder)

        assert call_kwargs["tags"] == [PROJECT_TAG]

    def test_register_merges_kwarg_with_add_tags(self, builder):
        """Test register() tags are merged with tags already applied via add_tags()"""
        builder.add_tags([PROJECT_TAG])

        call_kwargs = _register(builder, tags=[OWNER_TAG])

        assert call_kwargs["tags"] == [PROJECT_TAG, OWNER_TAG]

    def test_register_does_not_duplicate_existing_tag(self, builder):
        """Test re-supplying an existing tag to register() does not duplicate it"""
        builder.add_tags([PROJECT_TAG])

        call_kwargs = _register(builder, tags=[PROJECT_TAG])

        assert call_kwargs["tags"] == [PROJECT_TAG]

    def test_register_omits_tags_when_none_supplied(self, builder):
        """Test no tags argument is sent when neither register() nor add_tags() supplied any"""
        call_kwargs = _register(builder)

        assert "tags" not in call_kwargs
