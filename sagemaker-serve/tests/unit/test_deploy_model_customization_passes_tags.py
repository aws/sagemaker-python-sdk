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
"""Tests that ModelBuilder.deploy forwards tags onto the resources a model customization
deployment creates."""

from __future__ import absolute_import

from contextlib import ExitStack
from unittest.mock import Mock, patch

import pytest

from sagemaker.core.resources import (
    Action,
    Artifact,
    Association,
    Endpoint,
    EndpointConfig,
    InferenceComponent,
)
from sagemaker.core.resources import Tag as CoreTag
from sagemaker.core.shapes import InferenceComponentComputeResourceRequirements, Tag
from sagemaker.serve.model_builder import ModelBuilder, _merge_tags, _normalize_tags

ENDPOINT_NAME = "test-endpoint"
RECIPE_NAME = "llmft_test_recipe_lora"
HUB_CONTENT_NAME = "test-base-model"

PROJECT_TAG = {"key": "sagemaker:project-id", "value": "p-123"}
OWNER_TAG = {"key": "owner", "value": "team"}
BASE_TAG = {"key": "Base", "value": RECIPE_NAME}
# _deploy_nova_model emits the JumpStart tags under the "sagemaker-sdk:" prefix.
JUMPSTART_TAGS = [
    {"key": "sagemaker-sdk:jumpstart-model-id", "value": HUB_CONTENT_NAME},
    {"key": "sagemaker-sdk:recipe-name", "value": RECIPE_NAME},
]


@pytest.fixture
def builder():
    """A ModelBuilder wired with mocks so _deploy_model_customization needs no AWS calls."""
    session = Mock()
    session.boto_region_name = "us-west-2"
    session.sagemaker_config = {}

    model_builder = ModelBuilder(
        model=Mock(),
        sagemaker_session=session,
        role_arn="arn:aws:iam::123456789012:role/test",
        instance_type="ml.g5.2xlarge",
    )
    model_builder.built_model = Mock()
    model_builder.built_model.model_name = "test-model"
    model_builder._cached_compute_requirements = InferenceComponentComputeResourceRequirements(
        min_memory_required_in_mb=1024, number_of_cpu_cores_required=1
    )
    return model_builder


def _deploy(
    model_builder,
    peft_type="LORA",
    endpoint_exists=False,
    base_ic_exists=False,
    restricted=False,
    nova=False,
    via_deploy=False,
    **deploy_kwargs,
):
    """Run _deploy_model_customization (or deploy()) with the core resources mocked.

    Returns the mocks of the core resource calls.
    """
    model_package = Mock()
    model_package.managed_storage_type = "Restricted" if restricted else "None"
    container = Mock()
    container.base_model.recipe_name = RECIPE_NAME
    container.base_model.hub_content_name = HUB_CONTENT_NAME
    model_package.inference_specification.containers = [container]

    existing_endpoint = Mock()
    base_component = Mock()
    base_component.inference_component_name = f"{ENDPOINT_NAME}-inference-component"
    base_tag = Mock()
    base_tag.key, base_tag.value = "Base", RECIPE_NAME

    with ExitStack() as stack:
        enter = stack.enter_context
        enter(patch.object(model_builder, "_fetch_model_package", return_value=model_package))
        enter(patch.object(model_builder, "_fetch_peft", return_value=peft_type))
        enter(patch.object(model_builder, "_is_nova_model", return_value=nova))
        enter(patch.object(model_builder, "_does_endpoint_exist", return_value=endpoint_exists))
        enter(
            patch.object(
                model_builder,
                "_fetch_model_package_arn",
                return_value="arn:aws:sagemaker:us-west-2:123456789012:model-package/test/1",
            )
        )
        mocks = {
            "endpoint_config_create": enter(patch.object(EndpointConfig, "create")),
            "endpoint_create": enter(patch.object(Endpoint, "create")),
            "endpoint_get": enter(patch.object(Endpoint, "get", return_value=existing_endpoint)),
            "ic_create": enter(patch.object(InferenceComponent, "create")),
            "ic_get_all": enter(
                patch.object(
                    InferenceComponent,
                    "get_all",
                    return_value=[base_component] if base_ic_exists else [],
                )
            ),
            "tag_get_all": enter(patch.object(CoreTag, "get_all", return_value=[base_tag])),
        }
        enter(patch.object(InferenceComponent, "get"))
        enter(patch.object(Action, "create"))
        enter(patch.object(Artifact, "get_all", return_value=[]))
        enter(patch.object(Association, "add"))

        if via_deploy:
            enter(patch.object(model_builder, "_is_model_customization", return_value=True))
            enter(patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request"))
            model_builder.deploy(endpoint_name=ENDPOINT_NAME, **deploy_kwargs)
        else:
            model_builder._deploy_model_customization(
                endpoint_name=ENDPOINT_NAME, initial_instance_count=1, **deploy_kwargs
            )
    mocks["existing_endpoint"] = existing_endpoint
    return mocks


def _ic_create_kwargs(mocks):
    """Return the kwargs of each InferenceComponent.create call, keyed by component name."""
    return {
        call.kwargs["inference_component_name"]: call.kwargs
        for call in mocks["ic_create"].call_args_list
    }


class TestNormalizeTags:
    """Test cases for the tag normalization used by the model customization path"""

    @pytest.mark.parametrize(
        "tags",
        [
            [{"Key": "sagemaker:project-id", "Value": "p-123"}],
            [{"key": "sagemaker:project-id", "value": "p-123"}],
            [Tag(key="sagemaker:project-id", value="p-123")],
            {"sagemaker:project-id": "p-123"},
        ],
        ids=["aws-dicts", "lowercase-dicts", "shape-objects", "key-value-dict"],
    )
    def test_normalize_tags_accepts_each_form(self, tags):
        """Test each accepted tag form normalizes to the sagemaker-core form"""
        assert _normalize_tags(tags) == [PROJECT_TAG]

    def test_normalize_tags_to_aws_form(self):
        """Test tags can be normalized to the {"Key", "Value"} form add_tags() matches on"""
        tags = [PROJECT_TAG, Tag(key="owner", value="team")]

        assert _normalize_tags(tags, "Key", "Value") == [
            {"Key": "sagemaker:project-id", "Value": "p-123"},
            {"Key": "owner", "Value": "team"},
        ]

    @pytest.mark.parametrize("tags", [None, []])
    def test_normalize_tags_empty(self, tags):
        """Test no tags normalize to an empty list"""
        assert _normalize_tags(tags) == []

    def test_merge_tags_keeps_existing_key(self):
        """Test a new tag whose key is already present is dropped, as add_tags() does"""
        merged = _merge_tags([BASE_TAG], [{"key": "Base", "value": "other"}, PROJECT_TAG])

        assert merged == [BASE_TAG, PROJECT_TAG]


class TestDeployModelCustomizationPassesTags:
    """Test cases for tag forwarding on the model customization deploy path"""

    def test_new_endpoint_tags_every_created_resource(self, builder):
        """Test the endpoint config, endpoint, base IC and adapter IC all get the tags"""
        mocks = _deploy(builder, tags=[PROJECT_TAG])

        assert mocks["endpoint_config_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        assert mocks["endpoint_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        ic_kwargs = _ic_create_kwargs(mocks)
        assert ic_kwargs[f"{ENDPOINT_NAME}-inference-component"]["tags"] == [
            BASE_TAG,
            PROJECT_TAG,
        ]
        assert ic_kwargs[f"{ENDPOINT_NAME}-adapter"]["tags"] == [PROJECT_TAG]

    @pytest.mark.parametrize(
        "tags",
        [
            [{"Key": "sagemaker:project-id", "Value": "p-123"}],
            [Tag(key="sagemaker:project-id", value="p-123")],
            {"sagemaker:project-id": "p-123"},
        ],
        ids=["aws-dicts", "shape-objects", "key-value-dict"],
    )
    def test_tags_are_normalized_for_core_resources(self, builder, tags):
        """Test every accepted tag form reaches the creates in the sagemaker-core form"""
        mocks = _deploy(builder, tags=tags)

        assert mocks["endpoint_config_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        assert mocks["endpoint_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        assert _ic_create_kwargs(mocks)[f"{ENDPOINT_NAME}-adapter"]["tags"] == [PROJECT_TAG]

    def test_tags_and_tracing_config_on_new_endpoint_config(self, builder):
        """Test tags and tracing_config are both passed to EndpointConfig.create"""
        from sagemaker.core.shapes import TracingConfig

        tracing_config = TracingConfig(enable_tracing=True, initial_sampling_percentage=50)

        mocks = _deploy(builder, tags=[PROJECT_TAG], tracing_config=tracing_config)

        call_kwargs = mocks["endpoint_config_create"].call_args.kwargs
        assert call_kwargs["tags"] == [PROJECT_TAG]
        assert call_kwargs["tracing_config"] is tracing_config

    def test_existing_endpoint_and_base_ic_tags_only_new_adapter_ic(self, builder):
        """Test only the newly created adapter IC is tagged when the rest is reused"""
        mocks = _deploy(builder, endpoint_exists=True, base_ic_exists=True, tags=[PROJECT_TAG])

        mocks["endpoint_config_create"].assert_not_called()
        mocks["endpoint_create"].assert_not_called()
        ic_kwargs = _ic_create_kwargs(mocks)
        assert list(ic_kwargs) == [f"{ENDPOINT_NAME}-adapter"]
        assert ic_kwargs[f"{ENDPOINT_NAME}-adapter"]["tags"] == [PROJECT_TAG]
        assert not [
            name for name, _, _ in mocks["existing_endpoint"].mock_calls if "tag" in name.lower()
        ]

    def test_non_lora_ic_gets_tags(self, builder):
        """Test the single inference component of a non-LORA deployment gets the tags"""
        mocks = _deploy(builder, peft_type=None, tags=[PROJECT_TAG])

        ic_kwargs = _ic_create_kwargs(mocks)
        assert ic_kwargs[f"{ENDPOINT_NAME}-inference-component"]["tags"] == [PROJECT_TAG]

    def test_no_tags_leaves_create_arguments_unchanged(self, builder):
        """Test no tags argument is sent when neither deploy() nor add_tags() supplied any"""
        mocks = _deploy(builder)

        assert set(mocks["endpoint_config_create"].call_args.kwargs) == {
            "endpoint_config_name",
            "production_variants",
            "execution_role_arn",
            "enable_network_isolation",
        }
        # The new-endpoint path always passes tags=, as None when there are none.
        assert mocks["endpoint_create"].call_args.kwargs.get("tags") is None
        assert set(mocks["endpoint_create"].call_args.kwargs) - {"tags"} == {
            "endpoint_name",
            "endpoint_config_name",
        }
        ic_kwargs = _ic_create_kwargs(mocks)
        assert ic_kwargs[f"{ENDPOINT_NAME}-inference-component"]["tags"] == [BASE_TAG]
        assert "tags" not in ic_kwargs[f"{ENDPOINT_NAME}-adapter"]

    def test_no_tags_leaves_non_lora_ic_arguments_unchanged(self, builder):
        """Test the non-LORA inference component gets no tags argument without tags"""
        mocks = _deploy(builder, peft_type=None)

        assert "tags" not in _ic_create_kwargs(mocks)[f"{ENDPOINT_NAME}-inference-component"]

    def test_restricted_model_package_tags_endpoint_config_and_endpoint(self, builder):
        """Test the restricted model package branch tags its endpoint config and endpoint"""
        mocks = _deploy(builder, restricted=True, tags=[PROJECT_TAG])

        assert mocks["endpoint_config_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        assert mocks["endpoint_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        mocks["ic_create"].assert_not_called()

    def test_restricted_model_package_without_tags_unchanged(self, builder):
        """Test the restricted model package branch sends no tags argument without tags"""
        mocks = _deploy(builder, restricted=True)

        assert "tags" not in mocks["endpoint_config_create"].call_args.kwargs
        assert set(mocks["endpoint_create"].call_args.kwargs) == {
            "endpoint_name",
            "endpoint_config_name",
        }

    def test_nova_tags_endpoint_config_and_adds_to_jumpstart_tags(self, builder):
        """Test a Nova deployment tags its endpoint config and adds the tags to the endpoint's"""
        mocks = _deploy(builder, nova=True, tags=[PROJECT_TAG])

        assert mocks["endpoint_config_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        assert mocks["endpoint_create"].call_args.kwargs["tags"] == JUMPSTART_TAGS + [PROJECT_TAG]
        mocks["ic_create"].assert_not_called()

    def test_nova_keeps_jumpstart_tag_on_key_clash(self, builder):
        """Test a supplied tag with a JumpStart tag's key does not replace it on the endpoint"""
        clashing_tag = {"key": "sagemaker-sdk:jumpstart-model-id", "value": "other"}

        mocks = _deploy(builder, nova=True, tags=[clashing_tag, PROJECT_TAG])

        assert mocks["endpoint_create"].call_args.kwargs["tags"] == JUMPSTART_TAGS + [PROJECT_TAG]

    def test_nova_without_tags_unchanged(self, builder):
        """Test a Nova deployment without tags sends the same arguments as before"""
        mocks = _deploy(builder, nova=True)

        assert "tags" not in mocks["endpoint_config_create"].call_args.kwargs
        assert mocks["endpoint_create"].call_args.kwargs["tags"] == JUMPSTART_TAGS

    def test_merges_deploy_tags_with_add_tags(self, builder):
        """Test deploy() tags are merged with tags already applied via add_tags()"""
        builder.add_tags([{"Key": "sagemaker:project-id", "Value": "p-123"}])

        mocks = _deploy(builder, tags=[OWNER_TAG])

        assert mocks["endpoint_config_create"].call_args.kwargs["tags"] == [
            PROJECT_TAG,
            OWNER_TAG,
        ]
        assert _ic_create_kwargs(mocks)[f"{ENDPOINT_NAME}-adapter"]["tags"] == [
            PROJECT_TAG,
            OWNER_TAG,
        ]

    def test_merges_lowercase_add_tags_with_deploy_tags(self, builder):
        """Test add_tags() tags in the lowercase form also merge with deploy() tags"""
        builder.add_tags([PROJECT_TAG])

        mocks = _deploy(builder, tags=[Tag(key="owner", value="team")])

        assert mocks["endpoint_create"].call_args.kwargs["tags"] == [PROJECT_TAG, OWNER_TAG]

    def test_add_tags_alone_tags_created_resources(self, builder):
        """Test tags applied via add_tags() reach the creates without deploy() tags"""
        builder.add_tags([{"Key": "sagemaker:project-id", "Value": "p-123"}])

        mocks = _deploy(builder)

        assert mocks["endpoint_config_create"].call_args.kwargs["tags"] == [PROJECT_TAG]
        assert mocks["endpoint_create"].call_args.kwargs["tags"] == [PROJECT_TAG]

    def test_does_not_duplicate_existing_tag(self, builder):
        """Test re-supplying a tag applied via add_tags() does not duplicate it"""
        builder.add_tags([{"Key": "sagemaker:project-id", "Value": "p-123"}])

        mocks = _deploy(builder, tags=[PROJECT_TAG])

        assert mocks["endpoint_config_create"].call_args.kwargs["tags"] == [PROJECT_TAG]

    def test_deploy_forwards_tags_to_model_customization(self, builder):
        """Test deploy() forwards tags through **kwargs to the created resources"""
        mocks = _deploy(builder, via_deploy=True, tags=[PROJECT_TAG])

        # deploy() also adds its model-source discovery tag, so assert membership.
        assert PROJECT_TAG in mocks["endpoint_config_create"].call_args.kwargs["tags"]
        assert PROJECT_TAG in mocks["endpoint_create"].call_args.kwargs["tags"]
        assert PROJECT_TAG in _ic_create_kwargs(mocks)[f"{ENDPOINT_NAME}-adapter"]["tags"]
