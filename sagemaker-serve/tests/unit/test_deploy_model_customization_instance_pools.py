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
"""Tests that a multi-adapter (LORA) deployment with fallback instance types gives its
endpoint variant instance pools and its base inference component one specification per
instance type."""

from __future__ import absolute_import

import inspect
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
from sagemaker.core.shapes import InferenceComponentComputeResourceRequirements
from sagemaker.serve.model_builder import ModelBuilder

ENDPOINT_NAME = "test-endpoint"
RECIPE_NAME = "llmft_test_recipe_lora"
HUB_CONTENT_NAME = "test-base-model"
BASE_IC_NAME = f"{ENDPOINT_NAME}-inference-component"

PRIMARY = "ml.g5.12xlarge"
FALLBACK = "ml.g5.24xlarge"

# Each per-instance recipe hosting config is a self-consistent bundle of its instance type,
# serving container image (EcrAddress) and container Environment. A pooled base inference
# component serves the built model's container on every pool type, so the two configs share
# one image and environment, as published hosting configs for one recipe typically do.
SHARED_IMAGE = "123.dkr.ecr.us-west-2.amazonaws.com/serving:latest"
PRIMARY_CONFIG = {
    "InstanceType": PRIMARY,
    "EcrAddress": SHARED_IMAGE,
    "Environment": {"OPTION_TENSOR_PARALLEL_DEGREE": "4"},
}
FALLBACK_CONFIG = {
    "InstanceType": FALLBACK,
    "EcrAddress": SHARED_IMAGE,
    "Environment": {"OPTION_TENSOR_PARALLEL_DEGREE": "4"},
}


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
        instance_type=PRIMARY,
    )
    model_builder.built_model = Mock()
    model_builder.built_model.model_name = "test-model"
    model_builder._cached_compute_requirements = InferenceComponentComputeResourceRequirements(
        min_memory_required_in_mb=1024, number_of_cpu_cores_required=1
    )
    model_builder._adapter_s3_uri = "s3://bucket/adapter/"
    return model_builder


def _deploy(
    model_builder,
    fallback_instance_types=None,
    endpoint_exists=False,
    hosting_configs=None,
    mocks=None,
    **deploy_kwargs,
):
    """Run _deploy_model_customization with the core resources and recipe helpers mocked.

    fallback_instance_types is set directly on the builder, as deploy() does before it calls
    _deploy_model_customization. hosting_configs overrides the recipe's published hosting
    configs (the primary's config stays the applied one). Pass a dict as mocks to read the core
    resource mocks after the call raises. Returns the mocks of the core resource calls.
    """
    mocks = {} if mocks is None else mocks
    model_builder._fallback_instance_types = list(fallback_instance_types or [])

    model_package = Mock()
    model_package.managed_storage_type = "None"
    container = Mock()
    container.base_model.recipe_name = RECIPE_NAME
    container.base_model.hub_content_name = HUB_CONTENT_NAME
    model_package.inference_specification.containers = [container]

    existing_endpoint = Mock()

    def resolve_compute(instance_type, config):
        """A per-config compute shape, distinct per instance type so the test can tell them apart."""
        return InferenceComponentComputeResourceRequirements(
            min_memory_required_in_mb=2048 if instance_type == FALLBACK else 1024,
            number_of_cpu_cores_required=1,
            number_of_accelerator_devices_required=4,
        )

    with ExitStack() as stack:
        enter = stack.enter_context
        enter(patch.object(model_builder, "_fetch_model_package", return_value=model_package))
        enter(patch.object(model_builder, "_fetch_peft", return_value="LORA"))
        enter(patch.object(model_builder, "_is_nova_model", return_value=False))
        enter(patch.object(model_builder, "_does_endpoint_exist", return_value=endpoint_exists))
        enter(
            patch.object(
                model_builder,
                "_fetch_model_package_arn",
                return_value="arn:aws:sagemaker:us-west-2:123456789012:model-package/test/1",
            )
        )
        # Recipe helpers the pooled base-IC specs resolve against.
        enter(
            patch.object(
                model_builder,
                "_resolve_recipe_hosting_configs",
                return_value=hosting_configs or [PRIMARY_CONFIG, FALLBACK_CONFIG],
            )
        )
        enter(
            patch.object(
                model_builder, "_select_recipe_hosting_config", return_value=PRIMARY_CONFIG
            )
        )
        enter(
            patch.object(
                model_builder,
                "_resolve_compute_requirements_from_config",
                side_effect=resolve_compute,
            )
        )
        # GPU-count guard: both instance types are GPU with 4 accelerators by default.
        enter(patch.object(model_builder, "_is_gpu_instance", return_value=True))
        enter(
            patch.object(
                model_builder, "_infer_accelerator_count_from_instance_type", return_value=4
            )
        )

        mocks.update(
            {
                "endpoint_config_create": enter(patch.object(EndpointConfig, "create")),
                "endpoint_create": enter(patch.object(Endpoint, "create")),
                "endpoint_get": enter(
                    patch.object(Endpoint, "get", return_value=existing_endpoint)
                ),
                "ic_create": enter(patch.object(InferenceComponent, "create")),
                "ic_get_all": enter(patch.object(InferenceComponent, "get_all", return_value=[])),
                "tag_get_all": enter(patch.object(CoreTag, "get_all", return_value=[])),
            }
        )
        enter(patch.object(InferenceComponent, "get"))
        enter(patch.object(Action, "create"))
        enter(patch.object(Artifact, "get_all", return_value=[]))
        enter(patch.object(Association, "add"))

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


class TestMultiAdapterInstancePools:
    """Instance pooling on the multi-adapter (LORA) deploy path."""

    def test_variant_gets_instance_pools_in_priority_order(self, builder):
        """The variant carries instance pools (primary then fallback), with no ModelNameOverride."""
        mocks = _deploy(builder, fallback_instance_types=[FALLBACK])

        variants = mocks["endpoint_config_create"].call_args.kwargs["production_variants"]
        assert len(variants) == 1
        pools = variants[0].instance_pools
        assert [p.instance_type for p in pools] == [PRIMARY, FALLBACK]
        assert [p.priority for p in pools] == [1, 2]
        # An unset model_name_override is the shape's Unassigned() sentinel, which is falsy.
        assert all(not p.model_name_override for p in pools)
        # A pooled variant must not also pin a flat instance_type.
        assert not variants[0].instance_type

    def test_base_ic_gets_per_instance_type_specifications(self, builder):
        """The base IC uses plural specifications, one per instance type with its own compute."""
        mocks = _deploy(builder, fallback_instance_types=[FALLBACK])

        base = _ic_create_kwargs(mocks)[BASE_IC_NAME]
        assert "specification" not in base
        specs = base["specifications"]
        assert [s.instance_type for s in specs] == [PRIMARY, FALLBACK]
        # Each spec carries its own per-config compute (fallback differs from primary).
        assert specs[0].compute_resource_requirements.min_memory_required_in_mb == 1024
        assert specs[1].compute_resource_requirements.min_memory_required_in_mb == 2048
        assert all(s.model_name == "test-model" for s in specs)

    def test_base_ic_specifications_name_the_model_without_a_container(self, builder):
        """CreateInferenceComponent rejects a specification that sets both a model name and a
        container ("may specify either a Model Name or a Container Specification"), so each
        pooled spec names only the built model."""
        mocks = _deploy(builder, fallback_instance_types=[FALLBACK])

        specs = _ic_create_kwargs(mocks)[BASE_IC_NAME]["specifications"]
        # An unset container is the shape's Unassigned() sentinel, which is falsy.
        assert all(s.model_name and not s.container for s in specs)

    @pytest.mark.parametrize(
        "field, value, differs",
        [
            ("EcrAddress", "123.dkr.ecr.us-west-2.amazonaws.com/other:latest", "image"),
            ("Environment", {"OPTION_TENSOR_PARALLEL_DEGREE": "8"}, "environment"),
        ],
    )
    def test_fallback_with_a_different_container_raises_before_any_resource_is_created(
        self, builder, field, value, differs
    ):
        """A fallback whose hosting config needs a different image or environment cannot be served
        by the built model's container, so the deploy refuses before creating anything."""
        fallback_config = dict(FALLBACK_CONFIG, **{field: value})
        mocks = {}
        with pytest.raises(ValueError, match=f"different container {differs}"):
            _deploy(
                builder,
                fallback_instance_types=[FALLBACK],
                hosting_configs=[PRIMARY_CONFIG, fallback_config],
                mocks=mocks,
            )
        mocks["endpoint_config_create"].assert_not_called()
        mocks["endpoint_create"].assert_not_called()
        mocks["ic_create"].assert_not_called()

    def test_existing_endpoint_with_fallbacks_skips_the_container_check(self, builder):
        """Against an existing endpoint no pool is built, so differing fallback containers are
        not checked and the singular-spec deploy proceeds."""
        fallback_config = dict(FALLBACK_CONFIG, EcrAddress="other:latest")
        mocks = _deploy(
            builder,
            fallback_instance_types=[FALLBACK],
            endpoint_exists=True,
            hosting_configs=[PRIMARY_CONFIG, fallback_config],
        )

        assert _ic_create_kwargs(mocks)[BASE_IC_NAME]["specification"].model_name == "test-model"

    def test_adapter_ic_unchanged(self, builder):
        """The adapter IC still references the base IC and carries only the adapter artifact."""
        mocks = _deploy(builder, fallback_instance_types=[FALLBACK])

        adapter = _ic_create_kwargs(mocks)[f"{ENDPOINT_NAME}-adapter"]
        spec = adapter["specification"]
        assert spec.base_inference_component_name == BASE_IC_NAME
        assert spec.container.artifact_url == "s3://bucket/adapter/"
        assert "specifications" not in adapter

    def test_existing_endpoint_with_fallbacks_skips_pools_and_uses_singular_spec(self, builder):
        """Fallbacks against an existing endpoint can't re-pool its variant, so the base IC stays
        a singular-spec component and no pooling is attempted."""
        mocks = _deploy(builder, fallback_instance_types=[FALLBACK], endpoint_exists=True)

        # The endpoint already exists, so no new endpoint config/variant is created.
        mocks["endpoint_config_create"].assert_not_called()
        # The base IC (no matching one existed) is created with a singular specification,
        # matching the pre-existing non-pooled variant rather than a pooled per-type one.
        base = _ic_create_kwargs(mocks)[BASE_IC_NAME]
        assert "specifications" not in base
        assert base["specification"].model_name == "test-model"
        assert not base["specification"].instance_type

    def test_existing_endpoint_with_fallbacks_warns_pooling_skipped(self, builder):
        """Requesting fallbacks against an existing endpoint logs a warning that pooling is skipped."""
        with patch("sagemaker.serve.model_builder.logger") as mock_logger:
            _deploy(builder, fallback_instance_types=[FALLBACK], endpoint_exists=True)
        warnings = " ".join(
            str(call.args[0]) for call in mock_logger.warning.call_args_list if call.args
        )
        assert "fallback_instance_types is ignored" in warnings

    def test_pooled_specifications_match_the_real_inference_component_create_signature(
        self, builder
    ):
        """The plural kwargs the pooled path passes must bind to the real vended
        InferenceComponent.create signature, not just the mocks."""
        from sagemaker.core.resources import InferenceComponent

        params = set(inspect.signature(InferenceComponent.create).parameters)
        # The pooled base IC passes these; the no-fallback path passes `specification` instead.
        assert {"specifications", "specification", "runtime_config"} <= params

    def test_no_fallbacks_keeps_singular_specification_and_flat_instance_type(self, builder):
        """Without fallbacks the variant pins a flat instance type and the base IC uses a singular spec."""
        mocks = _deploy(builder)

        variant = mocks["endpoint_config_create"].call_args.kwargs["production_variants"][0]
        assert variant.instance_type == PRIMARY
        # An unset instance_pools is the shape's Unassigned() sentinel, which is falsy.
        assert not variant.instance_pools
        base = _ic_create_kwargs(mocks)[BASE_IC_NAME]
        assert "specifications" not in base
        assert base["specification"].model_name == "test-model"
        assert not base["specification"].instance_type

    def test_gpu_count_mismatch_raises_before_any_resource_is_created(self, builder):
        """Two GPU instances with different accelerator counts raise (count mismatch)."""

        def accel_count(instance_type):
            return 8 if instance_type == FALLBACK else 4

        builder._fallback_instance_types = [FALLBACK]
        with patch.object(
            builder, "_infer_accelerator_count_from_instance_type", side_effect=accel_count
        ):
            with pytest.raises(ValueError, match="matching accelerator count"):
                builder._validate_fallback_gpu_counts()

    def test_cpu_fallback_against_gpu_primary_raises(self, builder):
        """A CPU fallback (None accelerators) against a GPU primary raises (classes differ)."""

        def accel_count(instance_type):
            # The real helper returns None (never 0) for a CPU instance.
            return None if instance_type == FALLBACK else 4

        builder._fallback_instance_types = [FALLBACK]
        with patch.object(
            builder, "_infer_accelerator_count_from_instance_type", side_effect=accel_count
        ):
            with pytest.raises(ValueError, match="matching accelerator count"):
                builder._validate_fallback_gpu_counts()

    def test_cpu_primary_against_gpu_fallback_raises(self, builder):
        """A GPU fallback against a CPU primary (None) raises (classes differ)."""

        def accel_count(instance_type):
            return 4 if instance_type == FALLBACK else None

        builder._fallback_instance_types = [FALLBACK]
        with patch.object(
            builder, "_infer_accelerator_count_from_instance_type", side_effect=accel_count
        ):
            with pytest.raises(ValueError, match="matching accelerator count"):
                builder._validate_fallback_gpu_counts()

    def test_cpu_primary_with_cpu_fallback_is_allowed(self, builder):
        """A CPU primary with a CPU fallback passes the guard (both resolve to None)."""
        builder.instance_type = "ml.c5.2xlarge"
        builder._fallback_instance_types = ["ml.c5.4xlarge"]
        with patch.object(
            builder, "_infer_accelerator_count_from_instance_type", return_value=None
        ):
            # Must not raise: both are CPU instances (None), so their classes match.
            builder._validate_fallback_gpu_counts()

    def test_gpu_primary_with_matching_gpu_fallback_is_allowed(self, builder):
        """A GPU primary with a GPU fallback of equal accelerator count passes the guard."""
        builder._fallback_instance_types = [FALLBACK]
        with patch.object(builder, "_infer_accelerator_count_from_instance_type", return_value=4):
            # Must not raise.
            builder._validate_fallback_gpu_counts()

    def test_primary_in_fallbacks_raises(self, builder):
        """The primary instance type appearing in fallback_instance_types raises up front."""
        builder._fallback_instance_types = [PRIMARY]
        with pytest.raises(ValueError, match="must not also appear in fallback_instance_types"):
            builder._validate_fallback_gpu_counts()

    def test_duplicate_fallback_raises(self, builder):
        """A duplicate fallback instance type raises up front (would create two pools/specs)."""
        builder._fallback_instance_types = [FALLBACK, FALLBACK]
        with pytest.raises(ValueError, match="duplicate entries"):
            builder._validate_fallback_gpu_counts()

    def test_validate_resolves_each_accelerator_count_once(self, builder):
        """The guard issues one accelerator-count lookup per instance type (no redundant EC2 call)."""
        builder._fallback_instance_types = [FALLBACK]
        with patch.object(
            builder, "_infer_accelerator_count_from_instance_type", return_value=4
        ) as infer:
            builder._validate_fallback_gpu_counts()
        # One call for the primary + one per fallback, not two per type.
        assert infer.call_count == 2
        assert [c.args[0] for c in infer.call_args_list] == [PRIMARY, FALLBACK]


class TestBaseIcSpecificationConfigResolution:
    """config_for resolution inside _base_ic_specifications, mirroring _recipe_fallback_containers."""

    def _specs_for(self, builder, hosting_configs, applied):
        """Call _base_ic_specifications with the recipe resolvers mocked to the given configs."""
        builder._fallback_instance_types = [FALLBACK]
        primary_compute = InferenceComponentComputeResourceRequirements(
            min_memory_required_in_mb=1024, number_of_cpu_cores_required=1
        )
        with patch.object(
            builder, "_resolve_recipe_hosting_configs", return_value=hosting_configs
        ), patch.object(
            builder, "_select_recipe_hosting_config", return_value=applied
        ), patch.object(
            builder,
            "_resolve_compute_requirements_from_config",
            return_value=primary_compute,
        ):
            return builder._base_ic_specifications(primary_compute)

    def test_zero_offering_fallback_uses_applied_config(self, builder):
        """A fallback offered by no config is served by the applied (Default) config, not raised."""
        applied = {
            "InstanceType": PRIMARY,
            "EcrAddress": "123.dkr.ecr.us-west-2.amazonaws.com/applied:latest",
            "Environment": {},
        }
        specs = self._specs_for(builder, hosting_configs=[applied], applied=applied)

        assert [s.instance_type for s in specs] == [PRIMARY, FALLBACK]
        # The fallback, offered by no config, is still a model-only spec sized like the primary.
        assert not specs[1].container
        assert specs[1].model_name == "test-model"

    def test_ambiguous_fallback_raises(self, builder):
        """A fallback offered by more than one config raises because its container is ambiguous."""
        applied = {"InstanceType": PRIMARY, "EcrAddress": "a:latest", "Environment": {}}
        cfg_a = {
            "Profile": "a",
            "InstanceType": "ml.g5.48xlarge",
            "SupportedInstanceTypes": [FALLBACK],
            "EcrAddress": "a:latest",
            "Environment": {},
        }
        cfg_b = {
            "Profile": "b",
            "InstanceType": "ml.p4d.24xlarge",
            "SupportedInstanceTypes": [FALLBACK],
            "EcrAddress": "b:latest",
            "Environment": {},
        }
        with pytest.raises(ValueError, match="ambiguous"):
            self._specs_for(builder, hosting_configs=[applied, cfg_a, cfg_b], applied=applied)
