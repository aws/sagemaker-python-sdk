"""Unit tests for model-based (single-model) and shadow deployments of fine-tuned models."""

import re
import unittest
from unittest.mock import Mock, call, patch

from botocore.exceptions import ClientError

from sagemaker.core.enums import EndpointType
from sagemaker.core.resources import (
    Endpoint,
    EndpointConfig,
    InferenceComponent,
    Model,
    ModelPackage,
    TrainingJob,
)
from sagemaker.core.shapes import (
    Alarm,
    AutoRollbackConfig,
    BlueGreenUpdatePolicy,
    CapacitySize,
    DeploymentConfig,
    ProductionVariant,
    TracingConfig,
    TrafficRoutingConfig,
)
from sagemaker.core.utils.exceptions import FailedStatusError
from sagemaker.core.utils.utils import Unassigned
from sagemaker.serve.model_builder import ModelBuilder
from sagemaker.train.agent_rft_job import AgentRFTJob
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.model_trainer import ModelTrainer

ROLE = "arn:aws:iam::123456789012:role/SageMakerRole"
ADAPTER = "s3://bucket/job/output/model/checkpoints/hf/"
MERGED = "s3://bucket/job/output/model/checkpoints/hf_merged/"
MERGED_PREFIX = dict(Bucket="bucket", Prefix="job/output/model/checkpoints/hf_merged/", MaxKeys=1)
NO_MERGED_WEIGHTS = (
    f"No merged weights at {MERGED}: a single-model or shadow deployment of this LoRA model "
    "needs them. Deploy to a Multi-Adapter endpoint instead."
)
# A deployment names the model of the merged weights and the shadow endpoint config after the
# built model and the endpoint, with a marker and unique_name_from_base's unique suffix.
UNIQUE = r"-\d{10}-[0-9a-f]{4}"
MERGED_MODEL_NAME = rf"^qwen3-support-merged{UNIQUE}$"
SHADOW_CONFIG_NAME = rf"^qwen3-support-shadow{UNIQUE}$"
# SageMaker's pattern for model and endpoint configuration names.
SAGEMAKER_NAME = r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$"
LONG_NAME = "qwen3-8b-instruct-support-tickets-lora-r16-alpha32-2026-10-06-1"


def _not_found(*args, **kwargs):
    raise ClientError({"Error": {"Code": "ValidationException"}}, "DescribeEndpoint")


def _same_second(*random_parts):
    """Make unique_name_from_base draw ``random_parts`` in turn, all in the same second."""
    return patch.multiple(
        "sagemaker.core.common_utils",
        time=Mock(**{"time.return_value": 1791244800.5}),
        random=Mock(**{"randrange.side_effect": list(random_parts)}),
    )


class ModelBasedDeployTest(unittest.TestCase):
    def setUp(self):
        session = Mock()
        session.boto_region_name = "us-west-2"
        session.config = {}
        session.sagemaker_config = {}
        # The merged weights are in S3 unless a test empties the listing.
        self.s3 = session.boto_session.client.return_value
        self.s3.list_objects_v2.return_value = {
            "KeyCount": 1,
            "Contents": [{"Key": "job/output/model/checkpoints/hf_merged/a"}],
        }
        job = Mock(spec=TrainingJob)
        job.serverless_job_config = Mock()
        job.model_package_config = Mock()
        self.builder = ModelBuilder(
            model=job,
            role_arn=ROLE,
            sagemaker_session=session,
            image_uri="hosting-image:latest",
            instance_type="ml.g5.2xlarge",
        )
        self.builder.env_vars = {"SM_NUM_GPUS": "1"}
        self.builder.built_model = Mock()
        self.builder.built_model.model_name = "qwen3-support"
        self.builder._adapter_s3_uri = ADAPTER

    @staticmethod
    def _endpoint(**fields):
        endpoint = Mock()
        endpoint.endpoint_config_name = "qwen3-support"
        # A real Endpoint reports an absent field as Unassigned().
        endpoint.last_deployment_config = Unassigned()
        for name, value in fields.items():
            setattr(endpoint, name, value)
        return endpoint

    def _deploy(
        self,
        peft="LORA",
        existing=False,
        current_config=None,
        endpoint=None,
        nova=False,
        restricted=False,
        ineligibility=None,
        real_eligibility=False,
        endpoint_name="qwen3-support",
        **kwargs,
    ):
        model_package = Mock()
        model_package.inference_specification.containers = [Mock()]
        model_package.inference_specification.containers[0].base_model.recipe_name = "recipe-lora"
        if endpoint is None:
            endpoint = self._endpoint()
        get = {"return_value": endpoint} if existing else {"side_effect": _not_found}
        # The endpoint's eligibility for a shadow is tested in ShadowIneligibilityReasonTest.
        eligibility = (
            patch.object(
                ModelBuilder,
                "_shadow_ineligibility_reason",
                wraps=ModelBuilder._shadow_ineligibility_reason,
            )
            if real_eligibility
            else patch.object(
                ModelBuilder, "_shadow_ineligibility_reason", return_value=ineligibility
            )
        )
        with (
            eligibility as eligibility_check,
            patch.object(self.builder, "_fetch_model_package", return_value=model_package),
            patch.object(self.builder, "_fetch_peft", return_value=peft),
            patch.object(self.builder, "_is_nova_model", return_value=nova),
            patch.object(self.builder, "_deploy_nova_model") as nova_deploy,
            patch(
                "sagemaker.serve.utils.model_package_utils.is_restricted_model_package",
                return_value=restricted,
            ),
            patch.object(
                Model, "create", side_effect=lambda **create: Mock(model_name=create["model_name"])
            ) as model_create,
            patch.object(EndpointConfig, "create") as config_create,
            patch.object(EndpointConfig, "get", return_value=current_config),
            patch.object(Endpoint, "get", **get),
            patch.object(Endpoint, "create", return_value=endpoint) as endpoint_create,
            patch.object(InferenceComponent, "create") as ic_create,
        ):
            # Recorded before the call so that tests of a refused deployment can inspect them.
            self.calls = dict(
                model_create=model_create,
                config_create=config_create,
                endpoint_create=endpoint_create,
                nova_deploy=nova_deploy,
                endpoint=endpoint,
                eligibility_check=eligibility_check,
            )
            result = self.builder._deploy_model_customization(endpoint_name=endpoint_name, **kwargs)
        return result, model_create, config_create, endpoint_create, ic_create, endpoint

    def test_lora_model_based_serves_the_merged_weights_on_one_variant(self):
        tracing = TracingConfig(enable_tracing=True, initial_sampling_percentage=100)
        _, model_create, config_create, endpoint_create, ic_create, _ = self._deploy(
            endpoint_type=EndpointType.MODEL_BASED, tracing_config=tracing
        )
        container = model_create.call_args[1]["primary_container"]
        self.assertEqual(container.image, "hosting-image:latest")
        self.assertEqual(container.environment, {"SM_NUM_GPUS": "1"})
        self.assertEqual(container.model_data_source.s3_data_source.s3_uri, MERGED)
        self.assertEqual(model_create.call_args[1]["execution_role_arn"], ROLE)
        config = config_create.call_args[1]
        self.assertIs(config["tracing_config"], tracing)
        (variant,) = config["production_variants"]
        self.assertEqual(variant.variant_name, "AllTraffic")
        self.assertRegex(variant.model_name, MERGED_MODEL_NAME)
        self.assertEqual(variant.model_name, model_create.call_args[1]["model_name"])
        self.assertEqual(self.builder.merged_model_name, variant.model_name)
        self.assertEqual(variant.instance_type, "ml.g5.2xlarge")
        self.assertNotIn("execution_role_arn", config)
        endpoint_create.assert_called_once()
        ic_create.assert_not_called()

    def test_full_fine_tune_reuses_the_built_model(self):
        _, model_create, config_create, _, ic_create, _ = self._deploy(
            peft=None, endpoint_type=EndpointType.MODEL_BASED
        )
        model_create.assert_not_called()
        (variant,) = config_create.call_args[1]["production_variants"]
        self.assertEqual(variant.model_name, "qwen3-support")
        self.assertNotIn("tracing_config", config_create.call_args[1])
        ic_create.assert_not_called()

    def test_model_based_refuses_an_existing_endpoint(self):
        with self.assertRaisesRegex(ValueError, "already exists. Pass shadow=True"):
            self._deploy(existing=True, endpoint_type=EndpointType.MODEL_BASED)

    def test_lora_without_an_adapter_path_raises(self):
        self.builder._adapter_s3_uri = None
        with self.assertRaisesRegex(ValueError, "merged weights"):
            self._deploy(endpoint_type=EndpointType.MODEL_BASED)

    CONFIG_FIELDS = (
        "tracing_config",
        "data_capture_config",
        "kms_key_id",
        "vpc_config",
        "enable_network_isolation",
        "metrics_config",
        "execution_role_arn",
        "async_inference_config",
        "explainer_config",
        "shadow_production_variants",
    )

    def _current_config(self, variants, **fields):
        current = Mock(spec=["production_variants", *self.CONFIG_FIELDS])
        current.production_variants = variants
        for name in self.CONFIG_FIELDS:
            # A real EndpointConfig reports an absent field as Unassigned().
            setattr(current, name, fields.get(name, Unassigned()))
        return current

    def test_shadow_keeps_production_and_adds_the_model_as_shadow(self):
        primary = ProductionVariant(
            variant_name="AllTraffic",
            model_name="qwen3-v1",
            instance_type="ml.g5.2xlarge",
            initial_instance_count=1,
        )
        current_tracing = TracingConfig(enable_tracing=True, initial_sampling_percentage=100)
        current = self._current_config(
            [primary], tracing_config=current_tracing, kms_key_id="key-1"
        )
        result, model_create, config_create, endpoint_create, ic_create, endpoint = self._deploy(
            existing=True,
            current_config=current,
            shadow=True,
            shadow_variant_name="candidate-v2",
        )
        config = config_create.call_args[1]
        self.assertRegex(config["endpoint_config_name"], SHADOW_CONFIG_NAME)
        self.assertEqual(self.builder.shadow_endpoint_config_name, config["endpoint_config_name"])
        self.assertEqual(config["production_variants"], [primary])
        (shadow,) = config["shadow_production_variants"]
        self.assertEqual(shadow.variant_name, "candidate-v2")
        self.assertRegex(shadow.model_name, MERGED_MODEL_NAME)
        self.assertEqual(shadow.model_name, model_create.call_args[1]["model_name"])
        self.assertEqual(self.builder.merged_model_name, shadow.model_name)
        self.assertIs(config["tracing_config"], current_tracing)
        self.assertEqual(config["kms_key_id"], "key-1")
        self.assertNotIn("execution_role_arn", config)
        self.assertEqual(endpoint.endpoint_config_name, config["endpoint_config_name"])
        endpoint.update.assert_called_once_with(retain_all_variant_properties=True)
        endpoint_create.assert_not_called()
        ic_create.assert_not_called()
        self.assertIs(result, endpoint)

    def test_model_based_variant_gets_the_capacity_reservation(self):
        plan = "arn:aws:sagemaker:us-west-2:123456789012:training-plan/inference-plan"
        _, _, config_create, _, _, _ = self._deploy(
            endpoint_type=EndpointType.MODEL_BASED,
            capacity_reservation_config={"MlReservationArn": plan},
        )
        (variant,) = config_create.call_args[1]["production_variants"]
        self.assertEqual(variant.capacity_reservation_config.ml_reservation_arn, plan)
        self.assertEqual(
            variant.capacity_reservation_config.capacity_reservation_preference,
            "capacity-reservations-only",
        )

    def test_shadow_variant_gets_the_capacity_reservation(self):
        primary = ProductionVariant(
            variant_name="AllTraffic",
            model_name="qwen3-v1",
            instance_type="ml.g5.2xlarge",
            initial_instance_count=1,
        )
        reservation = "arn:aws:sagemaker:us-west-2:123456789012:ml-reservation/odcr-1"
        _, _, config_create, _, _, _ = self._deploy(
            existing=True,
            current_config=self._current_config([primary]),
            shadow=True,
            capacity_reservation_config={"MlReservationArn": reservation},
        )
        config = config_create.call_args[1]
        self.assertEqual(config["production_variants"], [primary])
        (shadow,) = config["shadow_production_variants"]
        self.assertEqual(shadow.capacity_reservation_config.ml_reservation_arn, reservation)

    def test_shadow_uses_a_given_tracing_config(self):
        primary = ProductionVariant(variant_name="AllTraffic", model_name="qwen3-v1")
        tracing = TracingConfig(enable_tracing=True, initial_sampling_percentage=50)
        _, _, config_create, _, _, _ = self._deploy(
            existing=True,
            current_config=self._current_config([primary]),
            shadow=True,
            tracing_config=tracing,
        )
        self.assertIs(config_create.call_args[1]["tracing_config"], tracing)
        self.assertTrue(
            config_create.call_args[1]["shadow_production_variants"][0].variant_name.startswith(
                "shadow-"
            )
        )

    def _assert_nothing_created(self):
        self.calls["model_create"].assert_not_called()
        self.calls["config_create"].assert_not_called()
        self.calls["endpoint_create"].assert_not_called()
        self.calls["endpoint"].update.assert_not_called()
        self.s3.list_objects_v2.assert_not_called()

    def test_shadow_deploy_checks_the_endpoint_with_the_shared_function(self):
        self._deploy(
            existing=True, shadow=True, current_config=self._current_config([self._primary()])
        )
        self.calls["eligibility_check"].assert_called_once_with(
            "qwen3-support", self.builder.sagemaker_session
        )
        self.calls["endpoint"].update.assert_called_once()

    def test_shadow_deploy_refuses_an_ineligible_endpoint_before_creating_anything(self):
        with self.assertRaises(ValueError) as raised:
            self._deploy(
                existing=True,
                shadow=True,
                ineligibility="has 2 production variants",
                current_config=self._current_config([self._primary()]),
            )
        self.assertEqual(
            str(raised.exception),
            "Endpoint 'qwen3-support' cannot take a shadow variant: has 2 production variants.",
        )
        self._assert_nothing_created()

    def test_shadow_deploy_refuses_a_serverless_endpoint(self):
        client = self.builder.sagemaker_session.sagemaker_client
        client.describe_endpoint.return_value = {
            "EndpointStatus": "InService",
            "EndpointConfigName": "qwen3-support",
        }
        client.describe_endpoint_config.return_value = {
            "ProductionVariants": [
                {
                    "VariantName": "AllTraffic",
                    "ModelName": "qwen3-v1",
                    "ServerlessConfig": {"MemorySizeInMB": 6144, "MaxConcurrency": 4},
                }
            ]
        }
        with self.assertRaises(ValueError) as raised:
            self._deploy(
                existing=True,
                shadow=True,
                real_eligibility=True,
                current_config=self._current_config([self._primary()]),
            )
        self.assertEqual(
            str(raised.exception),
            "Endpoint 'qwen3-support' cannot take a shadow variant: serverless.",
        )
        client.describe_endpoint_config.assert_called_once_with(EndpointConfigName="qwen3-support")
        self._assert_nothing_created()

    def _primary(self):
        return ProductionVariant(
            variant_name="AllTraffic",
            model_name="qwen3-v1",
            instance_type="ml.g5.2xlarge",
            initial_instance_count=1,
        )

    def test_shadow_update_retains_production_capacity(self):
        # An autoscaled production variant must not be reset to its config's initial count,
        # while the new shadow variant starts at the count it was deployed with.
        primary = self._primary()
        _, _, config_create, _, _, endpoint = self._deploy(
            existing=True,
            current_config=self._current_config([primary]),
            shadow=True,
            initial_instance_count=2,
        )
        endpoint.update.assert_called_once_with(retain_all_variant_properties=True)
        config = config_create.call_args[1]
        self.assertEqual(config["production_variants"], [primary])
        (shadow,) = config["shadow_production_variants"]
        self.assertEqual(shadow.initial_instance_count, 2)
        self.assertEqual(shadow.instance_type, "ml.g5.2xlarge")

    def test_shadow_update_keeps_the_endpoint_deployment_guardrails(self):
        # A canary rollout with auto-rollback alarms applies to the shadow update too; an
        # endpoint without a deployment configuration is updated as before.
        guardrails = DeploymentConfig(
            blue_green_update_policy=BlueGreenUpdatePolicy(
                traffic_routing_configuration=TrafficRoutingConfig(
                    type="CANARY",
                    wait_interval_in_seconds=600,
                    canary_size=CapacitySize(type="CAPACITY_PERCENT", value=10),
                )
            ),
            auto_rollback_configuration=AutoRollbackConfig(
                alarms=[Alarm(alarm_name="qwen3-support-5xx")]
            ),
        )
        for last_deployment_config, expected in (
            (guardrails, dict(retain_all_variant_properties=True, retain_deployment_config=True)),
            (Unassigned(), dict(retain_all_variant_properties=True)),
            (None, dict(retain_all_variant_properties=True)),
        ):
            with self.subTest(last_deployment_config=last_deployment_config):
                endpoint = self._endpoint(last_deployment_config=last_deployment_config)
                self._deploy(
                    existing=True,
                    endpoint=endpoint,
                    shadow=True,
                    current_config=self._current_config([self._primary()]),
                )
                endpoint.update.assert_called_once_with(**expected)

    def test_shadow_refuses_a_variant_name_already_on_the_endpoint(self):
        current_shadow = ProductionVariant(variant_name="candidate", model_name="qwen3-v2")
        current = self._current_config(
            [self._primary()], shadow_production_variants=[current_shadow]
        )
        for name in ("candidate", "AllTraffic"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, f"already has a variant named '{name}'"):
                    self._deploy(
                        existing=True, current_config=current, shadow=True, shadow_variant_name=name
                    )
                self.calls["model_create"].assert_not_called()
                self.calls["config_create"].assert_not_called()

    def test_shadow_carries_the_execution_role(self):
        exec_role = "arn:aws:iam::123456789012:role/EndpointRole"
        _, _, config_create, _, _, _ = self._deploy(
            existing=True,
            shadow=True,
            current_config=self._current_config([self._primary()], execution_role_arn=exec_role),
        )
        self.assertEqual(config_create.call_args[1]["execution_role_arn"], exec_role)

    def _rolled_back_endpoint(self, failure_reason):
        endpoint = self._endpoint(failure_reason=failure_reason)

        def rolled_back():
            endpoint.endpoint_config_name = "qwen3-support"

        endpoint.refresh.side_effect = rolled_back
        return endpoint

    def test_shadow_update_that_rolls_back_raises(self):
        endpoint = self._rolled_back_endpoint("Shadow variant failed the ping health check.")
        with self.assertRaises(RuntimeError) as raised:
            self._deploy(
                existing=True,
                endpoint=endpoint,
                shadow=True,
                current_config=self._current_config([self._primary()]),
            )
        message = str(raised.exception)
        new_config = self.calls["config_create"].call_args[1]["endpoint_config_name"]
        self.assertIn(f"'{new_config}'", message)
        self.assertIn("still serves 'qwen3-support'", message)
        self.assertIn("production is unaffected", message)
        self.assertIn("Failure reason: Shadow variant failed the ping health check.", message)
        endpoint.wait_for_status.assert_called_once_with("InService")
        self.assertEqual(self.builder.shadow_endpoint_config_name, new_config)
        self.assertEqual(self.builder.previous_endpoint_config_name, "qwen3-support")

    def test_shadow_rollback_without_a_failure_reason(self):
        endpoint = self._rolled_back_endpoint(Unassigned())
        with self.assertRaises(RuntimeError) as raised:
            self._deploy(
                existing=True,
                endpoint=endpoint,
                shadow=True,
                current_config=self._current_config([self._primary()]),
            )
        self.assertNotIn("Failure reason", str(raised.exception))

    def test_shadow_update_that_fails_raises_with_both_configs(self):
        endpoint = self._endpoint()
        endpoint.wait_for_status.side_effect = FailedStatusError(
            resource_type="Endpoint", status="UpdateRollbackFailed", reason="capacity"
        )
        with self.assertRaises(RuntimeError) as raised:
            self._deploy(
                existing=True,
                endpoint=endpoint,
                shadow=True,
                current_config=self._current_config([self._primary()]),
            )
        message = str(raised.exception)
        new_config = self.calls["config_create"].call_args[1]["endpoint_config_name"]
        self.assertIn(
            f"from endpoint config 'qwen3-support' to shadow endpoint config " f"'{new_config}'",
            message,
        )
        self.assertIn("production may be affected", message)
        self.assertIn("UpdateRollbackFailed", message)
        self.assertIsInstance(raised.exception.__cause__, FailedStatusError)

    def test_shadow_without_wait_returns_after_the_update(self):
        endpoint = self._rolled_back_endpoint(Unassigned())
        result, _, config_create, _, _, _ = self._deploy(
            existing=True,
            endpoint=endpoint,
            shadow=True,
            wait=False,
            current_config=self._current_config([self._primary()]),
        )
        self.assertIs(result, endpoint)
        endpoint.update.assert_called_once_with(retain_all_variant_properties=True)
        endpoint.wait_for_status.assert_not_called()
        self.assertEqual(
            self.builder.shadow_endpoint_config_name,
            config_create.call_args[1]["endpoint_config_name"],
        )

    def test_shadow_records_the_new_and_previous_config_names(self):
        _, _, config_create, _, _, _ = self._deploy(
            existing=True, shadow=True, current_config=self._current_config([self._primary()])
        )
        self.assertEqual(
            self.builder.shadow_endpoint_config_name,
            config_create.call_args[1]["endpoint_config_name"],
        )
        self.assertEqual(self.builder.previous_endpoint_config_name, "qwen3-support")

    def test_model_based_deploy_leaves_the_shadow_config_names_unset(self):
        self.assertIsNone(self.builder.shadow_endpoint_config_name)
        self.assertIsNone(self.builder.previous_endpoint_config_name)
        # Values from an earlier shadow deployment with this builder are cleared.
        self.builder.shadow_endpoint_config_name = "qwen3-support-shadow-1791244800-1a2b"
        self.builder.previous_endpoint_config_name = "qwen3-support"
        self._deploy(endpoint_type=EndpointType.MODEL_BASED)
        self.assertIsNone(self.builder.shadow_endpoint_config_name)
        self.assertIsNone(self.builder.previous_endpoint_config_name)

    def test_shadow_is_refused_for_nova_models_and_restricted_packages(self):
        for case, message in (
            ("nova", "Nova models cannot be deployed as a shadow"),
            ("restricted", "Restricted model packages cannot be deployed as " "a shadow"),
        ):
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, message):
                    self._deploy(existing=True, shadow=True, **{case: True})
                self.calls["nova_deploy"].assert_not_called()
                self.calls["config_create"].assert_not_called()
                self.calls["endpoint_create"].assert_not_called()

    def _lora_deployments(self):
        return (
            ("model-based", dict(endpoint_type=EndpointType.MODEL_BASED)),
            (
                "shadow",
                dict(
                    existing=True,
                    shadow=True,
                    current_config=self._current_config([self._primary()]),
                ),
            ),
        )

    def test_lora_deployments_record_the_merged_model_name(self):
        for case, kwargs in self._lora_deployments():
            with self.subTest(case=case):
                self.builder.merged_model_name = None
                self._deploy(**kwargs)
                self.assertRegex(self.builder.merged_model_name, MERGED_MODEL_NAME)
                self.calls["model_create"].assert_called_once()
                self.assertEqual(
                    self.builder.merged_model_name,
                    self.calls["model_create"].call_args[1]["model_name"],
                )
                self.s3.list_objects_v2.assert_called_with(**MERGED_PREFIX)

    def test_missing_merged_weights_refuse_the_deployment_before_creating_anything(self):
        self.s3.list_objects_v2.return_value = {"KeyCount": 0}
        for case, kwargs in self._lora_deployments():
            with self.subTest(case=case):
                with self.assertRaises(ValueError) as raised:
                    self._deploy(**kwargs)
                self.assertEqual(str(raised.exception), NO_MERGED_WEIGHTS)
                self.s3.list_objects_v2.assert_called_with(**MERGED_PREFIX)
                self.calls["model_create"].assert_not_called()
                self.calls["config_create"].assert_not_called()
                self.calls["endpoint_create"].assert_not_called()
                self.calls["endpoint"].update.assert_not_called()
                self.assertIsNone(self.builder.merged_model_name)
                self.assertIsNone(self.builder.shadow_endpoint_config_name)

    def test_full_fine_tune_records_no_merged_model(self):
        # A name recorded by an earlier deployment with this builder is cleared.
        self.builder.merged_model_name = "qwen3-support-merged-1791244800-1a2b"
        self._deploy(peft=None, endpoint_type=EndpointType.MODEL_BASED)
        self.assertIsNone(self.builder.merged_model_name)
        self.s3.list_objects_v2.assert_not_called()

    def test_names_of_a_63_character_base_keep_their_marker_within_63_characters(self):
        self.builder.built_model.model_name = LONG_NAME
        _, model_create, config_create, _, _, _ = self._deploy(
            existing=True,
            shadow=True,
            endpoint_name=LONG_NAME,
            current_config=self._current_config([self._primary()]),
        )
        self.assertEqual(len(LONG_NAME), 63)
        for marker, name, recorded in (
            ("-merged", model_create.call_args[1]["model_name"], self.builder.merged_model_name),
            (
                "-shadow",
                config_create.call_args[1]["endpoint_config_name"],
                self.builder.shadow_endpoint_config_name,
            ),
        ):
            with self.subTest(marker=marker):
                self.assertRegex(name, rf"^{re.escape(LONG_NAME[:40])}{marker}{UNIQUE}$")
                self.assertEqual(len(name), 63)
                self.assertRegex(name, SAGEMAKER_NAME)
                self.assertEqual(recorded, name)

    def test_builds_whose_names_share_56_characters_get_different_merged_models(self):
        # Both names were once cut to the same 56 characters plus "-merged", so the second
        # CreateModel failed with "already exists".
        shared = LONG_NAME[:56]
        names = []
        with _same_second(0x1A2B, 0x3C4D):
            for built_model_name in (LONG_NAME, f"{shared}10-07-1"):
                self.builder.built_model.model_name = built_model_name
                self._deploy(endpoint_type=EndpointType.MODEL_BASED)
                names.append(self.calls["model_create"].call_args[1]["model_name"])
                self.assertEqual(self.builder.merged_model_name, names[-1])
        self.assertEqual(
            names,
            [f"{shared[:40]}-merged-1791244800-1a2b", f"{shared[:40]}-merged-1791244800-3c4d"],
        )

    def test_shadow_deploys_in_the_same_second_get_different_config_names(self):
        configs, models = [], []
        # Each deploy names its endpoint config, then the model of the merged weights.
        with _same_second(0x1A2B, 0x3C4D, 0x5E6F, 0x7A8B):
            for _ in range(2):
                _, model_create, config_create, _, _, _ = self._deploy(
                    existing=True,
                    shadow=True,
                    current_config=self._current_config([self._primary()]),
                )
                configs.append(config_create.call_args[1]["endpoint_config_name"])
                models.append(model_create.call_args[1]["model_name"])
                self.assertEqual(self.builder.shadow_endpoint_config_name, configs[-1])
                self.assertEqual(self.builder.merged_model_name, models[-1])
        self.assertEqual(
            configs,
            ["qwen3-support-shadow-1791244800-1a2b", "qwen3-support-shadow-1791244800-5e6f"],
        )
        self.assertEqual(
            models, ["qwen3-support-merged-1791244800-3c4d", "qwen3-support-merged-1791244800-7a8b"]
        )

    def test_default_deploy_still_uses_inference_components(self):
        from sagemaker.core.shapes import InferenceComponentComputeResourceRequirements

        self.builder._cached_compute_requirements = InferenceComponentComputeResourceRequirements(
            min_memory_required_in_mb=1024, number_of_cpu_cores_required=1
        )
        with (
            patch.object(InferenceComponent, "get_all", return_value=[]),
            patch.object(InferenceComponent, "get"),
            patch("sagemaker.core.resources.Action.create"),
            patch("sagemaker.core.resources.Artifact.get_all", return_value=[]),
            patch("sagemaker.core.resources.Association.add"),
        ):
            _, model_create, _, _, ic_create, _ = self._deploy(peft=None)
        model_create.assert_not_called()
        ic_create.assert_called()


class MergedWeightsTest(unittest.TestCase):
    """get_merged_weights_s3_uri() and merged_weights_exist(), before and after build()."""

    ARN = "arn:aws:sagemaker:us-west-2:123456789012:model-package/qwen3-support/1"

    def setUp(self):
        self.session = Mock()
        self.session.boto_region_name = "us-west-2"
        self.session.config = {}
        self.session.sagemaker_config = {}
        self.s3 = self.session.boto_session.client.return_value
        get_package = patch.object(ModelPackage, "get")
        self.get_package = get_package.start()
        self.addCleanup(get_package.stop)
        telemetry = patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
        self.telemetry = telemetry.start()
        self.addCleanup(telemetry.stop)

    @classmethod
    def _model_package(
        cls,
        recipe_name="qwen3-4b-lora",
        is_checkpoint=Unassigned(),
        managed_storage_type=Unassigned(),
    ):
        container = Mock()
        container.is_checkpoint = is_checkpoint
        container.base_model.recipe_name = recipe_name
        container.base_model.hub_content_name = recipe_name.rsplit("-", 1)[0]
        container.model_data_source.s3_data_source.s3_uri = "s3://bucket/package/output"
        package = Mock(spec=ModelPackage)
        package.model_package_arn = cls.ARN
        package.managed_storage_type = managed_storage_type
        package.inference_specification = Mock(containers=[container])
        return package

    @classmethod
    def _training_job(cls, peft):
        job = Mock(spec=TrainingJob)
        job.serverless_job_config = Mock(peft=peft)
        job.model_package_config = Mock(source_model_package_arn=cls.ARN)
        job.output_model_package_arn = cls.ARN
        job.model_artifacts = Mock(s3_model_artifacts="s3://bucket/job/output/model")
        return job

    def _builder(self, model, package):
        self.get_package.return_value = package
        return ModelBuilder(
            model=model,
            role_arn=ROLE,
            sagemaker_session=self.session,
            image_uri="hosting-image:latest",
            instance_type="ml.g5.2xlarge",
        )

    def _build(self, builder):
        built = Mock()
        built.model_name = "qwen3-support"
        hub_document = {"HostingArtifactUri": "s3://jumpstart/qwen3-4b/"}
        with (
            patch.object(builder, "_get_serve_setting"),
            patch.object(builder, "_fetch_and_cache_recipe_config"),
            patch.object(
                builder, "_fetch_hub_document_for_custom_model", return_value=hub_document
            ),
            patch.object(Model, "create", return_value=built),
        ):
            builder.build()
        return builder

    def _lora_sources(self):
        """Each LoRA source, with its model package and merged weights' prefix."""
        package = self._model_package()
        trainer = Mock(spec=ModelTrainer)
        trainer._latest_training_job = self._training_job("LORA")
        rft_job = Mock(spec=AgentRFTJob)
        rft_job.output_model_package_arn = self.ARN
        return (
            ("training job", self._training_job("LORA"), package, MERGED),
            ("ModelTrainer", trainer, package, MERGED),
            ("AgentRFTJob", rft_job, package, "s3://bucket/package/output/checkpoints/hf_merged/"),
            (
                "model package with IsCheckpoint unset",
                package,
                package,
                "s3://bucket/package/output/model/checkpoints/hf_merged/",
            ),
        )

    def _before_and_after_build(self, builder, method):
        """Return ``method``'s result before build(), which must create nothing, and after."""
        with patch.object(Model, "create") as model_create:
            before = method()
        model_create.assert_not_called()
        self._build(builder)
        return before, method()

    def test_lora_merged_weights_s3_uri_is_the_same_before_and_after_build(self):
        for case, model, package, expected in self._lora_sources():
            with self.subTest(case=case):
                builder = self._builder(model, package)
                before, after = self._before_and_after_build(
                    builder, builder.get_merged_weights_s3_uri
                )
                self.assertEqual(before, expected)
                self.assertEqual(after, expected)
        self.s3.list_objects_v2.assert_not_called()

    def test_models_that_serve_their_own_weights_need_no_merged_weights(self):
        merged_package = self._model_package(is_checkpoint=False)
        for case, model, package in (
            ("IsCheckpoint false", merged_package, merged_package),
            ("full fine-tune", self._training_job(None), self._model_package("qwen3-4b-sft")),
        ):
            with self.subTest(case=case):
                builder = self._builder(model, package)
                for method in (builder.get_merged_weights_s3_uri, builder.merged_weights_exist):
                    self.assertEqual(self._before_and_after_build(builder, method), (None, None))
        self.s3.list_objects_v2.assert_not_called()

    def test_nova_models_and_restricted_packages_need_no_merged_weights(self):
        for case, package in (
            ("nova", self._model_package("nova-lite-lora")),
            ("restricted", self._model_package(managed_storage_type="Restricted")),
        ):
            with self.subTest(case=case):
                self.assertIsNone(self._builder(package, package).get_merged_weights_s3_uri())

    def test_lora_source_without_a_known_adapter_location_raises(self):
        package = self._model_package()
        trainer = Mock(spec=BaseTrainer)
        trainer._latest_training_job = self._training_job("LORA")
        builder = self._builder(trainer, package)
        with self.assertRaisesRegex(ValueError, "no adapter path under checkpoints/hf/"):
            builder.get_merged_weights_s3_uri()

    def test_merged_weights_exist_lists_the_prefix(self):
        for response, expected in (
            (
                {"KeyCount": 1, "Contents": [{"Key": "job/output/model/checkpoints/hf_merged/a"}]},
                True,
            ),
            ({"KeyCount": 0}, False),
        ):
            with self.subTest(expected=expected):
                self.s3.list_objects_v2.return_value = response
                builder = self._builder(self._training_job("LORA"), self._model_package())
                self.assertEqual(
                    self._before_and_after_build(builder, builder.merged_weights_exist),
                    (expected, expected),
                )
                self.s3.list_objects_v2.assert_called_with(**MERGED_PREFIX)
        self.session.boto_session.client.assert_any_call("s3")


class ShadowIneligibilityReasonTest(unittest.TestCase):
    """ModelBuilder.shadow_ineligibility_reason() says why an endpoint cannot take a shadow."""

    def setUp(self):
        self.session = Mock()
        self.session.sagemaker_config = {}
        self.client = self.session.sagemaker_client
        self.client.describe_endpoint.return_value = {
            "EndpointStatus": "InService",
            "EndpointConfigName": "qwen3-support",
        }
        self.client.list_inference_components.return_value = {"InferenceComponents": []}
        telemetry = patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
        telemetry.start()
        self.addCleanup(telemetry.stop)

    @staticmethod
    def _variant(**fields):
        return {"VariantName": "AllTraffic", "ModelName": "qwen3-v1", **fields}

    def _reason(self, production=None, **config):
        self.client.describe_endpoint_config.return_value = {
            "EndpointConfigName": "qwen3-support",
            "ProductionVariants": [self._variant()] if production is None else production,
            **config,
        }
        return ModelBuilder.shadow_ineligibility_reason(
            "qwen3-support", sagemaker_session=self.session
        )

    def test_an_eligible_endpoint_has_no_reason(self):
        # An existing shadow variant is no reason: deploy(shadow=True) replaces it.
        self.assertIsNone(
            self._reason(
                ShadowProductionVariants=[
                    self._variant(VariantName="shadow-1", ModelName="qwen3-v2")
                ]
            )
        )
        self.client.describe_endpoint.assert_called_once_with(EndpointName="qwen3-support")
        self.client.describe_endpoint_config.assert_called_once_with(
            EndpointConfigName="qwen3-support"
        )
        self.client.list_inference_components.assert_not_called()

    def test_each_reason(self):
        no_model = {"VariantName": "AllTraffic", "InstanceType": "ml.g5.2xlarge"}
        for case, production, config, components, expected in (
            (
                "inference components",
                [no_model],
                {},
                [{"InferenceComponentName": "ic"}],
                "has inference components",
            ),
            (
                "two variants",
                [self._variant(), self._variant(VariantName="b")],
                {},
                [],
                "has 2 production variants",
            ),
            ("no model", [no_model], {}, [], "its production variant has no ModelName"),
            (
                "serverless",
                [self._variant(ServerlessConfig={"MemorySizeInMB": 6144})],
                {},
                [],
                "serverless",
            ),
            (
                "async",
                None,
                {"AsyncInferenceConfig": {"OutputConfig": {}}},
                [],
                "asynchronous inference",
            ),
            (
                "explainer",
                None,
                {"ExplainerConfig": {"ClarifyExplainerConfig": {}}},
                [],
                "has an explainer",
            ),
        ):
            with self.subTest(case=case):
                self.client.list_inference_components.return_value = {
                    "InferenceComponents": components
                }
                self.assertEqual(self._reason(production, **config), expected)

    def test_an_endpoint_that_is_not_in_service(self):
        self.client.describe_endpoint.return_value = {
            "EndpointStatus": "Updating",
            "EndpointConfigName": "qwen3-support",
        }
        self.assertEqual(self._reason(), "not InService (Updating)")
        self.client.describe_endpoint_config.assert_not_called()

    def test_inference_components_are_listed_only_for_a_variant_without_a_model(self):
        self._reason([{"VariantName": "AllTraffic"}])
        self.client.list_inference_components.assert_called_once_with(
            EndpointNameEquals="qwen3-support", MaxResults=1
        )

    def test_uses_a_default_session(self):
        with (
            patch("sagemaker.serve.model_builder.Session") as default_session,
            patch(
                "sagemaker.core.telemetry.telemetry_logging._get_default_sagemaker_session",
                return_value=self.session,
            ),
        ):
            client = default_session.return_value.sagemaker_client
            client.describe_endpoint.return_value = {"EndpointStatus": "Creating"}
            reason = ModelBuilder.shadow_ineligibility_reason("qwen3-support")
        self.assertEqual(reason, "not InService (Creating)")
        self.client.describe_endpoint.assert_not_called()


class ListShadowEligibilityTest(unittest.TestCase):
    """ModelBuilder.list_shadow_eligibility() checks every endpoint, one at a time."""

    def setUp(self):
        self.session = Mock()
        self.session.sagemaker_config = {}
        self.client = self.session.sagemaker_client
        self.paginate = self.client.get_paginator.return_value.paginate
        self.paginate.return_value = [
            {"Endpoints": [{"EndpointName": "a"}, {"EndpointName": "b"}]},
            {"Endpoints": [{"EndpointName": "c"}]},
        ]
        telemetry = patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
        telemetry.start()
        self.addCleanup(telemetry.stop)

    @staticmethod
    def _client_error(code):
        return ClientError({"Error": {"Code": code, "Message": code}}, "DescribeEndpoint")

    def _list(self, reasons, **kwargs):
        with patch.object(
            ModelBuilder, "_shadow_ineligibility_reason", side_effect=reasons
        ) as check:
            listed = ModelBuilder.list_shadow_eligibility(**kwargs)
        return listed, check

    def test_each_status_across_two_pages(self):
        # Reading "a" fails (it was deleted mid-listing), and the others are still checked.
        listed, check = self._list(
            [self._client_error("ValidationException"), None, "has an explainer"],
            sagemaker_session=self.session,
        )
        self.assertEqual(
            listed,
            [
                ("a", "not checked: ValidationException"),
                ("b", "eligible"),
                ("c", "not eligible: has an explainer"),
            ],
        )
        self.client.get_paginator.assert_called_once_with("list_endpoints")
        self.assertEqual(
            check.call_args_list, [call(name, self.session) for name in ("a", "b", "c")]
        )

    def test_a_throttled_endpoint_does_not_stop_the_listing(self):
        listed, _ = self._list(
            [None, self._client_error("ThrottlingException"), None], sagemaker_session=self.session
        )
        self.assertEqual(
            listed,
            [("a", "eligible"), ("b", "not checked: ThrottlingException"), ("c", "eligible")],
        )

    def test_a_failed_listing_raises(self):
        def pages():
            yield {"Endpoints": [{"EndpointName": "a"}]}
            raise ClientError({"Error": {"Code": "AccessDeniedException"}}, "ListEndpoints")

        self.paginate.return_value = pages()
        with self.assertRaises(ClientError):
            self._list([None], sagemaker_session=self.session)

    def test_one_default_session_is_used_throughout(self):
        with (
            patch("sagemaker.serve.model_builder.Session") as default_session,
            patch(
                "sagemaker.core.telemetry.telemetry_logging._get_default_sagemaker_session",
                return_value=self.session,
            ),
        ):
            default_session.return_value.sagemaker_client = self.client
            listed, check = self._list([None, None, None])
        default_session.assert_called_once_with()
        self.assertEqual(len(listed), 3)
        for checked in check.call_args_list:
            self.assertIs(checked.args[1], default_session.return_value)

    def test_checks_each_endpoint_with_the_shared_rules(self):
        # Unpatched: "b" was deleted between ListEndpoints and its DescribeEndpoint.
        self.paginate.return_value = [{"Endpoints": [{"EndpointName": "a"}, {"EndpointName": "b"}]}]
        described = {"EndpointStatus": "InService", "EndpointConfigName": "a"}
        self.client.describe_endpoint.side_effect = [
            described,
            self._client_error("ValidationException"),
        ]
        self.client.describe_endpoint_config.return_value = {
            "ProductionVariants": [
                {
                    "VariantName": "AllTraffic",
                    "ModelName": "m",
                    "ServerlessConfig": {"MemorySizeInMB": 2048},
                }
            ]
        }
        self.assertEqual(
            ModelBuilder.list_shadow_eligibility(sagemaker_session=self.session),
            [("a", "not eligible: serverless"), ("b", "not checked: ValidationException")],
        )


class ShadowEndpointTestCase(unittest.TestCase):
    """An endpoint serving a shadow deployment, through a mocked SageMaker client."""

    SHADOW_CONFIG = "qwen3-support-shadow-1791244800-1a2b"

    def setUp(self):
        self.session = Mock()
        self.session.sagemaker_config = {}
        self.client = self.session.sagemaker_client
        self.client.describe_endpoint_config.return_value = {"EndpointConfigName": "qwen3-support"}
        for target in (
            "sagemaker.core.telemetry.telemetry_logging._send_telemetry_request",
            "sagemaker.core.helper.session_helper.time.sleep",
        ):
            patcher = patch(target)
            patcher.start()
            self.addCleanup(patcher.stop)

    @classmethod
    def _described(cls, config=None, status="InService", shadow=True, **fields):
        described = {
            "EndpointName": "qwen3-support",
            "EndpointStatus": status,
            "EndpointConfigName": config or cls.SHADOW_CONFIG,
            "ProductionVariants": [{"VariantName": "AllTraffic"}],
            **fields,
        }
        if shadow:
            described["ShadowProductionVariants"] = [{"VariantName": "shadow-1"}]
        return described


class RemoveShadowTest(ShadowEndpointTestCase):
    """ModelBuilder.remove_shadow() returns an endpoint to its pre-shadow configuration."""

    def _remove(self, wait=False):
        ModelBuilder.remove_shadow(
            "qwen3-support",
            self.SHADOW_CONFIG,
            "qwen3-support",
            sagemaker_session=self.session,
            wait=wait,
        )

    def test_refuses_an_endpoint_that_is_not_serving_the_shadow(self):
        for case, described, current in (
            ("not InService", self._described(status="Updating"), self.SHADOW_CONFIG),
            (
                "another config",
                self._described(config="qwen3-support-shadow-2"),
                "qwen3-support-shadow-2",
            ),
            ("no shadow variant", self._described(shadow=False), self.SHADOW_CONFIG),
        ):
            with self.subTest(case=case):
                self.client.describe_endpoint.return_value = described
                with self.assertRaises(ValueError) as raised:
                    self._remove()
                message = str(raised.exception)
                self.assertIn(f"endpoint config '{current}'", message)
                self.assertIn(
                    "Another shadow deployment or a promotion may have changed the " "endpoint",
                    message,
                )
                self.client.update_endpoint.assert_not_called()

    def test_refuses_when_the_previous_config_is_gone(self):
        self.client.describe_endpoint.return_value = self._described()
        self.client.describe_endpoint_config.side_effect = ClientError(
            {
                "Error": {
                    "Code": "ValidationException",
                    "Message": "Could not find endpoint configuration",
                }
            },
            "DescribeEndpointConfig",
        )
        with self.assertRaisesRegex(
            ValueError, "'qwen3-support' of endpoint 'qwen3-support' " "does not exist"
        ):
            self._remove()
        self.client.describe_endpoint_config.assert_called_once_with(
            EndpointConfigName="qwen3-support"
        )
        self.client.update_endpoint.assert_not_called()

    def test_update_retains_variants_and_any_deployment_config(self):
        guardrails = {"AutoRollbackConfiguration": {"Alarms": [{"AlarmName": "qwen3-5xx"}]}}
        for described, expected in (
            (self._described(), dict(RetainAllVariantProperties=True)),
            (
                self._described(LastDeploymentConfig=guardrails),
                dict(RetainAllVariantProperties=True, RetainDeploymentConfig=True),
            ),
        ):
            with self.subTest(expected=expected):
                self.client.update_endpoint.reset_mock()
                self.client.describe_endpoint.return_value = described
                self._remove()
                self.client.update_endpoint.assert_called_once_with(
                    EndpointName="qwen3-support", EndpointConfigName="qwen3-support", **expected
                )

    def test_without_wait_returns_after_submitting_the_update(self):
        self.client.describe_endpoint.return_value = self._described()
        self._remove()
        self.client.update_endpoint.assert_called_once()
        self.client.describe_endpoint.assert_called_once_with(EndpointName="qwen3-support")

    def test_wait_returns_once_the_endpoint_is_back_on_the_previous_config(self):
        self.client.describe_endpoint.side_effect = [
            self._described(),
            self._described(status="Updating"),
            self._described(config="qwen3-support", shadow=False),
        ]
        self._remove(wait=True)
        self.assertEqual(self.client.describe_endpoint.call_count, 3)

    def test_wait_raises_when_the_update_rolls_back(self):
        self.client.describe_endpoint.side_effect = [
            self._described(),
            self._described(status="Updating"),
            self._described(status="RollingBack"),
            self._described(FailureReason="Production variant failed the ping health check."),
        ]
        with self.assertRaises(RuntimeError) as raised:
            self._remove(wait=True)
        message = str(raised.exception)
        self.assertIn(
            "did not return to endpoint config 'qwen3-support' with its shadow "
            f"variants (none): it is InService on '{self.SHADOW_CONFIG}' with shadow "
            "variants (shadow-1).",
            message,
        )
        self.assertIn("Failure reason: Production variant failed the ping health check.", message)

    def test_wait_succeeds_when_the_previous_configs_shadow_comes_back(self):
        # This shadow replaced shadow-0, which the previous config still has.
        earlier_shadow = [{"VariantName": "shadow-0"}]
        self.client.describe_endpoint_config.return_value = {
            "EndpointConfigName": "qwen3-support",
            "ShadowProductionVariants": earlier_shadow,
        }
        self.client.describe_endpoint.side_effect = [
            self._described(),
            self._described(status="Updating"),
            self._described(
                config="qwen3-support", shadow=False, ShadowProductionVariants=earlier_shadow
            ),
        ]
        self._remove(wait=True)
        self.client.update_endpoint.assert_called_once()

    def test_wait_raises_when_other_shadow_variants_come_back(self):
        self.client.describe_endpoint_config.return_value = {
            "EndpointConfigName": "qwen3-support",
            "ShadowProductionVariants": [{"VariantName": "shadow-0"}],
        }
        for case, back, names in (
            ("another shadow", self._described(config="qwen3-support"), "shadow-1"),
            ("no shadow", self._described(config="qwen3-support", shadow=False), "none"),
        ):
            with self.subTest(case=case):
                self.client.describe_endpoint.side_effect = [self._described(), back]
                with self.assertRaises(RuntimeError) as raised:
                    self._remove(wait=True)
                self.assertEqual(
                    str(raised.exception),
                    "Endpoint 'qwen3-support' did not return to endpoint config 'qwen3-support' "
                    "with its shadow variants (shadow-0): it is InService on 'qwen3-support' "
                    f"with shadow variants ({names}).",
                )

    def test_wait_polls_the_shadow_removal_status(self):
        self.client.describe_endpoint.return_value = self._described()
        with patch.object(
            ModelBuilder,
            "_shadow_removal_status",
            side_effect=[
                ("in_progress", "Updating"),
                ("complete", "InService on 'qwen3-support' with shadow variants (none)"),
            ],
        ) as status:
            self._remove(wait=True)
        self.assertEqual(status.call_count, 2)
        status.assert_called_with("qwen3-support", "qwen3-support", self.session)

    def test_wait_raises_from_the_failed_status(self):
        self.client.describe_endpoint.return_value = self._described()
        for detail, ending in (
            (f"InService on '{self.SHADOW_CONFIG}' with shadow variants (shadow-1)", "."),
            (
                "Failed on 'qwen3-support' with shadow variants (none). Failure reason: capacity.",
                "",
            ),
        ):
            with self.subTest(detail=detail):
                with patch.object(
                    ModelBuilder, "_shadow_removal_status", return_value=("failed", detail)
                ):
                    with self.assertRaises(RuntimeError) as raised:
                        self._remove(wait=True)
                self.assertEqual(
                    str(raised.exception),
                    "Endpoint 'qwen3-support' did not return to endpoint config 'qwen3-support' "
                    f"with its shadow variants (none): it is {detail}{ending}",
                )

    def test_uses_a_default_session(self):
        with (
            patch("sagemaker.serve.model_builder.Session") as default_session,
            patch(
                "sagemaker.core.telemetry.telemetry_logging._get_default_sagemaker_session",
                return_value=self.session,
            ),
        ):
            client = default_session.return_value.sagemaker_client
            client.describe_endpoint.return_value = self._described()
            ModelBuilder.remove_shadow("qwen3-support", self.SHADOW_CONFIG, "qwen3-support")
        client.update_endpoint.assert_called_once()
        self.client.update_endpoint.assert_not_called()


class ShadowRemovalStatusTest(ShadowEndpointTestCase):
    """ModelBuilder.shadow_removal_status() reports how far a shadow removal has got."""

    def _status(self, *described, previous_shadows=()):
        self.client.describe_endpoint.side_effect = list(described)
        self.client.describe_endpoint_config.return_value = {
            "EndpointConfigName": "qwen3-support",
            "ShadowProductionVariants": [{"VariantName": n} for n in previous_shadows],
        }
        return ModelBuilder.shadow_removal_status(
            "qwen3-support", "qwen3-support", sagemaker_session=self.session
        )

    def test_complete(self):
        self.assertEqual(
            self._status(self._described(config="qwen3-support", shadow=False)),
            ("complete", "InService on 'qwen3-support' with shadow variants (none)"),
        )
        self.client.describe_endpoint_config.assert_called_once_with(
            EndpointConfigName="qwen3-support"
        )

    def test_complete_when_the_previous_configs_shadow_is_back(self):
        back = self._described(
            config="qwen3-support",
            shadow=False,
            ShadowProductionVariants=[{"VariantName": "shadow-0"}],
        )
        self.assertEqual(
            self._status(back, previous_shadows=["shadow-0"]),
            ("complete", "InService on 'qwen3-support' with shadow variants (shadow-0)"),
        )

    def test_in_progress(self):
        for status in ("Creating", "Updating", "SystemUpdating", "RollingBack"):
            with self.subTest(status=status):
                self.assertEqual(
                    self._status(self._described(status=status)), ("in_progress", status)
                )
        self.client.describe_endpoint_config.assert_not_called()

    def test_failed(self):
        for case, described, previous_shadows, detail in (
            (
                "rolled back",
                self._described(FailureReason="Production variant failed the ping health check."),
                (),
                f"InService on '{self.SHADOW_CONFIG}' with shadow variants (shadow-1). Failure "
                "reason: Production variant failed the ping health check.",
            ),
            (
                "another shadow on the previous config",
                self._described(config="qwen3-support"),
                ["shadow-0"],
                "InService on 'qwen3-support' with shadow variants (shadow-1)",
            ),
            (
                "the previous config's shadow is missing",
                self._described(config="qwen3-support", shadow=False),
                ["shadow-0"],
                "InService on 'qwen3-support' with shadow variants (none)",
            ),
            (
                "failed",
                self._described(
                    status="Failed", config="qwen3-support", shadow=False, FailureReason="capacity"
                ),
                (),
                "Failed on 'qwen3-support' with shadow variants (none). Failure reason: "
                "capacity",
            ),
        ):
            with self.subTest(case=case):
                self.assertEqual(
                    self._status(described, previous_shadows=previous_shadows), ("failed", detail)
                )


class NovaTracingTest(unittest.TestCase):
    def test_nova_endpoint_config_gets_the_tracing_config(self):
        session = Mock()
        session.boto_region_name = "us-west-2"
        session.config = {}
        session.sagemaker_config = {}
        builder = ModelBuilder(
            model=Mock(spec=TrainingJob),
            role_arn=ROLE,
            sagemaker_session=session,
            instance_type="ml.g6.48xlarge",
        )
        builder.built_model = Mock()
        builder.built_model.model_name = "nova-lite"
        model_package = Mock()
        model_package.inference_specification.containers = [Mock()]
        model_package.inference_specification.containers[0].base_model.hub_content_name = "nova"
        model_package.inference_specification.containers[0].base_model.recipe_name = None
        tracing = TracingConfig(enable_tracing=True, initial_sampling_percentage=100)
        with (
            patch.object(builder, "_fetch_model_package", return_value=model_package),
            patch.object(EndpointConfig, "create") as config_create,
            patch.object(Endpoint, "create", return_value=Mock()),
        ):
            builder._deploy_nova_model(endpoint_name="nova-ep", wait=False, tracing_config=tracing)
        self.assertIs(config_create.call_args[1]["tracing_config"], tracing)


class JumpStartTracingTest(unittest.TestCase):
    """deploy(tracing_config=..., tags=...) reaches the new endpoint config for JumpStart models."""

    def _deploy(self, endpoint_type, exists=False, tags=None, tracing=None):
        from sagemaker.core.inference_config import ResourceRequirements
        from sagemaker.core.jumpstart.configs import JumpStartConfig
        from sagemaker.core.training.configs import Compute
        from sagemaker.serve.mode.function_pointers import Mode

        session = Mock()
        session.boto_region_name = "us-west-2"
        session.endpoint_in_service_or_not = Mock(return_value=exists)
        session.sagemaker_config = {}
        session.settings.include_jumpstart_tags = False
        session._append_sagemaker_config_tags = Mock(return_value=[])
        with patch("sagemaker.serve.model_builder._retrieve_model_deploy_kwargs", return_value={}):
            builder = ModelBuilder.from_jumpstart_config(
                jumpstart_config=JumpStartConfig(
                    model_id="meta-textgenerationneuron-llama-2-7b", model_version="1.0.0"
                ),
                role_arn=ROLE,
                compute=Compute(instance_type="ml.inf2.xlarge"),
                sagemaker_session=session,
            )
        builder.built_model = Mock()
        builder.built_model.model_name = "llama"
        builder.model_server = None
        builder.mode = Mode.SAGEMAKER_ENDPOINT
        builder.inference_component_name = None
        if tracing is None:
            tracing = TracingConfig(enable_tracing=True, initial_sampling_percentage=100)
        with (
            patch("sagemaker.serve.model_builder.Endpoint.get"),
            patch(
                "sagemaker.serve.model_builder.session_helper.production_variant",
                return_value={"VariantName": "AllTraffic"},
            ),
        ):
            builder.deploy(
                endpoint_name="llama-ep",
                instance_type="ml.inf2.xlarge",
                initial_instance_count=1,
                endpoint_type=endpoint_type,
                tracing_config=tracing,
                wait=False,
                resources=ResourceRequirements(requests={"memory": 1024, "copies": 1}),
                **({"tags": tags} if tags else {}),
            )
        return session

    def test_model_based_endpoint_config_gets_the_tracing_config(self):
        session = self._deploy(EndpointType.MODEL_BASED)
        self.assertEqual(
            session.endpoint_from_production_variants.call_args[1]["tracing_config_dict"],
            {"EnableTracing": True, "InitialSamplingPercentage": 100},
        )

    def test_model_based_endpoint_config_gets_disabled_tracing(self):
        tracing = TracingConfig(enable_tracing=False, initial_sampling_percentage=0)
        session = self._deploy(EndpointType.MODEL_BASED, tracing=tracing)
        self.assertEqual(
            session.endpoint_from_production_variants.call_args[1]["tracing_config_dict"],
            {"EnableTracing": False, "InitialSamplingPercentage": 0},
        )

    def test_lowercase_tags_reach_the_endpoint_config_as_key_value(self):
        session = self._deploy(EndpointType.MODEL_BASED, tags=[{"key": "team", "value": "ml"}])
        self.assertEqual(
            session.endpoint_from_production_variants.call_args[1]["tags"],
            [{"Key": "team", "Value": "ml"}],
        )

    def test_inference_component_endpoint_config_gets_the_tracing_config(self):
        session = self._deploy(EndpointType.INFERENCE_COMPONENT_BASED)
        self.assertEqual(
            session.endpoint_from_production_variants.call_args[1]["tracing_config_dict"],
            {"EnableTracing": True, "InitialSamplingPercentage": 100},
        )

    def test_existing_inference_component_endpoint_keeps_its_tracing(self):
        with patch("sagemaker.serve.model_builder.logger") as logger:
            session = self._deploy(EndpointType.INFERENCE_COMPONENT_BASED, exists=True)
        session.endpoint_from_production_variants.assert_not_called()
        self.assertTrue(
            any("tracing stays as it is" in str(c[0][0]) for c in logger.warning.call_args_list)
        )


if __name__ == "__main__":
    unittest.main()
