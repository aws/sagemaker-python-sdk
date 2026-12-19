"""Unit tests for deploy(fallback_instance_types=...): instance pools on a single-model endpoint."""

import re
import unittest
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError

from sagemaker.core.enums import EndpointType
from sagemaker.core.inference_config import ResourceRequirements
from sagemaker.core.resources import (
    Endpoint,
    EndpointConfig,
    InferenceComponent,
    Model,
    TrainingJob,
)
from sagemaker.core.shapes import ContainerDefinition, InstancePool, VpcConfig
from sagemaker.serve.mode.function_pointers import Mode
from sagemaker.serve.model_builder import (
    ModelBuilder,
    _fallback_container,
    _instance_pools,
    _instance_type_marker,
    _unique_marked_name,
)

ROLE = "arn:aws:iam::123456789012:role/SageMakerRole"
# A fallback's model is named after the variant's model, with the fallback's instance type as a
# marker and unique_name_from_base's unique suffix.
UNIQUE = r"-\d{10}-[0-9a-f]{4}"
# SageMaker's pattern for model names.
SAGEMAKER_NAME = r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$"
LONG_NAME = "qwen3-8b-instruct-support-tickets-lora-r16-alpha32-2026-10-06-1"


def _not_found(*args, **kwargs):
    raise ClientError({"Error": {"Code": "ValidationException"}}, "DescribeEndpoint")


def _session():
    session = Mock(boto_region_name="us-west-2", config={}, sagemaker_config={})
    session.settings.include_jumpstart_tags = False
    session._append_sagemaker_config_tags = Mock(return_value=[])
    return session


def _assert_nothing_created(test, builder, creates):
    """Assert that a refused deployment made none of the ``creates`` calls and no pool model."""
    for create in creates:
        create.assert_not_called()
    test.assertFalse(builder.instance_pool_model_names)


class _FakeModels:
    """Model.get and Model.create over an in-memory set of models."""

    def __init__(self, model):
        self.models = {model.model_name: model}

    def get(self, model_name, **kwargs):
        return self.models[model_name]

    def create(self, region=None, tags=None, **create):
        self.models[create["model_name"]] = Model(**create)
        return Mock(model_name=create["model_name"])


class InstancePoolHelpersTest(unittest.TestCase):
    def test_marked_names_keep_their_marker_within_63_characters(self):
        for instance_type, marker in (
            ("ml.g5.12xlarge", "-g5-12xlarge"),
            ("ml.p4de.24xlarge", "-p4de-24xlarge"),
            ("ml.trn1n.32xlarge", "-trn1n-32xlarge"),
        ):
            with self.subTest(instance_type=instance_type):
                self.assertEqual(_instance_type_marker(instance_type), marker)
                name = _unique_marked_name(LONG_NAME, marker)
                self.assertLessEqual(len(name), 63)
                self.assertRegex(name, SAGEMAKER_NAME)
                self.assertRegex(name, rf"^qwen3-8b-instruct-.*{marker}{UNIQUE}$")

    def test_fallback_container(self):
        image, env = _fallback_container(
            "lmi:g6e",
            {"TP": "1", "DTYPE": "fp16", "MAX_LEN": "8192", "USER": "x"},
            "lmi:g6e",
            {"TP": "1", "DTYPE": "fp16", "MAX_LEN": "32768"},
            "lmi:g5",
            {"TP": "4", "MAX_LEN": "16384", "BATCH": "vllm"},
        )
        # The image came from the primary's hosting config, so the fallback's replaces it.
        self.assertEqual(image, "lmi:g5")
        # A key with the primary config's value becomes the fallback's (TP) or is dropped (DTYPE);
        # a user override (MAX_LEN) and a user-only key (USER) are kept; BATCH is added.
        self.assertEqual(env, {"TP": "4", "MAX_LEN": "8192", "USER": "x", "BATCH": "vllm"})
        # An image the user supplied is kept on every pool.
        self.assertEqual(
            _fallback_container("custom:1", {}, "lmi:g6e", {}, "lmi:g5", {}), ("custom:1", {})
        )

    def test_instance_pools(self):
        name = "qwen3-06b-g5-12xlarge-1791244800-1a2b"
        overrides = {"ml.g5.12xlarge": name, "ml.g6e.4xlarge": None}
        self.assertEqual(
            _instance_pools("ml.g6e.2xlarge", overrides),
            [
                InstancePool(instance_type="ml.g6e.2xlarge", priority=1),
                InstancePool(instance_type="ml.g5.12xlarge", priority=2, model_name_override=name),
                InstancePool(instance_type="ml.g6e.4xlarge", priority=3),
            ],
        )
        self.assertEqual(
            _instance_pools("ml.g6e.2xlarge", overrides, as_dicts=True),
            [
                {"InstanceType": "ml.g6e.2xlarge", "Priority": 1},
                {"InstanceType": "ml.g5.12xlarge", "Priority": 2, "ModelNameOverride": name},
                {"InstanceType": "ml.g6e.4xlarge", "Priority": 3},
            ],
        )


class JumpStartInstancePoolsTest(unittest.TestCase):
    """A JumpStart model's fallbacks get JumpStart's hosting configuration per instance type."""

    PRIMARY = "ml.g6e.2xlarge"
    LMI = "763104351884.dkr.ecr.us-west-2.amazonaws.com/djl-inference:0.33.0-lmi15.0.0-cu128"
    G6E_ENV = {"OPTION_TENSOR_PARALLEL_DEGREE": "1", "OPTION_MAX_MODEL_LEN": "32768"}
    G5_ENV = {"OPTION_TENSOR_PARALLEL_DEGREE": "4", "OPTION_MAX_MODEL_LEN": "16384"}

    def setUp(self):
        from sagemaker.core.jumpstart.configs import JumpStartConfig
        from sagemaker.core.training.configs import Compute

        self.init_kwargs = {
            self.PRIMARY: Mock(image_uri=self.LMI, env=dict(self.G6E_ENV)),
            "ml.g6e.4xlarge": Mock(image_uri=self.LMI, env=dict(self.G6E_ENV)),
            "ml.g5.12xlarge": Mock(image_uri="lmi:g5", env=dict(self.G5_ENV)),
        }
        with patch(
            "sagemaker.serve.model_builder._retrieve_model_deploy_kwargs",
            return_value={"model_data_download_timeout": 600},
        ):
            self.builder = ModelBuilder.from_jumpstart_config(
                jumpstart_config=JumpStartConfig(
                    model_id="huggingface-reasoning-qwen3-06b", model_version="1.0.0"
                ),
                role_arn=ROLE,
                compute=Compute(instance_type=self.PRIMARY),
                sagemaker_session=_session(),
            )
        self.builder.model_name = "qwen3-06b"
        self.builder.built_model = Mock(model_name="qwen3-06b")
        # As build() leaves it: JumpStart's image, not the caller's.
        self.builder.image_uri, self.builder._is_custom_image_uri = self.LMI, False
        self.builder.model_server = None
        self.builder.mode = Mode.SAGEMAKER_ENDPOINT
        self.builder.inference_component_name = None
        self.builder.sagemaker_session.endpoint_in_service_or_not.return_value = False
        self.models = _FakeModels(
            Model(
                model_name="qwen3-06b",
                primary_container=ContainerDefinition(
                    image=self.LMI,
                    environment={**self.G6E_ENV, "HF_MODEL_ID": "/opt/ml/model"},
                    model_data_url="s3://jumpstart/qwen3-06b/",
                ),
                execution_role_arn=ROLE,
                enable_network_isolation=True,
            )
        )

    def _deploy(self, **kwargs):
        session = self.builder.sagemaker_session
        with patch.object(
            ModelBuilder, "_resolve_model_source_id", return_value=None
        ), patch.object(ModelBuilder, "_is_jumpstart_model_id", return_value=True), patch(
            "sagemaker.core.jumpstart.factory.utils.get_init_kwargs",
            side_effect=self._get_init_kwargs,
        ) as get_init_kwargs, patch.object(
            ModelBuilder, "_deploy", autospec=True, side_effect=ModelBuilder._deploy
        ) as deploy, patch.object(
            Model, "get", side_effect=self.models.get
        ), patch.object(
            Model, "create", side_effect=self.models.create
        ) as model_create, patch(
            "sagemaker.serve.model_builder.Endpoint.get"
        ):
            self.calls = dict(get_init_kwargs=get_init_kwargs, deploy=deploy)
            self.builder.deploy(
                endpoint_name="qwen3-ep",
                instance_type=self.PRIMARY,
                initial_instance_count=1,
                wait=False,
                **kwargs,
            )
        (variant,) = session.endpoint_from_production_variants.call_args[1]["production_variants"]
        return variant, model_create

    def _get_init_kwargs(self, instance_type, image_uri=None, **init):
        """JumpStart's init kwargs for ``instance_type``; a given image is kept, as JumpStart does."""
        init_kwargs = self.init_kwargs[instance_type]
        if image_uri:
            init_kwargs.image_uri = image_uri
        return init_kwargs

    def test_pools_reach_the_endpoint_config_without_an_instance_type(self):
        # Callers feature-detect the attribute; deploy() resets an earlier deployment's names.
        self.assertIsNone(ModelBuilder.instance_pool_model_names)
        self.builder.instance_pool_model_names = {"ml.g5.2xlarge": "from-an-earlier-deploy"}
        variant, model_create = self._deploy(
            fallback_instance_types=("ml.g5.12xlarge", "ml.g6e.4xlarge"),
            variant_instance_provision_timeout_in_seconds=900,
            tags=[{"Key": "team", "Value": "ml"}],
        )
        # Only the fallback whose container differs gets a model of its own.
        (create,) = (c[1] for c in model_create.call_args_list)
        name = create["model_name"]
        self.assertRegex(name, rf"^qwen3-06b-g5-12xlarge{UNIQUE}$")
        self.assertEqual(self.builder.instance_pool_model_names, {"ml.g5.12xlarge": name})
        self.assertNotIn("InstanceType", variant)
        self.assertEqual(variant["ModelName"], "qwen3-06b")
        self.assertEqual(
            variant["InstancePools"],
            [
                {"InstanceType": "ml.g6e.2xlarge", "Priority": 1},
                {"InstanceType": "ml.g5.12xlarge", "Priority": 2, "ModelNameOverride": name},
                {"InstanceType": "ml.g6e.4xlarge", "Priority": 3},
            ],
        )
        self.assertEqual(variant["VariantInstanceProvisionTimeoutInSeconds"], 900)
        # The variant keeps its own settings, such as the model download timeout.
        self.assertEqual(variant["ModelDataDownloadTimeoutInSeconds"], 600)
        container = create["primary_container"]
        self.assertEqual(
            (container.image, container.environment, container.model_data_url),
            (
                "lmi:g5",
                {**self.G5_ENV, "HF_MODEL_ID": "/opt/ml/model"},
                "s3://jumpstart/qwen3-06b/",
            ),
        )
        self.assertEqual(
            (
                create["execution_role_arn"],
                create["enable_network_isolation"],
                create["tags"],
                create["region"],
            ),
            (ROLE, True, [{"key": "team", "value": "ml"}], "us-west-2"),
        )
        self.assertNotIn("vpc_config", create)
        # Each instance type is resolved as build resolves the deployment's.
        lookups = [c[1] for c in self.calls["get_init_kwargs"].call_args_list]
        self.assertEqual(
            [(c["instance_type"], c["model_id"], c["model_version"]) for c in lookups],
            [
                (t, "huggingface-reasoning-qwen3-06b", "1.0.0")
                for t in (self.PRIMARY, "ml.g5.12xlarge", "ml.g6e.4xlarge")
            ],
        )
        # The fallback kwargs are popped and do not reach the deployment paths.
        popped = {"fallback_instance_types", "variant_instance_provision_timeout_in_seconds"}
        self.assertFalse(popped & set(self.calls["deploy"].call_args[1]))

    def test_an_inference_component_deploy_ignores_the_fallbacks(self):
        variant, model_create = self._deploy(
            fallback_instance_types=["ml.g5.12xlarge"],
            endpoint_type=EndpointType.INFERENCE_COMPONENT_BASED,
            resources=ResourceRequirements(requests={"memory": 1024, "copies": 1}),
        )
        self.assertEqual(variant["InstanceType"], self.PRIMARY)
        self.assertNotIn("InstancePools", variant)
        model_create.assert_not_called()
        self.calls["get_init_kwargs"].assert_not_called()
        self.assertEqual(self.builder.instance_pool_model_names, {})

    def test_a_fallback_without_an_image_raises_before_creating_a_model(self):
        self.init_kwargs["ml.g7.12xlarge"] = Mock(image_uri=None, env={}, config_name="lmi")
        with self.assertRaisesRegex(ValueError, "fallback instance type 'ml.g7.12xlarge'"):
            # ml.g5.12xlarge, which needs a model of its own, comes first.
            self._deploy(fallback_instance_types=("ml.g5.12xlarge", "ml.g7.12xlarge"))
        self.assertEqual(list(self.models.models), ["qwen3-06b"])

    def test_a_caller_image_serves_a_fallback_without_an_image(self):
        self.builder.image_uri, self.builder._is_custom_image_uri = "my-image", True
        self.models.models["qwen3-06b"].primary_container.image = "my-image"
        self.init_kwargs["ml.g7.12xlarge"] = Mock(image_uri=None, env=dict(self.G5_ENV))
        variant, model_create = self._deploy(fallback_instance_types=["ml.g7.12xlarge"])
        lookups = self.calls["get_init_kwargs"].call_args_list
        self.assertEqual([c[1]["image_uri"] for c in lookups], ["my-image", "my-image"])
        (create,) = (c[1] for c in model_create.call_args_list)
        self.assertEqual(create["primary_container"].image, "my-image")
        self.assertEqual(variant["ModelName"], "qwen3-06b")


class FineTunedInstancePoolsTest(unittest.TestCase):
    """A fine-tuned model's fallbacks get its recipe's hosting config per instance type."""

    MERGED = "s3://bucket/job/output/model/checkpoints/hf_merged/"
    BUILT = "s3://bucket/job/output/model/"

    def setUp(self):
        session = _session()
        # The merged weights are in S3.
        self.s3 = session.boto_session.client.return_value
        self.s3.list_objects_v2.return_value = {"KeyCount": 1}
        job = Mock(spec=TrainingJob, serverless_job_config=Mock(), model_package_config=Mock())
        self.builder = ModelBuilder(
            model=job,
            role_arn=ROLE,
            sagemaker_session=session,
            image_uri="hosting-image:latest",
            instance_type="ml.g5.2xlarge",
        )
        # Build applied the Default config's environment over the user's.
        self.builder.env_vars = {"SM_NUM_GPUS": "1", "LOG_LEVEL": "debug"}
        self.builder.built_model = Mock(model_name="qwen3-support")
        self.builder._adapter_s3_uri = "s3://bucket/job/output/model/checkpoints/hf/"
        self.configs = [
            # The Default config offers the deployment's instance type and ml.g5.4xlarge.
            {
                "Profile": "Default",
                "InstanceType": "ml.g5.2xlarge",
                "SupportedInstanceTypes": ["ml.g5.4xlarge"],
                "EcrAddress": "hosting-image:latest",
                "Environment": {"SM_NUM_GPUS": "1"},
            },
            {
                "InstanceType": "ml.g5.12xlarge",
                "EcrAddress": "hosting-image:latest",
                "Environment": {"SM_NUM_GPUS": "4"},
            },
            {
                "InstanceType": "ml.g6e.2xlarge",
                "EcrAddress": "hosting-image-g6e:latest",
                "Environment": {"SM_NUM_GPUS": "1"},
            },
        ]
        # A fine-tuned model is built with one container in Containers.
        self.models = _FakeModels(
            Model(
                model_name="qwen3-support",
                containers=[
                    ContainerDefinition(
                        image="hosting-image:latest",
                        environment=dict(self.builder.env_vars),
                        model_data_source={
                            "s3_data_source": {
                                "s3_uri": self.BUILT,
                                "s3_data_type": "S3Prefix",
                                "compression_type": "None",
                            }
                        },
                    )
                ],
                execution_role_arn=ROLE,
                vpc_config=VpcConfig(security_group_ids=["sg-1"], subnets=["subnet-1"]),
            )
        )

    def _deploy(self, peft="LORA", **kwargs):
        model_package = Mock()
        model_package.inference_specification.containers = [Mock()]
        model_package.inference_specification.containers[0].base_model.recipe_name = "recipe-lora"
        endpoint = Mock()
        with patch.object(
            ModelBuilder, "_resolve_model_source_id", return_value=None
        ), patch.object(self.builder, "_is_model_customization", return_value=True), patch.object(
            self.builder, "_fetch_model_package", return_value=model_package
        ), patch.object(
            self.builder, "_fetch_peft", return_value=peft
        ), patch.object(
            self.builder, "_is_nova_model", return_value=False
        ), patch.object(
            self.builder, "_resolve_recipe_hosting_configs", return_value=self.configs
        ), patch(
            "sagemaker.serve.utils.model_package_utils.is_restricted_model_package",
            return_value=False,
        ), patch.object(
            Model, "get", side_effect=self.models.get
        ), patch.object(
            Model, "create", side_effect=self.models.create
        ) as model_create, patch.object(
            EndpointConfig, "create"
        ) as config_create, patch.object(
            Endpoint, "get", side_effect=_not_found
        ), patch.object(
            Endpoint, "create", return_value=endpoint
        ) as endpoint_create, patch.object(
            InferenceComponent, "create"
        ) as ic_create:
            # Recorded before the call so that tests of a refused deployment can inspect them.
            self.creates = [
                model_create,
                config_create,
                endpoint_create,
                ic_create,
                endpoint.update,
                self.s3.list_objects_v2,
            ]
            self.builder.deploy(endpoint_name="qwen3-support", wait=False, **kwargs)
        (variant,) = config_create.call_args[1]["production_variants"]
        return variant, [c[1] for c in model_create.call_args_list]

    def test_lora_fallback_from_another_config_gets_a_model_of_the_merged_weights(self):
        variant, (merged, fallback) = self._deploy(
            endpoint_type=EndpointType.MODEL_BASED,
            fallback_instance_types=["ml.g5.12xlarge", "ml.g5.4xlarge"],
            variant_instance_provision_timeout_in_seconds=1800,
            tags={"team": "ml"},
        )
        self.assertRegex(merged["model_name"], rf"^qwen3-support-merged{UNIQUE}$")
        # Named after the merged model, shortened to keep the marker within 63 characters.
        name = fallback["model_name"]
        self.assertRegex(name, rf"^{re.escape(merged['model_name'][:35])}-g5-12xlarge{UNIQUE}$")
        self.assertEqual(len(name), 63)
        self.assertEqual(self.builder.instance_pool_model_names, {"ml.g5.12xlarge": name})
        # The fallback's model copies the merged model, with the other config's environment.
        container = fallback["primary_container"]
        self.assertEqual(
            (
                container.image,
                container.environment,
                container.model_data_source.s3_data_source.s3_uri,
            ),
            ("hosting-image:latest", {"SM_NUM_GPUS": "4", "LOG_LEVEL": "debug"}, self.MERGED),
        )
        self.assertEqual(
            (fallback["execution_role_arn"], fallback["tags"]),
            (ROLE, [{"key": "team", "value": "ml"}]),
        )
        self.assertEqual(variant.model_name, self.builder.merged_model_name)
        self.assertEqual(
            variant.instance_pools,
            [
                InstancePool(instance_type="ml.g5.2xlarge", priority=1),
                InstancePool(instance_type="ml.g5.12xlarge", priority=2, model_name_override=name),
                InstancePool(instance_type="ml.g5.4xlarge", priority=3),
            ],
        )
        self.assertEqual(variant.variant_instance_provision_timeout_in_seconds, 1800)
        self.assertNotIsInstance(variant.instance_type, str)

    def test_full_fine_tune_fallback_copies_the_built_model(self):
        variant, (create,) = self._deploy(
            peft=None,
            endpoint_type=EndpointType.MODEL_BASED,
            fallback_instance_types=["ml.g6e.2xlarge"],
        )
        self.assertRegex(create["model_name"], rf"^qwen3-support-g6e-2xlarge{UNIQUE}$")
        (container,) = create["containers"]
        self.assertEqual(
            (
                container.image,
                container.environment,
                container.model_data_source.s3_data_source.s3_uri,
            ),
            ("hosting-image-g6e:latest", {"SM_NUM_GPUS": "1", "LOG_LEVEL": "debug"}, self.BUILT),
        )
        self.assertEqual(create["vpc_config"].security_group_ids, ["sg-1"])
        self.assertNotIn("enable_network_isolation", create)
        self.assertEqual(variant.model_name, "qwen3-support")
        self.assertEqual(variant.instance_pools[1].model_name_override, create["model_name"])

    def test_a_fallback_offered_by_the_applied_config_gets_no_model(self):
        variant, creates = self._deploy(
            peft=None,
            endpoint_type=EndpointType.MODEL_BASED,
            fallback_instance_types=["ml.g5.4xlarge"],
        )
        self.assertEqual((creates, self.builder.instance_pool_model_names), ([], {}))
        self.assertEqual(
            variant.instance_pools,
            [
                InstancePool(instance_type="ml.g5.2xlarge", priority=1),
                InstancePool(instance_type="ml.g5.4xlarge", priority=2),
            ],
        )

    def test_a_fallback_offered_by_no_config_falls_back_to_the_applied_config(self):
        # An instance type published by no hosting config is no longer refused: it is served with
        # the applied (Default) config, mirroring _select_recipe_hosting_config's primary path.
        # The applied config here is the base model's own container, so the fallback reuses the
        # base model (no ModelNameOverride) rather than getting a distinct one.
        with self.assertLogs("sagemaker", level="WARNING") as logs:
            variant, creates = self._deploy(
                peft=None,
                endpoint_type=EndpointType.MODEL_BASED,
                fallback_instance_types=["ml.p5.48xlarge"],
            )
        self.assertTrue(
            any(
                "ml.p5.48xlarge does not match any published hosting config" in m
                for m in logs.output
            )
        )
        self.assertEqual((creates, self.builder.instance_pool_model_names), ([], {}))
        self.assertEqual(
            variant.instance_pools,
            [
                InstancePool(instance_type="ml.g5.2xlarge", priority=1),
                InstancePool(instance_type="ml.p5.48xlarge", priority=2),
            ],
        )

    def test_a_fallback_offered_by_several_configs_is_refused(self):
        long_context = {
            "Profile": "LongContext",
            "InstanceType": "ml.g5.12xlarge",
            "EcrAddress": "hosting-image:latest",
            "Environment": {"SM_NUM_GPUS": "4", "MAX_LEN": "65536"},
        }
        message = (
            r"'ml.g5.12xlarge' matches 2 published hosting configs .* "
            r"\(\['ml.g5.12xlarge', 'LongContext'\]\)"
        )
        with patch.object(self, "configs", self.configs + [long_context]):
            with self.assertRaisesRegex(ValueError, message):
                self._deploy(
                    endpoint_type=EndpointType.MODEL_BASED,
                    fallback_instance_types=["ml.g5.12xlarge"],
                )
            _assert_nothing_created(self, self.builder, self.creates)


class NovaInstancePoolsTest(unittest.TestCase):
    """A Nova model's fallbacks get Nova's hosting config per instance type."""

    IMAGE = "176779409107.dkr.ecr.us-west-2.amazonaws.com/nova-inference-repo:SM-Inference-latest"

    def setUp(self):
        self.builder = ModelBuilder(
            model=Mock(spec=TrainingJob),
            role_arn=ROLE,
            sagemaker_session=_session(),
            instance_type="ml.g5.24xlarge",
        )
        self.builder.built_model = Mock(model_name="nova-micro")
        self.model_package = Mock()
        self.model_package.inference_specification.containers = [Mock()]
        base_model = self.model_package.inference_specification.containers[0].base_model
        base_model.hub_content_name, base_model.recipe_name = "nova-textgeneration-micro", None
        self.models = _FakeModels(
            Model(
                model_name="nova-micro",
                primary_container=ContainerDefinition(
                    image=self.IMAGE,
                    environment={"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "8"},
                    model_data_url="s3://escrow/nova-micro/",
                ),
                execution_role_arn=ROLE,
                enable_network_isolation=True,
            )
        )

    def _deploy(self, **kwargs):
        with patch.object(
            ModelBuilder, "_resolve_model_source_id", return_value=None
        ), patch.object(self.builder, "_is_model_customization", return_value=True), patch.object(
            self.builder, "_is_nova_model", return_value=True
        ), patch.object(
            self.builder, "_fetch_model_package", return_value=self.model_package
        ), patch.object(
            self.builder, "_get_nova_hosting_config_from_hub_document", return_value=None
        ), patch.object(
            self.builder, "_base_model_name", return_value="nova-micro"
        ), patch.object(
            Model, "get", side_effect=self.models.get
        ), patch.object(
            Model, "create", side_effect=self.models.create
        ) as model_create, patch.object(
            EndpointConfig, "create"
        ) as config_create, patch.object(
            Endpoint, "create", return_value=Mock()
        ) as endpoint_create:
            self.creates = [model_create, config_create, endpoint_create]
            self.builder.deploy(endpoint_name="nova-ep", wait=False, **kwargs)
        (variant,) = config_create.call_args[1]["production_variants"]
        return variant, [c[1] for c in model_create.call_args_list]

    def test_a_fallback_with_another_environment_gets_a_model(self):
        variant, (create,) = self._deploy(
            fallback_instance_types=["ml.g6.12xlarge", "ml.g6.24xlarge"],
            variant_instance_provision_timeout_in_seconds=1200,
        )
        name = create["model_name"]
        self.assertRegex(name, rf"^nova-micro-g6-12xlarge{UNIQUE}$")
        container = create["primary_container"]
        self.assertEqual(
            (container.image, container.model_data_url, container.environment),
            (
                self.IMAGE,
                "s3://escrow/nova-micro/",
                {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "6"},
            ),
        )
        self.assertIs(create["enable_network_isolation"], True)
        self.assertEqual(self.builder.instance_pool_model_names, {"ml.g6.12xlarge": name})
        self.assertEqual(variant.model_name, "nova-micro")
        self.assertEqual(
            variant.instance_pools,
            [
                InstancePool(instance_type="ml.g5.24xlarge", priority=1),
                InstancePool(instance_type="ml.g6.12xlarge", priority=2, model_name_override=name),
                InstancePool(instance_type="ml.g6.24xlarge", priority=3),
            ],
        )
        self.assertEqual(variant.variant_instance_provision_timeout_in_seconds, 1200)
        self.assertNotIsInstance(variant.instance_type, str)

    def test_a_user_override_of_the_environment_is_kept_on_fallback_models(self):
        # Nova build lets the user's environment override the hosting config's.
        self.models.models["nova-micro"].primary_container.environment["MAX_CONCURRENCY"] = "4"
        variant, (create,) = self._deploy(
            fallback_instance_types=["ml.p5.48xlarge", "ml.g6.12xlarge"]
        )
        self.assertRegex(create["model_name"], rf"^nova-micro-p5-48xlarge{UNIQUE}$")
        self.assertEqual(
            create["primary_container"].environment,
            {"CONTEXT_LENGTH": "128000", "MAX_CONCURRENCY": "4"},
        )
        # ml.g6.12xlarge's config differs only in MAX_CONCURRENCY, which the user overrode, so
        # the built model serves it.
        self.assertEqual(
            self.builder.instance_pool_model_names, {"ml.p5.48xlarge": create["model_name"]}
        )
        self.assertEqual(
            variant.instance_pools[2], InstancePool(instance_type="ml.g6.12xlarge", priority=3)
        )

    def test_an_unsupported_fallback_is_refused_before_creating_anything(self):
        with self.assertRaisesRegex(
            ValueError,
            "Instance type 'ml.g4dn.12xlarge' not " "supported for 'nova-textgeneration-micro'",
        ):
            self._deploy(fallback_instance_types=["ml.g6.12xlarge", "ml.g4dn.12xlarge"])
        _assert_nothing_created(self, self.builder, self.creates)


if __name__ == "__main__":
    unittest.main()
