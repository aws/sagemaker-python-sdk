"""Unit tests for selecting a fine-tuned model's hosting configuration (deployment config)."""

import ast
import copy
import re
import unittest
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError

from sagemaker.core.enums import EndpointType
from sagemaker.core.resources import (
    Action,
    Artifact,
    Association,
    Endpoint,
    EndpointConfig,
    InferenceComponent,
    Model,
    TrainingJob,
)
from sagemaker.serve.model_builder import ModelBuilder

ROLE = "arn:aws:iam::123456789012:role/SageMakerRole"
RECIPE = "llmft_qwen3_0_dot_6b_seq4k_gpu_sft_lora"
IMAGE = "763104351884.dkr.ecr.us-west-2.amazonaws.com/djl-inference:lmi"
P5_IMAGE = "763104351884.dkr.ecr.us-west-2.amazonaws.com/djl-inference:lmi-p5"
OUTPUT = "s3://bucket/job/output/model"
IC_ARN = "arn:aws:sagemaker:us-west-2:123456789012:inference-component/qwen3-p5"


def _hosting_config(instance_type, gpus, cpus, image=IMAGE, profile=None):
    config = {
        "EcrAddress": image,
        "InstanceType": instance_type,
        "Environment": {"OPTION_TENSOR_PARALLEL_DEGREE": str(gpus), "SM_NUM_GPUS": str(gpus)},
        "ComputeResourceRequirements": {
            "MinMemoryRequiredInMb": 32768,
            "NumberOfAcceleratorDevicesRequired": gpus,
            "NumberOfCpuCoresRequired": cpus,
        },
    }
    if profile:
        config["Profile"] = profile
    return config


# The shape of a recipe's HostingConfigs in a SageMaker Public Hub model document.
HOSTING_CONFIGS = [
    _hosting_config("ml.g6.4xlarge", 1, 12, profile="Default"),
    _hosting_config("ml.g5.4xlarge", 1, 12),
    _hosting_config("ml.g6e.48xlarge", 8, 100),
    _hosting_config("ml.p5.48xlarge", 8, 100, image=P5_IMAGE),
]
PUBLISHED = ["ml.g5.4xlarge", "ml.g6.4xlarge", "ml.g6e.48xlarge", "ml.p5.48xlarge"]


def _hub_document(hosting_configs=None):
    return {
        "HostingArtifactUri": "s3://jumpstart/qwen3-0-6b/",
        "RecipeCollection": [
            {"Name": "another-recipe", "HostingConfigs": [_hosting_config("ml.c5.xlarge", 0, 4)]},
            {
                "Name": RECIPE,
                "HostingConfigs": HOSTING_CONFIGS if hosting_configs is None else hosting_configs,
            },
        ],
    }


def _not_found(*args, **kwargs):
    raise ClientError({"Error": {"Code": "ValidationException"}}, "DescribeEndpoint")


class FineTunedDeploymentConfigTestCase(unittest.TestCase):
    """A fine-tuned model from a TrainingJob, with the hub document and EC2 lookups mocked."""

    hub_document = staticmethod(_hub_document)

    def setUp(self):
        self.document = self.hub_document()
        self.session = Mock()
        self.session.boto_region_name = "us-west-2"
        self.session.config = {}
        self.session.sagemaker_config = {}
        self.job = Mock(spec=TrainingJob)
        self.job.serverless_job_config = Mock()
        self.job.model_package_config = Mock()
        self.job.model_artifacts = Mock(s3_model_artifacts=OUTPUT)
        self.model_package = Mock()
        container = Mock()
        container.base_model.recipe_name = RECIPE
        container.base_model.hub_content_name = "huggingface-reasoning-qwen3-06b"
        container.model_data_source.s3_data_source.s3_uri = OUTPUT
        self.model_package.inference_specification.containers = [container]
        telemetry = patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
        telemetry.start()
        self.addCleanup(telemetry.stop)

    def _builder(self, nova=False, **kwargs):
        builder = ModelBuilder(
            model=self.job, role_arn=ROLE, sagemaker_session=self.session, **kwargs
        )
        for name, value in (
            ("_fetch_model_package", {"return_value": self.model_package}),
            # A fresh document per call, as the hub returns.
            (
                "_fetch_hub_document_for_custom_model",
                {"side_effect": lambda: copy.deepcopy(self.document)},
            ),
            ("_is_nova_model", {"return_value": nova}),
            ("_get_instance_resources", {"return_value": (192, 2097152)}),
            (
                "_infer_accelerator_count_from_instance_type",
                {"side_effect": lambda instance_type: 8 if "48xlarge" in instance_type else 1},
            ),
            ("_get_serve_setting", {"return_value": Mock()}),
            (
                "_fetch_model_package_arn",
                {"return_value": "arn:aws:sagemaker:us-west-2:123456789012:model-package/qwen/1"},
            ),
        ):
            patcher = patch.object(builder, name, **value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return builder


class SetDeploymentConfigTest(FineTunedDeploymentConfigTestCase):
    def test_selects_the_config_published_for_the_instance_type(self):
        builder = self._builder(instance_type="ml.p5.48xlarge")
        # Before a selection, the config build would pick for the constructor's instance type.
        self.assertEqual(builder.get_deployment_config()["DeploymentConfigName"], "ml.p5.48xlarge")
        self.assertIsNone(builder._selected_hosting_config)
        builder.set_deployment_config(instance_type="ml.p5.48xlarge")
        selected = builder.get_deployment_config()
        self.assertEqual(selected["DeploymentConfigName"], "ml.p5.48xlarge")
        self.assertEqual(selected["DeploymentArgs"]["InstanceType"], "ml.p5.48xlarge")
        self.assertEqual(selected["DeploymentArgs"]["ImageUri"], P5_IMAGE)
        self.assertEqual(
            selected["DeploymentArgs"]["Environment"]["OPTION_TENSOR_PARALLEL_DEGREE"], "8"
        )
        self.assertFalse(selected["IsDefault"])
        self.assertEqual(builder.instance_type, "ml.p5.48xlarge")

    def test_either_argument_alone_selects_a_config(self):
        for args, kwargs, name in (
            ((), {"instance_type": "ml.p5.48xlarge"}, "ml.p5.48xlarge"),
            (("Default",), {}, "Default"),
        ):
            with self.subTest(args=args, kwargs=kwargs):
                builder = self._builder()
                builder.set_deployment_config(*args, **kwargs)
                self.assertEqual(builder.get_deployment_config()["DeploymentConfigName"], name)

    def test_selects_by_config_name(self):
        for config_name, instance_type, is_default in (
            ("Default", "ml.g6.4xlarge", True),
            ("ml.g6e.48xlarge", "ml.g6e.48xlarge", False),
        ):
            with self.subTest(config_name=config_name):
                builder = self._builder()
                builder.set_deployment_config(config_name=config_name)
                selected = builder.get_deployment_config()
                self.assertEqual(selected["DeploymentConfigName"], config_name)
                self.assertEqual(selected["DeploymentArgs"]["InstanceType"], instance_type)
                self.assertEqual(selected["IsDefault"], is_default)
                self.assertEqual(builder.instance_type, instance_type)

    def test_unknown_instance_type_lists_the_published_ones(self):
        builder = self._builder(instance_type="ml.g5.2xlarge")
        with self.assertRaises(ValueError) as raised:
            builder.set_deployment_config(instance_type="ml.g5.2xlarge")
        self.assertEqual(
            str(raised.exception),
            "No deployment config published for instance type 'ml.g5.2xlarge'. "
            f"Available instance types: {PUBLISHED}",
        )
        # Nothing was selected; build would fall back to the Default config.
        self.assertIsNone(builder._selected_hosting_config)
        self.assertEqual(builder.get_deployment_config()["DeploymentConfigName"], "Default")
        self.assertEqual(builder.instance_type, "ml.g5.2xlarge")

    def test_unknown_config_name_or_a_mismatched_pair_raises(self):
        builder = self._builder()
        with self.assertRaisesRegex(
            ValueError,
            r"No deployment config named 'Fast' is published for this model\. "
            r"Available config names: \['Default', 'ml\.g5\.4xlarge', ",
        ):
            builder.set_deployment_config(config_name="Fast")
        with self.assertRaisesRegex(
            ValueError,
            r"^No deployment config published for instance type 'ml\.p5\.48xlarge' in "
            r"deployment config 'Default'\. Available instance types: \['ml\.g6\.4xlarge'\]$",
        ):
            builder.set_deployment_config(config_name="Default", instance_type="ml.p5.48xlarge")
        with self.assertRaisesRegex(ValueError, "Pass instance_type or config_name"):
            builder.set_deployment_config()
        self.assertIsNone(builder._selected_hosting_config)
        self.assertEqual(builder.get_deployment_config()["DeploymentConfigName"], "Default")

    def test_selection_must_come_before_build(self):
        builder = self._builder()
        builder.built_model = Mock()
        with self.assertRaisesRegex(ValueError, r"before build\(\)"):
            builder.set_deployment_config(instance_type="ml.p5.48xlarge")
        self.assertIsNone(builder._selected_hosting_config)

    def test_returned_configs_are_copies(self):
        builder = self._builder()
        builder.set_deployment_config(instance_type="ml.p5.48xlarge")
        builder.get_deployment_config()["DeploymentArgs"]["Environment"]["SM_NUM_GPUS"] = "1"
        environment = builder.get_deployment_config()["DeploymentArgs"]["Environment"]
        self.assertEqual(environment["SM_NUM_GPUS"], "8")

    def test_recipe_without_hosting_configs_raises(self):
        self.document = _hub_document(hosting_configs=[])
        for nova, hint in ((False, False), (True, True)):
            with self.subTest(nova=nova):
                builder = self._builder(nova=nova)
                with self.assertRaises(ValueError) as raised:
                    builder.list_deployment_configs()
                message = str(raised.exception)
                self.assertIn(
                    f"recipe '{RECIPE}' does not publish any hosting configurations", message
                )
                self.assertEqual("Nova models use built-in hosting configurations" in message, hint)


class OfferedInstanceTypesTest(FineTunedDeploymentConfigTestCase):
    """A config can offer more instance types than its own under SupportedInstanceTypes."""

    @staticmethod
    def hub_document():
        default = _hosting_config("ml.g6.12xlarge", 4, 48, profile="Default")
        default["SupportedInstanceTypes"] = ["ml.g6.12xlarge", "ml.g6.24xlarge"]
        return _hub_document([default, _hosting_config("ml.p5.48xlarge", 8, 100)])

    def test_an_offered_instance_type_selects_and_filters(self):
        builder = self._builder()
        (listed,) = builder.list_deployment_configs(instance_type="ml.g6.24xlarge")
        self.assertEqual(listed["DeploymentConfigName"], "Default")
        self.assertEqual(listed["DeploymentArgs"]["InstanceType"], "ml.g6.24xlarge")
        builder.set_deployment_config(instance_type="ml.g6.24xlarge")
        self.assertEqual(builder.get_deployment_config(), listed)
        self.assertEqual(builder.instance_type, "ml.g6.24xlarge")

    def test_an_instance_type_two_configs_offer_is_ambiguous(self):
        self.document = _hub_document(
            [
                _hosting_config("ml.p5.48xlarge", 8, 100, profile="Default"),
                _hosting_config("ml.p5.48xlarge", 4, 100),
            ]
        )
        builder = self._builder()
        with self.assertRaisesRegex(
            ValueError,
            r"2 deployment configs match: \['Default', 'ml\.p5\.48xlarge'\]\. Pass both "
            "config_name and instance_type",
        ):
            builder.set_deployment_config(instance_type="ml.p5.48xlarge")
        builder.set_deployment_config(config_name="ml.p5.48xlarge", instance_type="ml.p5.48xlarge")
        selected = builder.get_deployment_config()
        self.assertEqual(selected["DeploymentArgs"]["Environment"]["SM_NUM_GPUS"], "4")


class UnnamedConfigNamesTest(FineTunedDeploymentConfigTestCase):
    """An unnamed config is named by its own instance type, not the others it offers."""

    @staticmethod
    def hub_document():
        # A also offers C's instance type.
        config_a = _hosting_config("ml.g6.12xlarge", 4, 48)
        config_a["SupportedInstanceTypes"] = ["ml.g6.12xlarge", "ml.g6.4xlarge"]
        return _hub_document([config_a, _hosting_config("ml.g6.4xlarge", 1, 12)])

    def test_listing_names_each_config_by_its_own_instance_type(self):
        builder = self._builder()
        for instance_type in (None, "ml.g6.4xlarge"):
            with self.subTest(instance_type=instance_type):
                listed = builder.list_deployment_configs(instance_type=instance_type)
                self.assertEqual(
                    [c["DeploymentConfigName"] for c in listed], ["ml.g6.12xlarge", "ml.g6.4xlarge"]
                )
        config_a, _ = builder.list_deployment_configs(instance_type="ml.g6.4xlarge")
        self.assertEqual(config_a["DeploymentArgs"]["InstanceType"], "ml.g6.4xlarge")

    def test_config_name_selects_each_config(self):
        for config_name, instance_type, gpus, serves_on in (
            ("ml.g6.4xlarge", None, "1", "ml.g6.4xlarge"),
            ("ml.g6.4xlarge", "ml.g6.4xlarge", "1", "ml.g6.4xlarge"),
            ("ml.g6.12xlarge", None, "4", "ml.g6.12xlarge"),
            ("ml.g6.12xlarge", "ml.g6.4xlarge", "4", "ml.g6.4xlarge"),
        ):
            with self.subTest(config_name=config_name, instance_type=instance_type):
                builder = self._builder()
                builder.set_deployment_config(config_name=config_name, instance_type=instance_type)
                selected = builder.get_deployment_config()
                self.assertEqual(selected["DeploymentConfigName"], config_name)
                self.assertEqual(selected["DeploymentArgs"]["Environment"]["SM_NUM_GPUS"], gpus)
                self.assertEqual(selected["DeploymentArgs"]["InstanceType"], serves_on)
                self.assertEqual(builder.instance_type, serves_on)
                listed = builder.list_deployment_configs(instance_type=serves_on)
                self.assertIn(selected, listed)

    def test_selection_by_instance_type_alone_is_unchanged(self):
        builder = self._builder()
        with self.assertRaisesRegex(
            ValueError,
            r"^2 deployment configs match: \['ml\.g6\.12xlarge', 'ml\.g6\.4xlarge'\]\. Pass both "
            r"config_name and instance_type to select one\. The selection is ambiguous\.$",
        ):
            builder.set_deployment_config(instance_type="ml.g6.4xlarge")
        builder.set_deployment_config(instance_type="ml.g6.12xlarge")
        self.assertEqual(builder.get_deployment_config()["DeploymentConfigName"], "ml.g6.12xlarge")

    def test_configs_that_share_a_name_and_instance_type_cannot_be_selected(self):
        self.document = _hub_document(
            [_hosting_config("ml.g6.4xlarge", 1, 12), _hosting_config("ml.g6.4xlarge", 1, 8)]
        )
        with self.assertRaisesRegex(
            ValueError,
            r"^2 deployment configs match: \['ml\.g6\.4xlarge', 'ml\.g6\.4xlarge'\]\. They "
            r"share that config name and instance type, so neither can be selected\. The "
            r"selection is ambiguous\.$",
        ):
            self._builder().set_deployment_config(
                config_name="ml.g6.4xlarge", instance_type="ml.g6.4xlarge"
            )


class ListedInstanceTypesMatchSelectionTest(FineTunedDeploymentConfigTestCase):
    """A listed config's SupportedInstanceTypes are the instance types that select it."""

    @staticmethod
    def hub_document():
        default = _hosting_config("ml.g6.12xlarge", 4, 48, profile="Default")
        default["SupportedInstanceTypes"] = ["ml.g6.24xlarge", "ml.p5.48xlarge"]
        throughput = _hosting_config("ml.g6.24xlarge", 4, 96, profile="Throughput")
        throughput["SupportedInstanceTypes"] = ["ml.g6.48xlarge"]
        return _hub_document([default, _hosting_config("ml.p5.48xlarge", 8, 100), throughput])

    def _selected_by(self, instance_type):
        """Return the names of the configs set_deployment_config(instance_type=...) matches."""
        builder = self._builder()
        try:
            builder.set_deployment_config(instance_type=instance_type)
        except ValueError as e:
            ambiguous = re.match(r"(\d+) deployment configs match: (\[.*?\])\. ", str(e))
            if ambiguous:
                self.ambiguous.add(instance_type)
                names = ast.literal_eval(ambiguous.group(2))
                self.assertEqual(len(names), int(ambiguous.group(1)))
                return set(names)
            self.assertTrue(str(e).startswith("No deployment config published"), str(e))
            return set()
        return {builder.get_deployment_config()["DeploymentConfigName"]}

    def test_listed_instance_types_are_the_ones_selection_matches(self):
        # Callers detect that the listing reports offered instance types by this name.
        self.assertEqual(
            ModelBuilder._DEPLOYMENT_CONFIG_OFFERED_INSTANCE_TYPES_KEY, "SupportedInstanceTypes"
        )
        listed = {
            c["DeploymentConfigName"]: c["DeploymentArgs"]["SupportedInstanceTypes"]
            for c in self._builder().list_deployment_configs()
        }
        self.assertEqual(
            listed,
            {
                "Default": ["ml.g6.12xlarge", "ml.g6.24xlarge", "ml.p5.48xlarge"],
                "ml.p5.48xlarge": ["ml.p5.48xlarge"],
                "Throughput": ["ml.g6.24xlarge", "ml.g6.48xlarge"],
            },
        )
        self.ambiguous = set()
        selecting = {name: [] for name in listed}
        for instance_type in sorted({i for offered in listed.values() for i in offered}) + [
            "ml.c5.xlarge"
        ]:
            selected = self._selected_by(instance_type)
            for name in selected:
                selecting[name].append(instance_type)
            # The filtered listing reports the same configs, with the same instance types.
            filtered = self._builder().list_deployment_configs(instance_type=instance_type)
            self.assertEqual({c["DeploymentConfigName"] for c in filtered}, selected)
            for config in filtered:
                self.assertEqual(
                    config["DeploymentArgs"]["SupportedInstanceTypes"],
                    listed[config["DeploymentConfigName"]],
                )
        self.assertEqual(selecting, listed)
        # Instance types that two configs offer select neither: "2 deployment configs match".
        self.assertEqual(self.ambiguous, {"ml.g6.24xlarge", "ml.p5.48xlarge"})


class ListDeploymentConfigsTest(FineTunedDeploymentConfigTestCase):
    def test_lists_every_published_config(self):
        configs = self._builder().list_deployment_configs()
        self.assertEqual(
            [c["DeploymentConfigName"] for c in configs],
            ["Default", "ml.g5.4xlarge", "ml.g6e.48xlarge", "ml.p5.48xlarge"],
        )
        self.assertEqual([c["IsDefault"] for c in configs], [True, False, False, False])
        self.assertEqual(
            [c["DeploymentArgs"]["Environment"]["OPTION_TENSOR_PARALLEL_DEGREE"] for c in configs],
            ["1", "1", "8", "8"],
        )
        self.assertEqual(
            configs[3],
            {
                "DeploymentConfigName": "ml.p5.48xlarge",
                "DeploymentArgs": {
                    "ImageUri": P5_IMAGE,
                    "InstanceType": "ml.p5.48xlarge",
                    "SupportedInstanceTypes": ["ml.p5.48xlarge"],
                    "Environment": {"OPTION_TENSOR_PARALLEL_DEGREE": "8", "SM_NUM_GPUS": "8"},
                    "ComputeResourceRequirements": {
                        "MinMemoryRequiredInMb": 32768,
                        "NumberOfAcceleratorDevicesRequired": 8,
                        "NumberOfCpuCoresRequired": 100,
                    },
                    "ModelData": None,
                    "ModelPackageArn": None,
                    "ModelDataDownloadTimeout": None,
                    "ContainerStartupHealthCheckTimeout": None,
                    "AdditionalDataSources": None,
                },
                "BenchmarkMetrics": None,
                "AccelerationConfigs": None,
                "IsDefault": False,
            },
        )

    def test_filters_by_instance_type(self):
        builder = self._builder()
        (config,) = builder.list_deployment_configs(instance_type="ml.g6e.48xlarge")
        self.assertEqual(config["DeploymentArgs"]["InstanceType"], "ml.g6e.48xlarge")
        self.assertEqual(builder.list_deployment_configs(instance_type="ml.c5.xlarge"), [])


class BuildWithDeploymentConfigTest(FineTunedDeploymentConfigTestCase):
    def _build_and_deploy(self, builder, peft=None, **deploy_kwargs):
        endpoint = Mock()
        with patch.object(builder, "_fetch_peft", return_value=peft), patch.object(
            Model, "create", side_effect=lambda **create: Mock(model_name=create["model_name"])
        ) as model_create, patch.object(EndpointConfig, "create") as config_create, patch.object(
            Endpoint, "get", side_effect=_not_found
        ), patch.object(
            Endpoint, "create", return_value=endpoint
        ), patch.object(
            InferenceComponent, "create"
        ) as ic_create, patch.object(
            InferenceComponent, "get", return_value=Mock(inference_component_arn=IC_ARN)
        ), patch.object(
            Action, "create"
        ), patch.object(
            Artifact, "get_all", return_value=[]
        ), patch.object(
            Association, "add"
        ):
            builder.build(model_name="qwen3-p5")
            builder.deploy(endpoint_name="qwen3-p5", **deploy_kwargs)
        return model_create, config_create, ic_create

    def test_inference_component_deploy_uses_the_selected_config(self):
        builder = self._builder(instance_type="ml.p5.48xlarge")
        builder.set_deployment_config(instance_type="ml.p5.48xlarge")
        model_create, config_create, ic_create = self._build_and_deploy(builder)
        (container,) = model_create.call_args_list[0][1]["containers"]
        self.assertEqual(container.image, P5_IMAGE)
        self.assertEqual(container.environment["OPTION_TENSOR_PARALLEL_DEGREE"], "8")
        (variant,) = config_create.call_args[1]["production_variants"]
        self.assertEqual(variant.instance_type, "ml.p5.48xlarge")
        compute = ic_create.call_args[1]["specification"].compute_resource_requirements
        self.assertEqual(compute.number_of_accelerator_devices_required, 8)
        self.assertEqual(compute.number_of_cpu_cores_required, 100)

    def test_model_based_deploy_uses_the_selected_config(self):
        builder = self._builder(instance_type="ml.p5.48xlarge")
        builder.set_deployment_config(instance_type="ml.p5.48xlarge")
        # The merged weights are in S3, so the deployment's check for them passes.
        self.session.boto_session.client.return_value.list_objects_v2.return_value = {"KeyCount": 1}
        model_create, config_create, ic_create = self._build_and_deploy(
            builder, peft="LORA", endpoint_type=EndpointType.MODEL_BASED
        )
        # The LoRA model is served from its merged weights, with the selected config.
        merged = model_create.call_args_list[1][1]["primary_container"]
        self.assertEqual(merged.image, P5_IMAGE)
        self.assertEqual(merged.environment["OPTION_TENSOR_PARALLEL_DEGREE"], "8")
        self.assertEqual(
            merged.model_data_source.s3_data_source.s3_uri, f"{OUTPUT}/checkpoints/hf_merged/"
        )
        (variant,) = config_create.call_args[1]["production_variants"]
        self.assertEqual(variant.instance_type, "ml.p5.48xlarge")
        self.assertRegex(variant.model_name, r"^qwen3-p5-merged-\d{10}-[0-9a-f]{4}$")
        self.assertEqual(variant.model_name, model_create.call_args_list[1][1]["model_name"])
        self.assertEqual(builder.merged_model_name, variant.model_name)
        ic_create.assert_not_called()

    def test_no_selection_keeps_the_default_config(self):
        # Without a selection, build uses the Default config, or the config published for the
        # constructor's instance type when one is.
        for kwargs, instance_type, image, degree, cpus in (
            ({}, "ml.g6.4xlarge", IMAGE, "1", 12),
            ({"instance_type": "ml.p5.48xlarge"}, "ml.p5.48xlarge", P5_IMAGE, "8", 100),
        ):
            with self.subTest(**kwargs):
                builder = self._builder(**kwargs)
                model_create, config_create, ic_create = self._build_and_deploy(builder)
                (container,) = model_create.call_args_list[0][1]["containers"]
                self.assertEqual(container.image, image)
                self.assertEqual(container.environment["OPTION_TENSOR_PARALLEL_DEGREE"], degree)
                (variant,) = config_create.call_args[1]["production_variants"]
                self.assertEqual(variant.instance_type, instance_type)
                compute = ic_create.call_args[1]["specification"].compute_resource_requirements
                self.assertEqual(compute.number_of_cpu_cores_required, cpus)

    def test_build_serves_the_selection_on_an_instance_type_it_offers(self):
        builder = self._builder()
        builder.set_deployment_config(instance_type="ml.p5.48xlarge")
        builder.instance_type = "ml.g5.4xlarge"
        with patch("sagemaker.serve.model_builder.logger") as logger:
            _, config_create, _ = self._build_and_deploy(builder)
        self.assertTrue(
            any(
                "not offered by the deployment config" in c[0][0]
                for c in logger.warning.call_args_list
            )
        )
        (variant,) = config_create.call_args[1]["production_variants"]
        self.assertEqual(variant.instance_type, "ml.p5.48xlarge")


class StringModelDeploymentConfigTest(unittest.TestCase):
    """JumpStart and HuggingFace models keep their deployment config behaviour."""

    def _builder(self, model="meta-textgeneration-llama-3-8b"):
        session = Mock()
        session.boto_region_name = "us-west-2"
        session.config = {}
        session.sagemaker_config = {}
        with patch(
            "sagemaker.core.jumpstart.utils.validate_model_id_and_get_type", return_value=None
        ):
            builder = ModelBuilder(
                model=model,
                role_arn=ROLE,
                sagemaker_session=session,
                instance_type="ml.g5.2xlarge",
            )
        for name, value in (("_is_jumpstart_model_id", True), ("_use_jumpstart_equivalent", False)):
            patcher = patch.object(builder, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        telemetry = patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request")
        telemetry.start()
        self.addCleanup(telemetry.stop)
        return builder

    def test_set_deployment_config_selects_the_named_config(self):
        builder = self._builder()
        # Read, but not initialised, by set_deployment_config() for these models.
        builder.additional_model_data_sources = None
        config = {"DeploymentConfigName": "lmi-optimized", "DeploymentArgs": {}}
        # No JumpStart metadata: the setter defers validation to the downstream lookup.
        with patch.object(builder, "_ensure_metadata_configs"), patch.object(
            builder, "_get_deployment_configs", return_value=["metadata"]
        ) as get, patch.object(builder, "deployment_config_response_data", return_value=[config]):
            builder.set_deployment_config("lmi-optimized", "ml.g5.12xlarge")
        get.assert_called_once_with("lmi-optimized", "ml.g5.12xlarge")
        self.assertEqual(builder.config_name, "lmi-optimized")
        self.assertEqual(builder.instance_type, "ml.g5.12xlarge")
        self.assertIs(builder.get_deployment_config(), config)

    def test_set_deployment_config_requires_both_arguments_as_before(self):
        builder = self._builder()
        for args, kwargs, message in (
            (("lmi-optimized",), {}, "instance_type is required"),
            ((), {"config_name": "lmi-optimized"}, "instance_type is required"),
            ((), {"instance_type": "ml.g5.12xlarge"}, "config_name is required"),
            ((), {}, "config_name is required"),
            (("lmi-optimized", None), {}, "instance_type is required"),
            ((None, "ml.g5.12xlarge"), {}, "config_name is required"),
        ):
            with self.subTest(args=args, kwargs=kwargs):
                with patch.object(builder, "_get_deployment_configs") as get:
                    with self.assertRaisesRegex(ValueError, message):
                        builder.set_deployment_config(*args, **kwargs)
                get.assert_not_called()
                self.assertIsNone(builder.config_name)
                self.assertEqual(builder.instance_type, "ml.g5.2xlarge")
        # A model without deployment configs says so first.
        builder.model = Mock()
        with self.assertRaisesRegex(ValueError, "only supported for JumpStart or HuggingFace"):
            builder.set_deployment_config("lmi-optimized")

    def test_list_deployment_configs_delegates_to_jumpstart(self):
        builder = self._builder()
        with patch.object(builder, "_get_deployment_configs", return_value=[]) as get:
            self.assertEqual(builder.list_deployment_configs(), [])
        get.assert_called_once_with(None, "ml.g5.2xlarge")
        # Filtering matches each config's supported instances in the JumpStart metadata.
        with patch.object(builder, "_ensure_metadata_configs"):
            self.assertEqual(builder.list_deployment_configs(instance_type="ml.g5.2xlarge"), [])

    def test_models_without_deployment_configs_raise_as_before(self):
        builder = self._builder()
        builder._is_jumpstart_model_id.return_value = False
        with self.assertRaisesRegex(ValueError, "lmi cannot be set on this model"):
            builder.set_deployment_config("lmi", "ml.g5.2xlarge")
        builder.model = Mock()
        for call in (
            lambda: builder.set_deployment_config("lmi", "ml.g5.2xlarge"),
            builder.get_deployment_config,
            builder.list_deployment_configs,
        ):
            with self.assertRaisesRegex(ValueError, "only supported for JumpStart or HuggingFace"):
                call()


if __name__ == "__main__":
    unittest.main()
