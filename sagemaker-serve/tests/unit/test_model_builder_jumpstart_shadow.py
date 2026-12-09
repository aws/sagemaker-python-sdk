"""Unit tests for deploy(shadow=True) of a JumpStart model, and its refusal for other models.

They make no AWS calls: Endpoint, EndpointConfig and Model are patched, the session is a Mock whose
sagemaker_client answers DescribeEndpoint and DescribeEndpointConfig for the shared eligibility
check, the JumpStart lookups are stubbed, and telemetry is not sent.
"""

import re
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sagemaker.core.resources import Endpoint, EndpointConfig, Model
from sagemaker.core.shapes import (
    Alarm,
    AutoRollbackConfig,
    DeploymentConfig,
    ProductionVariant,
    TracingConfig,
)
from sagemaker.core.utils.utils import Unassigned
from sagemaker.serve.mode.function_pointers import Mode
from sagemaker.serve.model_builder import ModelBuilder

ROLE = "arn:aws:iam::123456789012:role/SageMakerRole"
JS_MODEL_ID = "huggingface-llm-qwen2-5-7b-instruct"
HF_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
BUILT_MODEL_NAME = "qwen-js-model"
ENDPOINT = "support-bot"
PREVIOUS_CONFIG = "support-bot-v1"
# _unique_marked_name(endpoint_name, "-shadow"), as for a model customization shadow.
SHADOW_CONFIG_NAME = r"^support-bot-shadow-\d{10}-[0-9a-f]{4}$"
MODEL_SOURCE_TAG = {"key": "sagemaker.amazonaws.com/model-source", "value": JS_MODEL_ID}
PRIMARY = ProductionVariant(
    variant_name="AllTraffic",
    model_name="qwen-v1",
    instance_type="ml.g5.2xlarge",
    initial_instance_count=1,
)
IN_SERVICE = {"EndpointStatus": "InService", "EndpointConfigName": PREVIOUS_CONFIG}
ONE_MODEL = {"ProductionVariants": [{"VariantName": "AllTraffic", "ModelName": "qwen-v1"}]}
CONFIG_FIELDS = (
    "tracing_config",
    "data_capture_config",
    "kms_key_id",
    "vpc_config",
    "enable_network_isolation",
    "metrics_config",
    "execution_role_arn",
    "shadow_production_variants",
)


@pytest.fixture(autouse=True)
def no_telemetry():
    # deploy() is wrapped by _telemetry_emitter, which would send an event over the network.
    with patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send:
        yield send


@pytest.fixture
def session():
    session = Mock()
    session.boto_region_name = "us-west-2"
    session.config = {}
    session.sagemaker_config = {}
    session.local_mode = False
    # What _shadow_ineligibility_reason reads: an InService endpoint with one model variant.
    session.sagemaker_client.describe_endpoint.return_value = IN_SERVICE
    session.sagemaker_client.describe_endpoint_config.return_value = ONE_MODEL
    return session


def _current_config(production, shadows=None, **fields):
    current = Mock(spec=["production_variants", *CONFIG_FIELDS])
    current.production_variants = list(production)
    # A real EndpointConfig reports an absent field as Unassigned().
    for name in CONFIG_FIELDS:
        setattr(current, name, fields.get(name, Unassigned()))
    if shadows is not None:
        current.shadow_production_variants = list(shadows)
    return current


@pytest.fixture
def sm():
    """Endpoint, EndpointConfig and Model with no AWS behind them."""
    endpoint = Mock()
    endpoint.endpoint_config_name = PREVIOUS_CONFIG
    endpoint.last_deployment_config = Unassigned()
    with patch.object(Endpoint, "get", return_value=endpoint) as endpoint_get, patch.object(
        Endpoint, "create"
    ) as endpoint_create, patch.object(
        EndpointConfig, "get", return_value=_current_config([PRIMARY])
    ) as config_get, patch.object(
        EndpointConfig, "create"
    ) as config_create, patch.object(
        Model, "create"
    ) as model_create:
        yield SimpleNamespace(
            endpoint=endpoint,
            endpoint_get=endpoint_get,
            endpoint_create=endpoint_create,
            config_get=config_get,
            config_create=config_create,
            model_create=model_create,
        )


def _builder(session, model=JS_MODEL_ID, jumpstart=True, mode=Mode.SAGEMAKER_ENDPOINT):
    """A ModelBuilder as build() leaves it, without building (which would call AWS)."""
    with patch("sagemaker.core.jumpstart.utils.validate_model_id_and_get_type", return_value=None):
        builder = ModelBuilder(
            model=model, role_arn=ROLE, sagemaker_session=session, instance_type="ml.g5.2xlarge"
        )
    # _is_jumpstart_model_id() caches its answer; set it so that no JumpStart manifest is read.
    builder._cached_is_jumpstart = jumpstart
    builder.mode = mode
    # build() records the Model it created on built_model (Model.get(model_name=...)).
    builder.built_model = Mock()
    builder.built_model.model_name = BUILT_MODEL_NAME
    return builder


def _assert_nothing_created(sm, session):
    sm.model_create.assert_not_called()
    sm.config_create.assert_not_called()
    sm.endpoint_create.assert_not_called()
    sm.endpoint.update.assert_not_called()
    session.endpoint_from_production_variants.assert_not_called()
    session.create_endpoint_config.assert_not_called()
    session.update_endpoint.assert_not_called()


def test_jumpstart_shadow_adds_the_built_model_as_the_shadow_variant(session, sm):
    tracing = TracingConfig(enable_tracing=True, initial_sampling_percentage=100)
    sm.config_get.return_value = _current_config([PRIMARY], tracing_config=tracing, kms_key_id="k")
    builder = _builder(session)

    result = builder.deploy(
        endpoint_name=ENDPOINT,
        instance_type="ml.g5.2xlarge",
        initial_instance_count=2,
        shadow=True,
        shadow_variant_name="candidate",
        tags=[{"key": "team", "value": "ml"}],
    )

    # One new endpoint configuration: production as it is, plus the built Model as the shadow.
    sm.config_create.assert_called_once()
    config = sm.config_create.call_args.kwargs
    assert re.match(SHADOW_CONFIG_NAME, config["endpoint_config_name"])
    assert config["production_variants"] == [PRIMARY]
    (shadow,) = config["shadow_production_variants"]
    assert shadow.variant_name == "candidate"
    assert shadow.model_name == BUILT_MODEL_NAME
    assert shadow.instance_type == "ml.g5.2xlarge"
    assert shadow.initial_instance_count == 2
    assert isinstance(shadow.volume_size_in_gb, Unassigned)
    # The current configuration's settings carry over; tracing defaults to the endpoint's.
    assert config["tracing_config"] is tracing
    assert config["kms_key_id"] == "k"
    assert {"key": "team", "value": "ml"} in config["tags"]
    assert MODEL_SOURCE_TAG in config["tags"]
    # The endpoint is updated in place, keeping production's current instance count and weight.
    assert sm.endpoint.endpoint_config_name == config["endpoint_config_name"]
    sm.endpoint.update.assert_called_once_with(retain_all_variant_properties=True)
    sm.endpoint.wait_for_status.assert_called_once_with("InService")
    # No model and no endpoint are created, and the plain JumpStart deploy does not run.
    sm.model_create.assert_not_called()
    sm.endpoint_create.assert_not_called()
    session.endpoint_from_production_variants.assert_not_called()
    assert result is sm.endpoint
    assert builder.shadow_endpoint_config_name == config["endpoint_config_name"]
    assert builder.previous_endpoint_config_name == PREVIOUS_CONFIG
    assert builder.merged_model_name is None


def test_jumpstart_shadow_keeps_the_endpoint_deployment_config(session, sm):
    sm.endpoint.last_deployment_config = DeploymentConfig(
        auto_rollback_configuration=AutoRollbackConfig(alarms=[Alarm(alarm_name="bot-5xx")])
    )
    _builder(session).deploy(endpoint_name=ENDPOINT, shadow=True)
    sm.endpoint.update.assert_called_once_with(
        retain_all_variant_properties=True, retain_deployment_config=True
    )


def test_jumpstart_shadow_variant_gets_the_jumpstart_variant_settings(session, sm):
    builder = _builder(session)
    # from_jumpstart_config() sets these from JumpStart's deploy kwargs.
    builder.model_data_download_timeout = 1200
    builder.container_startup_health_check_timeout = 1200
    builder.inference_ami_version = "al2-ami-sagemaker-inference-gpu-3-1"
    # A deploy() kwarg overrides the builder's value, as for a new JumpStart endpoint.
    builder.deploy(endpoint_name=ENDPOINT, shadow=True, volume_size=256)
    (shadow,) = sm.config_create.call_args.kwargs["shadow_production_variants"]
    assert shadow.model_data_download_timeout_in_seconds == 1200
    assert shadow.container_startup_health_check_timeout_in_seconds == 1200
    assert shadow.inference_ami_version == "al2-ami-sagemaker-inference-gpu-3-1"
    assert shadow.volume_size_in_gb == 256


@pytest.mark.parametrize(
    "described, config, reason",
    [
        ({**IN_SERVICE, "EndpointStatus": "Updating"}, ONE_MODEL, "not InService (Updating)"),
        (
            IN_SERVICE,
            {
                "ProductionVariants": [
                    {"VariantName": "a", "ModelName": "qwen-v1"},
                    {"VariantName": "b", "ModelName": "qwen-v0"},
                ]
            },
            "has 2 production variants",
        ),
        (
            IN_SERVICE,
            {
                "ProductionVariants": [
                    {
                        "VariantName": "AllTraffic",
                        "ModelName": "qwen-v1",
                        "ServerlessConfig": {"MemorySizeInMB": 6144, "MaxConcurrency": 4},
                    }
                ]
            },
            "serverless",
        ),
    ],
)
def test_jumpstart_shadow_refuses_an_ineligible_endpoint_before_creating_anything(
    session, sm, described, config, reason
):
    session.sagemaker_client.describe_endpoint.return_value = described
    session.sagemaker_client.describe_endpoint_config.return_value = config
    with pytest.raises(ValueError) as raised:
        _builder(session).deploy(endpoint_name=ENDPOINT, shadow=True)
    assert str(raised.value) == f"Endpoint '{ENDPOINT}' cannot take a shadow variant: {reason}."
    _assert_nothing_created(sm, session)


@pytest.mark.parametrize("name", ["AllTraffic", "candidate"])
def test_jumpstart_shadow_refuses_a_variant_name_already_on_the_endpoint(session, sm, name):
    current_shadow = ProductionVariant(variant_name="candidate", model_name="qwen-v2")
    sm.config_get.return_value = _current_config([PRIMARY], shadows=[current_shadow])
    with pytest.raises(ValueError, match=f"already has a variant named '{name}'"):
        _builder(session).deploy(endpoint_name=ENDPOINT, shadow=True, shadow_variant_name=name)
    _assert_nothing_created(sm, session)


def test_jumpstart_shadow_before_build_is_refused_before_anything_is_created(session, sm):
    builder = _builder(session)
    builder.built_model = None
    with pytest.raises(ValueError, match=r"Must call build\(\) before deploy\(\)"):
        builder.deploy(endpoint_name=ENDPOINT, shadow=True)
    session.sagemaker_client.describe_endpoint.assert_not_called()
    _assert_nothing_created(sm, session)


@pytest.mark.parametrize(
    "model, jumpstart, mode",
    [
        # A Hugging Face model ID that is not a JumpStart model ID.
        (HF_MODEL_ID, False, Mode.SAGEMAKER_ENDPOINT),
        # A JumpStart model in local mode has no SageMaker Model to put on a variant.
        (JS_MODEL_ID, True, Mode.LOCAL_CONTAINER),
    ],
)
def test_shadow_is_refused_for_other_models_before_anything_is_created(
    session, sm, model, jumpstart, mode
):
    builder = _builder(session, model=model, jumpstart=jumpstart, mode=mode)
    with patch.object(builder, "_deploy") as plain_deploy:
        with pytest.raises(ValueError, match="shadow=True is supported only for model custom"):
            builder.deploy(endpoint_name=ENDPOINT, shadow=True)
    # Before the fix, shadow was dropped here and _deploy created a new endpoint.
    plain_deploy.assert_not_called()
    session.sagemaker_client.describe_endpoint.assert_not_called()
    _assert_nothing_created(sm, session)


def test_jumpstart_without_shadow_still_deploys_a_new_endpoint(session, sm):
    builder = _builder(session)
    with patch.object(builder, "_deploy") as plain_deploy:
        builder.deploy(endpoint_name=ENDPOINT, instance_type="ml.g5.2xlarge")
    plain_deploy.assert_called_once()
    sm.config_create.assert_not_called()
    session.sagemaker_client.describe_endpoint.assert_not_called()
