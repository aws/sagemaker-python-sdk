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
"""ModelBuilder class for building and deploying machine learning models.

Provides a unified interface for building and deploying ML models across different
model servers and deployment modes.
"""

from __future__ import absolute_import, annotations

import json
import re
import os
import copy
import logging
import time
import uuid
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING, Union, Set, Tuple
from botocore.exceptions import ClientError
import packaging.version

from sagemaker.core.resources import (
    Model,
    Endpoint,
    TrainingJob,
    HubContent,
    InferenceComponent,
    EndpointConfig,
)
from sagemaker.core.shapes import (
    ContainerDefinition,
    ModelMetrics,
    MetadataProperties,
    ModelLifeCycle,
    DriftCheckBaselines,
    InferenceComponentComputeResourceRequirements,
    InferenceComponentSpecification,
    InferenceComponentContainerSpecification,
    InferenceComponentRuntimeConfig,
    InferenceComponentStartupParameters,
    InstancePool,
    ProductionVariant,
    ProductionVariantCapacityReservationConfig,
)
from sagemaker.core.shapes.shapes import BaseModel as CoreBaseModel
from sagemaker.core.resources import (
    ModelPackage,
    ModelPackageGroup,
    ModelCard,
    ModelPackageModelCard,
)
from sagemaker.core.utils.utils import logger, serialize
from sagemaker.core.exceptions import CapacityError, UnexpectedStatusException
from sagemaker.core.helper import session_helper
from sagemaker.core.helper.iam_role_resolver import resolve_and_validate_role
from sagemaker.core.helper.session_helper import (
    Session,
    _wait_until,
    _deploy_done,
)
from sagemaker.core.helper.pipeline_variable import StrPipeVar, PipelineVariable

from sagemaker.train.model_trainer import ModelTrainer
from sagemaker.core.training.configs import Compute, Networking, SourceCode
from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer
from sagemaker.train.agent_rft_job import AgentRFTJob

from sagemaker.serve.spec.inference_spec import InferenceSpec
from sagemaker.serve.local_resources import LocalEndpoint
from sagemaker.serve.spec.inference_base import AsyncCustomOrchestrator, CustomOrchestrator
from sagemaker.serve.builder.schema_builder import SchemaBuilder
from sagemaker.core.transformer import Transformer
from sagemaker.serve.mode.function_pointers import Mode
from sagemaker.serve.mode.local_container_mode import LocalContainerMode
from sagemaker.serve.mode.sagemaker_endpoint_mode import SageMakerEndpointMode
from sagemaker.serve.mode.in_process_mode import InProcessMode
from sagemaker.serve.utils.types import ModelServer, ModelHub
from sagemaker.serve.detector.image_detector import _get_model_base, _detect_framework_and_version
from sagemaker.serve.detector.pickler import save_pkl, save_xgboost
from sagemaker.serve.validations.check_image_uri import is_1p_image_uri, validate_hub_ecr_address
from sagemaker.core.inference_config import ResourceRequirements
from sagemaker.serve.inference_recommendation_mixin import _InferenceRecommenderMixin
from sagemaker.serve.model_builder_utils import _ModelBuilderUtils
from sagemaker.serve.model_builder_servers import _ModelBuilderServers, _cuda_13_inference_ami
from sagemaker.serve.validations.optimization import _validate_optimization_configuration
from sagemaker.core.enums import Tag
from sagemaker.core.model_registry import (
    get_model_package_args,
    create_model_package_from_containers,
)
from sagemaker.core.jumpstart.enums import JumpStartModelType

from sagemaker.core.jumpstart.configs import JumpStartConfig
from sagemaker.core.jumpstart.utils import add_jumpstart_uri_tags
from sagemaker.core.jumpstart.artifacts.kwargs import _retrieve_model_deploy_kwargs
from sagemaker.core.instance_types import describe_instance_type

from sagemaker.core.inference_config import AsyncInferenceConfig, ServerlessInferenceConfig
from sagemaker.serve.batch_inference.batch_transform_inference_config import (
    BatchTransformInferenceConfig,
)

from sagemaker.core.serializers import (
    NumpySerializer,
    TorchTensorSerializer,
)
from sagemaker.core.deserializers import (
    JSONDeserializer,
    TorchTensorDeserializer,
)
from sagemaker.core import s3
from sagemaker.core.explainer.explainer_config import ExplainerConfig
from sagemaker.core.enums import EndpointType
from sagemaker.core.common_utils import (
    Tags,
    _resolve_capacity_reservation_config,
    _resolve_routing_config,
    format_tags,
    resolve_value_from_config,
    unique_name_from_base,
    name_from_base,
    base_from_name,
    to_string,
    base_name_from_image,
    resolve_nested_dict_value_from_config,
    get_config_value,
    repack_model,
    update_container_with_inference_params,
)
from sagemaker.core.config.config_schema import (
    MODEL_ENABLE_NETWORK_ISOLATION_PATH,
    MODEL_EXECUTION_ROLE_ARN_PATH,
    MODEL_VPC_CONFIG_PATH,
    ENDPOINT_CONFIG_ASYNC_KMS_KEY_ID_PATH,
    MODEL_CONTAINERS_PATH,
)
from sagemaker.serve.constants import (
    LOCAL_MODES,
    SUPPORTED_MODEL_SERVERS,
    OMNI_TASKS,
    VLLM_TASKS,
    Framework,
)
from sagemaker.core.workflow.pipeline_context import PipelineSession, runnable_by_pipeline
from sagemaker.core import fw_utils
from sagemaker.core.helper.session_helper import container_def
from sagemaker.core.workflow import is_pipeline_variable
from sagemaker.core.workflow.functions import Join
from sagemaker.core.workflow.properties import Properties
from sagemaker.core.workflow.step_outputs import get_step

from sagemaker.core import image_uris
from sagemaker.core.fw_utils import model_code_key_prefix
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter, TelemetryParamType
from sagemaker.core.telemetry.constants import Feature
from sagemaker.serve.model_reuse import (
    build_source_tag,
    find_existing_sagemaker_endpoint,
    MODEL_SOURCE_TAG_KEY,
)
from sagemaker.core.training.utils import resolve_nova_checkpoint_uri
from sagemaker.train.common_utils.model_aliases import normalize_model_name

if TYPE_CHECKING:
    from sagemaker.serve.ai_inference_recommender._constants import (
        InferenceFramework,
        PerformanceTarget,
    )
    from sagemaker.serve.ai_inference_recommender.workload import Workload

_LOWEST_MMS_VERSION = "1.2"
SCRIPT_PARAM_NAME = "sagemaker_program"
DIR_PARAM_NAME = "sagemaker_submit_directory"
CONTAINER_LOG_LEVEL_PARAM_NAME = "sagemaker_container_log_level"
JOB_NAME_PARAM_NAME = "sagemaker_job_name"
MODEL_SERVER_WORKERS_PARAM_NAME = "sagemaker_model_server_workers"
SAGEMAKER_REGION_PARAM_NAME = "sagemaker_region"
SAGEMAKER_OUTPUT_LOCATION = "sagemaker_s3_output"


def _check_capacity_reservation_with_fallbacks(
    capacity_reservation_config: Optional[
        Union[Dict[str, Any], ProductionVariantCapacityReservationConfig]
    ],
    fallback_instance_types: List[str],
) -> None:
    """Refuse reserved capacity that instance pools cannot use, before anything is created.

    ``fallback_instance_types`` gives the variant instance pools of other instance types, and
    ``CreateEndpointConfig`` rejects two combinations of those pools with a reservation: a
    training plan (Capacity Blocks do not support mixed instance types), and the
    ``capacity-reservations-only`` preference (each pool's type would need the reservation's
    instance type, as no On-Demand fallback is allowed). An ML reservation without a preference
    stays valid: its instance type launches into the reservation and the other pools On-Demand.

    Raises:
        ValueError: For either rejected combination.
    """
    resolved = _resolve_capacity_reservation_config(capacity_reservation_config)
    if not resolved or not fallback_instance_types:
        return
    if ":training-plan/" in str(resolved.get("MlReservationArn", "")):
        raise ValueError(
            "capacity_reservation_config with a training plan cannot be combined with "
            "fallback_instance_types: SageMaker does not support training plans with instance "
            "pools of several instance types. Deploy on the training plan's instance type alone."
        )
    if resolved.get("CapacityReservationPreference") == "capacity-reservations-only":
        raise ValueError(
            'capacity_reservation_config with CapacityReservationPreference "capacity-'
            'reservations-only" cannot be combined with fallback_instance_types: the fallback '
            "instance types are not the reservation's instance type, and this preference allows "
            "no On-Demand fallback. Remove the preference to fall back to On-Demand, or remove "
            "fallback_instance_types."
        )


def _capacity_reservation_config_shape(
    capacity_reservation_config: Optional[
        Union[Dict[str, Any], ProductionVariantCapacityReservationConfig]
    ],
) -> Optional[ProductionVariantCapacityReservationConfig]:
    """Normalize a dict or shape capacity reservation config to the core shape."""
    resolved = _resolve_capacity_reservation_config(capacity_reservation_config)
    if not resolved:
        return None
    return ProductionVariantCapacityReservationConfig(
        capacity_reservation_preference=resolved.get("CapacityReservationPreference"),
        ml_reservation_arn=resolved.get("MlReservationArn"),
    )


def _normalize_tags(
    tags: Optional[Tags], key_name: str = "key", value_name: str = "value"
) -> List[Dict[str, Any]]:
    """Return ``tags`` as a list of ``{key_name: ..., value_name: ...}`` dicts.

    Accepts what :func:`format_tags` accepts: a ``{key: value}`` dict, or a list of
    ``{"Key": ..., "Value": ...}`` dicts, ``{"key": ..., "value": ...}`` dicts or
    ``sagemaker.core.shapes.Tag`` objects. The default ``{"key": ..., "value": ...}`` form is the
    one sagemaker-core ``create`` calls validate; they send it as ``{"Key": ..., "Value": ...}``.
    """
    normalized = []
    for tag in format_tags(tags) or []:
        if isinstance(tag, dict):
            key, value = tag.get("Key", tag.get("key")), tag.get("Value", tag.get("value"))
        else:
            key, value = tag.key, tag.value
        normalized.append({key_name: key, value_name: value})
    return normalized


def _merge_tags(tags: List[Dict[str, Any]], new_tags: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Append the ``new_tags`` whose key is not already in ``tags``, as ``add_tags`` does."""
    keys = {tag["key"] for tag in tags}
    return tags + [tag for tag in new_tags if tag["key"] not in keys]


# The characters unique_name_from_base appends to a base: "-<epoch seconds>-<4 hex digits>".
_UNIQUE_NAME_SUFFIX_LENGTH = 2 + 10 + 4
# The recommendation job starts its own deployments with these timeouts.
_RECOMMENDATION_STARTUP_TIMEOUT_SECONDS = 3600


def _unique_marked_name(base: str, marker: str) -> str:
    """Return a unique name of at most 63 characters that starts with ``base`` and ``marker``.

    The name is ``<base, shortened><marker>-<epoch seconds>-<4 hex digits>``, made by
    :func:`unique_name_from_base`. ``base`` is shortened to leave room for the marker, so
    ``unique_name_from_base`` never trims it.
    """
    trimmed = base[: 63 - _UNIQUE_NAME_SUFFIX_LENGTH - len(marker)]
    return unique_name_from_base(f"{trimmed}{marker}")


def _instance_type_marker(instance_type: str) -> str:
    """Return the name marker of an instance type: ``"ml.g5.12xlarge"`` -> ``"-g5-12xlarge"``."""
    return "-" + instance_type.removeprefix("ml.").replace(".", "-")


def _fallback_container(
    base_image: Optional[str],
    base_env: Optional[Dict[str, str]],
    primary_image: Optional[str],
    primary_env: Optional[Dict[str, str]],
    fallback_image: Optional[str],
    fallback_env: Optional[Dict[str, str]],
) -> Tuple[Optional[str], Dict[str, str]]:
    """Return the ``(image, environment)`` that serves a model on a fallback instance type.

    ``base_*`` is the container of the model on the variant, ``primary_*`` the hosting
    configuration it was built with for the deployment's instance type, and ``fallback_*`` the
    hosting configuration published for the fallback instance type. The image is the fallback's
    when the base image came from the primary's hosting configuration, else the base image (an
    image the user supplied is kept on every pool). The environment drops each base key whose
    value is the primary's (it came from the configuration), keeps every other base key (the
    user's, including an override of a configuration key), and adds each fallback key not
    already present, so each path keeps the precedence its build used.
    """
    image = fallback_image if base_image == primary_image else base_image
    primary_env = primary_env or {}
    env = {
        key: value
        for key, value in (base_env or {}).items()
        if key not in primary_env or primary_env[key] != value
    }
    for key, value in (fallback_env or {}).items():
        env.setdefault(key, value)
    return image, env


def _instance_pools(
    primary: str, overrides: Dict[str, Optional[str]], as_dicts: bool = False
) -> Union[List[InstancePool], List[Dict[str, Any]]]:
    """Return a variant's instance pools: ``primary`` at priority 1, then each fallback in order.

    ``overrides`` maps each fallback instance type, in priority order, to the model that serves
    it (its pool's ``ModelNameOverride``), or None for the variant's model. ``as_dicts`` returns
    ``{"InstanceType", "Priority", "ModelNameOverride"}`` dicts, for
    :func:`sagemaker.core.helper.session_helper.production_variant`, instead of
    ``InstancePool`` shapes.
    """
    pools = [(primary, 1, None)] + [
        (instance_type, priority, model_name)
        for priority, (instance_type, model_name) in enumerate(overrides.items(), start=2)
    ]
    if as_dicts:
        return [
            {
                "InstanceType": instance_type,
                "Priority": priority,
                **({"ModelNameOverride": model_name} if model_name else {}),
            }
            for instance_type, priority, model_name in pools
        ]
    return [
        InstancePool(
            instance_type=instance_type,
            priority=priority,
            **({"model_name_override": model_name} if model_name else {}),
        )
        for instance_type, priority, model_name in pools
    ]


@dataclass
class ModelBuilder(_InferenceRecommenderMixin, _ModelBuilderServers, _ModelBuilderUtils):
    """Unified interface for building and deploying machine learning models.

    ModelBuilder provides a streamlined workflow for preparing and deploying ML models to
    Amazon SageMaker. It supports multiple frameworks (PyTorch, TensorFlow, HuggingFace, etc.),
    model servers (TorchServe, TGI, Triton, etc.), and deployment modes (SageMaker endpoints,
    local containers, in-process).

    The typical workflow involves three steps:
    1. Initialize ModelBuilder with your model and configuration
    2. Call build() to create a deployable Model resource
    3. Call deploy() to create an Endpoint resource for inference

    Resource reuse:
        Both build() and deploy() accept ``reuse_resources`` (default False), and it
        must be set on each call you want to reuse — the flag is honored per call, not
        inherited. When True, ModelBuilder tags each resource it creates with the model
        source and, on a subsequent call for the same source, discovers the existing
        endpoint instead of creating a duplicate (logging a warning; it does not raise).
        This is useful because endpoint creation is slow and constrained by
        accelerated-instance capacity.

        - build(reuse_resources=True): on a hit, creates no new Model/EndpointConfig/
          Endpoint and sets ``built_model`` to the existing Model backing the reused
          endpoint.
        - deploy(reuse_resources=True): on a hit, returns the existing endpoint instead
          of creating a new one.

    Example:
        >>> from sagemaker.serve.model_builder import ModelBuilder
        >>> from sagemaker.serve.mode.function_pointers import Mode
        >>>
        >>> # Initialize with a trained model
        >>> model_builder = ModelBuilder(
        ...     model=my_pytorch_model,
        ...     role_arn="arn:aws:iam::123456789012:role/SageMakerRole",
        ...     instance_type="ml.m5.xlarge"
        ... )
        >>>
        >>> # Build the model (creates SageMaker Model resource)
        >>> model = model_builder.build()
        >>>
        >>> # Reuse an existing endpoint if one was already built from this source
        >>> model_builder.build(reuse_resources=True)
        >>> endpoint = model_builder.deploy(reuse_resources=True)
        >>>
        >>> # Deploy to endpoint (creates SageMaker Endpoint resource)
        >>> endpoint = model_builder.deploy(endpoint_name="my-endpoint")
        >>>
        >>> # Make predictions
        >>> result = endpoint.invoke(data=input_data)

    Args:
        model: The model to deploy. Can be a trained model object, ModelTrainer, TrainingJob,
            ModelPackage, JumpStart model ID string, or a raw S3 URI string pointing to model
            artifacts. For a raw S3 URI that targets a Nova base model, supply the base model
            via ``model_metadata={"BASE_MODEL_NAME": "..."}``. Either model or inference_spec
            is required.
        model_path: Local directory path where model artifacts are stored or will be downloaded.
        inference_spec: Custom inference specification with load() and invoke() functions.
        schema_builder: Defines input/output schema for serialization and deserialization.
        modelbuilder_list: List of ModelBuilder objects for multi-model deployments.
        pipeline_models: List of Model objects for creating inference pipelines.
        role_arn: IAM role ARN for SageMaker to assume.
        sagemaker_session: Session object for managing SageMaker API interactions.
        image_uri: Container image URI. Auto-selected if not specified.
        s3_model_data_url: S3 URI where model artifacts are stored or will be uploaded.
        source_code: Source code configuration for custom inference code.
        env_vars: Environment variables to set in the container.
        model_server: Model server to use (TORCHSERVE, TGI, TRITON, etc.).
        model_metadata: Dictionary to override model metadata (HF_TASK, MLFLOW_MODEL_PATH, etc.).
        log_level: Logging level for ModelBuilder operations (default: logging.DEBUG).
        content_type: MIME type of input data. Auto-derived from schema_builder if provided.
        accept_type: MIME type of output data. Auto-derived from schema_builder if provided.
        compute: Compute configuration specifying instance type and count.
        network: Network configuration including VPC settings and network isolation.
        instance_type: EC2 instance type for deployment (e.g., 'ml.m5.large').
        mode: Deployment mode (SAGEMAKER_ENDPOINT, LOCAL_CONTAINER, or IN_PROCESS).

    Note:
        ModelBuilder returns sagemaker.core.resources.Model and sagemaker.core.resources.Endpoint
        objects, not the deprecated PySDK Model and Predictor classes. Use endpoint.invoke()
        instead of predictor.predict() for inference.
    """

    # pylint: disable=attribute-defined-outside-init
    # Attributes are populated by build()/deploy() and the server/util mixins
    # during the build pipeline rather than in __init__, by design.

    # ========================================
    # Core Model Definition
    # ========================================
    model: Optional[
        Union[object, str, ModelTrainer, BaseTrainer, TrainingJob, ModelPackage, List[Model]]
    ] = field(
        default=None,
        metadata={
            "help": "The model object, JumpStart model ID, or training job from which to extract "
            "model artifacts. Can be a trained model object, ModelTrainer, TrainingJob, "
            "ModelPackage, JumpStart model ID string, or list of core models. "
            "Either model or inference_spec is required."
        },
    )
    model_path: Optional[str] = field(
        default_factory=lambda: "/tmp/sagemaker/model-builder/" + uuid.uuid1().hex,
        metadata={
            "help": "Local directory path where model artifacts are stored or will be downloaded. "
            "Defaults to a temporary directory under /tmp/sagemaker/model-builder/."
        },
    )
    inference_spec: Optional[InferenceSpec] = field(
        default=None,
        metadata={
            "help": "Custom inference specification with load() and invoke() functions for "
            "model loading and inference logic. Either model or inference_spec is required."
        },
    )
    schema_builder: Optional[SchemaBuilder] = field(
        default=None,
        metadata={
            "help": "Defines the input/output schema for the model. The schema builder handles "
            "serialization and deserialization of data between client and server. Can be omitted "
            "for certain HuggingFace models with supported task types."
        },
    )
    modelbuilder_list: Optional[List["ModelBuilder"]] = field(
        default=None,
        metadata={
            "help": "List of ModelBuilder objects for multi-model or inference component deployments. "
            "Used when deploying multiple models to a single endpoint."
        },
    )
    role_arn: Optional[str] = field(
        default=None,
        metadata={
            "help": "IAM role ARN for SageMaker to assume when creating models and endpoints. "
            "If not specified, attempts to use the default SageMaker execution role."
        },
    )
    sagemaker_session: Optional[Session] = field(
        default=None,
        metadata={
            "help": "Session object for managing interactions with SageMaker APIs and AWS services. "
            "If not specified, creates a session using the default AWS configuration."
        },
    )
    image_uri: Optional[StrPipeVar] = field(
        default=None,
        metadata={
            "help": "Container image URI for the model. If not specified, automatically selects "
            "an appropriate SageMaker-provided container based on framework and model server."
        },
    )
    s3_model_data_url: Optional[Union[str, PipelineVariable, Dict[str, Any]]] = field(
        default=None,
        metadata={
            "help": "S3 URI where model artifacts are stored or will be uploaded. If not specified, "
            "model artifacts are uploaded to a default S3 location."
        },
    )
    source_code: Optional[SourceCode] = field(
        default=None,
        metadata={
            "help": "Source code configuration for custom inference code, including source directory, "
            "entry point script, and dependencies."
        },
    )
    env_vars: Optional[Dict[str, StrPipeVar]] = field(
        default_factory=dict,
        metadata={
            "help": "Environment variables to set in the model container at runtime. Used to pass "
            "configuration and secrets to the inference code."
        },
    )
    model_server: Optional[ModelServer] = field(
        default=None,
        metadata={
            "help": "Model server to use for serving the model. Options include TORCHSERVE, MMS, "
            "TENSORFLOW_SERVING, DJL_SERVING, TRITON, TGI, and TEI. Required when using a custom image_uri."
        },
    )
    model_metadata: Optional[Dict[str, Any]] = field(
        default=None,
        metadata={
            "help": "Dictionary to override model metadata. Supported keys: HF_TASK (for HuggingFace "
            "models without task metadata), MLFLOW_MODEL_PATH (local or S3 path to MLflow artifacts), "
            "FINE_TUNING_MODEL_PATH (S3 path to fine-tuned model), FINE_TUNING_JOB_NAME (fine-tuning "
            "job name), CUSTOM_MODEL_PATH (local or S3 path to custom model artifacts), and "
            "BASE_MODEL_NAME (base model identifier for a raw S3 URI model, e.g. a Nova checkpoint "
            "deployed without a ModelPackage). "
            "FINE_TUNING_MODEL_PATH and FINE_TUNING_JOB_NAME are mutually exclusive."
        },
    )
    log_level: Optional[int] = field(
        default=logging.DEBUG,
        metadata={
            "help": "Logging level for ModelBuilder operations. Valid values are logging.CRITICAL, "
            "logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG, and logging.NOTSET. "
            "Controls verbosity of ModelBuilder logs."
        },
    )
    content_type: Optional[str] = field(
        default=None,
        metadata={
            "help": "MIME type of the input data for inference requests (e.g., 'application/json', "
            "'text/csv'). Automatically derived from the input sample if schema_builder is provided, "
            "but can be overridden."
        },
    )
    accept_type: Optional[str] = field(
        default=None,
        metadata={
            "help": "MIME type of the output data from inference responses (e.g., 'application/json'). "
            "Automatically derived from the output sample if schema_builder is provided, but can be overridden."
        },
    )

    compute: Optional[Compute] = field(
        default=None,
        metadata={
            "help": "Compute configuration specifying instance type and instance count for deployment. "
            "Alternative to specifying instance_type separately."
        },
    )
    network: Optional[Networking] = field(
        default=None,
        metadata={
            "help": "Network configuration including VPC settings (subnets, security groups) and "
            "network isolation settings for the model and endpoint."
        },
    )

    instance_type: Optional[str] = field(
        default=None,
        metadata={
            "help": "EC2 instance type for model deployment (e.g., 'ml.m5.large', 'ml.g5.xlarge'). "
            "Used to determine appropriate container images and for deployment."
        },
    )
    mode: Optional[Mode] = field(
        default=Mode.SAGEMAKER_ENDPOINT,
        metadata={
            "help": "Deployment mode for the model. Options: Mode.SAGEMAKER_ENDPOINT (deploy to "
            "SageMaker endpoint), Mode.LOCAL_CONTAINER (run locally in Docker container for testing), "
            "Mode.IN_PROCESS (run locally in current Python process for testing)."
        },
    )

    _base_name: Optional[str] = field(default=None, init=False)
    _is_sharded_model: Optional[bool] = field(default=False, init=False)
    _tags: Optional[Tags] = field(default=None, init=False)
    _optimizing: bool = field(default=False, init=False)
    _deployment_config: Optional[Dict[str, Any]] = field(default=None, init=False)
    _selected_hosting_config: Optional[Dict[str, Any]] = field(default=None, init=False)
    # deploy(fallback_instance_types=..., variant_instance_provision_timeout_in_seconds=...).
    _fallback_instance_types: List[str] = field(default_factory=list, init=False)
    _variant_provision_timeout: Optional[int] = field(default=None, init=False)

    shadow_endpoint_config_name: Optional[str] = field(
        default=None,
        init=False,
        metadata={
            "help": "Set by deploy(shadow=True): the new endpoint configuration that adds the "
            "shadow variant. Its name is unique to the deployment and contains '-shadow'. None "
            "for other deployments."
        },
    )
    previous_endpoint_config_name: Optional[str] = field(
        default=None,
        init=False,
        metadata={
            "help": "Set by deploy(shadow=True): the endpoint configuration the endpoint served "
            "before the shadow update. None for other deployments."
        },
    )
    merged_model_name: Optional[str] = field(
        default=None,
        init=False,
        metadata={
            "help": "Set by a single-model (endpoint_type=EndpointType.MODEL_BASED) or shadow "
            "deployment of a LoRA fine-tuned model: the model created from its merged weights. "
            "Its name is unique to the deployment and contains '-merged'. None for other "
            "deployments."
        },
    )
    instance_pool_model_names: Optional[Dict[str, str]] = field(
        default=None,
        init=False,
        metadata={
            "help": "Set by deploy(): for deploy(fallback_instance_types=...), maps each fallback "
            "instance type that got its own model to that model's name, which is unique to the "
            "deployment and contains the instance type, such as '-g5-12xlarge'. {} when no "
            "fallback got a model, and for other deployments."
        },
    )

    shared_libs: List[str] = field(
        default_factory=list,
        metadata={"help": "DEPRECATED: Use configure_for_torchserve() instead"},
    )
    dependencies: Optional[Dict[str, Any]] = field(
        default_factory=lambda: {"auto": True},
        metadata={"help": "DEPRECATED: Use configure_for_torchserve() instead"},
    )
    image_config: Optional[Dict[str, StrPipeVar]] = field(
        default=None,
        metadata={"help": "DEPRECATED: Use configure_for_torchserve() instead"},
    )

    def _create_session_with_region(self):
        """Create a SageMaker session with the correct region."""
        if hasattr(self, "region") and self.region:
            import boto3

            boto_session = boto3.Session(region_name=self.region)
            return Session(boto_session=boto_session)
        return Session()

    def __post_init__(self) -> None:
        """Initialize ModelBuilder after instantiation."""
        import warnings

        self._built_model_was_reused = False

        if self.sagemaker_session is None:
            self.sagemaker_session = self._create_session_with_region()

        # Set logger level based on log_level parameter
        if self.log_level is not None:
            logger.setLevel(self.log_level)

        self._warn_about_deprecated_parameters(warnings)
        self._initialize_region()
        self._initialize_compute_config()
        self._initialize_network_config()
        self._initialize_defaults()
        self._initialize_jumpstart_config()
        self._initialize_script_mode_variables()

    def _warn_about_deprecated_parameters(self, warnings) -> None:
        """Issue deprecation warnings for legacy parameters."""
        if self.shared_libs:
            warnings.warn(
                "The 'shared_libs' parameter is deprecated. Use configure_for_torchserve() instead.",
                DeprecationWarning,
                stacklevel=3,
            )

        if self.dependencies and self.dependencies != {"auto": False}:
            warnings.warn(
                "The 'dependencies' parameter is deprecated. Use configure_for_torchserve() instead.",
                DeprecationWarning,
                stacklevel=3,
            )

        if self.image_config is not None:
            warnings.warn(
                "The 'image_config' parameter is deprecated. Use configure_for_torchserve() instead.",
                DeprecationWarning,
                stacklevel=3,
            )

    def _initialize_compute_config(self) -> None:
        """Initialize compute configuration from Compute object."""
        if self.compute:
            self.instance_type = self.compute.instance_type
            self.instance_count = self.compute.instance_count or 1
        else:
            if not hasattr(self, "instance_type") or self.instance_type is None:
                self.instance_type = None
            if not hasattr(self, "instance_count") or self.instance_count is None:
                self.instance_count = 1

        self._user_provided_instance_type = bool(
            (self.compute and self.compute.instance_type) or self.instance_type
        )

        if not self.instance_type:
            self.instance_type = self._get_default_instance_type()

    def _initialize_network_config(self) -> None:
        """Initialize network configuration from Networking object."""
        if self.network:
            if hasattr(self.network, "vpc_config") and self.network.vpc_config:
                self.vpc_config = self.network.vpc_config
            else:
                self.vpc_config = (
                    {
                        "Subnets": self.network.subnets or [],
                        "SecurityGroupIds": self.network.security_group_ids or [],
                    }
                    if (self.network.subnets or self.network.security_group_ids)
                    else None
                )
            self._enable_network_isolation = self.network.enable_network_isolation
        else:
            if not hasattr(self, "vpc_config"):
                self.vpc_config = None
            if not hasattr(self, "_enable_network_isolation"):
                self._enable_network_isolation = False

    def _initialize_region(self) -> None:
        """Resolve the region before any spec lookups that depend on it.

        Must run before _initialize_compute_config: JumpStart default
        instance type resolution requires self.region to exist.
        """
        # Set region with priority: user input > sagemaker session > AWS account region > default
        if not hasattr(self, "region") or not self.region:
            if self.sagemaker_session and self.sagemaker_session.boto_region_name:
                self.region = self.sagemaker_session.boto_region_name
            else:
                # Try to get region from boto3 session (AWS account config)
                try:
                    import boto3

                    self.region = boto3.Session().region_name or None
                except Exception:
                    self.region = None  # Default fallback

    def _initialize_defaults(self) -> None:
        """Initialize default values for unset parameters."""
        if not hasattr(self, "model_name") or self.model_name is None:
            self.model_name = "model-" + str(uuid.uuid4())[:8]

        if not hasattr(self, "mode") or self.mode is None:
            self.mode = Mode.SAGEMAKER_ENDPOINT

        if not hasattr(self, "env_vars") or self.env_vars is None:
            self.env_vars = {}

        # Region is resolved earlier in _initialize_region(); re-run for safety
        # in case callers invoke _initialize_defaults directly.
        self._initialize_region()

        # At construction, only resolve a default role when none was supplied (so
        # building a ModelBuilder does no IAM work when a role is given). The
        # resolved role is validated for serving permissions at the actual
        # build/deploy operation (see _create_model), where a RoleValidationError
        # explains remediation if it is insufficient.
        if not self.role_arn:
            self.role_arn = resolve_and_validate_role(
                provided_role=None,
                role_type="serving",
                sagemaker_session=self.sagemaker_session,
            )

        self._metadata_configs = None
        self.s3_upload_path = None
        self.container_config = "host"
        self.inference_recommender_job_results = None
        self.container_log_level = logging.INFO

        if not hasattr(self, "framework"):
            self.framework = None
        if not hasattr(self, "framework_version"):
            self.framework_version = None

    def _fetch_default_instance_type_for_custom_model(self) -> str:
        hosting_configs = self._fetch_hosting_configs_for_custom_model()
        default_instance_type = hosting_configs.get("InstanceType")
        if not default_instance_type:
            raise ValueError(
                "Model is not supported for deployment. "
                "The hosting configuration does not specify a default instance type. "
                "Please specify an instance_type explicitly or use a different model."
            )
        logger.info(f"Fetching Instance Type from Hosting Configs - {default_instance_type}")
        return default_instance_type

    def _resolve_model_artifact_uri(self) -> Optional[str]:
        """Resolve the correct model artifact URI based on deployment type.

        This method determines the appropriate S3 URI for model artifacts depending on
        whether we're deploying a base model, a fine-tuned adapter (LORA), or a fully
        fine-tuned model.

        Returns:
            Optional[str]: S3 URI to model artifacts, or None when not needed

        Logic:
            - For LORA adapters: Returns None (adapter weights are separate)
            - For fine-tuned models: Returns None (model data is handled by the recipe/container)
            - For base models: Uses HostingArtifactUri from JumpStart hub metadata
            - For non-model-customization: Returns None

        Raises:
            ValueError: If model package or hub metadata is unavailable when needed
        """
        # Check if this is a LORA adapter deployment
        peft_type = self._fetch_peft()
        if peft_type == "LORA":
            # LORA adapters don't need artifact_url - they reference base component
            return None

        # For model customization deployments, check if we have a model package
        if self._is_model_customization():
            model_package = self._fetch_model_package()
            if model_package:
                if (
                    hasattr(model_package, "inference_specification")
                    and model_package.inference_specification
                    and hasattr(model_package.inference_specification, "containers")
                    and model_package.inference_specification.containers
                ):

                    container = model_package.inference_specification.containers[0]

                    # For fine-tuned models, return the S3 model weights path
                    if (
                        hasattr(container, "model_data_source")
                        and container.model_data_source
                        and hasattr(container.model_data_source, "s3_data_source")
                        and container.model_data_source.s3_data_source
                    ):
                        s3_uri = container.model_data_source.s3_data_source.s3_uri
                        if getattr(container, "is_checkpoint", None) is False:
                            hf_merged_uri = s3_uri.rstrip("/") + "/checkpoints/hf_merged/"
                            return hf_merged_uri
                        return s3_uri

                    # For base models, get HostingArtifactUri from JumpStart
                    if hasattr(container, "base_model") and container.base_model:
                        try:
                            hub_document = self._fetch_hub_document_for_custom_model()
                            hosting_artifact_uri = hub_document.get("HostingArtifactUri")
                            if hosting_artifact_uri:
                                return hosting_artifact_uri
                            logger.warning(
                                "HostingArtifactUri not found in JumpStart hub metadata. "
                                "Deployment may fail if artifact URI is required."
                            )
                            return None
                        except Exception as e:
                            logger.warning(
                                f"Failed to retrieve HostingArtifactUri from JumpStart metadata: {e}. "
                                f"Proceeding without artifact URI."
                            )
                            return None

        # For non-model-customization deployments, return None
        return None

    def _infer_instance_type_from_jumpstart(self) -> str:
        """Infer the appropriate instance type from JumpStart model metadata.

        Queries JumpStart metadata for the base model and selects an appropriate
        instance type from the supported list. Prefers GPU instance types for
        models that require GPU acceleration.

        Returns:
            str: The inferred instance type (e.g., 'ml.g5.12xlarge')

        Raises:
            ValueError: If instance type cannot be inferred from metadata
        """
        try:
            # Get the hub document which contains hosting configurations
            hub_document = self._fetch_hub_document_for_custom_model()
            hosting_configs = hub_document.get("HostingConfigs")

            if not hosting_configs:
                raise ValueError(
                    "Unable to infer instance type: Model does not have hosting configuration. "
                    "Please specify instance_type explicitly."
                )

            # Get the default hosting config
            config = next(
                (cfg for cfg in hosting_configs if cfg.get("Profile") == "Default"),
                hosting_configs[0],
            )

            # Extract supported instance types
            supported_instance_types = config.get("SupportedInstanceTypes", [])
            default_instance_type = config.get("InstanceType") or config.get("DefaultInstanceType")

            if not supported_instance_types and not default_instance_type:
                raise ValueError(
                    "Unable to infer instance type: Model metadata does not specify "
                    "supported instance types. Please specify instance_type explicitly."
                )

            # If default instance type is specified, use it
            if default_instance_type:
                logger.info(
                    f"Inferred instance type from JumpStart metadata: {default_instance_type}"
                )
                return default_instance_type

            # Fallback to first supported instance type
            selected_type = supported_instance_types[0]
            logger.info(f"Inferred instance type from JumpStart metadata: {selected_type}")
            return selected_type

        except Exception as e:
            # Provide helpful error message with context
            error_msg = (
                f"Unable to infer instance type for model customization deployment: {str(e)}. "
                "Please specify instance_type explicitly when creating ModelBuilder."
            )

            # Try to provide available instance types in error message if possible
            try:
                hub_document = self._fetch_hub_document_for_custom_model()
                hosting_configs = hub_document.get("HostingConfigs", [])
                if hosting_configs:
                    config = next(
                        (cfg for cfg in hosting_configs if cfg.get("Profile") == "Default"),
                        hosting_configs[0],
                    )
                    supported_types = config.get("SupportedInstanceTypes", [])
                    if supported_types:
                        error_msg += f"\nSupported instance types for this model: {supported_types}"
            except Exception:
                pass

            raise ValueError(error_msg)

    def _fetch_hub_document_for_custom_model(self) -> dict:
        base_model: CoreBaseModel = (
            self._fetch_model_package().inference_specification.containers[0].base_model
        )
        # Prefer an explicitly configured hub (e.g. a private hub used for
        # testing or for sourcing pre-release hosting configs); fall back to the
        # public JumpStart hub when none is set.
        hub_name = getattr(self, "hub_name", None) or "SageMakerPublicHub"
        hub_content = HubContent.get(
            hub_content_type="Model",
            hub_name=hub_name,
            hub_content_name=base_model.hub_content_name,
            hub_content_version=base_model.hub_content_version,
        )
        return json.loads(hub_content.hub_content_document)

    def _fetch_hosting_configs_for_custom_model(self) -> dict:
        hosting_configs = self._fetch_hub_document_for_custom_model().get("HostingConfigs")
        if not hosting_configs:
            raise ValueError(
                "Model is not supported for deployment. "
                "The model does not have hosting configuration. "
                "Please use a model that supports deployment or contact AWS support for assistance."
            )
        return hosting_configs

    def _get_instance_resources(self, instance_type: str) -> tuple:
        """Get CPU and memory for an instance type by querying EC2.

        Args:
            instance_type: The SageMaker instance type (for example 'ml.g5.12xlarge')

        Returns:
            A ``(vcpus, memory_mib)`` tuple, or ``(None, None)`` when EC2 does not know the
            instance type or the call fails
        """
        try:
            spec = describe_instance_type(
                instance_type, session=self.sagemaker_session.boto_session
            )
        except Exception as e:
            logger.warning(
                f"Could not query instance type {instance_type}: {e}. "
                f"Unable to validate CPU requirements. Proceeding with recipe defaults."
            )
            return None, None
        return spec.vcpus, spec.memory_mib

    def _resolve_compute_requirements(
        self, instance_type: str, user_resource_requirements: Optional[ResourceRequirements] = None
    ) -> InferenceComponentComputeResourceRequirements:
        """Resolve compute requirements by merging JumpStart metadata with user config.

        Retrieves default compute requirements from JumpStart model metadata and merges
        them with user-provided ResourceRequirements. User-provided values take precedence
        over defaults. Automatically determines number_of_accelerator_devices_required for
        GPU instances when not explicitly provided.

        Args:
            instance_type: The EC2 instance type for deployment (e.g., 'ml.g5.12xlarge')
            user_resource_requirements: Optional user-provided resource requirements

        Returns:
            InferenceComponentComputeResourceRequirements with all fields populated

        Raises:
            ValueError: If requirements are incompatible with instance_type or if
                       accelerator count cannot be determined for GPU instances

        Requirements: 2.1, 3.1, 3.2, 3.4
        """
        # Start with defaults from JumpStart metadata
        hub_document = self._fetch_hub_document_for_custom_model()
        hosting_configs = hub_document.get("HostingConfigs", [])

        if not hosting_configs:
            raise ValueError(
                "Unable to resolve compute requirements: Model does not have hosting configuration. "
                "Please provide resource requirements explicitly."
            )

        # Get the default hosting config
        config = next(
            (cfg for cfg in hosting_configs if cfg.get("Profile") == "Default"), hosting_configs[0]
        )

        return self._resolve_compute_requirements_from_config(
            instance_type=instance_type,
            config=config,
            user_resource_requirements=user_resource_requirements,
        )

    def _resolve_compute_requirements_from_config(
        self,
        instance_type: str,
        config: dict,
        user_resource_requirements: Optional[ResourceRequirements] = None,
    ) -> InferenceComponentComputeResourceRequirements:
        """Resolve compute requirements from a hosting config dictionary.

        Helper method that extracts compute requirements from an already-fetched
        hosting config and merges with user-provided requirements.

        Args:
            instance_type: The EC2 instance type for deployment
            config: The hosting config dictionary from JumpStart metadata
            user_resource_requirements: Optional user-provided resource requirements

        Returns:
            InferenceComponentComputeResourceRequirements with all fields populated

        Raises:
            ValueError: If requirements are incompatible with instance_type
        """
        # Extract default compute requirements from metadata
        compute_resource_requirements = config.get("ComputeResourceRequirements", {})
        default_cpus = compute_resource_requirements.get("NumberOfCpuCoresRequired", 1)
        # Use 1024 MB as safe default for min_memory - metadata values can exceed
        # SageMaker inference component limits (which are lower than raw EC2 memory)
        default_memory_mb = 1024
        default_accelerators = compute_resource_requirements.get(
            "NumberOfAcceleratorDevicesRequired"
        )

        # Get actual instance resources for validation
        actual_cpus, actual_memory_mb = self._get_instance_resources(instance_type)

        # Adjust CPU count if it exceeds instance capacity
        if actual_cpus and default_cpus > actual_cpus:
            logger.warning(
                f"Default requirements request {default_cpus} CPUs but {instance_type} has {actual_cpus}. "
                f"Adjusting to {actual_cpus}."
            )
            default_cpus = actual_cpus

        # Initialize with defaults
        final_cpus = default_cpus
        final_min_memory = default_memory_mb
        final_max_memory = None
        final_accelerators = default_accelerators

        # Merge with user-provided requirements (user values take precedence)
        if user_resource_requirements:
            if user_resource_requirements.num_cpus is not None:
                final_cpus = user_resource_requirements.num_cpus
            if user_resource_requirements.min_memory is not None:
                final_min_memory = user_resource_requirements.min_memory
            if user_resource_requirements.max_memory is not None:
                final_max_memory = user_resource_requirements.max_memory
            if user_resource_requirements.num_accelerators is not None:
                final_accelerators = user_resource_requirements.num_accelerators

        # Determine accelerator count for GPU instances if not provided
        # Also strip accelerator count for CPU instances (AWS rejects it)
        is_gpu_instance = self._is_gpu_instance(instance_type)

        if not is_gpu_instance:
            # CPU instance - must NOT include accelerator count
            if final_accelerators is not None:
                logger.info(
                    f"Removing accelerator count ({final_accelerators}) for CPU instance type {instance_type}"
                )
            final_accelerators = None
        elif final_accelerators is None:
            # GPU instance without accelerator count - try to infer
            accelerator_count = self._infer_accelerator_count_from_instance_type(instance_type)
            if accelerator_count is not None:
                final_accelerators = accelerator_count
                logger.info(
                    f"Inferred {final_accelerators} accelerator device(s) for instance type {instance_type}"
                )
            else:
                # Cannot determine accelerator count - raise descriptive error
                raise ValueError(
                    f"Instance type '{instance_type}' requires accelerator device count specification.\n"
                    f"Please provide ResourceRequirements with number of accelerators:\n\n"
                    f"    from sagemaker.core.inference_config import ResourceRequirements\n\n"
                    f"    resource_requirements = ResourceRequirements(\n"
                    f"        requests={{\n"
                    f"            'num_accelerators': <number_of_gpus>,\n"
                    f"            'memory': {final_min_memory}\n"
                    f"        }}\n"
                    f"    )\n\n"
                    f"For {instance_type}, check AWS documentation for the number of GPUs available."
                )

        # Validate requirements are compatible with instance type
        # Only validate user-provided requirements (defaults are already adjusted above)
        if user_resource_requirements:
            if (
                actual_cpus
                and user_resource_requirements.num_cpus is not None
                and user_resource_requirements.num_cpus > actual_cpus
            ):
                raise ValueError(
                    f"Resource requirements incompatible with instance type '{instance_type}'.\n"
                    f"Requested: {user_resource_requirements.num_cpus} CPUs\n"
                    f"Available: {actual_cpus} CPUs\n"
                    f"Please reduce CPU requirements or select a larger instance type."
                )

            if (
                actual_memory_mb
                and user_resource_requirements.min_memory is not None
                and user_resource_requirements.min_memory > actual_memory_mb
            ):
                raise ValueError(
                    f"Resource requirements incompatible with instance type '{instance_type}'.\n"
                    f"Requested: {user_resource_requirements.min_memory} MB memory\n"
                    f"Available: {actual_memory_mb} MB memory\n"
                    f"Please reduce memory requirements or select a larger instance type."
                )

        # Create and return InferenceComponentComputeResourceRequirements
        requirements = InferenceComponentComputeResourceRequirements(
            min_memory_required_in_mb=final_min_memory, number_of_cpu_cores_required=final_cpus
        )

        if final_max_memory is not None:
            requirements.max_memory_required_in_mb = final_max_memory

        if final_accelerators is not None:
            requirements.number_of_accelerator_devices_required = final_accelerators

        return requirements

    def _infer_accelerator_count_from_instance_type(self, instance_type: str) -> Optional[int]:
        """Infer the number of accelerator devices by querying EC2 instance type info.

        Args:
            instance_type: The SageMaker instance type (for example 'ml.g5.12xlarge')

        Returns:
            Number of accelerator devices, or None for a CPU instance, an instance type EC2
            does not know, or a failed call
        """
        try:
            spec = describe_instance_type(
                instance_type, session=self.sagemaker_session.boto_session
            )
        except Exception as e:
            logger.warning(f"Could not query GPU count for {instance_type}: {e}.")
            return None
        if spec.gpu_count > 0:
            return spec.gpu_count
        return None

    def _is_gpu_instance(self, instance_type: str) -> bool:
        """Check if an instance type has GPUs by querying EC2.

        Args:
            instance_type: The EC2 instance type (e.g., 'ml.g5.12xlarge')

        Returns:
            True if the instance type has GPUs, False otherwise
        """
        gpu_count = self._infer_accelerator_count_from_instance_type(instance_type)
        return gpu_count is not None and gpu_count > 0

    @staticmethod
    def _extract_hosting_configs_from_hub(
        hub_document: Dict[str, Any], recipe_name: str
    ) -> List[Dict[str, Any]]:
        """Discover the raw ``HostingConfigs`` for a recipe from an already-fetched hub document.

        The authoritative hosting configurations live under
        ``RecipeCollection[<recipe>].HostingConfigs``. Falls back to the top-level
        ``HostingConfigs`` when the matching recipe entry does not carry its own (some models
        publish there instead). Returns ``[]`` when neither is present — callers decide whether an
        empty result is an error (fine-tuned) or a signal to try another path (e.g. Nova).

        This is the single source of truth for config discovery so that
        :meth:`_resolve_recipe_hosting_configs` (used by list/get/set_deployment_config) and
        :meth:`_fetch_and_cache_recipe_config` (used by build) never diverge — in particular the
        top-level fallback is honored on BOTH the selection and the build paths.
        """
        for recipe in hub_document.get("RecipeCollection", []):
            if recipe.get("Name") == recipe_name:
                configs = recipe.get("HostingConfigs")
                if configs:
                    return configs
                break
        return hub_document.get("HostingConfigs") or []

    def _resolve_recipe_hosting_configs(self) -> List[Dict[str, Any]]:
        """Return the raw ``HostingConfigs`` list published for this model's recipe.

        A fine-tuned (model-customization) model serves the base model under its recipe, so the
        authoritative hosting configurations live in the JumpStart hub document (recipe-level, with
        a top-level fallback — see :meth:`_extract_hosting_configs_from_hub`). Raises when neither
        is present.
        """
        hub_document = self._fetch_hub_document_for_custom_model()
        model_package = self._fetch_model_package()
        containers = getattr(
            getattr(model_package, "inference_specification", None), "containers", None
        )
        if not containers:
            raise ValueError(
                "Model is not supported for deployment: the model package has no inference "
                "container to resolve a recipe from."
            )
        recipe_name = getattr(containers[0].base_model, "recipe_name", None) or ""

        configs = self._extract_hosting_configs_from_hub(hub_document, recipe_name)
        if configs:
            return configs

        detail = f"recipe '{recipe_name}'" if recipe_name else "this model's recipe"
        message = (
            f"Model is not supported for deployment: {detail} does not publish any "
            "hosting configurations."
        )
        if self._is_nova_model():
            message += (
                " Nova models use built-in hosting configurations; choose one with "
                "ModelBuilder(instance_type=...)."
            )
        raise ValueError(message)

    # The DeploymentArgs key under which list_deployment_configs() reports every instance type a
    # fine-tuned model's config offers, the set that set_deployment_config() matches against.
    _DEPLOYMENT_CONFIG_OFFERED_INSTANCE_TYPES_KEY = "SupportedInstanceTypes"

    @staticmethod
    def _raw_config_instance_type(cfg: Dict[str, Any]) -> Optional[str]:
        """Instance type of a raw recipe ``HostingConfigs`` entry.

        Recipe entries publish the instance type under ``InstanceType`` or, for some, only
        ``DefaultInstanceType``. Every place that reads a raw entry's instance type MUST use this
        so normalization, selection, and build-time matching stay consistent (otherwise a
        ``DefaultInstanceType``-only config is listable/selectable but silently fails to re-match
        at build and falls back to Default).

        This returns the config's PRIMARY/default instance (the one used as the normalized
        identifier and materialization target). A config may additionally advertise more instances
        via ``SupportedInstanceTypes`` — use :meth:`_raw_config_offered_instances` for matching.
        A config that publishes neither ``InstanceType`` nor ``DefaultInstanceType`` falls back to
        the smallest (sorted-first) of its ``SupportedInstanceTypes``, so it still has a primary
        instance (and therefore a name, see :meth:`_hosting_config_name`).
        """
        return (
            cfg.get("InstanceType")
            or cfg.get("DefaultInstanceType")
            or min(cfg.get("SupportedInstanceTypes") or [], default=None)
        )

    @staticmethod
    def _raw_config_offered_instances(cfg: Dict[str, Any]) -> set:
        """The full set of instance types a raw recipe ``HostingConfigs`` entry offers.

        Recipe hosting configs are, by contract, per-instance bundles: each entry publishes a
        single instance type via ``InstanceType``/``DefaultInstanceType`` (this is the observed
        recipe shape and what :meth:`_normalize_hosting_config` surfaces as one config == one
        instance). A config MAY, however, also advertise additional instances under
        ``SupportedInstanceTypes``; when present, those are honored for MATCHING (filter and
        select) so a config is findable by any instance it offers — not only its default. The
        normalized output still carries the primary/default instance as its identifier.
        """
        offered = set(cfg.get("SupportedInstanceTypes") or [])
        primary = ModelBuilder._raw_config_instance_type(cfg)
        if primary:
            offered.add(primary)
        return offered

    @staticmethod
    def _hosting_config_name(cfg: Dict[str, Any]) -> Optional[str]:
        """Return the ``DeploymentConfigName`` of a recipe hosting config.

        A config with a ``Profile`` is named by it. An unnamed config is named by its own
        instance type only, not by the other instance types it offers: another config may be
        named by one of those.
        """
        return cfg.get("Profile") or ModelBuilder._raw_config_instance_type(cfg)

    def _base_config_supported_instances(self, config_name: str) -> set:
        """Instance types a base/JumpStart deployment config supports, from JumpStart metadata.

        A base config is a multi-instance bundle: its JumpStart metadata lists
        ``supported_inference_instance_types`` plus a ``default_inference_instance_type``. Unlike a
        recipe's per-instance bundle, ONE base config can be deployed on several instances, so
        matching by the single materialized instance would wrongly discard a config that supports
        the requested instance but defaults to another. Return the full supported set (union of the
        supported list and the default) so filtering is against what the config actually offers.
        """
        meta = (self._metadata_configs or {}).get(config_name)
        resolved = getattr(meta, "resolved_config", None) or {}
        supported = set(resolved.get("supported_inference_instance_types") or [])
        default = resolved.get("default_inference_instance_type")
        if default:
            supported.add(default)
        return supported

    @staticmethod
    def _normalize_hosting_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a raw recipe ``HostingConfigs`` entry to the base response shape.

        This matches the SAME shape the base/JumpStart ``list_deployment_configs``
        response uses, so a caller can iterate results from either pathway
        identically.

        The serving fields live under ``DeploymentArgs`` with the SAME keys the base response
        nests (``ImageUri``, ``InstanceType``, ``Environment``, ``ComputeResourceRequirements``,
        ``ModelData``, ``ModelPackageArn``, ``ModelDataDownloadTimeout``,
        ``ContainerStartupHealthCheckTimeout``, ``AdditionalDataSources``), plus the additive
        ``SupportedInstanceTypes`` (sorted): every instance type the config offers, i.e. the set
        that the ``instance_type`` filter and :meth:`set_deployment_config` match on. This
        normalized (fine-tuned) shape always populates all of these keys, using ``None`` for values
        a recipe does not provide. NOTE: the base/JumpStart response is built from a slotted
        dataclass whose ``to_json()`` OMITS unset slots, so a base config may be MISSING some of
        these keys entirely. The normalized shape is therefore a superset of the base shape, not
        byte-identical to it — a caller iterating results from both pathways should use ``.get()``
        for the optional ``DeploymentArgs`` keys rather than direct indexing. ``BenchmarkMetrics``/
        ``AccelerationConfigs`` are ``None`` (recipes don't publish these today; extensible —
        populate when recipes do). ``IsDefault`` is an additive convenience the recipe uniquely
        provides (it marks one config with ``Profile == "Default"``); base responses carry no such
        flag, so callers of the base pathway must not assume it is present.
        """
        profile = cfg.get("Profile")
        instance_type = ModelBuilder._raw_config_instance_type(cfg)
        # Nested dicts are copied so a caller mutating a returned config cannot corrupt the raw
        # recipe config (or the stored selection, which get_deployment_config normalizes).
        return {
            # Configs are mostly unnamed (only "Default" has a Profile); fall back to the config's
            # OWN primary instance type (see _hosting_config_name). The name is stable: it never
            # tracks the instance a config is listed/materialized for, so the same config has the
            # same name in every listing and can be selected by it (config_name=...). It is not
            # guaranteed unique — two unnamed configs with the same primary instance share a name;
            # the setter rejects such ambiguity.
            "DeploymentConfigName": ModelBuilder._hosting_config_name(cfg),
            "DeploymentArgs": {
                "ImageUri": cfg.get("EcrAddress"),
                "InstanceType": instance_type,
                ModelBuilder._DEPLOYMENT_CONFIG_OFFERED_INSTANCE_TYPES_KEY: sorted(
                    ModelBuilder._raw_config_offered_instances(cfg)
                ),
                "Environment": dict(cfg.get("Environment") or {}),
                "ComputeResourceRequirements": dict(cfg.get("ComputeResourceRequirements") or {}),
                # Keys the base DeploymentArgs carries that recipe configs don't populate — present
                # as None so this fine-tuned shape is a compatible SUPERSET of the base
                # DeploymentArgs (the base to_json() omits unset slots, so base configs may lack
                # these keys; callers should .get() them, not index).
                "ModelData": None,
                "ModelPackageArn": None,
                "ModelDataDownloadTimeout": None,
                "ContainerStartupHealthCheckTimeout": None,
                "AdditionalDataSources": None,
            },
            "BenchmarkMetrics": None,
            "AccelerationConfigs": None,
            "IsDefault": profile == "Default",
        }

    @staticmethod
    def _materialize_normalized_for_instance(
        norm: Dict[str, Any], instance_type: str
    ) -> Dict[str, Any]:
        """Surface ``instance_type`` as the instance of an already-normalized config.

        Used when a config is returned in response to an instance-type filter: the returned data
        should be materialized for the requested instance. For the common per-instance bundle this
        is a no-op (the config's instance already equals the request). For a config that offered
        the instance only via ``SupportedInstanceTypes`` (default differs), this rewrites the
        nested ``InstanceType`` only. The ``DeploymentConfigName`` is left untouched — an unnamed
        config stays named by its own primary instance type (see :meth:`_hosting_config_name`), so
        its name never collides with another config that is named by the requested instance.
        """
        if norm["DeploymentArgs"].get("InstanceType") == instance_type:
            return norm
        materialized = copy.deepcopy(norm)
        materialized["DeploymentArgs"]["InstanceType"] = instance_type
        return materialized

    def _select_recipe_hosting_config(self, hosting_configs: list) -> dict:
        """Select which recipe hosting configuration to apply.

        A recipe publishes several pre-benchmarked hosting configurations (its
        ``HostingConfigs``); each is a self-consistent bundle of an instance type,
        serving container image (``EcrAddress``), container ``Environment`` (e.g.
        ``OPTION_TENSOR_PARALLEL_DEGREE``), and ``ComputeResourceRequirements``.

        Selection precedence — note the two input mechanisms have deliberately different
        no-match semantics:

        1. EXPLICIT selection via :meth:`set_deployment_config` (``_selected_hosting_config``):
           the stored raw config is applied exactly. If its instance type is no longer published
           at build time, this RAISES — an explicit selection is never silently downgraded to
           Default.
        2. CONSTRUCTOR-supplied ``instance_type`` (``_user_provided_instance_type`` with no explicit
           selection): the config whose ``InstanceType`` matches is applied so its image,
           environment, and compute requirements travel together. If it matches no published
           config, this WARNS and falls back to Default (precedence 3) — preserving prior behavior
           for direct callers who pin an instance without selecting a published bundle. Prefer
           :meth:`set_deployment_config` for fail-fast behavior.
        3. The ``Default`` config (or the first entry) — when no instance type was supplied, or the
           constructor-supplied instance type matched no published config.

        Args:
            hosting_configs: The recipe's ``HostingConfigs`` list.

        Returns:
            The selected hosting config dict.
        """
        if not hosting_configs:
            raise ValueError(
                "Model is not supported for deployment: no hosting configurations to select from."
            )
        if self._selected_hosting_config is not None:
            # An explicit set_deployment_config() selection is applied EXACTLY (the stored raw
            # config), never a re-derived one — so a hub-document change between selection and
            # build cannot silently swap in different image/environment/compute values. If the
            # selected instance type is no longer published at build time, fail loudly rather than
            # fall back to Default (an explicit selection must be honored or surfaced).
            selected_instance = self._raw_config_instance_type(self._selected_hosting_config)
            selected_offered = self._raw_config_offered_instances(self._selected_hosting_config)
            # Still published if any fresh config shares an offered instance with the stored
            # selection (matching the supported-set semantics used for selection).
            still_published = any(
                self._raw_config_offered_instances(cfg) & selected_offered
                for cfg in hosting_configs
            )
            if not still_published:
                raise ValueError(
                    "The deployment config previously selected via set_deployment_config() for "
                    f"instance type '{selected_instance}' is no longer published by this model's "
                    "recipe. Re-select an available config with "
                    "set_deployment_config(instance_type=...)."
                )
            return self._selected_hosting_config

        if self._user_provided_instance_type and self.instance_type:
            match = next(
                (
                    cfg
                    for cfg in hosting_configs
                    if self.instance_type in self._raw_config_offered_instances(cfg)
                ),
                None,
            )
            if match is not None:
                logger.info(
                    "Selected recipe hosting config for instance type %s.",
                    self.instance_type,
                )
                return match
            logger.warning(
                "Instance type %s does not match any published hosting config for this "
                "recipe; falling back to the Default hosting config's container image, "
                "environment, and compute requirements. Published instance types: %s",
                self.instance_type,
                [self._raw_config_instance_type(cfg) for cfg in hosting_configs],
            )
        return next(
            (cfg for cfg in hosting_configs if cfg.get("Profile") == "Default"),
            hosting_configs[0],
        )

    def _fetch_and_cache_recipe_config(self):
        """Fetch and cache image URI, compute requirements, and s3_upload_path from recipe during build."""
        hub_document = self._fetch_hub_document_for_custom_model()
        model_package = self._fetch_model_package()
        container = model_package.inference_specification.containers[0]
        recipe_name = getattr(container.base_model, "recipe_name", None) or ""

        if not self.s3_upload_path:
            from sagemaker.serve.utils.model_package_utils import get_s3_uri_from_inference_spec

            s3_uri = get_s3_uri_from_inference_spec(model_package.inference_specification)
            if s3_uri:
                self.s3_upload_path = s3_uri

        # Nova models resolve through their dedicated path (per-tier SMI validation + Nova env
        # precedence, where user overrides are applied LAST), regardless of where their hosting
        # configs live in the hub document. This MUST run before the generic recipe branch below —
        # otherwise a Nova model that publishes top-level HostingConfigs would be diverted to the
        # generic path and skip _validate_nova_smi_config / invert env precedence.
        if self._is_nova_model():
            nova_config = self._get_nova_hosting_config(instance_type=self.instance_type)
            if not self.image_uri:
                # Defense-in-depth: reject a hub-sourced image URI that spoofs an ECR host before
                # it can propagate to LocalContainerMode's docker login (see check_image_uri).
                validate_hub_ecr_address(nova_config["image_uri"])
                self.image_uri = nova_config["image_uri"]
            if self.env_vars:
                user_overrides = dict(self.env_vars)
                self.env_vars = dict(nova_config["env_vars"])
                self.env_vars.update(user_overrides)
            else:
                self.env_vars = nova_config["env_vars"]
            if not self.instance_type:
                self.instance_type = nova_config["instance_type"]
            self._validate_nova_smi_config()
            return

        # Use the SAME discovery logic as the selection API (recipe-level + top-level fallback) so
        # a config that was listable/selectable via list/set_deployment_config is also applied here
        # at build time. Previously this walked only recipe-level HostingConfigs, so a selected
        # top-level config was silently dropped at build.
        hosting_configs = self._extract_hosting_configs_from_hub(hub_document, recipe_name)
        if hosting_configs:
            config = self._select_recipe_hosting_config(hosting_configs)
            if not self.image_uri:
                # Defense-in-depth: reject a hub-sourced image URI that spoofs an ECR host before
                # it can propagate to LocalContainerMode's docker login (see check_image_uri).
                validate_hub_ecr_address(config.get("EcrAddress"))
                self.image_uri = config.get("EcrAddress")

            # Cache environment variables from recipe config. Use `or {}` (not a `{}` default) so a
            # config that publishes an explicit "Environment": null does not blow up dict()/update.
            recipe_env = config.get("Environment") or {}
            if self.env_vars:
                self.env_vars.update(recipe_env)
            else:
                self.env_vars = dict(recipe_env)

            if self._selected_hosting_config is not None:
                # An explicit selection is a self-consistent bundle. Keep the pinned instance if it
                # is one the config offers (the instance chosen at set time — a config may offer
                # several via SupportedInstanceTypes); otherwise snap to the config's primary so the
                # endpoint matches the applied image/env/compute even if the caller reassigned
                # instance_type after selecting.
                if self.instance_type not in self._raw_config_offered_instances(config):
                    logger.warning(
                        "Instance type %s is not offered by the deployment config "
                        "selected with set_deployment_config(); using %s.",
                        self.instance_type,
                        self._raw_config_instance_type(config),
                    )
                    self.instance_type = self._raw_config_instance_type(config)
            elif not self._user_provided_instance_type:
                # Infer instance type from JumpStart metadata if not provided by user
                recipe_instance_type = self._raw_config_instance_type(config)
                if recipe_instance_type:
                    self.instance_type = recipe_instance_type
                elif not self.instance_type:
                    self.instance_type = self._infer_instance_type_from_jumpstart()

            # Resolve compute requirements using the already-fetched hub document
            # This ensures requirements are determined through public methods
            # and properly merged with any user-provided configuration
            self._cached_compute_requirements = self._resolve_compute_requirements_from_config(
                instance_type=self.instance_type,
                config=config,
                user_resource_requirements=None,  # No user config at build time
            )
            return

        raise ValueError(
            f"Model with recipe '{recipe_name}' is not supported for deployment. "
            f"The recipe does not have hosting configuration. "
            f"Please use a model that supports deployment or contact AWS support for assistance."
        )

    def _resolve_hosting_config_from_base_model_name(self):
        """Resolve image_uri from Hub using base_model_name.

        Used when no model package is available (e.g. serverful SMTJ training jobs).
        The base_model_name is normalized to a Hub content name, then the Hub document
        is fetched to extract the inference container image URI.
        """
        # If user already provided image_uri, skip hub resolution
        if self.image_uri:
            logger.info(f"Using provided image_uri: {self.image_uri}")
            return

        base_model_name = self._base_model_name()
        hub_content_name = normalize_model_name(base_model_name)
        hub_name = getattr(self, "hub_name", None) or "SageMakerPublicHub"

        try:
            hub_content = HubContent.get(
                hub_content_type="Model",
                hub_name=hub_name,
                hub_content_name=hub_content_name,
            )
            hub_document = json.loads(hub_content.hub_content_document)
        except Exception as e:
            raise ValueError(
                f"Could not resolve hosting configuration from Hub for model "
                f"'{base_model_name}' (hub_content_name='{hub_content_name}'). "
                f"Please provide image_uri explicitly to ModelBuilder. Error: {e}"
            )

        # Try to find hosting configs in the RecipeCollection
        for recipe in hub_document.get("RecipeCollection", []):
            hosting_configs = recipe.get("HostingConfigs", [])
            if hosting_configs:
                config = self._select_hosting_config_entry(hosting_configs)
                self.image_uri = config.get("EcrAddress")
                if self.image_uri:
                    logger.info(f"Resolved image_uri from Hub: {self.image_uri}")
                    return

        raise ValueError(
            f"Could not resolve inference image URI from Hub for model "
            f"'{base_model_name}' (hub_content_name='{hub_content_name}'). "
            f"No hosting configuration found in the hub document. "
            f"Please provide image_uri explicitly to ModelBuilder."
        )

    @staticmethod
    def _select_hosting_config_entry(hosting_configs):
        """Select the best hosting config entry, preferring 'Default' profile."""
        return next(
            (cfg for cfg in hosting_configs if cfg.get("Profile") == "Default"),
            hosting_configs[0],
        )

    # Nova escrow ECR accounts per region
    _NOVA_ESCROW_ACCOUNTS = {
        "us-east-1": "708977205387",
        "us-west-2": "176779409107",
        "eu-west-2": "470633809225",
        "ap-northeast-1": "878185805882",
    }

    # Nova hosting configs per model (from Rhinestone modelDeployment.ts)
    # Environment: default env vars for deployment (highest tier context/concurrency).
    # Tiers: all (max_context_length, max_concurrency) bounds enforced by the container,
    #   sorted by context length. Source: AGISageMakerInference ALLOWLISTED_CONFIGURATIONS.
    _NOVA_HOSTING_CONFIGS = {
        "nova-textgeneration-micro": [
            {
                "InstanceType": "ml.g5.12xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "6"},
                "Tiers": [(4000, 12), (8000, 6)],
            },
            {
                "InstanceType": "ml.g5.24xlarge",
                "Profile": "Default",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "8"},
                "Tiers": [(8000, 8)],
            },
            {
                "InstanceType": "ml.g6.12xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "6"},
                "Tiers": [(4000, 12), (8000, 6)],
            },
            {
                "InstanceType": "ml.g6.24xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "8"},
                "Tiers": [(8000, 8)],
            },
            {
                "InstanceType": "ml.g6.48xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "12"},
                "Tiers": [(8000, 12)],
            },
            {
                "InstanceType": "ml.g6e.xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "2"},
                "Tiers": [(8000, 2)],
            },
            {
                "InstanceType": "ml.g6e.2xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "2"},
                "Tiers": [(8000, 2)],
            },
            {
                "InstanceType": "ml.g6e.4xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "4"},
                "Tiers": [(8000, 4)],
            },
            {
                "InstanceType": "ml.p5.48xlarge",
                "Environment": {"CONTEXT_LENGTH": "128000", "MAX_CONCURRENCY": "8"},
                "Tiers": [(16000, 128), (64000, 32), (128000, 8)],
            },
        ],
        "nova-textgeneration-lite": [
            {
                "InstanceType": "ml.g6.12xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "2"},
                "Tiers": [(8000, 2)],
            },
            {
                "InstanceType": "ml.g6.24xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "4"},
                "Tiers": [(8000, 4)],
            },
            {
                "InstanceType": "ml.g6.48xlarge",
                "Profile": "Default",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "8"},
                "Tiers": [(4000, 16), (8000, 8)],
            },
            {
                "InstanceType": "ml.p5.48xlarge",
                "Environment": {"CONTEXT_LENGTH": "128000", "MAX_CONCURRENCY": "8"},
                "Tiers": [(16000, 128), (60000, 8)],
            },
        ],
        "nova-textgeneration-pro": [
            {
                "InstanceType": "ml.p5.48xlarge",
                "Profile": "Default",
                "Environment": {"CONTEXT_LENGTH": "24000", "MAX_CONCURRENCY": "1"},
                "Tiers": [(8000, 8), (16000, 2), (24000, 1)],
            },
        ],
        "nova-textgeneration-lite-v2": [
            {
                "InstanceType": "ml.g6.48xlarge",
                "Environment": {"CONTEXT_LENGTH": "8000", "MAX_CONCURRENCY": "8"},
                "Tiers": [(8000, 8)],
            },
            {
                "InstanceType": "ml.p5.48xlarge",
                "Profile": "Default",
                "Environment": {"CONTEXT_LENGTH": "256000", "MAX_CONCURRENCY": "2"},
                "Tiers": [(16000, 128), (64000, 32), (128000, 8), (256000, 2)],
            },
        ],
    }

    def _base_model_name(self) -> Optional[str]:
        """Resolve the base model identifier once.

        Comes from the model package's ``base_model.hub_content_name`` when a
        package is available; otherwise from the trainer's ``base_model_name``
        (e.g. a BaseTrainer built from an S3 checkpoint).

        Returns:
            The base model name string, or None if it cannot be determined.
        """
        model_package = self._fetch_model_package()
        if model_package is not None:
            base_model = model_package.inference_specification.containers[0].base_model
            return getattr(base_model, "hub_content_name", None) if base_model else None
        if isinstance(self.model, BaseTrainer):
            return self.model.base_model_name
        # Raw S3 checkpoint: base model identity is supplied via model_metadata.
        if self.model_metadata:
            return self.model_metadata.get("BASE_MODEL_NAME")
        return None

    def _is_raw_s3_model(self) -> bool:
        """Return True if the model was provided as a raw S3 URI string."""
        return isinstance(self.model, str) and self.model.startswith("s3://")

    def _is_nova_model(self) -> bool:
        """Check if the model is a Nova model.

        Recognizes Nova from the model package's recipe/hub-content name, and also
        from a package-less source (raw S3 checkpoint or trainer) via the resolved
        ``base_model_name``. All supported Nova checkpoints — full-rank custom
        models and LoRA-merged models — are identified here.
        """
        model_package = self._fetch_model_package()
        if model_package:
            containers = getattr(model_package.inference_specification, "containers", None)
            if containers:
                base_model = getattr(containers[0], "base_model", None)
                if base_model:
                    recipe_name = getattr(base_model, "recipe_name", None) or ""
                    hub_content_name = getattr(base_model, "hub_content_name", None) or ""
                    if (isinstance(recipe_name, str) and "nova" in recipe_name.lower()) or (
                        isinstance(hub_content_name, str) and "nova" in hub_content_name.lower()
                    ):
                        return True

        # No (or non-Nova) model package: fall back to the base model name carried
        # by a trainer or supplied via model_metadata for a raw S3 checkpoint.
        base_model_name = self._base_model_name()
        return (
            isinstance(base_model_name, str)
            and bool(base_model_name)
            and "nova" in base_model_name.lower()
        )

    def _is_nova_model_for_telemetry(self) -> bool:
        """Check if the model is a Nova model for telemetry tracking."""
        try:
            return self._is_nova_model()
        except Exception:
            return False

    def _select_nova_hosting_config_entry(self, configs, instance_type, identifier):
        """Select a single hosting config entry from a list of Nova configs.

        Picks the entry matching ``instance_type`` when provided, otherwise the
        entry with ``Profile == "Default"`` (falling back to the first entry).

        Args:
            configs: List of hosting config dicts.
            instance_type: Requested instance type, or None.
            identifier: Model identifier used for error messages.

        Returns:
            The selected hosting config dict.

        Raises:
            ValueError: If ``instance_type`` is provided but no entry matches it.
        """
        if instance_type:
            config = next((c for c in configs if c.get("InstanceType") == instance_type), None)
            if not config:
                supported = [c.get("InstanceType") for c in configs]
                raise ValueError(
                    f"Instance type '{instance_type}' not supported for '{identifier}'. "
                    f"Supported: {supported}"
                )
            return config
        return next((c for c in configs if c.get("Profile") == "Default"), configs[0])

    def _get_nova_hosting_config_from_hub_document(self, instance_type=None):
        """Resolve Nova hosting config from the JumpStart hub document, if present.

        Reads hosting configs published in the hub content document, matching the
        standard schema used by other custom models. Looks first inside the
        ``RecipeCollection`` entry whose ``Name`` matches the recipe, then falls
        back to the top-level ``HostingConfigs``.

        Returns:
            A dict with ``image_uri``, ``env_vars``, and ``instance_type`` when a
            usable hosting config is found, otherwise ``None``.
        """
        try:
            hub_document = self._fetch_hub_document_for_custom_model()
        except Exception as e:  # pragma: no cover - defensive, hub may be unavailable
            logger.debug(f"Could not fetch hub document for Nova hosting config: {e}")
            return None

        if not hub_document:
            return None

        container = self._fetch_model_package().inference_specification.containers[0]
        recipe_name = getattr(container.base_model, "recipe_name", None) or ""

        hosting_configs = None
        for recipe in hub_document.get("RecipeCollection", []):
            if recipe.get("Name") == recipe_name:
                hosting_configs = recipe.get("HostingConfigs")
                break
        if not hosting_configs:
            hosting_configs = hub_document.get("HostingConfigs")

        if not hosting_configs:
            return None

        config = self._select_nova_hosting_config_entry(
            hosting_configs, instance_type, recipe_name or "nova"
        )

        image_uri = config.get("EcrAddress")
        if not image_uri:
            # Hosting config present but no image override; let the hardcoded
            # fallback supply the escrow image URI.
            return None

        resolved_instance_type = config.get("InstanceType") or config.get("DefaultInstanceType")

        return {
            "image_uri": image_uri,
            "env_vars": config.get("Environment", {}),
            "instance_type": resolved_instance_type,
        }

    def _get_nova_hosting_config(self, instance_type=None):
        """Get Nova hosting config (image URI, env vars, instance type).

        Prefers hosting configs published in the JumpStart hub document (the
        standard location used by other custom models). Falls back to the
        hardcoded ``_NOVA_HOSTING_CONFIGS``, matching Rhinestone's
        getNovaHostingConfigs(), when the hub document does not provide one.
        """
        hub_config = self._get_nova_hosting_config_from_hub_document(instance_type=instance_type)
        if hub_config:
            return hub_config

        model_package = self._fetch_model_package()
        if model_package:
            hub_content_name = model_package.inference_specification.containers[
                0
            ].base_model.hub_content_name
        else:
            # No model package (e.g. SMTJ trainer): resolve from base_model_name
            base_model_name = self._base_model_name()
            hub_content_name = normalize_model_name(base_model_name) if base_model_name else None

        configs = self._NOVA_HOSTING_CONFIGS.get(hub_content_name)
        if not configs:
            raise ValueError(
                f"Nova model '{hub_content_name}' is not supported for deployment. "
                f"Supported: {list(self._NOVA_HOSTING_CONFIGS.keys())}"
            )

        region = self.sagemaker_session.boto_region_name
        escrow_account = self._NOVA_ESCROW_ACCOUNTS.get(region)
        if not escrow_account:
            raise ValueError(
                f"Nova deployment is not supported in region '{region}'. "
                f"Supported: {list(self._NOVA_ESCROW_ACCOUNTS.keys())}"
            )

        image_uri = f"{escrow_account}.dkr.ecr.{region}.amazonaws.com/nova-inference-repo:SM-Inference-latest"

        config = self._select_nova_hosting_config_entry(configs, instance_type, hub_content_name)

        return {
            "image_uri": image_uri,
            "env_vars": config["Environment"],
            "instance_type": config["InstanceType"],
        }

    def _validate_nova_smi_config(self) -> None:
        """Validate CONTEXT_LENGTH and MAX_CONCURRENCY against per-tier bounds.

        Uses the Tiers field in _NOVA_HOSTING_CONFIGS to validate that the user's
        requested (context_length, max_concurrency) pair falls within the allowed
        bounds for the applicable tier. Only validates when both values are present.
        """
        if not self.env_vars:
            return

        context_length_str = self.env_vars.get("CONTEXT_LENGTH")
        max_concurrency_str = self.env_vars.get("MAX_CONCURRENCY")
        if context_length_str is None or max_concurrency_str is None:
            return

        model_package = self._fetch_model_package()
        if not model_package:
            return
        containers = getattr(model_package.inference_specification, "containers", None)
        if not containers:
            return
        base_model = getattr(containers[0], "base_model", None)
        if not base_model:
            return
        hub_content_name = getattr(base_model, "hub_content_name", None)
        if not hub_content_name:
            return

        configs = self._NOVA_HOSTING_CONFIGS.get(hub_content_name)
        if not configs:
            return

        instance_type = self.instance_type
        instance_config = next((c for c in configs if c["InstanceType"] == instance_type), None)
        if not instance_config:
            return

        tiers = instance_config.get("Tiers")
        if not tiers:
            return

        context_length = int(context_length_str)
        max_concurrency = int(max_concurrency_str)

        sorted_tiers = sorted(tiers, key=lambda t: t[0])
        max_supported_context = sorted_tiers[-1][0]

        if context_length > max_supported_context:
            raise ValueError(
                f"CONTEXT_LENGTH={context_length} exceeds maximum supported value "
                f"of {max_supported_context} for '{hub_content_name}' on {instance_type}."
            )

        for tier_context, tier_concurrency in sorted_tiers:
            if context_length <= tier_context:
                if max_concurrency > tier_concurrency:
                    raise ValueError(
                        f"MAX_CONCURRENCY={max_concurrency} exceeds maximum supported value "
                        f"of {tier_concurrency} for '{hub_content_name}' on {instance_type} "
                        f"at CONTEXT_LENGTH<={tier_context}."
                    )
                return

    def _initialize_jumpstart_config(self) -> None:
        """Initialize JumpStart-specific configuration."""
        if hasattr(self, "hub_name") and self.hub_name and not self.hub_arn:
            from sagemaker.core.jumpstart.hub.utils import generate_hub_arn_for_init_kwargs

            self.hub_arn = generate_hub_arn_for_init_kwargs(
                hub_name=self.hub_name, region=self.region, session=self.sagemaker_session
            )
        else:
            self.hub_name = None
            self.hub_arn = None

        if isinstance(self.model, str) and (not hasattr(self, "model_type") or not self.model_type):
            from sagemaker.core.jumpstart.utils import validate_model_id_and_get_type

            try:
                self.model_type = validate_model_id_and_get_type(
                    model_id=self.model,
                    model_version=self.model_version or "*",
                    region=self.region,
                    hub_arn=self.hub_arn,
                )
            except Exception:
                self.model_type = None

        if isinstance(self.model, str) and self.model_type:
            # Add tags for the JumpStart model
            from sagemaker.core.jumpstart.utils import add_jumpstart_model_info_tags
            from sagemaker.core.jumpstart.enums import JumpStartScriptScope

            self._tags = add_jumpstart_model_info_tags(
                self._tags,
                self.model,
                self.model_version or "*",
                self.model_type,
                self.config_name,
                JumpStartScriptScope.INFERENCE,
            )

        if not hasattr(self, "tolerate_vulnerable_model"):
            self.tolerate_vulnerable_model = None
        if not hasattr(self, "tolerate_deprecated_model"):
            self.tolerate_deprecated_model = None
        if not hasattr(self, "model_data_download_timeout"):
            self.model_data_download_timeout = None
        if not hasattr(self, "container_startup_health_check_timeout"):
            self.container_startup_health_check_timeout = None
        if not hasattr(self, "inference_ami_version"):
            self.inference_ami_version = None
        if not hasattr(self, "model_version"):
            self.model_version = None
        if not hasattr(self, "resource_requirements"):
            self.resource_requirements = None
        if not hasattr(self, "model_kms_key"):
            self.model_kms_key = None
        if not hasattr(self, "hub_name"):
            self.hub_name = None
        if not hasattr(self, "config_name"):
            self.config_name = None
        if not hasattr(self, "accept_eula"):
            self.accept_eula = None

    def _initialize_script_mode_variables(self) -> None:
        """Initialize script mode variables from source_code or defaults."""

        # Map SourceCode to model.py equivalents
        if self.source_code:
            self.entry_point = self.source_code.entry_script
            if hasattr(self.source_code, "requirements"):
                self.script_dependencies = (
                    [self.source_code.requirements] if self.source_code.requirements else []
                )
            else:
                self.script_dependencies = []
                logger.warning(
                    "No requirements.txt file found in source_code. "
                    "If you have any dependencies, please add them to requirements.txt"
                )
            # source_dir already exists as field, but ensure consistency
            if self.source_code.source_dir:
                self.source_dir = self.source_code.source_dir
            else:
                self.source_dir = None
        else:
            self.entry_point = None
            self.source_dir = None

        # Initialize missing script mode variables
        self.git_config = None
        self.key_prefix = None
        self.bucket = None
        self.uploaded_code = None
        self.repacked_model_data = None

    def _get_client_translators(self) -> tuple:
        """Get serializer and deserializer for client-side data translation."""
        serializer = None
        deserializer = None

        if self.content_type == "application/x-npy":
            serializer = NumpySerializer()
        elif self.content_type == "tensor/pt":
            serializer = TorchTensorSerializer()
        elif self.schema_builder and hasattr(self.schema_builder, "custom_input_translator"):
            serializer = self.schema_builder.custom_input_translator
        elif self.schema_builder:
            serializer = self.schema_builder.input_serializer

        if self.accept_type == "application/json":
            deserializer = JSONDeserializer()
        elif self.accept_type == "tensor/pt":
            deserializer = TorchTensorDeserializer()
        elif self.schema_builder and hasattr(self.schema_builder, "custom_output_translator"):
            deserializer = self.schema_builder.custom_output_translator
        elif self.schema_builder:
            deserializer = self.schema_builder.output_deserializer

        if serializer is None or deserializer is None:
            auto_serializer, auto_deserializer = (
                self._fetch_serializer_and_deserializer_for_framework(self.framework)
            )

            if serializer is None:
                serializer = auto_serializer
            if deserializer is None:
                deserializer = auto_deserializer

        if serializer is None:
            raise ValueError("Cannot determine serializer. Try providing a SchemaBuilder.")
        if deserializer is None:
            raise ValueError("Cannot determine deserializer. Try providing a SchemaBuilder.")

        return serializer, deserializer

    def _save_model_inference_spec(self) -> None:
        """Save model or inference specification to the model path."""

        # Skip saving for model customization - model artifacts already in S3
        if self._is_model_customization():
            return

        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)

        code_path = Path(self.model_path).joinpath("code")

        if self.inference_spec:
            if isinstance(self.inference_spec, (CustomOrchestrator, AsyncCustomOrchestrator)):
                # The SMD orchestrator entrypoint discards the second element of the
                # tuple, and a SchemaBuilder pickles with references to sagemaker.core
                # modules that an older sagemaker in the serving container cannot
                # import. Leave it out so serve.pkl stays loadable there.
                save_pkl(code_path, (self.inference_spec, None))
            else:
                save_pkl(code_path, (self.inference_spec, self.schema_builder))
        elif self.model:
            if isinstance(self.model, str):
                self.framework = None
                self.env_vars.update({"MODEL_CLASS_NAME": self.model})
            else:
                fw, _ = _detect_framework_and_version(str(_get_model_base(self.model)))
                self.framework = self._normalize_framework_to_enum(fw)
                self.env_vars.update(
                    {
                        "MODEL_CLASS_NAME": f"{self.model.__class__.__module__}.{self.model.__class__.__name__}"
                    }
                )

            if self.framework == Framework.XGBOOST:
                save_xgboost(code_path, self.model)
                save_pkl(code_path, (self.framework, self.schema_builder))
            else:
                save_pkl(code_path, (self.model, self.schema_builder))
        elif self._is_mlflow_model:
            save_pkl(code_path, self.schema_builder)
        else:
            raise ValueError("Cannot detect required model or inference spec")

    def _prepare_for_mode(
        self, model_path: Optional[str] = None, should_upload_artifacts: Optional[bool] = False
    ) -> Optional[tuple]:
        """Prepare model artifacts for the specified deployment mode."""
        self.s3_upload_path = None

        if self.mode == Mode.SAGEMAKER_ENDPOINT:
            self.modes[str(Mode.SAGEMAKER_ENDPOINT)] = SageMakerEndpointMode(
                inference_spec=self.inference_spec, model_server=self.model_server
            )
            self.s3_upload_path, env_vars_sagemaker = self.modes[
                str(Mode.SAGEMAKER_ENDPOINT)
            ].prepare(
                (model_path or self.model_path),
                self.secret_key,
                self.serve_settings.s3_model_data_url,
                self.sagemaker_session,
                self.image_uri,
                getattr(self, "model_hub", None) == ModelHub.JUMPSTART,
                should_upload_artifacts=should_upload_artifacts,
            )
            env_vars_sagemaker = env_vars_sagemaker or {}
            for key, value in env_vars_sagemaker.items():
                self.env_vars.setdefault(key, value)
            return self.s3_upload_path, env_vars_sagemaker

        if self.mode == Mode.LOCAL_CONTAINER:
            self.modes[str(Mode.LOCAL_CONTAINER)] = LocalContainerMode(
                inference_spec=self.inference_spec,
                schema_builder=self.schema_builder,
                session=self.sagemaker_session,
                model_path=self.model_path,
                env_vars=self.env_vars,
                model_server=self.model_server,
            )
            self.modes[str(Mode.LOCAL_CONTAINER)].prepare()
            if self.model_path:
                self.s3_upload_path = f"file://{self.model_path}"

            return None

        if self.mode == Mode.IN_PROCESS:
            self.modes[str(Mode.IN_PROCESS)] = InProcessMode(
                inference_spec=self.inference_spec,
                model=self.model,
                schema_builder=self.schema_builder,
                session=self.sagemaker_session,
                model_path=self.model_path,
                env_vars=self.env_vars,
            )
            self.modes[str(Mode.IN_PROCESS)].prepare()
            return None

        raise ValueError(
            f"Unsupported deployment mode: {self.mode}. "
            f"Supported modes: {Mode.LOCAL_CONTAINER}, {Mode.SAGEMAKER_ENDPOINT}, {Mode.IN_PROCESS}"
        )

    def _build_validations(self) -> None:
        """Validate ModelBuilder configuration before building."""
        if isinstance(self.model, ModelTrainer) and not self.inference_spec:
            # Check if this is a JumpStart ModelTrainer (which doesn't need InferenceSpec)
            if not (
                hasattr(self.model, "_jumpstart_config")
                and self.model._jumpstart_config is not None
            ):
                raise ValueError(
                    "InferenceSpec is required when using ModelTrainer, "
                    "unless it's a JumpStart ModelTrainer created with from_jumpstart_config()"
                )

        if isinstance(self.model, ModelTrainer):
            is_jumpstart = (
                hasattr(self.model, "_jumpstart_config")
                and self.model._jumpstart_config is not None
            )

            if not is_jumpstart and not self.image_uri:
                logger.warning(
                    "Non-JumpStart ModelTrainer detected without image_uri. Consider providing image_uri "
                    "to skip auto-detection and improve build performance."
                )

            if is_jumpstart:
                logger.info(
                    "JumpStart ModelTrainer detected. InferenceSpec and image_uri are optional "
                    "as JumpStart provides built-in inference logic and container detection."
                )
            else:
                logger.info(
                    "Non-JumpStart ModelTrainer requires InferenceSpec and benefits from explicit image_uri "
                    "for optimal performance."
                )

        if self.inference_spec and self.model and not isinstance(self.model, ModelTrainer):
            raise ValueError("Can only set one of the following: model, inference_spec.")

        if (
            self.image_uri
            and is_1p_image_uri(self.image_uri)
            and not self.model
            and not self.inference_spec
            and not getattr(self, "_is_mlflow_model", False)
        ):
            self._passthrough = True
            return

        if (
            self.image_uri
            and not is_1p_image_uri(self.image_uri)
            and not self.model
            and not self.inference_spec
            and not getattr(self, "_is_mlflow_model", False)
        ):
            self._passthrough = True
            return

        self._passthrough = False
        if self.image_uri and not is_1p_image_uri(self.image_uri) and self.model_server is None:
            raise ValueError(
                f"Model_server must be set when non-first-party image_uri is set. "
                f"Supported model servers: {SUPPORTED_MODEL_SERVERS}"
            )

    def _build_for_passthrough(self) -> Model:
        """Build model for pass-through cases with image-only deployment."""
        if not self.image_uri:
            raise ValueError("image_uri is required for pass-through cases")

        self.secret_key = ""

        model_artifact_uri = None
        if self.model_path and self.model_path.startswith("s3://"):
            model_artifact_uri = self.model_path
        elif isinstance(self.s3_model_data_url, str) and self.s3_model_data_url.startswith("s3://"):
            model_artifact_uri = self.s3_model_data_url
        elif is_pipeline_variable(self.s3_model_data_url):
            # The artifact does not exist yet: it is produced by an upstream
            # pipeline step. ``_upload_code(repack=True)`` defers the repack to a
            # ``_RepackModelStep`` created by ``ModelStep``.
            model_artifact_uri = self.s3_model_data_url

        has_source_code = bool(
            getattr(self, "entry_point", None) and getattr(self, "source_dir", None)
        )

        # Repack source_code into the model artifact so build() produces a
        # self-contained model.tar.gz (code under code/).
        if has_source_code and model_artifact_uri:
            if not (
                isinstance(self.s3_model_data_url, str)
                and self.s3_model_data_url.startswith("s3://")
            ):
                self.s3_model_data_url = model_artifact_uri
            self.s3_upload_path = None

            if self.mode in LOCAL_MODES:
                self._prepare_for_mode()

            return self._create_model()

        if getattr(self, "entry_point", None) and model_artifact_uri:
            # entry_point provided without a source_dir: repack cannot bundle the
            # code, so it would be dropped. Warn instead of silently ignoring it.
            logger.warning(
                "source_code was provided without a source_dir; the inference code "
                "will not be repacked into the model artifact. Provide "
                "SourceCode(source_dir=...) to bundle custom inference code."
            )

        if self.model_path and self.model_path.startswith("s3://"):
            self.s3_upload_path = self.model_path
        else:
            self.s3_upload_path = None

        # Ensure no script-mode artifacts are injected for passthrough
        self.source_dir = None
        self.entry_point = None
        self.dependencies = None
        self.git_config = None

        if self.mode in LOCAL_MODES:
            self._prepare_for_mode()

        return self._create_model()

    def _build_default_async_inference_config(self, async_inference_config):
        """Build default async inference config and return ``AsyncInferenceConfig``"""
        unique_folder = unique_name_from_base(self.model_name)
        if async_inference_config.output_path is None:
            async_output_s3uri = s3.s3_path_join(
                "s3://",
                self.sagemaker_session.default_bucket(),
                self.sagemaker_session.default_bucket_prefix,
                "async-endpoint-outputs",
                unique_folder,
            )
            async_inference_config.output_path = async_output_s3uri

        if async_inference_config.failure_path is None:
            async_failure_s3uri = s3.s3_path_join(
                "s3://",
                self.sagemaker_session.default_bucket(),
                self.sagemaker_session.default_bucket_prefix,
                "async-endpoint-failures",
                unique_folder,
            )
            async_inference_config.failure_path = async_failure_s3uri

        return async_inference_config

    def enable_network_isolation(self):
        """Whether to enable network isolation when creating this Model

        Returns:
            bool: If network isolation should be enabled or not.
        """
        return bool(self._enable_network_isolation)

    def _is_model_customization(self) -> bool:
        """Check if the model is from a model customization/fine-tuning job.

        Returns:
            bool: True if the model is from model customization, False otherwise.
        """
        from sagemaker.core.utils.utils import Unassigned

        if not self.model:
            return False

        # Direct ModelPackage input
        if isinstance(self.model, ModelPackage):
            return True

        # TrainingJob with model customization
        # Check both model_package_config (new location) and serverless_job_config (legacy)
        if isinstance(self.model, TrainingJob):
            # Check model_package_config first (new location)
            if (
                hasattr(self.model, "model_package_config")
                and self.model.model_package_config != Unassigned
                and getattr(self.model.model_package_config, "source_model_package_arn", Unassigned)
                != Unassigned
            ):
                return True
            # Fallback to serverless_job_config (legacy location)
            if (
                hasattr(self.model, "serverless_job_config")
                and self.model.serverless_job_config != Unassigned
                and hasattr(self.model, "output_model_package_arn")
                and self.model.output_model_package_arn != Unassigned
            ):
                return True

        # ModelTrainer with model customization
        if isinstance(self.model, ModelTrainer) and hasattr(self.model, "_latest_training_job"):
            # Resolve string job name to TrainingJob object if needed
            if isinstance(self.model._latest_training_job, str):
                self.model._latest_training_job = TrainingJob.get(
                    training_job_name=self.model._latest_training_job
                )
            # Check model_package_config first (new location)
            if (
                hasattr(self.model._latest_training_job, "model_package_config")
                and self.model._latest_training_job.model_package_config != Unassigned()
                and getattr(
                    self.model._latest_training_job.model_package_config,
                    "source_model_package_arn",
                    Unassigned(),
                )
                != Unassigned()
            ):
                return True
            # Fallback to serverless_job_config (legacy location)
            if (
                hasattr(self.model._latest_training_job, "serverless_job_config")
                and self.model._latest_training_job.serverless_job_config != Unassigned()
                and hasattr(self.model._latest_training_job, "output_model_package_arn")
                and self.model._latest_training_job.output_model_package_arn != Unassigned()
            ):
                return True

        # Raw S3 checkpoint with a Nova base model supplied via model_metadata
        # (e.g. a HyperPod/SMTJ Nova checkpoint deployed without a ModelPackage).
        if self._is_raw_s3_model() and self._is_nova_model():
            return True

        # AgentRFTJob from MultiTurnRLTrainer.attach()
        if isinstance(self.model, AgentRFTJob):
            return True

        # BaseTrainer with model customization
        if isinstance(self.model, MultiTurnRLTrainer):
            return True
        if isinstance(self.model, BaseTrainer) and hasattr(self.model, "_latest_training_job"):
            # Resolve string job name to TrainingJob object if needed
            if isinstance(self.model._latest_training_job, str):
                self.model._latest_training_job = TrainingJob.get(
                    training_job_name=self.model._latest_training_job
                )
            # Trainer built from an S3 checkpoint (e.g. Serverful SMTJ): no model
            # package, but the completed training job has an S3 output path that
            # holds the customized artifacts.
            output_data_config = getattr(
                self.model._latest_training_job, "output_data_config", None
            )
            s3_output_path = getattr(output_data_config, "s3_output_path", None)
            if s3_output_path and not isinstance(s3_output_path, Unassigned):
                return True
            # Check model_package_config first (new location)
            if (
                hasattr(self.model._latest_training_job, "model_package_config")
                and self.model._latest_training_job.model_package_config != Unassigned()
                and getattr(
                    self.model._latest_training_job.model_package_config,
                    "source_model_package_arn",
                    Unassigned(),
                )
                != Unassigned()
            ):
                return True
            # Fallback to serverless_job_config (legacy location)
            if (
                hasattr(self.model._latest_training_job, "serverless_job_config")
                and self.model._latest_training_job.serverless_job_config != Unassigned()
                and hasattr(self.model._latest_training_job, "output_model_package_arn")
                and self.model._latest_training_job.output_model_package_arn != Unassigned()
            ):
                return True

        return False

    def _fetch_model_package_arn(self) -> Optional[str]:
        """Fetch the model package ARN from the model.

        Returns:
            Optional[str]: The model package ARN, or None if not available.
        """
        from sagemaker.core.utils.utils import Unassigned

        if isinstance(self.model, ModelPackage):
            return self.model.model_package_arn
        if isinstance(self.model, AgentRFTJob):
            return self.model.output_model_package_arn
        if isinstance(self.model, TrainingJob):
            # Try output_model_package_arn first (preferred)
            if hasattr(self.model, "output_model_package_arn"):
                arn = self.model.output_model_package_arn
                if not isinstance(arn, Unassigned):
                    return arn

            # Fallback to model_package_config.source_model_package_arn
            if (
                hasattr(self.model, "model_package_config")
                and self.model.model_package_config != Unassigned
                and hasattr(self.model.model_package_config, "source_model_package_arn")
            ):
                arn = self.model.model_package_config.source_model_package_arn
                if not isinstance(arn, Unassigned):
                    return arn

            # Fallback to serverless_job_config.source_model_package_arn (legacy)
            if (
                hasattr(self.model, "serverless_job_config")
                and self.model.serverless_job_config != Unassigned
                and hasattr(self.model.serverless_job_config, "source_model_package_arn")
            ):
                arn = self.model.serverless_job_config.source_model_package_arn
                if not isinstance(arn, Unassigned):
                    return arn

            return None

        if isinstance(self.model, (ModelTrainer, BaseTrainer)):
            # Try output_model_package_arn directly on the trainer (e.g., MultiTurnRLTrainer)
            if hasattr(self.model, "output_model_package_arn"):
                arn = self.model.output_model_package_arn
                if arn and not isinstance(arn, Unassigned):
                    return arn

            if hasattr(self.model, "_latest_training_job"):
                # Resolve string job name to TrainingJob object if needed
                if isinstance(self.model._latest_training_job, str):
                    self.model._latest_training_job = TrainingJob.get(
                        training_job_name=self.model._latest_training_job
                    )
                # Try output_model_package_arn first (preferred)
                if hasattr(self.model._latest_training_job, "output_model_package_arn"):
                    arn = self.model._latest_training_job.output_model_package_arn
                    if not isinstance(arn, Unassigned):
                        return arn

                # Fallback to model_package_config.source_model_package_arn
                if (
                    hasattr(self.model._latest_training_job, "model_package_config")
                    and self.model._latest_training_job.model_package_config != Unassigned
                    and hasattr(
                        self.model._latest_training_job.model_package_config,
                        "source_model_package_arn",
                    )
                ):
                    arn = (
                        self.model._latest_training_job.model_package_config.source_model_package_arn
                    )
                    if not isinstance(arn, Unassigned):
                        return arn

            # Fallback to serverless_job_config.source_model_package_arn (legacy)
            if (
                hasattr(self.model._latest_training_job, "serverless_job_config")
                and self.model._latest_training_job.serverless_job_config != Unassigned
                and hasattr(
                    self.model._latest_training_job.serverless_job_config,
                    "source_model_package_arn",
                )
            ):
                arn = self.model._latest_training_job.serverless_job_config.source_model_package_arn
                if not isinstance(arn, Unassigned):
                    return arn

            return None

        return None

    def _fetch_model_package(self) -> Optional[ModelPackage]:
        """Fetch the ModelPackage resource.

        Returns:
            Optional[ModelPackage]: The ModelPackage resource, or None if not available.
        """
        if isinstance(self.model, ModelPackage):
            return self.model

        # Get the ARN and check if it's valid
        arn = self._fetch_model_package_arn()
        if arn:
            return ModelPackage.get(arn)
        return None

    def _resolve_model_source_id(self) -> Optional[str]:
        """Determine the model source identifier for reuse lookups.

        Resolution order:
        1. Model package ARN (if model_package available)
        2. Nova escrow checkpoint URI (for Nova model customization)
        3. Raw S3 URI passed as the model
        4. S3 model artifact URI
        5. JumpStart model ID

        Returns:
            Source identifier string, or None if cannot be determined.
        """
        model_package_arn = self._fetch_model_package_arn()
        if model_package_arn:
            return model_package_arn

        # For Nova model customization, the stable identifier is the escrow
        # checkpoint URI from the training job manifest. Resolve it before falling
        # back to s3_model_data_url, which may be an auto-generated per-deploy
        # "model-builder/<uuid>/" upload path that is useless as a reuse key.
        if self._is_model_customization() and self._is_nova_model():
            try:
                escrow_uri = self._resolve_nova_escrow_uri()
                if escrow_uri:
                    return escrow_uri
            except Exception as e:
                logger.warning("Could not resolve Nova escrow URI for reuse: %s", e)

        if isinstance(self.model, str):
            # A model passed as an S3 URI (e.g. a Nova escrow checkpoint path) is
            # itself the source identifier for reuse.
            if self.model.startswith("s3://"):
                return self.model
            if self._is_jumpstart_model_id():
                return self.model

        if self.s3_model_data_url and isinstance(self.s3_model_data_url, str):
            return self.s3_model_data_url

        return None

    def _get_model_for_endpoint(self, endpoint_name: str) -> Optional[Model]:
        """Return the Model resource backing a model-on-variant endpoint.

        Reads the endpoint's config production variant to find the model name,
        then fetches that Model. Returns None for IC-based endpoints (no
        ModelName on variant) or if the config cannot be read.
        """
        sagemaker_client = self.sagemaker_session.sagemaker_client
        try:
            endpoint_desc = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
            config_desc = sagemaker_client.describe_endpoint_config(
                EndpointConfigName=endpoint_desc["EndpointConfigName"]
            )
            variants = config_desc.get("ProductionVariants", [])
            if not variants:
                return None
            model_name = variants[0].get("ModelName")
            if not model_name:
                return None
            return Model.get(
                model_name=model_name,
                session=self.sagemaker_session.boto_session,
                region=self.region,
            )
        except Exception as e:
            logger.warning(
                "Could not resolve the Model backing endpoint %s: %s.",
                endpoint_name,
                e,
            )
            return None

    def _find_reusable_model(self) -> Optional["Model"]:
        """Find an existing SageMaker Model tagged with the same model source.

        Uses the Resource Groups Tagging API for efficient server-side tag
        filtering when available, falling back to paginated list+list_tags scan.
        Returns the Model resource if found (and it still exists), None otherwise.
        """
        source_id = self._resolve_model_source_id()
        if not source_id:
            return None

        from sagemaker.serve.model_reuse import normalize_tag_value, find_sagemaker_model_arn_by_tag

        tag_value = normalize_tag_value(source_id)
        sagemaker_client = self.sagemaker_session.sagemaker_client

        try:
            model_arn = find_sagemaker_model_arn_by_tag(sagemaker_client, tag_value)
            if model_arn:
                # Extract model name from ARN: arn:aws:sagemaker:region:account:model/name
                model_name = model_arn.rsplit("/", 1)[-1]
                return Model.get(
                    model_name=model_name,
                    session=self.sagemaker_session.boto_session,
                    region=self.region,
                )
        except Exception as e:
            logger.warning("Could not search Models for reuse: %s", e)

        return None

    def _find_reusable_endpoint(
        self,
        instance_type: Optional[str] = None,
        capacity_reservation_config: Optional[
            Union[Dict[str, Any], ProductionVariantCapacityReservationConfig]
        ] = None,
    ) -> Optional[str]:
        """Return the name of an existing endpoint that can be reused, if any.

        A candidate must carry the same model-source tag and match the requested
        deployment configuration (env vars, image URI, instance type, capacity
        reservation).

        Args:
            instance_type: The instance type requested for this deploy, if any.
            capacity_reservation_config: The capacity reservation requested for this
                deploy, if any.

        Returns:
            The reusable endpoint name, or None if there is no suitable match.
        """
        source_id = self._resolve_model_source_id()
        if not source_id:
            return None

        existing_arn = find_existing_sagemaker_endpoint(
            self.sagemaker_session.sagemaker_client,
            source_id,
        )
        if not existing_arn:
            return None

        existing_name = existing_arn.rsplit("/", 1)[-1]
        if self._reused_endpoint_matches_config(
            existing_name,
            instance_type=instance_type or self.instance_type,
            capacity_reservation_config=capacity_reservation_config,
        ):
            return existing_name

        logger.info(
            "Existing endpoint %s matches the model source but has different "
            "deployment configuration; creating a new endpoint.",
            existing_name,
        )
        return None

    def _reused_endpoint_matches_config(
        self,
        endpoint_name: str,
        instance_type: Optional[str] = None,
        capacity_reservation_config: Optional[
            Union[Dict[str, Any], ProductionVariantCapacityReservationConfig]
        ] = None,
    ) -> bool:
        """Check that a reuse candidate endpoint matches the requested deploy config.

        A source-tag match only proves the endpoint was built from the same model
        artifacts. Before reusing it, confirm the runtime configuration the caller
        requested (container environment variables, instance type, image URI, and
        capacity reservation) also matches, so a differently-configured request does
        not silently get an endpoint that contradicts it.

        Args:
            endpoint_name: Name of the candidate endpoint to inspect.
            instance_type: The instance type requested for this deploy, if any.
            capacity_reservation_config: The capacity reservation requested for this
                deploy, if any. A candidate matches when its variant has each value the
                request sets; keys the request leaves unset are not compared.

        Returns:
            True if the candidate matches (or the config cannot be read and reuse
            should be attempted), False if a definite mismatch is detected.
        """
        sagemaker_client = self.sagemaker_session.sagemaker_client
        try:
            endpoint_desc = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
            config_desc = sagemaker_client.describe_endpoint_config(
                EndpointConfigName=endpoint_desc["EndpointConfigName"]
            )
            variants = config_desc.get("ProductionVariants", [])
            if not variants:
                return True
            variant = variants[0]
            # InstanceType lives on the variant, so check it before the IC
            # early-return below -- otherwise an IC mismatch is silently reused.
            if (
                instance_type
                and variant.get("InstanceType")
                and instance_type != variant["InstanceType"]
            ):
                return False
            # Like InstanceType, the reservation lives on the variant: check it before
            # the IC early-return so an On-Demand endpoint is never reused for a
            # reserved-capacity request.
            requested_reservation = _resolve_capacity_reservation_config(
                capacity_reservation_config
            )
            if requested_reservation:
                existing_reservation = variant.get("CapacityReservationConfig") or {}
                # Compare only the keys the request sets: an ARN-only request matches an
                # endpoint on that reservation whatever its preference.
                if any(
                    existing_reservation.get(key) != value
                    for key, value in requested_reservation.items()
                ):
                    return False
            model_name = variant.get("ModelName")
            if not model_name:
                # IC-based endpoint: no ModelName to validate container config
                # against, and instance type is already checked above. Reuse it
                # (the Model was matched by tag in _find_reusable_model).
                return True
            model_desc = sagemaker_client.describe_model(ModelName=model_name)
            # Check PrimaryContainer and fallback to Containers list if PrimaryContainer is empty
            container = model_desc.get("PrimaryContainer")
            if not container:
                containers = model_desc.get("Containers") or []
                container = containers[0] if containers else {}
        except Exception as e:
            logger.warning(
                "Could not read configuration of existing endpoint %s: %s. "
                "Proceeding with reuse.",
                endpoint_name,
                e,
            )
            return True

        existing_env = container.get("Environment") or {}
        requested_env = self.env_vars or {}
        if requested_env and requested_env != existing_env:
            return False

        if self.image_uri and container.get("Image") and self.image_uri != container["Image"]:
            return False

        return True

    def _convert_model_data_source_to_local(self, model_data_source):
        """Convert Core ModelDataSource to Local dictionary format."""
        if not model_data_source:
            return None

        result = {}
        if hasattr(model_data_source, "s3_data_source") and model_data_source.s3_data_source:
            s3_source = model_data_source.s3_data_source
            s3_uri = getattr(s3_source, "s3_uri", None)
            if not s3_uri:
                return None  # No local conversion for restricted model packages
            result["S3DataSource"] = {
                "S3Uri": s3_uri,
                "S3DataType": s3_source.s3_data_type,
                "CompressionType": s3_source.compression_type,
            }

            # Handle ModelAccessConfig if present
            if hasattr(s3_source, "model_access_config") and s3_source.model_access_config:
                result["S3DataSource"]["ModelAccessConfig"] = {
                    "AcceptEula": s3_source.model_access_config.accept_eula
                }

        return result

    def _convert_additional_sources_to_local(self, additional_sources):
        """Convert Core AdditionalModelDataSource list to Local dictionary format."""
        if not additional_sources:
            return None

        result = []
        for source in additional_sources:
            source_dict = {
                "ChannelName": source.channel_name,
            }

            if hasattr(source, "s3_data_source") and source.s3_data_source:
                s3_source = source.s3_data_source
                source_dict["S3DataSource"] = {
                    "S3Uri": s3_source.s3_uri,
                    "S3DataType": s3_source.s3_data_type,
                    "CompressionType": s3_source.compression_type,
                }

                # Handle ModelAccessConfig if present
                if hasattr(s3_source, "model_access_config") and s3_source.model_access_config:
                    source_dict["S3DataSource"]["ModelAccessConfig"] = {
                        "AcceptEula": s3_source.model_access_config.accept_eula
                    }

            result.append(source_dict)

        return result

    def _get_source_code_env_vars(self) -> Dict[str, str]:
        """Convert SourceCode to Local Mode style for environment variables."""
        if not self.source_code:
            return {}

        script_name = self.source_code.entry_script
        dir_name = (
            self.source_code.source_dir
            if self.source_code.source_dir.startswith("s3://")
            else f"file://{self.source_code.source_dir}"
        )

        return {
            "SAGEMAKER_PROGRAM": script_name,
            "SAGEMAKER_SUBMIT_DIRECTORY": dir_name,
            "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",  # INFO level
            "SAGEMAKER_REGION": self.region,
        }

    def to_string(self, obj: object):
        """Convert an object to string

        This helper function handles converting PipelineVariable object to string as well

        Args:
            obj (object): The object to be converted
        """
        return obj.to_string() if is_pipeline_variable(obj) else str(obj)

    def is_repack(self) -> bool:
        """Whether the source code needs to be repacked before uploading to S3.

        Returns:
            bool: if the source need to be repacked or not
        """
        if self.source_dir is None or self.entry_point is None:
            return False

        if isinstance(self.model, ModelTrainer) and self.inference_spec:
            return False

        return self.source_dir and self.entry_point and not (self.key_prefix or self.git_config)

    def _upload_code(self, key_prefix: str, repack: bool = False) -> None:
        """Uploads code to S3 to be used with script mode with SageMaker inference.

        Args:
            key_prefix (str): The S3 key associated with the ``code_location`` parameter of the
                ``Model`` class.
            repack (bool): Optional. Set to ``True`` to indicate that the source code and model
                artifact should be repackaged into a new S3 object. (default: False).
        """
        local_code = get_config_value("local.local_code", self.sagemaker_session.config)

        bucket, key_prefix = s3.determine_bucket_and_prefix(
            bucket=self.bucket,
            key_prefix=key_prefix,
            sagemaker_session=self.sagemaker_session,
        )

        if (self.sagemaker_session.local_mode and local_code) or self.entry_point is None:
            self.uploaded_code = None
        elif not repack:
            self.uploaded_code = fw_utils.tar_and_upload_dir(
                session=self.sagemaker_session.boto_session,
                bucket=bucket,
                s3_key_prefix=key_prefix,
                script=self.entry_point,
                directory=self.source_dir,
                dependencies=self.script_dependencies,
                kms_key=self.model_kms_key,
                settings=self.sagemaker_session.settings,
            )

        if repack and self.s3_model_data_url is not None and self.entry_point is not None:
            if isinstance(self.s3_model_data_url, dict):
                logging.warning("ModelDataSource currently doesn't support model repacking")
                return
            if is_pipeline_variable(self.s3_model_data_url):
                # model is not yet there, defer repacking to later during pipeline execution
                if not isinstance(self.sagemaker_session, PipelineSession):
                    logging.warning(
                        "The model_data is a Pipeline variable of type %s, "
                        "which should be used under `PipelineSession` and "
                        "leverage `ModelStep` to create or register model. "
                        "Otherwise some functionalities e.g. "
                        "runtime repack may be missing. For more, see: "
                        "https://sagemaker.readthedocs.io/en/stable/"
                        "amazon_sagemaker_model_building_pipeline.html#model-step",
                        type(self.s3_model_data_url),
                    )
                    return
                self.sagemaker_session.context.need_runtime_repack.add(id(self))
                self.sagemaker_session.context.runtime_repack_output_prefix = s3.s3_path_join(
                    "s3://", bucket, key_prefix
                )
                # Add the uploaded_code and repacked_model_data to update the container env
                self.repacked_model_data = self.s3_model_data_url
                self.uploaded_code = fw_utils.UploadedCode(
                    s3_prefix=self.repacked_model_data,
                    script_name=os.path.basename(self.entry_point),
                )
                return
            if local_code and self.s3_model_data_url.startswith("file://"):
                repacked_model_data = self.s3_model_data_url
            else:
                repacked_model_data = "s3://" + "/".join([bucket, key_prefix, "model.tar.gz"])
                self.uploaded_code = fw_utils.UploadedCode(
                    s3_prefix=repacked_model_data,
                    script_name=os.path.basename(self.entry_point),
                )

            repack_dependencies = self.script_dependencies or []

            logger.info(
                "Repacking model artifact (%s), script artifact "
                "(%s), and dependencies (%s) "
                "into single tar.gz file located at %s. "
                "This may take some time depending on model size...",
                self.s3_model_data_url,
                self.source_dir,
                repack_dependencies,
                repacked_model_data,
            )

            repack_model(
                inference_script=self.entry_point,
                source_directory=self.source_dir,
                dependencies=repack_dependencies,
                model_uri=self.s3_model_data_url,
                repacked_model_uri=repacked_model_data,
                sagemaker_session=self.sagemaker_session,
                kms_key=self.model_kms_key,
            )

            self.repacked_model_data = repacked_model_data

    def _script_mode_env_vars(self):
        """Returns a mapping of environment variables for script mode execution"""
        script_name = self.env_vars.get(SCRIPT_PARAM_NAME.upper(), "")
        dir_name = self.env_vars.get(DIR_PARAM_NAME.upper(), "")
        if self.uploaded_code:
            script_name = self.uploaded_code.script_name
            if self.repacked_model_data or self.enable_network_isolation():
                dir_name = "/opt/ml/model/code"
            else:
                dir_name = self.uploaded_code.s3_prefix
        elif self.entry_point is not None:
            script_name = self.entry_point
            if self.source_dir is not None:
                dir_name = (
                    self.source_dir
                    if self.source_dir.startswith("s3://")
                    else "file://" + self.source_dir
                )
        return {
            SCRIPT_PARAM_NAME.upper(): script_name,
            DIR_PARAM_NAME.upper(): dir_name,
            CONTAINER_LOG_LEVEL_PARAM_NAME.upper(): self.to_string(self.container_log_level),
            SAGEMAKER_REGION_PARAM_NAME.upper(): self.region,
        }

    def _is_mms_version(self):
        """Determines if the framework corresponds to an and using MMS.

        Whether the framework version corresponds to an inference image using
        the Multi-Model Server (https://github.com/awslabs/multi-model-server).

        Returns:
            bool: If the framework version corresponds to an image using MMS.
        """
        if self.framework_version is None:
            return False

        lowest_mms_version = packaging.version.Version(_LOWEST_MMS_VERSION)
        framework_version = packaging.version.Version(self.framework_version)
        return framework_version >= lowest_mms_version

    def _get_container_env(self):
        """Placeholder docstring."""
        if not self._container_log_level:
            return self.env

        if self._container_log_level not in self.LOG_LEVEL_MAP:
            logging.warning("ignoring invalid container log level: %s", self._container_log_level)
            return self.env

        env = dict(self.env)
        env[self.LOG_LEVEL_PARAM_NAME] = self.LOG_LEVEL_MAP[self._container_log_level]
        return env

    def _prepare_container_def_base(self):
        """Base container definition logic from your prepare_container_def_base.

        dict or list[dict]: A container definition object or list of container definitions
            usable with the CreateModel API.
        """
        # Handle pipeline models with multiple containers
        if isinstance(self.model, list):
            if not all(isinstance(m, Model) for m in self.model):
                raise ValueError(
                    "When model is a list, all elements must be sagemaker.core.resources.Model instances. "
                    "Found non-Model instances in the list."
                )
            return self._prepare_pipeline_container_defs()

        deploy_key_prefix = fw_utils.model_code_key_prefix(
            getattr(self, "key_prefix", None), self.model_name, self.image_uri
        )

        deploy_env = copy.deepcopy(getattr(self, "env_vars", {}))

        if (
            getattr(self, "source_dir", None)
            or getattr(self, "dependencies", None)
            or getattr(self, "entry_point", None)
            or getattr(self, "git_config", None)
        ):

            self._upload_code(deploy_key_prefix, repack=getattr(self, "is_repack", lambda: False)())
            deploy_env.update(self._script_mode_env_vars())

        return container_def(
            self.image_uri,
            self._model_data_for_package(),
            deploy_env,
            image_config=getattr(self, "image_config", None),
            accept_eula=getattr(self, "accept_eula", None),
            additional_model_data_sources=getattr(self, "additional_model_data_sources", None),
            model_reference_arn=getattr(self, "model_reference_arn", None),
        )

    def _model_data_for_package(self):
        """Return the model data to package: repacked, else uploaded, else ``s3_model_data_url``."""
        return (
            getattr(self, "repacked_model_data", None)
            or getattr(self, "s3_upload_path", None)
            or getattr(self, "s3_model_data_url", None)
        )

    def _handle_tf_repack(self, deploy_key_prefix, instance_type, serverless_inference_config):
        """Handle TensorFlow-specific repack logic."""
        bucket, key_prefix = s3.determine_bucket_and_prefix(
            bucket=getattr(self, "bucket", None),
            key_prefix=deploy_key_prefix,
            sagemaker_session=self.sagemaker_session,
        )

        if self.entry_point and not is_pipeline_variable(getattr(self, "model_data", None)):
            model_data = s3.s3_path_join("s3://", bucket, key_prefix, "model.tar.gz")

            repack_model(
                self.entry_point,
                getattr(self, "source_dir", None),
                getattr(self, "dependencies", None),
                getattr(self, "model_data", None),
                model_data,
                self.sagemaker_session,
                kms_key=getattr(self, "model_kms_key", None),
            )

            # Update model_data for container_def
            self.model_data = model_data

        elif self.entry_point and is_pipeline_variable(getattr(self, "model_data", None)):
            # Handle pipeline variable case
            if isinstance(self.sagemaker_session, PipelineSession):
                self.sagemaker_session.context.need_runtime_repack.add(id(self))
                self.sagemaker_session.context.runtime_repack_output_prefix = s3.s3_path_join(
                    "s3://", bucket, key_prefix
                )
            else:
                logging.warning(
                    "The model_data is a Pipeline variable of type %s, "
                    "which should be used under `PipelineSession` and "
                    "leverage `ModelStep` to create or register model. "
                    "Otherwise some functionalities e.g. "
                    "runtime repack may be missing. For more, see: "
                    "https://sagemaker.readthedocs.io/en/stable/"
                    "amazon_sagemaker_model_building_pipeline.html#model-step",
                    type(getattr(self, "model_data", None)),
                )

    def _prepare_container_def(self):
        """Unified container definition preparation for all frameworks."""
        if (
            self.framework in [Framework.LDA, Framework.NTM, Framework.DJL, Framework.SPARKML]
            or self.framework is None
        ):
            return self._prepare_container_def_base()

        # Framework-specific validations
        if self.framework == Framework.SKLEARN and self.accelerator_type:
            raise ValueError("Accelerator types are not supported for Scikit-Learn.")

        py_tuple = platform.python_version_tuple()
        self.py_version = f"py{py_tuple[0]}{py_tuple[1]}"

        # Image URI resolution
        deploy_image = self.image_uri
        if not deploy_image:
            if self.instance_type is None and self.serverless_inference_config is None:
                raise ValueError(
                    "Must supply either an instance type (for choosing CPU vs GPU) or an image URI."
                )

            # Framework-specific image retrieval parameters
            image_params = {
                "framework": self.framework.value,
                "region": self.region,
                "version": self.framework_version,
                "instance_type": self.instance_type,
                "accelerator_type": self.accelerator_type,
                "image_scope": "inference",
                "serverless_inference_config": self.serverless_inference_config,
            }

            # Add framework-specific parameters
            if self.framework in [Framework.PYTORCH, Framework.MXNET, Framework.CHAINER]:
                image_params["py_version"] = getattr(self, "py_version", "py3")
            elif self.framework == Framework.HUGGINGFACE:
                image_params["py_version"] = getattr(self, "py_version", "py3")
                # Use framework_version for both TensorFlow and PyTorch base versions
                if "tensorflow" in self.framework_version.lower():
                    image_params["base_framework_version"] = f"tensorflow{self.framework_version}"
                else:
                    image_params["base_framework_version"] = f"pytorch{self.framework_version}"
                if hasattr(self, "inference_tool") and self.inference_tool:
                    image_params["inference_tool"] = self.inference_tool
            elif self.framework == Framework.SKLEARN:
                image_params["py_version"] = getattr(self, "py_version", "py3")

            deploy_image = image_uris.retrieve(**image_params)

        # Code upload logic
        deploy_key_prefix = model_code_key_prefix(
            getattr(self, "key_prefix", None), self.model_name, deploy_image
        )

        # Framework-specific repack logic
        repack_logic = {
            Framework.PYTORCH: lambda: getattr(self, "_is_mms_version", lambda: False)(),
            Framework.MXNET: lambda: getattr(self, "_is_mms_version", lambda: False)(),
            Framework.CHAINER: lambda: True,
            Framework.XGBOOST: lambda: getattr(self, "enable_network_isolation", lambda: False)(),
            Framework.SKLEARN: lambda: getattr(self, "enable_network_isolation", lambda: False)(),
            Framework.HUGGINGFACE: lambda: True,
            Framework.TENSORFLOW: lambda: False,  # TF has special logic
        }

        if self.framework == Framework.TENSORFLOW:
            # TensorFlow has special repack logic
            self._handle_tf_repack(
                deploy_key_prefix, self.instance_type, self.serverless_inference_config
            )
        else:
            should_repack = repack_logic.get(self.framework, lambda: False)()
            self._upload_code(deploy_key_prefix, repack=should_repack)

        # Environment variables
        deploy_env = dict(getattr(self, "env_vars", getattr(self, "env", {})))

        # Add script mode env vars for frameworks that support it
        if self.framework != Framework.TENSORFLOW:  # TF handles this differently
            deploy_env.update(self._script_mode_env_vars())
        elif self.framework == Framework.TENSORFLOW:
            deploy_env = getattr(self, "_get_container_env", lambda: deploy_env)()

        # Add model server workers if supported
        if hasattr(self, "model_server_workers") and self.model_server_workers:
            deploy_env[MODEL_SERVER_WORKERS_PARAM_NAME.upper()] = to_string(
                self.model_server_workers
            )

        # Model data resolution
        model_data_resolvers = {
            Framework.PYTORCH: lambda: getattr(self, "repacked_model_data", None)
            or getattr(self, "s3_upload_path", None)
            or getattr(self, "s3_model_data_url", None),
            Framework.MXNET: lambda: getattr(self, "repacked_model_data", None)
            or getattr(self, "s3_upload_path", None)
            or getattr(self, "s3_model_data_url", None),
            Framework.CHAINER: lambda: getattr(self, "repacked_model_data", None)
            or getattr(self, "s3_upload_path", None)
            or getattr(self, "s3_model_data_url", None),
            Framework.XGBOOST: lambda: getattr(self, "repacked_model_data", None)
            or getattr(self, "s3_upload_path", None)
            or getattr(self, "s3_model_data_url", None),
            Framework.SKLEARN: lambda: getattr(self, "repacked_model_data", None)
            or getattr(self, "s3_upload_path", None)
            or getattr(self, "s3_model_data_url", None),
            Framework.HUGGINGFACE: lambda: getattr(self, "repacked_model_data", None)
            or getattr(self, "s3_upload_path", None)
            or getattr(self, "s3_model_data_url", None),
            Framework.TENSORFLOW: lambda: getattr(
                self, "model_data", None
            ),  # TF still has special handling
        }

        model_data = model_data_resolvers[self.framework]()

        # Build container definition
        container_params = {
            "image_uri": deploy_image,
            "model_data_url": model_data,
            "env": deploy_env,
            "accept_eula": getattr(self, "accept_eula", None),
            "model_reference_arn": getattr(self, "model_reference_arn", None),
        }

        # Add optional parameters if they exist
        if hasattr(self, "image_config"):
            container_params["image_config"] = self.image_config
        if hasattr(self, "additional_model_data_sources"):
            container_params["additional_model_data_sources"] = self.additional_model_data_sources

        return container_def(**container_params)

    def _prepare_pipeline_container_defs(self):
        """Prepare container definitions for inference pipeline.

        Extracts container definitions from sagemaker.core.resources.Model objects.

        Returns:
            list[dict]: List of container definitions.
        """
        containers = []
        for core_model in self.model:
            # Check if containers is set and is a list (not Unassigned)
            if hasattr(core_model, "containers") and isinstance(core_model.containers, list):
                for c in core_model.containers:
                    containers.append(self._core_container_to_dict(c))
            elif hasattr(core_model, "primary_container") and core_model.primary_container:
                containers.append(self._core_container_to_dict(core_model.primary_container))
        return containers

    def _core_container_to_dict(self, container):
        """Convert a core ContainerDefinition into a CreateModel container dict.

        The core serializer already emits the exact CreateModel request shape for
        every field a ``ContainerDefinition`` supports, so the container is routed
        through it instead of copying a fixed subset of fields. Copying a subset
        dropped fields such as ``ModelPackageName`` and ``ModelDataSource``.

        Args:
            container (sagemaker.core.shapes.ContainerDefinition): The container to convert.

        Returns:
            dict: A container definition usable with the CreateModel API.
        """
        from sagemaker.core.utils.utils import serialize

        return serialize(container) or {}

    def _create_sagemaker_model(self):
        """Create a SageMaker Model Entity."""
        container_def = self._prepare_container_def()

        # A container does not always carry an image: a model-package reference
        # identifies its image through ModelPackageName instead, so Image is
        # looked up rather than indexed.
        resolved_image_uri = (
            container_def.get("Image")
            if isinstance(container_def, dict)
            else container_def[0].get("Image")
        )

        if not isinstance(self.sagemaker_session, PipelineSession):
            # _base_name, model_name are not needed under PipelineSession.
            # the model_data may be Pipeline variable
            # which may break the _base_name generation
            self._ensure_base_name_if_needed(
                image_uri=resolved_image_uri,
                script_uri=self.source_dir,
                model_uri=self._get_model_uri(),
            )

        self._init_sagemaker_session_if_does_not_exist(self.instance_type)
        # Depending on the instance type, a local session (or) a session is initialized.
        self.role_arn = resolve_value_from_config(
            self.role_arn,
            MODEL_EXECUTION_ROLE_ARN_PATH,
            sagemaker_session=self.sagemaker_session,
        )
        self.vpc_config = resolve_value_from_config(
            self.vpc_config,
            MODEL_VPC_CONFIG_PATH,
            sagemaker_session=self.sagemaker_session,
        )
        self._enable_network_isolation = resolve_value_from_config(
            self._enable_network_isolation,
            MODEL_ENABLE_NETWORK_ISOLATION_PATH,
            sagemaker_session=self.sagemaker_session,
        )
        self.env_vars = resolve_nested_dict_value_from_config(
            self.env_vars,
            ["Environment"],
            MODEL_CONTAINERS_PATH,
            sagemaker_session=self.sagemaker_session,
        )

        # Nova 1P images require network isolation on the Model resource.
        # A pipeline-variable image is only resolved at execution time, so it
        # cannot be inspected here; set enable_network_isolation explicitly then.
        enable_network_isolation = self._enable_network_isolation
        if (
            not enable_network_isolation
            and isinstance(resolved_image_uri, str)
            and "nova-" in resolved_image_uri
            and is_1p_image_uri(resolved_image_uri)
        ):
            enable_network_isolation = True

        create_model_args = dict(
            name=self.model_name,
            role=self.role_arn,
            container_defs=container_def,
            vpc_config=self.vpc_config,
            enable_network_isolation=enable_network_isolation,
            tags=format_tags(self._tags),
        )
        self.sagemaker_session.create_model(**create_model_args)
        if isinstance(self.sagemaker_session, PipelineSession):
            return
        # CreateModel above went through the configured session, so the reload
        # must use it too: a session-less get() describes the model in the
        # default boto session's account and fails cross-account.
        return Model.get(
            model_name=self.model_name,
            session=self.sagemaker_session.boto_session,
            region=self.region,
        )

    def _create_model(self):
        """Create a SageMaker Model instance from the current configuration."""
        if self._optimizing:
            return None

        # Resolve and validate the serving role: self.role_arn if set, otherwise
        # the caller's own identity role. The resolved role is validated for the
        # serving permissions; a RoleValidationError explains remediation.
        execution_role = resolve_and_validate_role(
            provided_role=self.role_arn,
            role_type="serving",
            sagemaker_session=self.sagemaker_session,
        )
        self.role_arn = execution_role

        if self.mode == Mode.LOCAL_CONTAINER:
            local_session = self._get_local_session()

            primary_container = self._prepare_container_def()
            local_session.sagemaker_client.create_model(
                ModelName=self.model_name,
                PrimaryContainer=primary_container,
                ExecutionRoleArn=execution_role,
            )

            return Model(
                model_name=self.model_name,
                primary_container=ContainerDefinition(
                    image=primary_container["Image"],
                    model_data_url=primary_container["ModelDataUrl"],
                    environment=primary_container["Environment"],
                ),
                execution_role_arn=execution_role,
            )
        if self.mode == Mode.IN_PROCESS:
            return Model(
                model_name=self.model_name,
                primary_container=ContainerDefinition(
                    image="dummy-in-process-image:latest",  # Not used in in-process mode
                    environment=self.env_vars or {},
                ),
                execution_role_arn=execution_role,
            )

        if self.mode == Mode.SAGEMAKER_ENDPOINT:
            self._init_sagemaker_session_if_does_not_exist(self.instance_type)
            # Resolve and validate the serving role: explicit role_arn if set,
            # otherwise the caller's own identity role. A RoleValidationError
            # explains remediation if the resolved role is insufficient.
            self.role_arn = resolve_and_validate_role(
                provided_role=self.role_arn,
                role_type="serving",
                sagemaker_session=self.sagemaker_session,
            )

            self.role_arn = resolve_value_from_config(
                self.role_arn,
                MODEL_EXECUTION_ROLE_ARN_PATH,
                sagemaker_session=self.sagemaker_session,
            )
            self.vpc_config = resolve_value_from_config(
                self.vpc_config,
                MODEL_VPC_CONFIG_PATH,
                sagemaker_session=self.sagemaker_session,
            )
            self._enable_network_isolation = resolve_value_from_config(
                self._enable_network_isolation,
                MODEL_ENABLE_NETWORK_ISOLATION_PATH,
                sagemaker_session=self.sagemaker_session,
            )
            self._tags = format_tags(self._tags)

            if (
                getattr(self.sagemaker_session, "settings", None) is not None
                and self.sagemaker_session.settings.include_jumpstart_tags
            ):
                self._tags = add_jumpstart_uri_tags(
                    tags=self._tags,
                    inference_model_uri=(
                        self.s3_model_data_url
                        if isinstance(self.s3_model_data_url, (str, dict))
                        else None
                    ),
                    inference_script_uri=self.source_dir,
                )

            if self.role_arn is None:
                raise ValueError("Role can not be null for deploying a model")

            return self._create_sagemaker_model()
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="model_builder.fetch_endpoint_names_for_base_model",
    )
    def fetch_endpoint_names_for_base_model(self) -> Set[str]:
        """Fetches endpoint names for the base model.

        Returns:
            Set of endpoint names for the base model.
        """
        from sagemaker.core.resources import Tag as CoreTag

        if not self._is_model_customization():
            raise ValueError(
                "This functionality is only supported for Model Customization use cases"
            )
        from sagemaker.serve.utils.model_package_utils import is_restricted_model_package

        model_package = self._fetch_model_package()
        if is_restricted_model_package(model_package):
            return set()
        recipe_name = model_package.inference_specification.containers[0].base_model.recipe_name
        endpoint_names = set()
        logger.error(f"recipe_name: {recipe_name}")
        for inference_component in InferenceComponent.get_all():
            logger.error(f"checking for {inference_component.inference_component_arn}")
            tags = CoreTag.get_all(resource_arn=inference_component.inference_component_arn)

            for tag in tags:
                if tag.key == "Base" and tag.value == recipe_name:
                    endpoint_names.add(inference_component.endpoint_name)
                    continue

        return endpoint_names

    def _resolve_lora_adapter_s3_uri(self, model_package: ModelPackage) -> str:
        """Resolve the LoRA adapter URI for a supported model source."""
        if isinstance(self.model, TrainingJob):
            model_artifacts = getattr(self.model, "model_artifacts", None)
            s3_uri = getattr(model_artifacts, "s3_model_artifacts", None)
            suffix = "/checkpoints/hf/"
        elif isinstance(self.model, ModelTrainer):
            training_job = getattr(self.model, "_latest_training_job", None)
            model_artifacts = getattr(training_job, "model_artifacts", None)
            s3_uri = getattr(model_artifacts, "s3_model_artifacts", None)
            suffix = "/checkpoints/hf/"
        elif isinstance(self.model, (AgentRFTJob, ModelPackage)):
            try:
                s3_uri = model_package.inference_specification.containers[
                    0
                ].model_data_source.s3_data_source.s3_uri
            except (AttributeError, IndexError, TypeError):
                s3_uri = None
            suffix = (
                "/model/checkpoints/hf/"
                if isinstance(self.model, ModelPackage)
                else "/checkpoints/hf/"
            )
        else:
            raise ValueError(
                "Cannot resolve a LoRA adapter artifact URI from model source type "
                f"'{type(self.model).__name__}'. Use a TrainingJob, ModelTrainer, "
                "AgentRFTJob, or ModelPackage source."
            )

        if not isinstance(s3_uri, str) or not s3_uri:
            raise ValueError(
                "Cannot resolve the LoRA adapter artifact URI from the model source. "
                "Ensure the training job or model package contains model artifacts."
            )

        if isinstance(self.model, (AgentRFTJob, ModelPackage)):
            return s3_uri.rstrip("/") + suffix
        return f"{s3_uri}{suffix}"

    def _prepare_reused_model_customization_deployment_state(
        self,
        model_package: Optional[ModelPackage],
        peft_type: Optional[str],
        inference_config: Optional[ResourceRequirements],
    ) -> None:
        """Restore deployment state skipped when a customization Model was reused."""
        if not getattr(self, "_built_model_was_reused", False):
            return
        if model_package is None or self._is_nova_model():
            return

        if inference_config is None and getattr(self, "_cached_compute_requirements", None) is None:
            self._fetch_and_cache_recipe_config()
            if getattr(self, "_cached_compute_requirements", None) is None:
                raise ValueError(
                    "Cannot resolve compute requirements for the reused model. "
                    "Provide ResourceRequirements explicitly."
                )

        if peft_type == "LORA" and not getattr(self, "_adapter_s3_uri", None):
            self._adapter_s3_uri = self._resolve_lora_adapter_s3_uri(model_package)

    def _build_single_modelbuilder(
        self,
        mode: Optional[Mode] = None,
        role_arn: Optional[str] = None,
        sagemaker_session: Optional[Session] = None,
    ) -> Model:
        """Create a deployable Model instance for single model deployment."""

        # Handle pipeline models early - they don't need normal model building
        if isinstance(self.model, list):
            if not all(isinstance(m, Model) for m in self.model):
                raise ValueError(
                    "When model is a list, all elements must be sagemaker.core.resources.Model instances. "
                    "Found non-Model instances in the list."
                )
            self.built_model = self._create_model()
            return self.built_model

        if mode:
            self.mode = mode
        if role_arn:
            self.role_arn = role_arn

        self.serve_settings = self._get_serve_setting()

        # Validate BaseTrainer has a completed training job before proceeding
        if isinstance(self.model, BaseTrainer):
            if (
                not hasattr(self.model, "_latest_training_job")
                or self.model._latest_training_job is None
            ):
                raise ValueError(
                    "The trainer passed to ModelBuilder does not have a completed training job. "
                    "Either call trainer.train() first, or manually set "
                    "trainer._latest_training_job = TrainingJob.get(training_job_name='<job-name>') "
                    "to attach a previously completed job."
                )

        # Handle model customization (fine-tuned models)
        if self._is_model_customization():
            if mode is not None and mode != Mode.SAGEMAKER_ENDPOINT:
                raise ValueError(
                    "Only SageMaker Endpoint Mode is supported for Model Customization use cases"
                )
            model_package = self._fetch_model_package()

            # Restricted model packages: artifacts are resolved by the service
            from sagemaker.serve.utils.model_package_utils import is_restricted_model_package

            if is_restricted_model_package(model_package):
                model_name = self.model_name or f"model-{uuid.uuid4().hex[:10]}"
                container_kwargs = {"model_package_name": self._fetch_model_package_arn()}
                if self.image_uri:
                    container_kwargs["image"] = self.image_uri
                is_nova = self._is_nova_model()
                if is_nova:
                    nova_config = self._get_nova_hosting_config(instance_type=self.instance_type)
                    if not self.image_uri:
                        container_kwargs["image"] = nova_config["image_uri"]
                    env = dict(nova_config["env_vars"])
                    if self.env_vars:
                        env.update(self.env_vars)
                    container_kwargs["environment"] = env
                    self.env_vars = env
                    if not self.instance_type:
                        self.instance_type = nova_config["instance_type"]
                    self._validate_nova_smi_config()
                container_def = ContainerDefinition(**container_kwargs)
                create_kwargs = {
                    "execution_role_arn": self.role_arn,
                    "model_name": model_name,
                    "containers": [container_def],
                }
                if is_nova:
                    create_kwargs["enable_network_isolation"] = True
                self.built_model = Model.create(**create_kwargs)
                return self.built_model

            # Fetch recipe config first to set image_uri, instance_type, env_vars,
            # and s3_upload_path. Only possible when a model package is available;
            # trainers built from an S3 checkpoint carry no package, so we resolve
            # hosting config from the Hub using base_model_name.
            if model_package is not None:
                base_model = model_package.inference_specification.containers[0].base_model
                if base_model is not None:
                    self._fetch_and_cache_recipe_config()
            else:
                # No model package (e.g. serverful SMTJ training job).
                # base_model_name is required to identify the model type and resolve
                # hosting config, escrow URI, tags, etc.
                if not self._base_model_name():
                    raise ValueError(
                        "trainer.base_model_name is required when deploying a model from an "
                        "S3 checkpoint (e.g. a serverful SMTJ training job) because no model "
                        "package is available to identify the model. "
                        "Set trainer.base_model_name before calling build()."
                    )
                # Resolve image_uri from Hub using base_model_name.
                self._resolve_hosting_config_from_base_model_name()

            # Nova models use a completely different deployment architecture
            if self._is_nova_model():
                escrow_uri = self._resolve_nova_escrow_uri()
                base_model_name = self._base_model_name()

                container_def = ContainerDefinition(
                    image=self.image_uri,
                    environment=self.env_vars,
                    model_data_source={
                        "s3_data_source": {
                            "s3_uri": escrow_uri.rstrip("/") + "/",
                            "s3_data_type": "S3Prefix",
                            "compression_type": "None",
                        }
                    },
                )
                model_name = self.model_name or f"model-{uuid.uuid4().hex[:10]}"
                nova_tags = [
                    {"key": "sagemaker-sdk:jumpstart-model-id", "value": base_model_name},
                ]
                # Tag the Model with the model source so it is discoverable and
                # trackable, mirroring the endpoint tagging done at deploy time.
                source_id = self._resolve_model_source_id()
                if source_id:
                    source_tag = build_source_tag(source_id)
                    nova_tags.append({"key": source_tag["key"], "value": source_tag["value"]})
                self.built_model = Model.create(
                    execution_role_arn=self.role_arn,
                    model_name=model_name,
                    containers=[container_def],
                    enable_network_isolation=True,
                    tags=nova_tags,
                )
                return self.built_model

            peft_type = self._fetch_peft()

            if peft_type == "LORA":
                # For LORA: Model points at JumpStart base model, not training output
                hub_document = self._fetch_hub_document_for_custom_model()
                hosting_artifact_uri = hub_document.get("HostingArtifactUri")
                if not hosting_artifact_uri:
                    raise ValueError(
                        "HostingArtifactUri not found in JumpStart hub metadata. "
                        "Cannot deploy LORA adapter without base model artifacts."
                    )
                accept_eula = getattr(self, "accept_eula", None)
                # Only models that declare a hosting EULA (gated models such as
                # Meta Llama) require explicit acceptance. Ungated models
                # (Apache-2.0, MIT, etc.) carry no HostingEulaUri and must deploy
                # without the flag. See HubContentDocument.HostingEulaUri.
                requires_eula = bool(hub_document.get("HostingEulaUri"))
                if requires_eula and not accept_eula:
                    raise ValueError(
                        "accept_eula must be set to True to deploy this model. "
                        "Please set accept_eula=True on the ModelBuilder instance to confirm "
                        "you have read and accepted the end-user license agreement for this model."
                    )
                container_def = ContainerDefinition(
                    image=self.image_uri,
                    environment=self.env_vars,
                    model_data_source={
                        "s3_data_source": {
                            "s3_uri": hosting_artifact_uri,
                            "s3_data_type": "S3Prefix",
                            "compression_type": "None",
                            # accept_eula may be None (default); coerce so the
                            # config never carries null for an ungated model.
                            "model_access_config": {"accept_eula": bool(accept_eula)},
                        }
                    },
                )
                # Store adapter path for use during deploy
                self._adapter_s3_uri = self._resolve_lora_adapter_s3_uri(model_package)
            else:
                # Non-LORA: Model points at training output
                from sagemaker.serve.utils.model_package_utils import get_s3_uri_from_inference_spec

                s3_uri = get_s3_uri_from_inference_spec(model_package.inference_specification)
                if not s3_uri:
                    raise ValueError(
                        "Cannot resolve model artifacts: s3_uri is None and model package "
                        "is not a Restricted Model Package."
                    )
                container = model_package.inference_specification.containers[0]
                if getattr(container, "is_checkpoint", None) is False:
                    self.s3_upload_path = s3_uri.rstrip("/") + "/checkpoints/hf_merged/"
                else:
                    self.s3_upload_path = s3_uri
                container_def = ContainerDefinition(
                    image=self.image_uri,
                    environment=self.env_vars,
                    model_data_source={
                        "s3_data_source": {
                            "s3_uri": self.s3_upload_path.rstrip("/") + "/",
                            "s3_data_type": "S3Prefix",
                            "compression_type": "None",
                        }
                    },
                )

            model_name = self.model_name or f"model-{uuid.uuid4().hex[:10]}"
            source_id = self._resolve_model_source_id()
            model_tags = None
            if source_id:
                source_tag = build_source_tag(source_id)
                model_tags = [{"key": source_tag["key"], "value": source_tag["value"]}]
            self.built_model = Model.create(
                execution_role_arn=self.role_arn,
                model_name=model_name,
                containers=[container_def],
                tags=model_tags,
            )
            return self.built_model

        self._serializer, self._deserializer = self._get_client_translators()
        self.modes = dict()

        if isinstance(self.model, TrainingJob):
            self.model_path = self.model.model_artifacts.s3_model_artifacts
            self.model = None
        elif isinstance(self.model, ModelTrainer):
            # Check if this is a JumpStart ModelTrainer
            if (
                hasattr(self.model, "_jumpstart_config")
                and self.model._jumpstart_config is not None
            ):
                # For JumpStart ModelTrainer, extract model_id and route to JumpStart flow
                jumpstart_config = self.model._jumpstart_config
                self.model_path = self.model._latest_training_job.model_artifacts.s3_model_artifacts
                self.model = jumpstart_config.model_id  # Set to model_id for JumpStart detection
                self.model_version = jumpstart_config.model_version
                self.accept_eula = jumpstart_config.accept_eula
                # Set internal flag to indicate this came from ModelTrainer
                self._from_jumpstart_model_trainer = True
            else:
                # Non-JumpStart ModelTrainer - use V2 flow
                self.model_path = self.model._latest_training_job.model_artifacts.s3_model_artifacts
                self.model = None

        self.sagemaker_session = (
            sagemaker_session or self.sagemaker_session or self._create_session_with_region()
        )
        if isinstance(self.model_path, str) and not self.model_path.startswith("s3://"):
            os.makedirs(self.model_path, exist_ok=True)
            self.sagemaker_session.settings._local_download_dir = self.model_path

        # LocalSagemakerClient (used by LocalSession) is not a botocore client and
        # has no _user_agent_creator, so only decorate clients that provide one.
        user_agent_creator = getattr(
            self.sagemaker_session.sagemaker_client, "_user_agent_creator", None
        )
        if user_agent_creator is not None:
            user_agent_creator.to_string = self._user_agent_decorator(user_agent_creator.to_string)

        self._is_custom_image_uri = self.image_uri is not None

        self._handle_mlflow_input()
        self._build_validations()

        if self.env_vars.get("HUGGING_FACE_HUB_TOKEN") and not self.env_vars.get("HF_TOKEN"):
            self.env_vars["HF_TOKEN"] = self.env_vars.get("HUGGING_FACE_HUB_TOKEN")
        elif self.env_vars.get("HF_TOKEN") and not self.env_vars.get("HUGGING_FACE_HUB_TOKEN"):
            self.env_vars["HUGGING_FACE_HUB_TOKEN"] = self.env_vars.get("HF_TOKEN")

        if getattr(self, "_passthrough", False):
            self.built_model = self._build_for_passthrough()
            return self.built_model

        if self.model_server and not (
            isinstance(self.model, str) and self._is_jumpstart_model_id()
        ):
            self.built_model = self._build_for_model_server()
            return self.built_model

        if isinstance(self.model, str):
            model_task = None

            if self._is_jumpstart_model_id():
                if self.mode == Mode.IN_PROCESS:
                    raise ValueError(
                        f"{self.mode} is not supported for JumpStart models. "
                        "Please use LOCAL_CONTAINER mode to deploy a JumpStart model locally."
                    )
                self.model_hub = ModelHub.JUMPSTART
                logger.debug("Building for JumpStart model ID...")
                self.built_model = self._build_for_jumpstart()
                return self.built_model

            if self.mode != Mode.IN_PROCESS and self._use_jumpstart_equivalent():
                self.model_hub = ModelHub.JUMPSTART
                logger.debug("Building for JumpStart equivalent model ID...")
                self.built_model = self._build_for_jumpstart()
                return self.built_model

            if self._is_huggingface_model():
                self.model_hub = ModelHub.HUGGINGFACE

                if self.model_metadata:
                    model_task = self.model_metadata.get("HF_TASK")

                if self.model_server == ModelServer.DJL_SERVING:
                    self.built_model = self._build_for_djl()
                    return self.built_model
                else:
                    hf_model_md = self.get_huggingface_model_metadata(
                        self.model, self.env_vars.get("HUGGING_FACE_HUB_TOKEN")
                    )

                    if model_task is None:
                        model_task = hf_model_md.get("pipeline_tag")

                    if self.schema_builder is None and model_task is not None:
                        self._hf_schema_builder_init(model_task)

                    # Task-based auto-selection. SGLang is not auto-selected by task; it is
                    # opt-in only via model_server=ModelServer.SGLANG, which is handled earlier
                    # by the _build_for_model_server() short-circuit above.
                    if model_task in VLLM_TASKS:
                        self.built_model = self._build_for_vllm()
                        return self.built_model
                    if model_task in OMNI_TASKS:
                        self.built_model = self._build_for_vllm_omni()
                        return self.built_model
                    if model_task in [
                        "sentence-similarity",
                        "feature-extraction",
                        "text-ranking",
                    ]:
                        self.built_model = self._build_for_tei()
                        return self.built_model
                    self.built_model = self._build_for_transformers()
                    return self.built_model

            raise ValueError(
                f"Model {self.model} is not detected as HuggingFace or JumpStart model"
            )

        if not self.model_server:
            if self.image_uri and is_1p_image_uri(self.image_uri):
                self.model_server = ModelServer.TRITON
                self.built_model = self._build_for_triton()
            else:
                self.model_server = ModelServer.TORCHSERVE
                self.built_model = self._build_for_torchserve()
            return self.built_model

        raise ValueError(f"Model server {self.model_server} is not supported")

    def _extract_and_extend_tags_from_model_trainer(self):
        if not isinstance(self.model, ModelTrainer):
            return

        # Check if tags attribute exists and is not None
        if not hasattr(self.model, "tags") or not self.model.tags:
            return

        jumpstart_tags = [
            tag
            for tag in self.model.tags
            if tag.key
            in ["sagemaker-sdk:jumpstart-model-id", "sagemaker-sdk:jumpstart-model-version"]
        ]

        self._tags.extend(jumpstart_tags)

    def _get_local_session(self):
        """Return the LocalSession to use for local container operations.

        Reuses ``self.sagemaker_session`` when it is already a ``LocalSession``, so the
        caller's boto session, region, clients and default bucket are kept. Otherwise
        builds a ``LocalSession`` on the configured boto session, leaving
        ``self.sagemaker_session`` unchanged.
        """
        from sagemaker.core.local.local_session import LocalSession

        if isinstance(self.sagemaker_session, LocalSession):
            return self.sagemaker_session
        return LocalSession(boto_session=getattr(self.sagemaker_session, "boto_session", None))

    def _deploy_local_endpoint(self, **kwargs):
        """Deploy the built model to a local endpoint."""

        # Extract parameters
        endpoint_name = kwargs.get("endpoint_name", getattr(self, "endpoint_name", None))
        if "endpoint_name" in kwargs:
            self.endpoint_name = endpoint_name

        update_endpoint = kwargs.get("update_endpoint", False)

        endpoint_name = endpoint_name or self.endpoint_name

        local_session = self._get_local_session()
        endpoint_exists = False

        try:
            _ = local_session.sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
            endpoint_exists = True
        except Exception:
            endpoint_exists = False

        if not endpoint_exists:
            return LocalEndpoint.create(
                endpoint_name=endpoint_name,
                endpoint_config_name=None,
                model_server=self.model_server,
                local_model=self.built_model,
                local_session=local_session,
                container_timeout_seconds=kwargs.get("container_timeout_in_seconds", 300),
                secret_key=self.secret_key,
                local_container_mode_obj=self.modes[str(Mode.LOCAL_CONTAINER)],
                serializer=self._serializer,
                deserializer=self._deserializer,
                container_config=self.container_config,
            )
        if update_endpoint:
            raise NotImplementedError("Update endpoint is not supported in local mode (V2 parity)")
        return LocalEndpoint.get(endpoint_name=endpoint_name, local_session=local_session)

    def _wait_for_endpoint(
        self,
        endpoint,
        poll=30,
        live_logging=False,
        show_progress=True,
        wait=True,
        stream_endpoint_logs=True,
    ):
        """Wait for an endpoint deployment to finish, with a rich progress bar.

        Args:
            stream_endpoint_logs (bool): Stream the endpoint's CloudWatch logs while
                waiting (default: True). Inference-component based endpoints host no
                model themselves and never get an endpoint log group, so they wait on
                status only.

        Raises:
            CapacityError: If the endpoint fails with a CapacityError.
            UnexpectedStatusException: If the endpoint finishes in any state other
                than ``InService``.
        """
        if not wait:
            logger.info(
                "🚀 Deployment started: Endpoint '%s' using %s in %s mode (deployment in progress)",
                endpoint,
                self.model_server,
                self.mode,
            )
            return

        # Use the ModelBuilder's sagemaker_session client (which has correct region)
        sagemaker_client = self.sagemaker_session.sagemaker_client

        if show_progress and not live_logging:
            from sagemaker.serve.deployment_progress import (
                EndpointDeploymentProgress,
                _deploy_done_with_progress,
                _live_logging_deploy_done_with_progress,
            )

            with EndpointDeploymentProgress(endpoint) as progress:
                # Check if we have permission for live logging
                from sagemaker.core.helper.session_helper import _has_permission_for_live_logging

                if stream_endpoint_logs and _has_permission_for_live_logging(
                    self.sagemaker_session.boto_session, endpoint
                ):
                    # Use live logging with Rich progress tracker
                    cloudwatch_client = self.sagemaker_session.boto_session.client("logs")
                    paginator = cloudwatch_client.get_paginator("filter_log_events")
                    from sagemaker.core.helper.session_helper import (
                        create_paginator_config,
                        EP_LOGGER_POLL,
                        _EndpointNotFoundBudget,
                    )

                    paginator_config = create_paginator_config()
                    not_found_budget = _EndpointNotFoundBudget()
                    desc = _wait_until(
                        lambda: _live_logging_deploy_done_with_progress(
                            sagemaker_client,
                            endpoint,
                            paginator,
                            paginator_config,
                            EP_LOGGER_POLL,
                            progress,
                            not_found_budget=not_found_budget,
                        ),
                        poll=EP_LOGGER_POLL,
                    )
                else:
                    # Fallback to status-only progress
                    desc = _wait_until(
                        lambda: _deploy_done_with_progress(sagemaker_client, endpoint, progress),
                        poll,
                    )
        else:
            # Existing implementation
            desc = _wait_until(lambda: _deploy_done(sagemaker_client, endpoint), poll)

        # _wait_until returns the DescribeEndpoint response of the final status.
        endpoint_status = desc.get("EndpointStatus")
        if endpoint_status != "InService":
            reason = desc.get("FailureReason")
            logger.error(
                "Deployment failed: Endpoint '%s' status is '%s'. Reason: %s",
                endpoint,
                endpoint_status,
                reason,
            )
            error_class = (
                CapacityError if "CapacityError" in str(reason) else UnexpectedStatusException
            )
            raise error_class(
                message=f"Error hosting endpoint {endpoint}: {endpoint_status}. Reason: {reason}.",
                allowed_statuses=["InService"],
                actual_status=endpoint_status,
            )

        endpoint_arn_info = (
            f" (ARN: {desc['EndpointArn']})"
            if self.mode == Mode.SAGEMAKER_ENDPOINT and desc.get("EndpointArn")
            else ""
        )
        logger.info(
            "Deployment successful: Endpoint '%s' using %s in %s mode%s",
            endpoint,
            self.model_server,
            self.mode,
            endpoint_arn_info,
        )

        return desc

    def _instance_pool_variant(
        self, instance_type: str, overrides: Dict[str, Optional[str]]
    ) -> Dict[str, Any]:
        """Return the ``ProductionVariant`` arguments that give a variant its instance pools.

        They replace ``instance_type``, which a variant with instance pools must not set.
        """
        variant = {"instance_pools": _instance_pools(instance_type, overrides)}
        if self._variant_provision_timeout is not None:
            variant["variant_instance_provision_timeout_in_seconds"] = (
                self._variant_provision_timeout
            )
        return variant

    def _create_instance_pool_models(
        self,
        base_model_name: str,
        primary_container: Tuple[Optional[str], Dict[str, str]],
        fallback_containers: Dict[str, Tuple[Optional[str], Dict[str, str]]],
        tags: Optional[Tags] = None,
    ) -> Dict[str, Optional[str]]:
        """Create a model for each fallback instance type that the variant's model cannot serve.

        ``base_model_name`` is the model on the variant, built with ``primary_container``, the
        ``(image, environment)`` of the deployment's instance type's hosting configuration.
        ``fallback_containers`` maps each fallback instance type, in priority order, to the
        ``(image, environment)`` of its own hosting configuration. A fallback whose container
        (:func:`_fallback_container`) is the base model's gets no model. For each other one, this
        creates a model with the base model's container, image and environment replaced, its
        execution role, VPC configuration and network isolation, and ``tags``, named after the
        base model with the instance type's marker (``-g5-12xlarge``) and a unique suffix, and
        records it on ``instance_pool_model_names`` as soon as it exists.

        Returns:
            Dict[str, Optional[str]]: Each fallback instance type, in priority order, mapped to
                its model's name, or None for the base model.
        """
        from sagemaker.core.utils.utils import Unassigned

        def is_set(value):
            return value is not None and not isinstance(value, Unassigned)

        base = Model.get(model_name=base_model_name, region=self.region)
        containers = list(base.containers) if is_set(base.containers) else []
        if is_set(base.primary_container):
            base_container, as_primary = base.primary_container, True
        elif len(containers) == 1:
            base_container, as_primary = containers[0], False
        else:
            raise ValueError(
                f"Model '{base_model_name}' has {len(containers)} containers; instance pools "
                "need a model with one container."
            )
        base_image = base_container.image if is_set(base_container.image) else None
        base_env = dict(base_container.environment) if is_set(base_container.environment) else {}
        model_kwargs = {}
        for name in ("execution_role_arn", "vpc_config", "enable_network_isolation"):
            value = getattr(base, name, None)
            if is_set(value):
                model_kwargs[name] = value
        tags = _normalize_tags(tags)
        if tags:
            model_kwargs["tags"] = tags

        overrides = {}
        for instance_type, (fallback_image, fallback_env) in fallback_containers.items():
            image, env = _fallback_container(
                base_image, base_env, *primary_container, fallback_image, fallback_env
            )
            if image == base_image and env == base_env:
                overrides[instance_type] = None
                continue
            container = base_container.model_copy(update={"image": image, "environment": env})
            model = Model.create(
                model_name=_unique_marked_name(
                    base_model_name, _instance_type_marker(instance_type)
                ),
                **({"primary_container": container} if as_primary else {"containers": [container]}),
                region=self.region,
                **model_kwargs,
            )
            self.instance_pool_model_names[instance_type] = model.model_name
            logger.info(
                "Created model '%s' to serve instance pool %s", model.model_name, instance_type
            )
            overrides[instance_type] = model.model_name
        return overrides

    def _jumpstart_init_kwargs(self, instance_type: str, image_uri: Optional[str] = None):
        """Return JumpStart's model init kwargs for ``instance_type``, as build reads them.

        ``image_uri`` is the caller's image, if any. JumpStart keeps it as is, so it need not
        publish an image for ``instance_type``.
        """
        from sagemaker.core.jumpstart.factory.utils import get_init_kwargs

        init_kwargs_params = dict(
            model_id=self.model,
            model_version=getattr(self, "model_version", None) or "*",
            region=self.region,
            instance_type=instance_type,
            sagemaker_session=self.sagemaker_session,
            tolerate_vulnerable_model=getattr(self, "tolerate_vulnerable_model", None),
            tolerate_deprecated_model=getattr(self, "tolerate_deprecated_model", None),
            config_name=getattr(self, "config_name", None),
        )
        # As _build_for_jumpstart does for a model in a private hub.
        hub_arn = getattr(self, "hub_arn", None)
        if hub_arn:
            init_kwargs_params["hub_arn"] = hub_arn
            hub_content_name = getattr(self, "hub_content_name", None)
            if hub_content_name:
                init_kwargs_params["model_id"] = hub_content_name
        if image_uri:
            init_kwargs_params["image_uri"] = image_uri
        return get_init_kwargs(**init_kwargs_params)

    def _resolve_jumpstart_fallbacks(self, instance_type: str):
        """Resolve a JumpStart model's hosting on each fallback instance type, creating nothing.

        Returns:
            Tuple: ``(primary_container, fallback_containers)``, the ``(image, environment)``
                arguments of :meth:`_create_instance_pool_models`, for the variant's
                ``instance_type`` and each fallback.

        Raises:
            ValueError: If the caller gave no image and JumpStart resolves none for a fallback
                instance type.
        """
        # build() records whether the caller gave the image, before _build_for_jumpstart sets
        # JumpStart's. A caller's image is kept on every pool.
        image_uri = self.image_uri if getattr(self, "_is_custom_image_uri", False) else None
        primary = self._jumpstart_init_kwargs(instance_type, image_uri)
        fallback_containers = {}
        for fallback in self._fallback_instance_types:
            init_kwargs = self._jumpstart_init_kwargs(fallback, image_uri)
            if not init_kwargs.image_uri:
                config_name = getattr(init_kwargs, "config_name", None)
                config_detail = f" in deployment config '{config_name}'" if config_name else ""
                raise ValueError(
                    f"JumpStart model '{self.model}' has no inference image for fallback "
                    f"instance type '{fallback}'{config_detail}. Remove it from "
                    "fallback_instance_types or choose one the config publishes an image for."
                )
            fallback_containers[fallback] = (init_kwargs.image_uri, init_kwargs.env or {})
        return (primary.image_uri, primary.env or {}), fallback_containers

    def _deploy_core_endpoint(self, **kwargs):
        # Extract and update self parameters
        initial_instance_count = kwargs.get(
            "initial_instance_count", getattr(self, "instance_count", None)
        )
        if "initial_instance_count" in kwargs:
            self.instance_count = initial_instance_count

        instance_type = kwargs.get("instance_type", getattr(self, "instance_type", None))
        if "instance_type" in kwargs:
            self.instance_type = instance_type

        accelerator_type = kwargs.get("accelerator_type", getattr(self, "accelerator_type", None))
        if "accelerator_type" in kwargs:
            self.accelerator_type = accelerator_type

        endpoint_name = kwargs.get("endpoint_name", getattr(self, "endpoint_name", None))
        if "endpoint_name" in kwargs:
            self.endpoint_name = endpoint_name

        tags = kwargs.get("tags", getattr(self, "_tags", None))
        if "tags" in kwargs:
            self._tags = tags

        kms_key = kwargs.get("kms_key", getattr(self, "kms_key", None))
        if "kms_key" in kwargs:
            self.kms_key = kms_key

        async_inference_config = kwargs.get(
            "async_inference_config", getattr(self, "async_inference_config", None)
        )
        if "async_inference_config" in kwargs:
            self.async_inference_config = async_inference_config

        serverless_inference_config = kwargs.get(
            "serverless_inference_config", getattr(self, "serverless_inference_config", None)
        )
        if "serverless_inference_config" in kwargs:
            self.serverless_inference_config = serverless_inference_config

        model_data_download_timeout = kwargs.get(
            "model_data_download_timeout", getattr(self, "model_data_download_timeout", None)
        )
        if "model_data_download_timeout" in kwargs:
            self.model_data_download_timeout = model_data_download_timeout

        resources = kwargs.get("resources", getattr(self, "resource_requirements", None))
        if "resources" in kwargs:
            self.resource_requirements = resources

        inference_component_name = kwargs.get(
            "inference_component_name", getattr(self, "inference_component_name", None)
        )
        if "inference_component_name" in kwargs:
            self.inference_component_name = inference_component_name

        container_startup_health_check_timeout = kwargs.get(
            "container_startup_health_check_timeout",
            getattr(self, "container_startup_health_check_timeout", None),
        )
        inference_ami_version = kwargs.get(
            "inference_ami_version", getattr(self, "inference_ami_version", None)
        )
        # Resolve (and validate) before any resources are created.
        capacity_reservation_config = _resolve_capacity_reservation_config(
            kwargs.get("capacity_reservation_config", None)
        )

        serializer = kwargs.get("serializer", None)
        deserializer = kwargs.get("deserializer", None)

        # Override _serializer and _deserializer if provided
        if serializer:
            self._serializer = serializer
        if deserializer:
            self._deserializer = deserializer

        data_capture_config = kwargs.get("data_capture_config", None)
        tracing_config = kwargs.get("tracing_config", None)
        volume_size = kwargs.get("volume_size", getattr(self, "volume_size", None))
        inference_recommendation_id = kwargs.get("inference_recommendation_id", None)
        explainer_config = kwargs.get("explainer_config", None)
        endpoint_logging = kwargs.get("endpoint_logging", False)
        endpoint_type = kwargs.get("endpoint_type", EndpointType.MODEL_BASED)
        managed_instance_scaling = kwargs.get("managed_instance_scaling", None)
        routing_config = kwargs.get("routing_config", None)
        update_endpoint = kwargs.get("update_endpoint", False)
        wait = kwargs.get("wait", True)

        if tags:
            self.add_tags(tags)
            tags = format_tags(self._tags)
        else:
            tags = format_tags(self._tags)

        routing_config = _resolve_routing_config(routing_config)

        if (
            inference_recommendation_id is not None
            or self.inference_recommender_job_results is not None
        ):
            instance_type, initial_instance_count = self._update_params(
                instance_type=instance_type,
                initial_instance_count=initial_instance_count,
                accelerator_type=accelerator_type,
                async_inference_config=async_inference_config,
                serverless_inference_config=serverless_inference_config,
                explainer_config=explainer_config,
                inference_recommendation_id=inference_recommendation_id,
                inference_recommender_job_results=self.inference_recommender_job_results,
            )

        is_async = async_inference_config is not None
        if is_async and not isinstance(async_inference_config, AsyncInferenceConfig):
            raise ValueError("async_inference_config needs to be a AsyncInferenceConfig object")

        is_explainer_enabled = explainer_config is not None
        if is_explainer_enabled and not isinstance(explainer_config, ExplainerConfig):
            raise ValueError("explainer_config needs to be a ExplainerConfig object")

        is_serverless = serverless_inference_config is not None
        if not is_serverless and not (instance_type and initial_instance_count):
            raise ValueError(
                "Must specify instance type and instance count unless using serverless inference"
            )

        if is_serverless and not isinstance(serverless_inference_config, ServerlessInferenceConfig):
            raise ValueError(
                "serverless_inference_config needs to be a ServerlessInferenceConfig object"
            )

        if is_serverless and capacity_reservation_config:
            raise ValueError(
                "capacity_reservation_config is not supported for serverless inference. "
                "Deploy to an instance-based endpoint to use reserved capacity."
            )

        if self._is_sharded_model:
            if endpoint_type != EndpointType.INFERENCE_COMPONENT_BASED:
                logger.warning(
                    "Forcing INFERENCE_COMPONENT_BASED endpoint for sharded model. ADVISORY - "
                    "Use INFERENCE_COMPONENT_BASED endpoints over MODEL_BASED endpoints."
                )
                endpoint_type = EndpointType.INFERENCE_COMPONENT_BASED

            if self._enable_network_isolation:
                raise ValueError(
                    "EnableNetworkIsolation cannot be set to True since SageMaker Fast Model "
                    "Loading of model requires network access."
                )

            if resources and resources.num_cpus and resources.num_cpus > 0:
                logger.warning(
                    "NumberOfCpuCoresRequired should be 0 for the best experience with SageMaker "
                    "Fast Model Loading. Configure by setting `num_cpus` to 0 in `resources`."
                )

        if self.role_arn is None:
            raise ValueError("Role can not be null for deploying a model")

        routing_config = _resolve_routing_config(routing_config)

        if (
            inference_recommendation_id is not None
            or self.inference_recommender_job_results is not None
        ):
            instance_type, initial_instance_count = self._update_params(
                instance_type=instance_type,
                initial_instance_count=initial_instance_count,
                accelerator_type=accelerator_type,
                async_inference_config=async_inference_config,
                serverless_inference_config=serverless_inference_config,
                explainer_config=explainer_config,
                inference_recommendation_id=inference_recommendation_id,
                inference_recommender_job_results=self.inference_recommender_job_results,
            )

        is_async = async_inference_config is not None
        if is_async and not isinstance(async_inference_config, AsyncInferenceConfig):
            raise ValueError("async_inference_config needs to be a AsyncInferenceConfig object")

        is_explainer_enabled = explainer_config is not None
        if is_explainer_enabled and not isinstance(explainer_config, ExplainerConfig):
            raise ValueError("explainer_config needs to be a ExplainerConfig object")

        is_serverless = serverless_inference_config is not None
        if not is_serverless and not (instance_type and initial_instance_count):
            raise ValueError(
                "Must specify instance type and instance count unless using serverless inference"
            )

        if is_serverless and not isinstance(serverless_inference_config, ServerlessInferenceConfig):
            raise ValueError(
                "serverless_inference_config needs to be a ServerlessInferenceConfig object"
            )

        if self._is_sharded_model:
            if endpoint_type != EndpointType.INFERENCE_COMPONENT_BASED:
                logger.warning(
                    "Forcing INFERENCE_COMPONENT_BASED endpoint for sharded model. ADVISORY - "
                    "Use INFERENCE_COMPONENT_BASED endpoints over MODEL_BASED endpoints."
                )
                endpoint_type = EndpointType.INFERENCE_COMPONENT_BASED

            if self._enable_network_isolation:
                raise ValueError(
                    "EnableNetworkIsolation cannot be set to True since SageMaker Fast Model "
                    "Loading of model requires network access."
                )

            if resources and resources.num_cpus and resources.num_cpus > 0:
                logger.warning(
                    "NumberOfCpuCoresRequired should be 0 for the best experience with SageMaker "
                    "Fast Model Loading. Configure by setting `num_cpus` to 0 in `resources`."
                )

        if serverless_inference_config is None:
            inference_ami_version = self._resolve_inference_ami_version(
                instance_type=instance_type,
                inference_ami_version=inference_ami_version,
            )

        if endpoint_type == EndpointType.INFERENCE_COMPONENT_BASED:
            if update_endpoint:
                raise ValueError(
                    "Currently update_endpoint is supported for single model endpoints"
                )
            if endpoint_name:
                self.endpoint_name = endpoint_name
            else:

                if self.model_name:
                    self.endpoint_name = name_from_base(self.model_name)
            # [TODO]: Refactor to a module
            managed_instance_scaling_config = {}
            if managed_instance_scaling:
                managed_instance_scaling_config["Status"] = "ENABLED"
                if "MaxInstanceCount" in managed_instance_scaling:
                    managed_instance_scaling_config["MaxInstanceCount"] = managed_instance_scaling[
                        "MaxInstanceCount"
                    ]
                if "MinInstanceCount" in managed_instance_scaling:
                    managed_instance_scaling_config["MinInstanceCount"] = managed_instance_scaling[
                        "MinInstanceCount"
                    ]
                else:
                    managed_instance_scaling_config["MinInstanceCount"] = initial_instance_count

            endpoint_exists = self.sagemaker_session.endpoint_in_service_or_not(self.endpoint_name)
            if endpoint_exists:
                if capacity_reservation_config:
                    logger.warning(
                        "capacity_reservation_config is ignored because endpoint %s already "
                        "exists; the inference component is added to the endpoint's existing "
                        "capacity.",
                        self.endpoint_name,
                    )
                if tracing_config is not None:
                    logger.warning(
                        "tracing_config applies only to a new endpoint's configuration; "
                        "endpoint '%s' already exists, so its tracing stays as it is.",
                        self.endpoint_name,
                    )
            else:
                from sagemaker.core.utils.utils import serialize

                production_variant = session_helper.production_variant(
                    instance_type=instance_type,
                    initial_instance_count=initial_instance_count,
                    volume_size=volume_size,
                    model_data_download_timeout=model_data_download_timeout,
                    container_startup_health_check_timeout=container_startup_health_check_timeout,
                    managed_instance_scaling=managed_instance_scaling_config,
                    routing_config=routing_config,
                    inference_ami_version=inference_ami_version,
                    capacity_reservation_config=capacity_reservation_config,
                )

                self.sagemaker_session.endpoint_from_production_variants(
                    name=self.endpoint_name,
                    production_variants=[production_variant],
                    tags=tags,
                    kms_key=kms_key,
                    vpc_config=self.vpc_config,
                    enable_network_isolation=self._enable_network_isolation,
                    role=self.role_arn,
                    tracing_config_dict=(
                        serialize(tracing_config) if tracing_config is not None else None
                    ),
                    live_logging=False,  # TODO: enable when IC supports this
                    wait=False,
                )
                # An IC-based endpoint hosts no model itself, so it never gets an
                # endpoint log group to stream: wait on its status only.
                self._wait_for_endpoint(
                    endpoint=self.endpoint_name,
                    show_progress=True,
                    wait=wait,
                    stream_endpoint_logs=False,
                )

            core_endpoint = Endpoint.get(
                endpoint_name=self.endpoint_name,
                session=self.sagemaker_session.boto_session,
                region=self.region,
            )

            # [TODO]: Refactor to a module
            startup_parameters = {}
            if model_data_download_timeout:
                startup_parameters["ModelDataDownloadTimeoutInSeconds"] = (
                    model_data_download_timeout
                )
            if container_startup_health_check_timeout:
                startup_parameters["ContainerStartupHealthCheckTimeoutInSeconds"] = (
                    container_startup_health_check_timeout
                )

            inference_component_spec = {
                "ModelName": self.built_model.model_name,
                "StartupParameters": startup_parameters,
                "ComputeResourceRequirements": resources.get_compute_resource_requirements(),
            }
            runtime_config = {"CopyCount": resources.copy_count}
            self.inference_component_name = (
                inference_component_name
                or self.inference_component_name
                or unique_name_from_base(self.model_name)
            )

            # [TODO]: Add endpoint_logging support
            self.sagemaker_session.create_inference_component(
                inference_component_name=self.inference_component_name,
                endpoint_name=self.endpoint_name,
                variant_name="AllTraffic",  # default variant name
                specification=inference_component_spec,
                runtime_config=runtime_config,
                tags=tags,
                wait=False,
            )
            self._wait_for_endpoint(
                endpoint=self.endpoint_name,
                show_progress=True,
                wait=wait,
                stream_endpoint_logs=False,
            )

            return core_endpoint

        else:

            serverless_inference_config_dict = (
                serverless_inference_config._to_request_dict() if is_serverless else None
            )
            pool_kwargs = {}
            if (
                self._fallback_instance_types
                and not update_endpoint
                and not is_serverless
                and isinstance(self.model, str)
                and self._is_jumpstart_model_id()
            ):
                # The variant serves self.model_name; each fallback that needs another container
                # gets a copy of it.
                overrides = self._create_instance_pool_models(
                    self.model_name, *self._resolve_jumpstart_fallbacks(instance_type), tags=tags
                )
                pool_kwargs = dict(
                    instance_pools=_instance_pools(instance_type, overrides, as_dicts=True),
                    variant_instance_provision_timeout=self._variant_provision_timeout,
                )
            production_variant = session_helper.production_variant(
                self.model_name,
                instance_type,
                initial_instance_count,
                accelerator_type=accelerator_type,
                serverless_inference_config=serverless_inference_config_dict,
                volume_size=volume_size,
                model_data_download_timeout=model_data_download_timeout,
                container_startup_health_check_timeout=container_startup_health_check_timeout,
                routing_config=routing_config,
                inference_ami_version=inference_ami_version,
                capacity_reservation_config=capacity_reservation_config,
                **pool_kwargs,
            )
            if endpoint_name:
                self.endpoint_name = endpoint_name
            else:
                base_endpoint_name = base_from_name(self.model_name)
                self.endpoint_name = name_from_base(base_endpoint_name)

            data_capture_config_dict = None
            if data_capture_config is not None:
                data_capture_config_dict = data_capture_config._to_request_dict()

            from sagemaker.core.utils.utils import serialize

            tracing_config_dict = serialize(tracing_config) if tracing_config is not None else None

            async_inference_config_dict = None
            if is_async:
                if (
                    async_inference_config.output_path is None
                    or async_inference_config.failure_path is None
                ):
                    async_inference_config = self._build_default_async_inference_config(
                        async_inference_config
                    )
                async_inference_config.kms_key_id = resolve_value_from_config(
                    async_inference_config.kms_key_id,
                    ENDPOINT_CONFIG_ASYNC_KMS_KEY_ID_PATH,
                    sagemaker_session=self.sagemaker_session,
                )
                async_inference_config_dict = async_inference_config._to_request_dict()

            explainer_config_dict = None
            if is_explainer_enabled:
                explainer_config_dict = explainer_config._to_request_dict()

            if update_endpoint:
                # Reuse the variant built above so every variant setting (including
                # capacity_reservation_config) carries over to the new endpoint config.
                if tracing_config is not None:
                    logger.warning(
                        "tracing_config applies only to a new endpoint's configuration; "
                        "update_endpoint keeps endpoint '%s' tracing as it is.",
                        self.endpoint_name,
                    )
                endpoint_config_name = self.sagemaker_session.create_endpoint_config(
                    name=name_from_base(base_from_name(self.model_name)),
                    production_variants=[production_variant],
                    tags=tags,
                    kms_key=kms_key,
                    data_capture_config_dict=data_capture_config_dict,
                    explainer_config_dict=explainer_config_dict,
                    async_inference_config_dict=async_inference_config_dict,
                )
                self.sagemaker_session.update_endpoint(
                    self.endpoint_name, endpoint_config_name, wait=wait
                )
            else:
                self.sagemaker_session.endpoint_from_production_variants(
                    name=self.endpoint_name,
                    production_variants=[production_variant],
                    tags=tags,
                    kms_key=kms_key,
                    wait=False,
                    data_capture_config_dict=data_capture_config_dict,
                    explainer_config_dict=explainer_config_dict,
                    async_inference_config_dict=async_inference_config_dict,
                    tracing_config_dict=tracing_config_dict,
                    live_logging=endpoint_logging,
                )
                self._wait_for_endpoint(endpoint=self.endpoint_name, show_progress=True, wait=wait)

            # Create and return Endpoint
            core_endpoint = Endpoint.get(
                endpoint_name=self.endpoint_name,
                session=self.sagemaker_session.boto_session,
                region=self.region,
            )

            return core_endpoint

    def _deploy(self, **kwargs):
        self.accept_eula = kwargs.get("accept_eula", getattr(self, "accept_eula", False))
        self.built_model = kwargs.get("built_model", getattr(self, "built_model", None))

        if not hasattr(self, "built_model") or self.built_model is None:
            raise ValueError("Must call build() before deploy()")

        if hasattr(self, "model_server") and self.model_server:
            wrapper_method = self._get_deploy_wrapper()
            if wrapper_method:
                endpoint = wrapper_method(**kwargs)
                return endpoint

        if self.mode == Mode.LOCAL_CONTAINER:
            endpoint = self._deploy_local_endpoint(**kwargs)
        elif self.mode == Mode.SAGEMAKER_ENDPOINT:
            endpoint = self._deploy_core_endpoint(**kwargs)
        elif self.mode == Mode.IN_PROCESS:
            endpoint = LocalEndpoint.create(
                endpoint_name=kwargs.get("endpoint_name"),
                model_server=self.model_server,
                in_process_mode=True,
                local_model=self.built_model,
                container_timeout_seconds=kwargs.get("container_timeout_in_seconds", 300),
                secret_key=self.secret_key,
                in_process_mode_obj=self.modes[str(Mode.IN_PROCESS)],
                serializer=self._serializer,
                deserializer=self._deserializer,
                container_config=self.container_config,
            )
        else:
            raise ValueError(f"Deployment mode {self.mode} not supported")

        return endpoint

    def _get_deploy_wrapper(self):
        """Get the appropriate deploy wrapper method for the current model server."""
        if isinstance(self.model, str) and self._is_jumpstart_model_id():
            return self._js_builder_deploy_wrapper

        wrapper_map = {
            ModelServer.DJL_SERVING: self._djl_model_builder_deploy_wrapper,
            ModelServer.TGI: self._tgi_model_builder_deploy_wrapper,
            ModelServer.TEI: self._tei_model_builder_deploy_wrapper,
            ModelServer.MMS: self._transformers_model_builder_deploy_wrapper,
        }

        if self.model_server in wrapper_map:
            return wrapper_map.get(self.model_server)
        return None

    def _does_ic_exist(self, ic_name: str) -> bool:
        """Check if inference component exists."""
        try:
            self.sagemaker_session.describe_inference_component(inference_component_name=ic_name)
            return True
        except ClientError as e:
            return "Could not find inference component" not in e.response["Error"]["Message"]

    def _update_inference_component(
        self, ic_name: str, resource_requirements: ResourceRequirements, **kwargs
    ):
        """Update existing inference component."""
        startup_parameters = {}
        if kwargs.get("model_data_download_timeout"):
            startup_parameters["ModelDataDownloadTimeoutInSeconds"] = kwargs[
                "model_data_download_timeout"
            ]
        if kwargs.get("container_timeout_in_seconds"):
            startup_parameters["ContainerStartupHealthCheckTimeoutInSeconds"] = kwargs[
                "container_timeout_in_seconds"
            ]

        compute_rr = resource_requirements.get_compute_resource_requirements()
        inference_component_spec = {
            "ModelName": self.model_name,
            "StartupParameters": startup_parameters,
            "ComputeResourceRequirements": compute_rr,
        }
        runtime_config = {"CopyCount": resource_requirements.copy_count}

        return self.sagemaker_session.update_inference_component(
            inference_component_name=ic_name,
            specification=inference_component_spec,
            runtime_config=runtime_config,
        )

    def _deploy_for_ic(
        self,
        ic_data: Dict[str, Any],
        endpoint_name: str,
        ic_exists: Optional[bool] = None,
        **kwargs,
    ) -> Endpoint:
        """Deploy/update inference component and return V3 Endpoint.

        ``ic_exists`` lets a caller that already described the component skip a second
        DescribeInferenceComponent call; None means look it up here.
        """
        ic_name = ic_data.get("Name")
        resource_requirements = ic_data.get("ResourceRequirements")
        built_model = ic_data.get("Model")

        if ic_exists is None:
            ic_exists = self._does_ic_exist(ic_name)
        if ic_exists:
            if kwargs.get("capacity_reservation_config") is not None:
                # The reservation is bound to the endpoint's production variant, not to the
                # inference component, so an in-place IC update cannot apply or change it.
                logger.warning(
                    "capacity_reservation_config is ignored when updating existing inference "
                    "component %s; capacity is reserved on the endpoint %s, which is not "
                    "recreated.",
                    ic_name,
                    endpoint_name,
                )
            # Update existing IC
            self._update_inference_component(ic_name, resource_requirements, **kwargs)
            # Return existing endpoint
            return Endpoint.get(
                endpoint_name=endpoint_name,
                session=self.sagemaker_session.boto_session,
                region=self.region,
            )
        else:
            # Create new IC via _deploy()
            return self._deploy(
                built_model=built_model,
                endpoint_name=endpoint_name,
                endpoint_type=EndpointType.INFERENCE_COMPONENT_BASED,
                resources=resource_requirements,
                inference_component_name=ic_name,
                instance_type=kwargs.pop("instance_type", self.instance_type),
                initial_instance_count=kwargs.pop("initial_instance_count", 1),
                **kwargs,
            )

    def _reset_build_state(self):
        """Reset all dynamically added build-related state."""
        # Core build state
        self.built_model = None
        self.secret_key = ""
        self._built_model_was_reused = False
        for attr in ["_cached_compute_requirements", "_adapter_s3_uri"]:
            if hasattr(self, attr):
                delattr(self, attr)

        # JumpStart preparation flags
        for attr in ["prepared_for_djl", "prepared_for_tgi", "prepared_for_mms"]:
            if hasattr(self, attr):
                delattr(self, attr)

        # JumpStart cached data
        for attr in [
            "js_model_config",
            "existing_properties",
            "_cached_js_model_specs",
            "_cached_is_jumpstart",
        ]:
            if hasattr(self, attr):
                delattr(self, attr)

        # HuggingFace cached data
        if hasattr(self, "hf_model_config"):
            delattr(self, "hf_model_config")

        # Mode and serving state
        if hasattr(self, "modes"):
            delattr(self, "modes")
        if hasattr(self, "serve_settings"):
            delattr(self, "serve_settings")

        # Serialization state
        for attr in ["_serializer", "_deserializer"]:
            if hasattr(self, attr):
                delattr(self, attr)

        # Upload/packaging state
        self.s3_model_data_url = None
        self.s3_upload_path = None
        for attr in ["uploaded_code", "repacked_model_data"]:
            if hasattr(self, attr):
                delattr(self, attr)

        # Image and passthrough flags
        for attr in ["_is_custom_image_uri", "_passthrough"]:
            if hasattr(self, attr):
                delattr(self, attr)

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="model_builder.build",
        telemetry_params=[
            ("mode", TelemetryParamType.ATTR_VALUE),
            ("_is_nova_model_for_telemetry", TelemetryParamType.ATTR_CALL),
            ("_jumpstart_model_id", TelemetryParamType.ATTR_CALL),
            ("network", TelemetryParamType.ATTR_EXISTS),
            ("source_code", TelemetryParamType.ATTR_EXISTS),
            ("inference_spec", TelemetryParamType.ATTR_EXISTS),
            ("reuse_resources", TelemetryParamType.KWARG_EXISTS),
        ],
    )
    @runnable_by_pipeline
    def build(
        self,
        model_name: Optional[str] = None,
        mode: Optional[Mode] = None,
        role_arn: Optional[str] = None,
        sagemaker_session: Optional[Session] = None,
        region: Optional[str] = None,
        reuse_resources: bool = False,
        tags: Optional[Tags] = None,
    ) -> Union[Model, "ModelBuilder", None]:
        """Build a deployable ``Model`` instance with ``ModelBuilder``.

        Creates a SageMaker ``Model`` resource with the appropriate container image,
        model artifacts, and configuration. This method prepares the model for deployment
        but does not deploy it to an endpoint. Use the deploy() method to create an endpoint.

        Note: This returns a ``sagemaker.core.resources.Model`` object, not the deprecated
        PySDK Model class.

        Args:
            model_name (str, optional): The name for the SageMaker model. If not specified,
                a unique name will be generated. (Default: None).
            mode (Mode, optional): The mode of operation. Options are SAGEMAKER_ENDPOINT,
                LOCAL_CONTAINER, or IN_PROCESS. (Default: None, uses mode from initialization).
            role_arn (str, optional): The IAM role ARN for SageMaker to assume when creating
                the model and endpoint. (Default: None).
            sagemaker_session (Session, optional): Session object which manages interactions
                with Amazon SageMaker APIs and any other AWS services needed. If not specified,
                uses the session from initialization or creates one using the default AWS
                configuration chain. (Default: None).
            region (str, optional): The AWS region for deployment. If specified and different
                from the current region, a new session will be created. (Default: None).
            reuse_resources (bool, optional): If True, checks for an existing Model built
                from the same model source before creating one. On a match, build() creates
                no new Model and sets ``built_model`` to the existing Model; on a miss, it
                creates a new Model. Endpoint reuse is handled independently by passing
                ``reuse_resources=True`` to deploy(). (Default: False).
            tags (Optional[Tags]): Tags to attach to the SageMaker Model resource that
                build() creates, as boto-style ``{"Key": ..., "Value": ...}`` dicts or
                ``sagemaker.core.shapes.Tag`` objects. Tags passed here are merged with
                any added through ``add_tags()`` and are preserved when the build is
                captured by a pipeline ``ModelStep``. Pass tags here rather than to
                ``deploy()`` when the model is built without an endpoint — for a pipeline
                step, batch transform, evaluation, or an inference pipeline.
                (Default: None).

        Returns:
            Union[Model, ModelBuilder, None]: A ``sagemaker.core.resources.Model`` resource
                that represents the created SageMaker model, or a ``ModelBuilder`` instance
                for multi-model scenarios.

        Example:
            >>> model_builder = ModelBuilder(model=my_model, role_arn=role)
            >>> model = model_builder.build()  # Creates Model resource
            >>> endpoint = model_builder.deploy()  # Creates Endpoint resource
            >>> result = endpoint.invoke(data=input_data)
        """
        self._built_model_was_reused = False

        # Tag the Model resource that build() creates. Without this the only way to
        # set _tags was deploy(), so every model built without an endpoint -- a
        # pipeline ModelStep, batch transform, evaluation, an inference pipeline --
        # was created untagged with no public way to fix it (#6501).
        # format_tags() expands the {key: value} mapping form; serialize() turns
        # sagemaker.core.shapes.Tag objects into the boto-style {"Key", "Value"}
        # dicts the CreateModel request needs, so both representations are accepted.
        if tags is not None:
            from sagemaker.core.utils.utils import serialize

            self.add_tags(serialize(format_tags(tags)))

        if hasattr(self, "built_model") and self.built_model is not None:
            logger.warning(
                "ModelBuilder.build() has already been called. "
                "Reusing ModelBuilder objects is not recommended and may cause issues. "
                "Please create a new ModelBuilder instance for additional builds."
            )

            # Reset build variables if user chooses to do this. Cannot guarantee it will work
            self._reset_build_state()

        # Validate and set region
        if region and region != self.region:
            logger.warning("Changing region from '%s' to '%s' during build()", self.region, region)
            self.region = region
            # Recreate session with new region
            self.sagemaker_session = self._create_session_with_region()

        # Validate and set role_arn
        if role_arn and role_arn != self.role_arn:
            logger.debug("Updating role_arn during build()")
            self.role_arn = role_arn

        self.model_name = model_name or getattr(self, "model_name", None)
        self.mode = mode or getattr(self, "mode", None)
        self.instance_type = getattr(self, "instance_type", None)
        self.s3_model_data_url = getattr(self, "s3_model_data_url", None)
        self.sagemaker_session = (
            sagemaker_session
            or getattr(self, "sagemaker_session", None)
            or self._create_session_with_region()
        )
        self.framework = getattr(self, "framework", None)
        self.framework_version = getattr(self, "framework_version", None)
        self.git_config = getattr(self, "git_config", None)
        self.model_kms_key = getattr(self, "model_kms_key", None)
        self.model_server_workers = getattr(self, "model_server_workers", None)
        self.serverless_inference_config = getattr(self, "serverless_inference_config", None)
        self.accelerator_type = getattr(self, "accelerator_type", None)
        self.model_reference_arn = getattr(self, "model_reference_arn", None)
        self.accept_eula = getattr(self, "accept_eula", None)
        self.container_log_level = getattr(self, "container_log_level", None)

        # Inference-component builds (modelbuilder_list or a custom orchestrator
        # inference spec) populate self._deployables and manage their own reuse by
        # IC name at deploy time. The endpoint-return reuse short-circuit only
        # applies to single-model builds, so those IC builds still run normally.
        is_inference_component_build = bool(self.modelbuilder_list) or isinstance(
            self.inference_spec, (CustomOrchestrator, AsyncCustomOrchestrator)
        )

        # Resource reuse: if an existing Model built from the same source is
        # found (by model-source tag), skip creating a new one. Endpoint reuse is
        # resolved separately at deploy() time; build() only handles the Model.
        if reuse_resources and not is_inference_component_build:
            self.serve_settings = self._get_serve_setting()
            reused_model = self._find_reusable_model()
            if reused_model is not None:
                logger.info(
                    "Reusing existing Model %r (matched model-source tag). "
                    "No new Model will be created. Pass reuse_resources=False "
                    "to force a new Model.",
                    reused_model.model_name,
                )
                self.built_model = reused_model
                self._built_model_was_reused = True
                return self.built_model

        deployables = {}

        if not self.modelbuilder_list and not isinstance(
            self.inference_spec, (CustomOrchestrator, AsyncCustomOrchestrator)
        ):
            self.serve_settings = self._get_serve_setting()
            model = self._build_single_modelbuilder(
                mode=self.mode,
                role_arn=self.role_arn,
                sagemaker_session=self.sagemaker_session,
            )
            model_arn_info = (
                f" (ARN: {self.built_model.model_arn})"
                if self.mode == Mode.SAGEMAKER_ENDPOINT and hasattr(self.built_model, "model_arn")
                else ""
            )
            logger.info(
                "✅ Model has been created: '%s' using server %s in %s mode%s",
                self.model_name,
                self.model_server,
                self.mode,
                model_arn_info,
            )
            return model

        built_ic_models = []
        if self.modelbuilder_list:
            logger.debug("Detected ModelBuilders in modelbuilder_list.")

            for mb in self.modelbuilder_list:
                if mb.mode == Mode.IN_PROCESS or mb.mode == Mode.LOCAL_CONTAINER:
                    raise ValueError(
                        "Bulk ModelBuilder building is only supported for SageMaker Endpoint Mode."
                    )

                if (not mb.resource_requirements and not mb.inference_component_name) and (
                    not mb.inference_spec
                    or not isinstance(
                        mb.inference_spec, (CustomOrchestrator, AsyncCustomOrchestrator)
                    )
                ):
                    raise ValueError(
                        "Bulk ModelBuilder building is only supported for Inference Components "
                        + "and custom orchestrators."
                    )

            for mb in self.modelbuilder_list:

                mb.serve_settings = mb._get_serve_setting()

                logger.debug("Building ModelBuilder %s.", mb.model_name)

                mb = mb._get_inference_component_resource_requirements(mb=mb)

                built_model = mb._build_single_modelbuilder(
                    role_arn=self.role_arn, sagemaker_session=self.sagemaker_session
                )
                built_ic_models.append(
                    {
                        "Name": mb.inference_component_name,
                        "ResourceRequirements": mb.resource_requirements,
                        "Model": built_model,
                    }
                )
                model_arn_info = (
                    f" (ARN: {mb.built_model.model_arn})"
                    if mb.mode == Mode.SAGEMAKER_ENDPOINT and hasattr(mb.built_model, "model_arn")
                    else ""
                )
                logger.info(
                    "✅ Model build successful: '%s' using server %s in %s mode%s",
                    mb.model_name,
                    mb.model_server,
                    mb.mode,
                    model_arn_info,
                )
            deployables["InferenceComponents"] = built_ic_models

        if isinstance(self.inference_spec, (CustomOrchestrator, AsyncCustomOrchestrator)):
            logger.debug("Building custom orchestrator.")
            if self.mode == Mode.IN_PROCESS or self.mode == Mode.LOCAL_CONTAINER:
                raise ValueError(
                    "Custom orchestrator deployment is only supported for"
                    "SageMaker Endpoint Mode."
                )
            self.serve_settings = self._get_serve_setting()
            cpu_or_gpu_instance = self._get_processing_unit()
            self.image_uri = self._get_smd_image_uri(processing_unit=cpu_or_gpu_instance)
            self.model_server = ModelServer.SMD
            built_orchestrator = self._build_single_modelbuilder(
                mode=Mode.SAGEMAKER_ENDPOINT,
                role_arn=role_arn,
                sagemaker_session=sagemaker_session,
            )
            if not self.resource_requirements:
                logger.info(
                    "Custom orchestrator resource_requirements not found. "
                    "Building as a SageMaker Endpoint instead of Inference Component."
                )
                deployables["CustomOrchestrator"] = {
                    "Mode": "Endpoint",
                    "Model": built_orchestrator,
                }
            else:

                if built_ic_models:
                    if (
                        self.dependencies["auto"]
                        or "requirements" in self.dependencies
                        or "custom" in self.dependencies
                    ):
                        logger.warning(
                            "Custom orchestrator network isolation must be False when dependencies "
                            "are specified or using autocapture. To enable network isolation, "
                            "package all dependencies in the container or model artifacts "
                            "ahead of time."
                        )
                        built_orchestrator._enable_network_isolation = False
                        for model in built_ic_models:
                            model["Model"]._enable_network_isolation = False
                deployables["CustomOrchestrator"] = {
                    "Name": self.inference_component_name,
                    "Mode": "InferenceComponent",
                    "ResourceRequirements": self.resource_requirements,
                    "Model": built_orchestrator,
                }

            logger.info(
                "✅ Custom orchestrator build successful: '%s' using server %s in %s mode",
                self.model_name,
                self.model_server,
                self.mode,
            )

        self._deployables = deployables
        return self

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.configure_for_torchserve"
    )
    def configure_for_torchserve(
        self,
        shared_libs: Optional[List[str]] = None,
        dependencies: Optional[Dict[str, Any]] = None,
        image_config: Optional[Dict[str, StrPipeVar]] = None,
    ) -> "ModelBuilder":
        """Configure ModelBuilder for TorchServe deployment."""
        if shared_libs is not None:
            self.shared_libs = shared_libs
        if dependencies is not None:
            self.dependencies = dependencies
        if image_config is not None:
            self.image_config = image_config

        self.model_server = ModelServer.TORCHSERVE
        return self

    @classmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.from_jumpstart_config"
    )
    def from_jumpstart_config(
        cls,
        jumpstart_config: JumpStartConfig,
        role_arn: Optional[str] = None,
        compute: Optional[Compute] = None,
        network: Optional[Networking] = None,
        image_uri: Optional[str] = None,
        env_vars: Optional[Dict[str, str]] = None,
        model_kms_key: Optional[str] = None,
        resource_requirements: Optional[ResourceRequirements] = None,
        tolerate_vulnerable_model: Optional[bool] = None,
        tolerate_deprecated_model: Optional[bool] = None,
        sagemaker_session: Optional[Session] = None,
        schema_builder: Optional[SchemaBuilder] = None,
    ) -> "ModelBuilder":
        """Create a ``ModelBuilder`` instance from a JumpStart configuration.

        This class method provides a convenient way to create a ModelBuilder for deploying
        pre-trained models from Amazon SageMaker JumpStart. It automatically retrieves the
        appropriate model artifacts, container images, and default configurations for the
        specified JumpStart model.

        Args:
            jumpstart_config (JumpStartConfig): Configuration object specifying the JumpStart
                model to use. Must include model_id and optionally model_version and
                inference_config_name.
            role_arn (str, optional): The IAM role ARN for SageMaker to assume when creating
                the model and endpoint. If not specified, attempts to use the default SageMaker
                execution role. (Default: None).
            compute (Compute, optional): Compute configuration specifying instance type and
                instance count for deployment. For example, Compute(instance_type='ml.g5.xlarge',
                instance_count=1). (Default: None).
            network (Networking, optional): Network configuration including VPC settings and
                network isolation. For example, Networking(vpc_config={'Subnets': [...],
                'SecurityGroupIds': [...]}, enable_network_isolation=False). (Default: None).
            image_uri (str, optional): Custom container image URI. If not specified, uses
                the default JumpStart container image for the model. (Default: None).
            env_vars (Dict[str, str], optional): Environment variables to set in the container.
                These will be merged with default JumpStart environment variables. (Default: None).
            model_kms_key (str, optional): KMS key ARN used to encrypt model artifacts when
                uploading to S3. (Default: None).
            resource_requirements (ResourceRequirements, optional): The compute resource
                requirements for deploying the model to an inference component based endpoint.
                (Default: None).
            tolerate_vulnerable_model (bool, optional): If True, allows deployment of models
                with known security vulnerabilities. Use with caution. (Default: None).
            tolerate_deprecated_model (bool, optional): If True, allows deployment of deprecated
                JumpStart models. (Default: None).
            sagemaker_session (Session, optional): Session object which manages interactions
                with Amazon SageMaker APIs and any other AWS services needed. If not specified,
                creates one using the default AWS configuration chain. (Default: None).
            schema_builder (SchemaBuilder, optional): Schema builder for defining input/output
                schemas. If not specified, uses default schemas for the JumpStart model.
                (Default: None).

        Returns:
            ModelBuilder: A configured ``ModelBuilder`` instance ready to build and deploy
                the specified JumpStart model.

        Example:
            >>> from sagemaker.core.jumpstart.configs import JumpStartConfig
            >>> from sagemaker.serve.model_builder import ModelBuilder
            >>>
            >>> js_config = JumpStartConfig(
            ...     model_id="huggingface-llm-mistral-7b",
            ...     model_version="*"
            ... )
            >>>
            >>> from sagemaker.core.training.configs import Compute
            >>>
            >>> model_builder = ModelBuilder.from_jumpstart_config(
            ...     jumpstart_config=js_config,
            ...     compute=Compute(instance_type="ml.g5.2xlarge", instance_count=1)
            ... )
            >>>
            >>> model = model_builder.build()  # Creates Model resource
            >>> endpoint = model_builder.deploy()  # Creates Endpoint resource
            >>> result = endpoint.invoke(data=input_data)  # Make predictions
        """
        deploy_kwargs = {}
        if compute and compute.instance_type:  # Only retrieve if instance_type is provided
            try:
                deploy_kwargs = _retrieve_model_deploy_kwargs(
                    model_id=jumpstart_config.model_id,
                    model_version=jumpstart_config.model_version or "*",
                    instance_type=compute.instance_type,
                    region=sagemaker_session.boto_region_name if sagemaker_session else None,
                    tolerate_vulnerable_model=tolerate_vulnerable_model or False,
                    tolerate_deprecated_model=tolerate_deprecated_model or False,
                    sagemaker_session=sagemaker_session or Session(),
                    config_name=jumpstart_config.inference_config_name,
                )
            except Exception:
                pass

        # Initialize JumpStart-Related Variables

        mb_instance = cls(
            model=jumpstart_config.model_id,
            role_arn=role_arn,
            compute=compute,
            network=network,
            image_uri=image_uri,
            env_vars=env_vars or {},
            sagemaker_session=sagemaker_session,
            schema_builder=schema_builder,
        )

        mb_instance.model_version = jumpstart_config.model_version or "*"
        mb_instance.resource_requirements = resource_requirements
        mb_instance.model_kms_key = model_kms_key
        mb_instance.hub_name = jumpstart_config.hub_name
        mb_instance.hub_content_name = getattr(jumpstart_config, "hub_content_name", None)
        if mb_instance.hub_name and not getattr(mb_instance, "hub_arn", None):
            from sagemaker.core.jumpstart.hub.utils import (
                generate_hub_arn_for_init_kwargs,
            )

            mb_instance.hub_arn = generate_hub_arn_for_init_kwargs(
                hub_name=mb_instance.hub_name,
                region=mb_instance.region,
                session=mb_instance.sagemaker_session,
            )
        mb_instance.config_name = jumpstart_config.inference_config_name
        mb_instance.accept_eula = jumpstart_config.accept_eula
        mb_instance.tolerate_vulnerable_model = tolerate_vulnerable_model
        mb_instance.tolerate_deprecated_model = tolerate_deprecated_model
        mb_instance.model_data_download_timeout = deploy_kwargs.get("model_data_download_timeout")
        mb_instance.container_startup_health_check_timeout = deploy_kwargs.get(
            "container_startup_health_check_timeout"
        )
        mb_instance.inference_ami_version = deploy_kwargs.get("inference_ami_version")
        mb_instance.volume_size = deploy_kwargs.get("volume_size")

        # Apply network isolation from JumpStart model spec if not set by user via network param
        if not mb_instance._enable_network_isolation and deploy_kwargs.get(
            "enable_network_isolation"
        ):
            mb_instance._enable_network_isolation = deploy_kwargs["enable_network_isolation"]

        return mb_instance

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.transformer")
    def transformer(
        self,
        instance_count,
        instance_type,
        strategy=None,
        assemble_with=None,
        output_path=None,
        output_kms_key=None,
        accept=None,
        env=None,
        max_concurrent_transforms=None,
        max_payload=None,
        tags=None,
        volume_kms_key=None,
    ):
        """Return a ``Transformer`` that uses this Model.

        Args:
            instance_count (int): Number of EC2 instances to use.
            instance_type (str): Type of EC2 instance to use, for example,
                'ml.c4.xlarge'.
            strategy (str): The strategy used to decide how to batch records in
                a single request (default: None). Valid values: 'MultiRecord'
                and 'SingleRecord'.
            assemble_with (str): How the output is assembled (default: None).
                Valid values: 'Line' or 'None'.
            output_path (str): S3 location for saving the transform result. If
                not specified, results are stored to a default bucket.
            output_kms_key (str): Optional. KMS key ID for encrypting the
                transform output (default: None).
            accept (str): The accept header passed by the client to
                the inference endpoint. If it is supported by the endpoint,
                it will be the format of the batch transform output.
            env (dict): Environment variables to be set for use during the
                transform job (default: None).
            max_concurrent_transforms (int): The maximum number of HTTP requests
                to be made to each individual transform container at one time.
            max_payload (int): Maximum size of the payload in a single HTTP
                request to the container in MB.
            tags (Optional[Tags]): Tags for labeling a transform job. If
                none specified, then the tags used for the training job are used
                for the transform job.
            volume_kms_key (str): Optional. KMS key ID for encrypting the volume
                attached to the ML compute instance (default: None).
        """
        self._init_sagemaker_session_if_does_not_exist(self.instance_type)
        tags = format_tags(tags)

        # Ensure model has been built
        if not hasattr(self, "built_model") or self.built_model is None:
            raise ValueError("Must call build() before creating transformer")

        # Network isolation disables custom environment variables
        if self._enable_network_isolation:
            env = None

        return Transformer(
            self.built_model.model_name,
            instance_count,
            instance_type,
            strategy=strategy,
            assemble_with=assemble_with,
            output_path=output_path,
            output_kms_key=output_kms_key,
            accept=accept,
            max_concurrent_transforms=max_concurrent_transforms,
            max_payload=max_payload,
            env=env,
            tags=tags,
            base_transform_job_name=self.model_name,
            volume_kms_key=volume_kms_key,
            sagemaker_session=self.sagemaker_session,
        )

    @property
    def benchmark_metrics(self):
        """Benchmark metrics for the model's JumpStart deployment configs.

        Returns a pandas ``DataFrame`` (one row per config/instance) built from
        the model's published benchmark data. Available for JumpStart models
        (or HuggingFace models with a JumpStart equivalent) before deploy.
        """
        import pandas as pd

        df = pd.DataFrame(self._get_deployment_configs_benchmarks_data())
        df.index = [""] * len(df)
        return df

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.display_benchmark_metrics"
    )
    def display_benchmark_metrics(self, **kwargs) -> None:
        """Display benchmark metrics for JumpStart models."""
        if not isinstance(self.model, str):
            raise ValueError("Benchmarking is only supported for JumpStart or HuggingFace models")
        if self._is_jumpstart_model_id() or self._use_jumpstart_equivalent():
            df = self.benchmark_metrics

            instance_type = kwargs.get("instance_type")
            if instance_type:
                df = df[df["Instance Type"].str.contains(instance_type)]

            print(df.to_markdown(index=False, floatfmt=".2f"))
        else:
            raise ValueError("This model does not have benchmark metrics available")

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.set_deployment_config"
    )
    def set_deployment_config(
        self, config_name: Optional[str] = None, instance_type: Optional[str] = None
    ) -> None:
        """Select the deployment config to apply to the model.

        One API for both model types. For base/JumpStart models, ``config_name`` chooses a named
        deployment config (with ``instance_type``); both are required. For fine-tuned models,
        select by ``instance_type``, ``config_name``, or both — pass the ``DeploymentConfigName``
        and/or an instance from ``DeploymentArgs.SupportedInstanceTypes`` of a config from
        :meth:`list_deployment_configs`. An unnamed config's name is its own primary instance type.
        With ``config_name`` alone, the config is served on its own instance type. If more than one
        published config matches, this raises and asks for both ``config_name`` and
        ``instance_type``. The whole matching config (container image, environment, and compute
        requirements) is applied at build/deploy time. For fine-tuned models, select before
        :meth:`build`: calling this on an already-built model raises.

        Image override: a caller-provided ``image_uri`` on the builder takes precedence over the
        selected config's ``ImageUri`` — the config's environment and compute requirements still
        apply, so the result is a hybrid of the caller's image with the recipe config's other
        fields. Leave ``image_uri`` unset to apply the published config's image verbatim.
        """
        if self._is_model_customization():
            if getattr(self, "built_model", None) is not None:
                # build() has already applied a config's image and environment to the model.
                raise ValueError(
                    "Call set_deployment_config() before build(): this model is already built."
                )
            if not config_name and not instance_type:
                raise ValueError(
                    "Pass instance_type or config_name to select one of this model's deployment "
                    "configs (see list_deployment_configs())."
                )
            # Resolve the recipe's raw configs ONCE and match on config name and/or instance type.
            # Store a deep copy of the matched RAW config so the exact selection (image/env/compute)
            # is applied at build time — independent of later hub-document changes or caller
            # mutation of any returned config. get_deployment_config() normalizes this raw config
            # for output.
            raw_configs = self._resolve_recipe_hosting_configs()
            matches = raw_configs
            if config_name:
                matches = [c for c in matches if self._hosting_config_name(c) == config_name]
                if not matches:
                    names = sorted({self._hosting_config_name(c) for c in raw_configs} - {None})
                    raise ValueError(
                        f"No deployment config named '{config_name}' is published for this "
                        f"model. Available config names: {names}"
                    )
            if instance_type:
                # Match on the config's full offered set (its instance plus any
                # SupportedInstanceTypes), so a config is selectable by any instance it offers, not
                # only its default.
                candidates = matches
                matches = [
                    c for c in candidates if instance_type in self._raw_config_offered_instances(c)
                ]
                if not matches:
                    available = sorted(
                        {inst for c in candidates for inst in self._raw_config_offered_instances(c)}
                    )
                    scope = f" in deployment config '{config_name}'" if config_name else ""
                    raise ValueError(
                        f"No deployment config published for instance type '{instance_type}'"
                        f"{scope}. Available instance types: {available}"
                    )
            if len(matches) > 1:
                remedy = (
                    "They share that config name and instance type, so neither can be selected."
                    if config_name and instance_type
                    else "Pass both config_name and instance_type to select one."
                )
                raise ValueError(
                    f"{len(matches)} deployment configs match: "
                    f"{[self._hosting_config_name(c) for c in matches]}. {remedy} "
                    "The selection is ambiguous."
                )
            selected = copy.deepcopy(matches[0])
            # With config_name alone, the config is served on its own (primary) instance type.
            instance_type = instance_type or self._raw_config_instance_type(selected)
            self._selected_hosting_config = selected
            if instance_type:
                self.instance_type = instance_type
                self._user_provided_instance_type = True
            logger.info(
                "Selected deployment config '%s' for instance type %s.",
                self._hosting_config_name(selected),
                self.instance_type,
            )
            return

        if not isinstance(self.model, str):
            raise ValueError(
                "Deployment config is only supported for JumpStart or HuggingFace models"
            )

        if not (self._is_jumpstart_model_id() or self._use_jumpstart_equivalent()):
            raise ValueError(f"The deployment config {config_name} cannot be set on this model")

        if not config_name:
            raise ValueError("config_name is required to set a deployment config on this model.")

        if not instance_type:
            raise ValueError("instance_type is required to set a deployment config on this model.")

        # Fail fast on an unpublished config name or an instance the config does not support,
        # mirroring the fine-tuned branch — otherwise a bogus selection is recorded silently and
        # simply applies nothing at build time. Only enforced when JumpStart metadata is available
        # (the authoritative source); if it can't be resolved we defer to the downstream lookup.
        self._ensure_metadata_configs()
        if self._metadata_configs:
            if config_name not in self._metadata_configs:
                raise ValueError(
                    f"No deployment config named '{config_name}' is published for this model. "
                    f"Available config names: {sorted(self._metadata_configs)}"
                )
            supported = self._base_config_supported_instances(config_name)
            if supported and instance_type not in supported:
                raise ValueError(
                    f"Deployment config '{config_name}' does not support instance type "
                    f"'{instance_type}'. Supported instance types: {sorted(supported)}"
                )

        self.config_name = config_name
        self.instance_type = instance_type

        self._deployment_config = None

        self._deployment_config = self.get_deployment_config()

        if self._deployment_config:
            deployment_args = self._deployment_config.get("DeploymentArgs", {})
            if deployment_args.get("AdditionalDataSources"):
                self.additional_model_data_sources = deployment_args["AdditionalDataSources"]

        if self.additional_model_data_sources:
            self.speculative_decoding_draft_model_source = "sagemaker"
            self.add_tags({"Key": Tag.SPECULATIVE_DRAFT_MODEL_PROVIDER, "Value": "sagemaker"})
            self.remove_tag_with_key(Tag.OPTIMIZATION_JOB_NAME)
            self.remove_tag_with_key(Tag.FINE_TUNING_MODEL_PATH)
            self.remove_tag_with_key(Tag.FINE_TUNING_JOB_NAME)

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.get_deployment_config"
    )
    def get_deployment_config(self) -> Optional[Dict[str, Any]]:
        """Get the deployment config that will be applied to the model.

        One API for both model types. For fine-tuned models, returns the config chosen via
        :meth:`set_deployment_config` if one was set, otherwise the config that would be selected
        by default at build time (matching a provided instance type, else the default config); it
        raises if the model publishes no hosting configs. NOTE: this differs from the base/
        JumpStart path, which returns ``None`` until a config is explicitly set — the fine-tuned
        path always has a well-defined default (its recipe's Default config), so it reports that.

        This reports the RECORDED selection without re-validating it against the live recipe;
        build (:meth:`_select_recipe_hosting_config`) is the source of truth and raises if an
        explicitly selected config is no longer published. So after a recipe changes, this getter
        may still return a selection that build would reject — call it before build, not as a
        freshness check.
        """
        if self._is_model_customization():
            # The chosen RAW config: an explicit selection, else the config build would pick.
            # _resolve_recipe_hosting_configs raises when no configs are published, so a non-empty
            # list is guaranteed on the fallback path.
            chosen = (
                self._selected_hosting_config
                if self._selected_hosting_config is not None
                else self._select_recipe_hosting_config(self._resolve_recipe_hosting_configs())
            )
            norm = self._normalize_hosting_config(chosen)
            # Report the config materialized for the EFFECTIVE instance (what build will deploy),
            # so this agrees with list_deployment_configs(instance_type=...) and set_deployment_
            # config() for the same selection — including when the pinned instance came from the
            # config's SupportedInstanceTypes (differs from its default). Only rewrite when the
            # pinned instance is one the config offers; otherwise the normalized default stands.
            if self.instance_type and self.instance_type in self._raw_config_offered_instances(
                chosen
            ):
                norm = self._materialize_normalized_for_instance(norm, self.instance_type)
            return norm

        if not isinstance(self.model, str):
            raise ValueError(
                "Deployment config is only supported for JumpStart or HuggingFace models"
            )

        if not (self._is_jumpstart_model_id() or self._use_jumpstart_equivalent()):
            raise ValueError("This model does not have any deployment config yet")

        if self.config_name is None:
            return None

        if self._deployment_config is None:

            for config in self.list_deployment_configs():
                if config.get("DeploymentConfigName") == self.config_name:
                    self._deployment_config = config
                    break

        return self._deployment_config

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.list_deployment_configs"
    )
    def list_deployment_configs(self, instance_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """List the deployment configs available for the model in the current region.

        One API for both model types, returning a compatible dict shape so callers can iterate
        results from either pathway: ``DeploymentConfigName`` plus a ``DeploymentArgs`` block
        (``ImageUri``, ``InstanceType``, ``Environment``, ``ComputeResourceRequirements``) and
        ``BenchmarkMetrics`` / ``AccelerationConfigs``. The base/JumpStart response may OMIT unset
        ``DeploymentArgs`` keys (its serializer drops empty slots), while the fine-tuned shape
        always populates them (``None`` when unset) — a superset. Use ``.get()`` for the optional
        keys when consuming both pathways. For fine-tuned models the recipe's published configs are
        normalized into this shape;
        ``BenchmarkMetrics``/``AccelerationConfigs`` are empty (recipes don't publish them yet) and
        an additive ``IsDefault`` flag marks the recipe's Default config. When ``instance_type`` is
        provided, only configs offering that instance type are returned — the supported way to
        narrow the alternatives before selecting. A config "offers" an instance if that instance is
        its published/default instance OR appears in the config's supported-instance metadata; a
        matched config is materialized for the requested instance in the returned data (its
        ``DeploymentArgs.InstanceType``). For fine-tuned models, ``DeploymentArgs`` also carries
        ``SupportedInstanceTypes`` (sorted): every instance type the config offers, the set the
        filter and :meth:`set_deployment_config` match on. A fine-tuned config's
        ``DeploymentConfigName`` is its ``Profile`` (e.g. ``Default``), else its own primary
        instance type — stable regardless of the ``instance_type`` filter.
        """
        if self._is_model_customization():
            configs = []
            for raw in self._resolve_recipe_hosting_configs():
                if instance_type is not None and instance_type not in (
                    self._raw_config_offered_instances(raw)
                ):
                    continue
                norm = self._normalize_hosting_config(raw)
                if instance_type is not None:
                    # Materialize the returned config FOR the requested instance. Common case: the
                    # config's single instance already equals it (no-op). Superset case: the config
                    # offered the instance via SupportedInstanceTypes but defaults to another —
                    # surface the requested instance so the result is materialized for it.
                    norm = self._materialize_normalized_for_instance(norm, instance_type)
                configs.append(norm)
            return configs

        if not isinstance(self.model, str):
            raise ValueError(
                "Deployment config is only supported for JumpStart or HuggingFace models"
            )

        if not (self._is_jumpstart_model_id() or self._use_jumpstart_equivalent()):
            raise ValueError("Deployment config is only supported for JumpStart models")

        if instance_type is None:
            # No narrowing: return every config materialized at its default (original base API).
            return self.deployment_config_response_data(
                self._get_deployment_configs(self.config_name, self.instance_type)
            )

        # A base config is a MULTI-instance bundle. Filtering on the single materialized instance
        # would wrongly discard a config that supports the requested instance but defaults to
        # another, so filter against each config's supported-instance metadata and materialize the
        # matched configs FOR the requested instance (pass it as the selected instance so
        # JumpStart resolves image/env/compute for it, not the default).
        self._ensure_metadata_configs()
        configs = []
        for config_name in self._metadata_configs or {}:
            if instance_type not in self._base_config_supported_instances(config_name):
                continue
            configs.extend(
                cfg
                for cfg in self.deployment_config_response_data(
                    self._get_deployment_configs(config_name, instance_type)
                )
                if cfg.get("DeploymentConfigName") == config_name
            )
        return configs

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.optimize")
    # Add these methods to the current V3 ModelBuilder class:
    def optimize(
        self,
        model_name: Optional[str] = "optimize_model",
        output_path: Optional[str] = None,
        instance_type: Optional[str] = None,
        role_arn: Optional[str] = None,
        sagemaker_session: Optional[Session] = None,
        region: Optional[str] = None,
        tags: Optional[Tags] = None,
        job_name: Optional[str] = None,
        accept_eula: Optional[bool] = None,
        quantization_config: Optional[Dict] = None,
        compilation_config: Optional[Dict] = None,
        speculative_decoding_config: Optional[Dict] = None,
        sharding_config: Optional[Dict] = None,
        env_vars: Optional[Dict] = None,
        vpc_config: Optional[Dict] = None,
        kms_key: Optional[str] = None,
        image_uri: Optional[str] = None,
        max_runtime_in_sec: Optional[int] = 36000,
    ):
        """Create an optimized deployable ``Model`` instance with ``ModelBuilder``.

        Runs a SageMaker model optimization job to quantize, compile, or shard the model
        for improved inference performance. Returns a ``Model`` resource that can be deployed
        using the deploy() method.

        Note: This returns a ``sagemaker.core.resources.Model`` object.

        Args:
            output_path (str, optional): S3 URI where the optimized model artifacts will be stored.
                If not specified, uses the default output path. (Default: None).
            instance_type (str, optional): Target deployment instance type that the model is
                optimized for. For example, 'ml.p4d.24xlarge'. (Default: None).
            role_arn (str, optional): IAM execution role ARN for the optimization job.
                If not specified, uses the role from initialization. (Default: None).
            sagemaker_session (Session, optional): Session object which manages interactions
                with Amazon SageMaker APIs and any other AWS services needed. If not specified,
                uses the session from initialization or creates one using the default AWS
                configuration chain. (Default: None).
            region (str, optional): The AWS region for the optimization job. If specified and
                different from the current region, a new session will be created. (Default: None).
            model_name (str, optional): The name for the optimized SageMaker model. If not
                specified, a unique name will be generated. (Default: None).
            tags (Tags, optional): Tags for labeling the model optimization job. (Default: None).
            job_name (str, optional): The name of the model optimization job. If not specified,
                a unique name will be generated. (Default: None).
            accept_eula (bool, optional): For models that require a Model Access Config,
                specify True or False to indicate whether model terms of use have been accepted.
                The accept_eula value must be explicitly defined as True in order to accept
                the end-user license agreement (EULA) that some models require. (Default: None).
            quantization_config (Dict, optional): Quantization configuration specifying the
                quantization method and parameters. For example:
                {'OverrideEnvironment': {'OPTION_QUANTIZE': 'awq'}}. (Default: None).
            compilation_config (Dict, optional): Compilation configuration for optimizing
                the model for specific hardware. (Default: None).
            speculative_decoding_config (Dict, optional): Speculative decoding configuration
                for improving inference latency of large language models. (Default: None).
            sharding_config (Dict, optional): Model sharding configuration for distributing
                large models across multiple devices. (Default: None).
            env_vars (Dict, optional): Additional environment variables to pass to the
                optimization container. (Default: None).
            vpc_config (Dict, optional): VPC configuration for the optimization job.
                Should contain 'Subnets' and 'SecurityGroupIds' keys. (Default: None).
            kms_key (str, optional): KMS key ARN used to encrypt the optimized model artifacts
                when uploading to S3. (Default: None).
            image_uri (str, optional): Custom container image URI for the optimization job.
                If not specified, uses the default optimization container. (Default: None).
            max_runtime_in_sec (int): Maximum job execution time in seconds. The optimization
                job will be stopped if it exceeds this time. (Default: 36000).

        Returns:
            Model: A ``sagemaker.core.resources.Model`` resource containing the optimized
                model artifacts, ready for deployment.

        Example:
            >>> model_builder = ModelBuilder(model=my_model, role_arn=role)
            >>> optimized_model = model_builder.optimize(
            ...     instance_type="ml.g5.xlarge",
            ...     quantization_config={'OverrideEnvironment': {'OPTION_QUANTIZE': 'awq'}}
            ... )
            >>> endpoint = model_builder.deploy()
            >>> result = endpoint.invoke(data=input_data)

        For deployment recommendations across candidate instance types and
        optimization variants, see :meth:`generate_deployment_recommendations`.
        """
        # Update parameters if provided
        if region and region != self.region:
            logger.warning(
                "Changing region from '%s' to '%s' during optimize()", self.region, region
            )
            self.region = region
            self.sagemaker_session = self._create_session_with_region()

        if role_arn and role_arn != self.role_arn:
            logger.debug("Updating role_arn during optimize()")
            self.role_arn = role_arn

        self.region = region or self.region
        if sagemaker_session:
            self.sagemaker_session = sagemaker_session

        self.model_name = model_name or getattr(self, "model_name", None)
        self.framework = getattr(self, "framework", None)
        self.framework_version = getattr(self, "framework_version", None)
        self.accept_eula = accept_eula or getattr(self, "accept_eula", None)
        self.instance_type = instance_type or getattr(self, "instance_type", None)
        self.container_log_level = getattr(self, "container_log_level", None)
        self.serve_settings = self._get_serve_setting()

        self._optimizing = True

        return self._model_builder_optimize_wrapper(
            output_path=output_path,
            instance_type=instance_type,
            role_arn=role_arn,
            tags=tags,
            job_name=job_name,
            accept_eula=accept_eula,
            quantization_config=quantization_config,
            compilation_config=compilation_config,
            speculative_decoding_config=speculative_decoding_config,
            sharding_config=sharding_config,
            env_vars=env_vars,
            vpc_config=vpc_config,
            kms_key=kms_key,
            image_uri=image_uri,
            max_runtime_in_sec=max_runtime_in_sec,
            sagemaker_session=sagemaker_session,
        )

    def _model_builder_optimize_wrapper(
        self,
        output_path: Optional[str] = None,
        instance_type: Optional[str] = None,
        role_arn: Optional[str] = None,
        region: Optional[str] = None,
        tags: Optional[Tags] = None,
        job_name: Optional[str] = None,
        accept_eula: Optional[bool] = None,
        quantization_config: Optional[Dict] = None,
        compilation_config: Optional[Dict] = None,
        speculative_decoding_config: Optional[Dict] = None,
        sharding_config: Optional[Dict] = None,
        env_vars: Optional[Dict] = None,
        vpc_config: Optional[Dict] = None,
        kms_key: Optional[str] = None,
        image_uri: Optional[str] = None,
        max_runtime_in_sec: Optional[int] = 36000,
        sagemaker_session: Optional[Session] = None,
    ) -> Model:
        """Runs a model optimization job."""
        if (
            hasattr(self, "_enable_network_isolation")
            and self._enable_network_isolation
            and sharding_config
        ):
            raise ValueError(
                "EnableNetworkIsolation cannot be set to True since SageMaker Fast Model "
                "Loading of model requires network access."
            )

        _validate_optimization_configuration(
            is_jumpstart=self._is_jumpstart_model_id(),
            instance_type=instance_type,
            quantization_config=quantization_config,
            compilation_config=compilation_config,
            sharding_config=sharding_config,
            speculative_decoding_config=speculative_decoding_config,
        )

        self.is_compiled = compilation_config is not None
        self.is_quantized = quantization_config is not None
        self.speculative_decoding_draft_model_source = (
            self._extract_speculative_draft_model_provider(speculative_decoding_config)
        )

        if self.mode != Mode.SAGEMAKER_ENDPOINT:
            raise ValueError("Model optimization is only supported in Sagemaker Endpoint Mode.")

        if sharding_config and (
            quantization_config or compilation_config or speculative_decoding_config
        ):
            raise ValueError(
                (
                    "Sharding config is mutually exclusive "
                    "and cannot be combined with any other optimization."
                )
            )

        if sharding_config:
            has_tensor_parallel_degree_in_env_vars = (
                env_vars and "OPTION_TENSOR_PARALLEL_DEGREE" in env_vars
            )
            has_tensor_parallel_degree_in_overrides = (
                sharding_config
                and sharding_config.get("OverrideEnvironment")
                and "OPTION_TENSOR_PARALLEL_DEGREE" in sharding_config.get("OverrideEnvironment")
            )
            if (
                not has_tensor_parallel_degree_in_env_vars
                and not has_tensor_parallel_degree_in_overrides
            ):
                raise ValueError(
                    (
                        "OPTION_TENSOR_PARALLEL_DEGREE is a required "
                        "environment variable with sharding config."
                    )
                )

        # Validate and set region
        if region and region != self.region:
            logger.warning(
                "Changing region from '%s' to '%s' during optimize()", self.region, region
            )
            self.region = region
            # Recreate session with new region
            self.sagemaker_session = self._create_session_with_region()

        # Validate and set role_arn
        if role_arn and role_arn != self.role_arn:
            logger.debug("Updating role_arn during optimize()")
            self.role_arn = role_arn

        self.sagemaker_session = (
            sagemaker_session or self.sagemaker_session or self._create_session_with_region()
        )
        self.instance_type = instance_type or self.instance_type

        job_name = job_name or f"modelbuilderjob-{uuid.uuid4().hex}"

        if self._is_jumpstart_model_id():
            # Build using V3 method instead of self.build()
            self.built_model = self._build_single_modelbuilder(
                mode=self.mode, sagemaker_session=self.sagemaker_session
            )
            # Set deployment config on built_model if needed
            input_args = self._optimize_for_jumpstart(
                output_path=output_path,
                instance_type=instance_type,
                tags=tags,
                job_name=job_name,
                accept_eula=accept_eula,
                quantization_config=quantization_config,
                compilation_config=compilation_config,
                speculative_decoding_config=speculative_decoding_config,
                sharding_config=sharding_config,
                env_vars=env_vars,
                vpc_config=vpc_config,
                kms_key=kms_key,
                max_runtime_in_sec=max_runtime_in_sec,
            )

        else:
            if self.model_server != ModelServer.DJL_SERVING:
                logger.info("Overriding model server to DJL_SERVING.")
                self.model_server = ModelServer.DJL_SERVING

            # Build using V3 method instead of self.build()
            self.built_model = self._build_single_modelbuilder(
                mode=self.mode, sagemaker_session=self.sagemaker_session
            )
            input_args = self._optimize_for_hf(
                output_path=output_path,
                tags=tags,
                job_name=job_name,
                quantization_config=quantization_config,
                compilation_config=compilation_config,
                speculative_decoding_config=speculative_decoding_config,
                sharding_config=sharding_config,
                env_vars=env_vars,
                vpc_config=vpc_config,
                kms_key=kms_key,
                max_runtime_in_sec=max_runtime_in_sec,
            )

        if sharding_config:
            self._is_sharded_model = True

        if input_args:
            optimization_instance_type = input_args["DeploymentInstanceType"]

            gpu_instance_families = ["g5", "g6", "p4d", "p4de", "p5"]
            is_gpu_instance = optimization_instance_type and any(
                gpu_instance_family in optimization_instance_type
                for gpu_instance_family in gpu_instance_families
            )

            is_llama_3_plus = self.model and bool(
                re.search(r"llama-3[\.\-][1-9]\d*", self.model.lower())
            )

            if is_gpu_instance and self.model and self.is_compiled:
                if is_llama_3_plus:
                    raise ValueError(
                        "Compilation is not supported for models greater "
                        "than Llama-3.0 with a GPU instance."
                    )
                if speculative_decoding_config:
                    raise ValueError(
                        "Compilation is not supported with speculative decoding with "
                        "a GPU instance."
                    )

            if image_uri:
                input_args["OptimizationConfigs"][0]["ModelQuantizationConfig"]["Image"] = image_uri

            self.sagemaker_session.sagemaker_client.create_optimization_job(**input_args)
            job_status = self.sagemaker_session.wait_for_optimization_job(job_name)

            # KEY CHANGE: Generate optimized CoreModel instead of PySDK Model
            return self._generate_optimized_core_model(job_status)

        self._optimizing = False
        self.built_model = self._create_model()
        return self.built_model

    @_telemetry_emitter(
        feature=Feature.INFERENCE_RECOMMENDER,
        func_name="ModelBuilder.generate_deployment_recommendations",
    )
    def generate_deployment_recommendations(
        self,
        workload: Optional[Union["Workload", str]] = None,
        performance_target: Optional[Union[str, "PerformanceTarget"]] = None,
        *,
        output_path: Optional[str] = None,
        role_arn: Optional[str] = None,
        instance_types: Optional[List[str]] = None,
        capacity_reservation_arns: Optional[List[str]] = None,
        advanced_optimization: bool = True,
        framework: Optional[Union[str, "InferenceFramework"]] = None,
        model_package_group: Optional[str] = None,
        adapters: Optional[Dict[str, str]] = None,
        tags: Optional[Tags] = None,
        job_name: Optional[str] = None,
        workload_config_name: Optional[str] = None,
        wait: bool = True,
        **workload_kwargs: Any,
    ):
        """Run an ``AIRecommendationJob`` for the model on this builder.

        The service explores deployment configurations across the candidate
        instance types and ranks them against ``performance_target``.
        Inspect ranked rows via ``self.recommendations``; deploy a row with
        ``self.deploy(role=role)`` (top recommendation) or
        ``self.deploy(role=role, recommendation_index=N)``.

        Args:
            workload: Optional. A ``Workload`` instance, or the name/ARN of
                an existing ``AIWorkloadConfig``. Omit and pass workload
                keyword arguments inline (``tokenizer=``, ``concurrency=``,
                etc.) to construct a synthetic workload on the fly.
                ``tokenizer`` defaults to the model configured on this builder.
            performance_target: Required. A ``PerformanceTarget`` member
                (``THROUGHPUT``, ``TTFT_MS``, ``COST``) or the equivalent string.
            output_path: ``s3://`` URI for recommendation output. Defaults
                to the session's default bucket.
            role_arn: IAM execution role ARN. Defaults to the role configured
                on this builder, then to the session's execution role.
            instance_types: Up to 3 candidate instance types to evaluate.
            capacity_reservation_arns: Optional list of ML reservation ARNs.
            advanced_optimization: If ``True`` (default), let the service
                explore optimization variants (speculative decoding, kernel
                tuning) on top of the candidate instance types.
            framework: An ``InferenceFramework`` member (``LMI``, ``VLLM``) or
                the equivalent string.
            model_package_group: Optional model package group identifier.
            adapters: LoRA adapters to size with the base model, as
                {adapter_id: model package ARN or s3:// prefix of the PEFT
                artifacts}. Up to 10. Each adapter_id becomes the inference
                component name when the recommendation is deployed.
            tags: Optional resource tags.
            job_name: Optional job name. Auto-generated if omitted.
            workload_config_name: Optional name for the auto-created
                workload config. Auto-generated if omitted.
            wait: If ``True`` (default), block until the job reaches a
                terminal state.
            **workload_kwargs: Inline workload parameters, only used when
                ``workload`` is omitted. Forwarded to
                :meth:`Workload.synthetic`.

        Returns:
            The created ``AIRecommendationJob``. When ``wait=True``, the job
            is in a terminal state on return; ``self.recommendations`` is
            populated.
        """
        from sagemaker.serve.ai_inference_recommender import Workload
        from sagemaker.serve.ai_inference_recommender._model_builder_methods import (
            run_recommendation_job,
        )

        if performance_target is None:
            raise ValueError(
                "performance_target is required. " "Use 'throughput', 'ttft-ms', or 'cost'."
            )

        if workload is None:
            if not workload_kwargs:
                raise ValueError(
                    "generate_deployment_recommendations requires either a "
                    "workload= argument or inline workload keyword "
                    "arguments (e.g. tokenizer=...)."
                )
            if "tokenizer" not in workload_kwargs:
                inferred = self._infer_tokenizer()
                if inferred is None:
                    raise ValueError(
                        "Could not infer a tokenizer from this builder; pass "
                        "tokenizer=... explicitly."
                    )
                workload_kwargs["tokenizer"] = inferred
            workload = Workload.synthetic(**workload_kwargs)
        elif workload_kwargs:
            raise ValueError(
                "generate_deployment_recommendations accepts either workload= "
                "or inline workload keyword arguments, not both."
            )

        job = run_recommendation_job(
            self,
            workload=workload,
            performance_target=performance_target,
            output_path=output_path,
            role_arn=role_arn,
            instance_types=instance_types,
            capacity_reservation_arns=capacity_reservation_arns,
            advanced_optimization=advanced_optimization,
            framework=framework,
            model_package_group=model_package_group,
            adapters=adapters,
            tags=tags,
            name=job_name,
            workload_config_name=workload_config_name,
            wait=wait,
        )
        self._recommendation_job = job
        return job

    def _infer_tokenizer(self) -> Optional[str]:
        """Resolve a HuggingFace tokenizer id for the model on this builder.

        Returns the HuggingFace id for the configured model, or ``None`` if one
        cannot be determined.
        """
        mapping = getattr(self, "_jumpstart_mapping", None) or {}
        current = getattr(self, "model", None)
        if isinstance(current, str):
            for hf_id, meta in mapping.items():
                if meta.get("jumpstart-model-id") == current:
                    return hf_id
            if "/" in current:
                return current
        return None

    @property
    def recommendations(self):
        """Recommendation rows from the most recent ``generate_deployment_recommendations`` call.

        Returns a list-like view; ``repr()`` renders a comparative table across
        rows, and ``.best`` is a shortcut for the top-ranked row. Each row
        forwards attribute access to the underlying service shape (e.g.,
        ``rec.deployment_configuration.instance_type``).

        Deploy via ``self.deploy(recommendation_index=N)`` or
        ``self.deploy(recommendation_spec_name="...")``.

        Empty if no recommendation job has been run, or if the job has not
        produced recommendations yet.
        """
        from sagemaker.serve.ai_inference_recommender._recommendation_view import (
            _RecommendationView,
            _RecommendationsView,
        )

        job = getattr(self, "_recommendation_job", None)
        if job is None:
            return _RecommendationsView()
        rows = list(job.recommendations or [])
        return _RecommendationsView(_RecommendationView(row, index=i) for i, row in enumerate(rows))

    @classmethod
    def from_recommendation_job(
        cls,
        recommendation_job,
        *,
        sagemaker_session: Optional[Session] = None,
    ) -> "ModelBuilder":
        """Create a ``ModelBuilder`` from an existing ``AIRecommendationJob``.

        Use this to deploy a recommendation from a job that this Python
        process didn't run (e.g. a job kicked off in a notebook last week,
        or owned by a teammate). After construction, call
        :meth:`deploy` with ``recommendation_index=`` or
        ``recommendation_spec_name=`` as you would after ``generate_deployment_recommendations``.

        Args:
            recommendation_job: Either the name of an existing
                ``AIRecommendationJob`` or an ``AIRecommendationJob`` resource.
            sagemaker_session: Optional SageMaker session. Used only when
                ``recommendation_job`` is a name and we have to ``.get()`` it.

        Returns:
            A ``ModelBuilder`` ready for ``.deploy(...)``.

        Example:
            >>> mb = ModelBuilder.from_recommendation_job("my-rec-job")
            >>> endpoint = mb.deploy(role=role, recommendation_index=0)
        """
        from sagemaker.core.resources import AIRecommendationJob

        if isinstance(recommendation_job, str):
            job = AIRecommendationJob.get(
                ai_recommendation_job_name=recommendation_job,
                session=sagemaker_session,
            )
        else:
            job = recommendation_job

        builder = cls(sagemaker_session=sagemaker_session) if sagemaker_session else cls()
        builder._recommendation_job = job
        return builder

    def _deploy_recommendation(
        self,
        *,
        recommendation_index: int,
        recommendation_spec_name: Optional[str],
        recommendation_row: Optional[Any] = None,
        endpoint_name: Optional[str],
        model_name: Optional[str],
        endpoint_config_name: Optional[str],
        role: Optional[str],
        instance_type: Optional[str],
        initial_instance_count: Optional[int],
        tags: Optional[List[Dict[str, str]]],
        wait: bool,
        auto_approve: bool = False,
        capacity_reservation_config: Optional[
            Union[Dict[str, Any], ProductionVariantCapacityReservationConfig]
        ] = None,
        tracing_config: Optional[Any] = None,
    ) -> Endpoint:
        """Deploy a row from ``self._recommendation_job`` to a live endpoint.

        ModelPackage path only: every recommendation row carries a
        ``ModelPackageArn`` per the AI inference recommender API contract.
        The package must be Approved before deploy (``CreateModel`` requires
        it); pass ``auto_approve=True`` to approve it in place instead of
        raising. Model + EndpointConfig + Endpoint are created from the package.
        Rows with ``adapter_details`` deploy as one base inference component
        plus one component per adapter; see ``_deploy_recommendation_adapters``.

        Row selection: ``recommendation_spec_name`` wins over
        ``recommendation_index`` when both are given.
        """
        import time as _time
        from sagemaker.core.shapes.shapes import (
            ContainerDefinition as _ContainerDefinition,
            ProductionVariant as _ProductionVariant,
            ProductionVariantRoutingConfig as _ProductionVariantRoutingConfig,
        )

        role = role or self.role_arn
        if role is None:
            raise ValueError(
                "deploy() requires role (IAM execution role ARN) when "
                "deploying a recommendation. The role is used as the "
                "ExecutionRoleArn on the new Model."
            )

        rows = self._recommendation_job.recommendations or []
        if not rows:
            self._recommendation_job.refresh()
            rows = self._recommendation_job.recommendations or []
        if not rows:
            status = self._recommendation_job.ai_recommendation_job_status
            failure_reason = getattr(self._recommendation_job, "failure_reason", None)
            raise RuntimeError(
                f"AIRecommendationJob has no recommendations (status={status}). "
                f"{'Job failed: ' + str(failure_reason) if status == 'Failed' else 'Call job.wait() before deploy.'}"
            )

        if recommendation_row is not None:
            # Row object passed to deploy(recommendation=...): use it directly,
            # no positional lookup that a re-read/refresh could misroute.
            rec = recommendation_row
        elif recommendation_spec_name is not None:
            matches = [
                row
                for row in rows
                if getattr(
                    getattr(row, "model_details", None), "inference_specification_name", None
                )
                == recommendation_spec_name
            ]
            if not matches:
                available = sorted(
                    {
                        name
                        for name in (
                            getattr(
                                getattr(row, "model_details", None),
                                "inference_specification_name",
                                None,
                            )
                            for row in rows
                        )
                        if name
                    }
                )
                raise ValueError(
                    f"No recommendation row matches recommendation_spec_name="
                    f"{recommendation_spec_name!r}. "
                    f"Available: {available or '(none reported)'}."
                )
            if len(matches) > 1:
                logger.warning(
                    "recommendation_spec_name=%r matched %d recommendations; "
                    "deploying the first. Use recommendation_index to pick a "
                    "specific one.",
                    recommendation_spec_name,
                    len(matches),
                )
            rec = matches[0]
        else:
            if not 0 <= recommendation_index < len(rows):
                raise ValueError(
                    f"recommendation_index={recommendation_index} is out of range; "
                    f"the recommendation job returned {len(rows)} recommendation(s) "
                    f"(valid indices 0..{len(rows) - 1})."
                )
            rec = rows[recommendation_index]
        model_details = getattr(rec, "model_details", None)
        deployment_config = getattr(rec, "deployment_configuration", None)

        model_package_arn = (
            getattr(model_details, "model_package_arn", None) if model_details else None
        )
        if not model_package_arn:
            raise ValueError(
                "Recommendation has no ModelPackageArn; cannot deploy. "
                f"Raw recommendation: {rec}"
            )
        adapter_details = getattr(rec, "adapter_details", None)
        min_memory_mb = (
            getattr(deployment_config, "min_cpu_memory_required_in_mb", None)
            if deployment_config
            else None
        )
        if adapter_details and not min_memory_mb:
            raise ValueError(
                "Recommendation has adapters but no MinCpuMemoryRequiredInMb, so its base "
                f"inference component cannot be sized. Raw recommendation: {rec}"
            )
        inference_specification_name = (
            getattr(model_details, "inference_specification_name", None) if model_details else None
        )

        # Thread the builder's session through the create calls so they use the
        # same region/account as the ModelPackage below, not the SDK default.
        boto_session = getattr(self.sagemaker_session, "boto_session", None)

        # CreateModel(ModelPackageName=...) requires an Approved package.
        # Approval is a governance gate the caller owns, so require it by
        # default and only approve in place when auto_approve is set.
        sm_client = self.sagemaker_session.sagemaker_client
        described = sm_client.describe_model_package(ModelPackageName=model_package_arn)
        approval_status = described.get("ModelApprovalStatus")
        if approval_status != "Approved":
            if not auto_approve:
                raise ValueError(
                    f"ModelPackage {model_package_arn} has approval status "
                    f"{approval_status!r} and cannot be deployed. Approve it "
                    "first (e.g. sagemaker_client.update_model_package("
                    "ModelPackageArn=..., ModelApprovalStatus='Approved')), or "
                    "pass auto_approve=True to approve it as part of deploy."
                )
            logger.warning(
                "Auto-approving ModelPackage %s (status was %s) before deploy; "
                "this bypasses any manual-approval governance on its model "
                "package group.",
                model_package_arn,
                approval_status,
            )
            sm_client.update_model_package(
                ModelPackageArn=model_package_arn,
                ModelApprovalStatus="Approved",
                ApprovalDescription="Approved by ModelBuilder recommendation deploy",
            )

        suffix = uuid.uuid4().hex[:8]
        ts = int(_time.time())
        resolved_model_name = model_name or f"sm-rec-model-{ts}-{suffix}"
        resolved_endpoint_config_name = endpoint_config_name or f"sm-rec-config-{ts}-{suffix}"
        resolved_endpoint_name = endpoint_name or f"sm-rec-endpoint-{ts}-{suffix}"

        # Deploy directly from the recommendation's ModelPackage. Optimized
        # recommendations (kernel tuning / speculative decoding) carry the base
        # weights and any draft model as AdditionalModelDataSources on the
        # package; the hosting stack resolves those channels itself, so no
        # client-side collapsing is needed.
        if adapter_details:
            # Inference components reject a model that names an inference specification.
            primary_container = self._recommendation_component_container(deployment_config)
        else:
            container_def_kwargs = {"model_package_name": model_package_arn}
            if inference_specification_name:
                container_def_kwargs["inference_specification_name"] = inference_specification_name
            primary_container = _ContainerDefinition(**container_def_kwargs)

        Model.create(
            model_name=resolved_model_name,
            primary_container=primary_container,
            execution_role_arn=role,
            tags=tags,
            session=boto_session,
        )

        rec_instance_type = (
            getattr(deployment_config, "instance_type", None) if deployment_config else None
        )
        rec_instance_count = (
            getattr(deployment_config, "instance_count", None) if deployment_config else None
        )
        rec_copy_count = (
            getattr(deployment_config, "copy_count_per_instance", None)
            if deployment_config
            else None
        )

        # The recommendation's instance count wins over deploy()'s default of 1;
        # an explicit initial_instance_count > 1 still overrides it.
        resolved_instance_count = rec_instance_count or 1
        if initial_instance_count and initial_instance_count > 1:
            resolved_instance_count = initial_instance_count

        resolved_instance_type = instance_type or rec_instance_type
        inference_ami_version = _cuda_13_inference_ami(
            getattr(deployment_config, "image_uri", None) if deployment_config else None,
            resolved_instance_type,
        )

        if adapter_details:
            return self._deploy_recommendation_adapters(
                adapters=adapter_details.s3_uris,
                model_name=resolved_model_name,
                endpoint_config_name=resolved_endpoint_config_name,
                endpoint_name=resolved_endpoint_name,
                role=role,
                instance_type=resolved_instance_type,
                instance_count=resolved_instance_count,
                copy_count=rec_copy_count or 1,
                min_memory_mb=min_memory_mb,
                inference_ami_version=inference_ami_version,
                tracing_config=tracing_config,
                tags=tags,
                wait=wait,
                session=boto_session,
                capacity_reservation_config=_capacity_reservation_config_shape(
                    capacity_reservation_config
                ),
            )

        variant_kwargs: Dict[str, Any] = {
            "variant_name": "AllTraffic",
            "model_name": resolved_model_name,
            "instance_type": resolved_instance_type,
            "initial_instance_count": resolved_instance_count,
            "model_data_download_timeout_in_seconds": _RECOMMENDATION_STARTUP_TIMEOUT_SECONDS,
            "container_startup_health_check_timeout_in_seconds": (
                _RECOMMENDATION_STARTUP_TIMEOUT_SECONDS
            ),
        }
        if inference_ami_version:
            variant_kwargs["inference_ami_version"] = inference_ami_version
        if rec_copy_count and rec_copy_count > 1:
            variant_kwargs.setdefault("inference_ami_version", "al2-ami-sagemaker-inference-gpu-2")
            variant_kwargs["routing_config"] = _ProductionVariantRoutingConfig(
                routing_strategy="LEAST_OUTSTANDING_REQUESTS"
            )
        capacity_reservation_shape = _capacity_reservation_config_shape(capacity_reservation_config)
        if capacity_reservation_shape is not None:
            variant_kwargs["capacity_reservation_config"] = capacity_reservation_shape
        production_variant = _ProductionVariant(**variant_kwargs)

        EndpointConfig.create(
            endpoint_config_name=resolved_endpoint_config_name,
            production_variants=[production_variant],
            tags=tags,
            session=boto_session,
            **({"tracing_config": tracing_config} if tracing_config is not None else {}),
        )

        endpoint = Endpoint.create(
            endpoint_name=resolved_endpoint_name,
            endpoint_config_name=resolved_endpoint_config_name,
            tags=tags,
            session=boto_session,
        )
        if wait:
            endpoint.wait_for_status(target_status="InService")
        return endpoint

    @staticmethod
    def _recommendation_component_container(deployment_config: Any) -> ContainerDefinition:
        """Base model container for a multi-adapter recommendation.

        The recommendation's image runs on the ``base_model`` channel mounted at
        ``/opt/ml/model``, so environment values that point at that channel's
        mount are repointed there.
        """
        from sagemaker.core.shapes import ModelDataSource, S3ModelDataSource

        channels = {c.channel_name: c.uri for c in (getattr(deployment_config, "s3", None) or [])}
        if "base_model" not in channels:
            raise ValueError(
                "Recommendation has adapters but no base_model S3 channel, so its base "
                "inference component cannot be built."
            )
        channel_mount = "/opt/ml/additional-model-data-sources/base_model"
        environment = {
            key: (
                "/opt/ml/model" + value[len(channel_mount) :]
                if value == channel_mount or value.startswith(channel_mount + "/")
                else value
            )
            for key, value in (deployment_config.environment_variables or {}).items()
        }
        return ContainerDefinition(
            image=deployment_config.image_uri,
            model_data_source=ModelDataSource(
                s3_data_source=S3ModelDataSource(
                    s3_uri=channels["base_model"], s3_data_type="S3Prefix", compression_type="None"
                )
            ),
            environment=environment,
        )

    def _deploy_recommendation_adapters(
        self,
        *,
        adapters: List[Any],
        model_name: str,
        endpoint_config_name: str,
        endpoint_name: str,
        role: str,
        instance_type: str,
        instance_count: int,
        copy_count: int,
        min_memory_mb: int,
        inference_ami_version: Optional[str],
        tracing_config: Optional[Any],
        tags: Optional[List[Dict[str, str]]],
        wait: bool,
        session: Optional[Any],
        capacity_reservation_config: Optional[ProductionVariantCapacityReservationConfig] = None,
    ) -> Endpoint:
        """Deploy a multi-adapter recommendation as inference components.

        The base model becomes one inference component, then each LoRA adapter
        becomes a component named by its adapter id.
        """
        EndpointConfig.create(
            endpoint_config_name=endpoint_config_name,
            production_variants=[
                ProductionVariant(
                    variant_name="AllTraffic",
                    instance_type=instance_type,
                    initial_instance_count=instance_count,
                    inference_ami_version=inference_ami_version,
                    **(
                        {"capacity_reservation_config": capacity_reservation_config}
                        if capacity_reservation_config is not None
                        else {}
                    ),
                )
            ],
            execution_role_arn=role,
            tags=tags,
            session=session,
            **({"tracing_config": tracing_config} if tracing_config is not None else {}),
        )
        endpoint = Endpoint.create(
            endpoint_name=endpoint_name,
            endpoint_config_name=endpoint_config_name,
            tags=tags,
            session=session,
        )
        endpoint.wait_for_status("InService")

        accelerators = self._infer_accelerator_count_from_instance_type(instance_type)
        base_ic_name = f"{endpoint_name}-base"
        InferenceComponent.create(
            inference_component_name=base_ic_name,
            endpoint_name=endpoint_name,
            variant_name="AllTraffic",
            specification=InferenceComponentSpecification(
                model_name=model_name,
                startup_parameters=InferenceComponentStartupParameters(
                    model_data_download_timeout_in_seconds=_RECOMMENDATION_STARTUP_TIMEOUT_SECONDS,
                    container_startup_health_check_timeout_in_seconds=(
                        _RECOMMENDATION_STARTUP_TIMEOUT_SECONDS
                    ),
                ),
                compute_resource_requirements=InferenceComponentComputeResourceRequirements(
                    min_memory_required_in_mb=min_memory_mb,
                    number_of_accelerator_devices_required=(
                        max(1, accelerators // copy_count) if accelerators else None
                    ),
                ),
            ),
            runtime_config=InferenceComponentRuntimeConfig(copy_count=copy_count),
            tags=tags,
            session=session,
        )
        InferenceComponent.get(
            inference_component_name=base_ic_name, session=session
        ).wait_for_status("InService")

        for adapter in adapters:
            InferenceComponent.create(
                inference_component_name=adapter.adapter_id,
                endpoint_name=endpoint_name,
                specification=InferenceComponentSpecification(
                    base_inference_component_name=base_ic_name,
                    container=InferenceComponentContainerSpecification(artifact_url=adapter.s3_uri),
                ),
                tags=tags,
                session=session,
            )
        if wait:
            for adapter in adapters:
                InferenceComponent.get(
                    inference_component_name=adapter.adapter_id, session=session
                ).wait_for_status("InService")
        return endpoint

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="model_builder.deploy",
        telemetry_params=[
            ("mode", TelemetryParamType.ATTR_VALUE),
            ("instance_type", TelemetryParamType.ATTR_VALUE),
            ("_is_model_customization", TelemetryParamType.ATTR_CALL),
            ("_is_nova_model_for_telemetry", TelemetryParamType.ATTR_CALL),
            ("_jumpstart_model_id", TelemetryParamType.ATTR_CALL),
            ("network", TelemetryParamType.ATTR_EXISTS),
            ("compute", TelemetryParamType.ATTR_EXISTS),
            ("update_endpoint", TelemetryParamType.KWARG_EXISTS),
            ("reuse_resources", TelemetryParamType.KWARG_EXISTS),
        ],
    )
    def deploy(
        self,
        endpoint_name: str = None,
        initial_instance_count: Optional[int] = 1,
        instance_type: Optional[str] = None,
        wait: bool = True,
        update_endpoint: Optional[bool] = False,
        container_timeout_in_seconds: int = 300,
        inference_config: Optional[
            Union[
                ServerlessInferenceConfig,
                AsyncInferenceConfig,
                BatchTransformInferenceConfig,
                ResourceRequirements,
            ]
        ] = None,
        custom_orchestrator_instance_type: str = None,
        custom_orchestrator_initial_instance_count: int = None,
        reuse_resources: bool = False,
        # Recommendation-mode kwargs. These take effect only on the
        # recommendation deploy path (a recommendation job is attached and
        # use_recommendation is not False); they are ignored when deploying a
        # normally-built model. That path is taken when
        # generate_deployment_recommendations was called previously, or when
        # this builder was hydrated via ModelBuilder.from_recommendation_job(...).
        use_recommendation: Optional[bool] = None,
        recommendation: Optional[Any] = None,
        recommendation_index: int = 0,
        recommendation_spec_name: Optional[str] = None,
        auto_approve: bool = False,
        role: Optional[str] = None,
        model_name: Optional[str] = None,
        endpoint_config_name: Optional[str] = None,
        capacity_reservation_config: Optional[
            Union[Dict[str, Any], ProductionVariantCapacityReservationConfig]
        ] = None,
        **kwargs,
    ) -> Union[Endpoint, LocalEndpoint, Transformer]:
        """Deploy the built model to an ``Endpoint``.

        Creates a SageMaker ``EndpointConfig`` and deploys an ``Endpoint`` resource from the
        model created by build(). The model must be built before calling deploy().

        Note: This returns a ``sagemaker.core.resources.Endpoint`` object, not the deprecated
        PySDK Predictor class. Use endpoint.invoke() to make predictions.

        Args:
            endpoint_name (str): The name of the endpoint to create. If not specified,
                a unique endpoint name will be created. (Default: "endpoint").
            initial_instance_count (int, optional): The initial number of instances to run
                in the endpoint. Required for instance-based endpoints. (Default: 1).
            instance_type (str, optional): The EC2 instance type to deploy this model to.
                For example, 'ml.p2.xlarge'. Required for instance-based endpoints unless
                using serverless inference. (Default: None).
            wait (bool): Whether the call should wait until the deployment completes.
                (Default: True).
            update_endpoint (bool): Flag to update the model in an existing Amazon SageMaker
                endpoint. If True, deploys a new EndpointConfig to an existing endpoint and
                deletes resources from the previous EndpointConfig. (Default: False).
            container_timeout_in_seconds (int): The timeout value, in seconds, for the container
                to respond to requests. (Default: 300).
            inference_config (Union[ServerlessInferenceConfig, AsyncInferenceConfig,
                BatchTransformInferenceConfig, ResourceRequirements], optional): Unified inference
                configuration parameter. Can be used instead of individual config parameters.
                (Default: None).
            custom_orchestrator_instance_type (str, optional): Instance type for custom
                orchestrator deployment. (Default: None).
            custom_orchestrator_initial_instance_count (int, optional): Initial instance count
                for custom orchestrator deployment. (Default: None).
            reuse_resources (bool): If False (default), always creates a new endpoint.
                If True, checks for an existing endpoint created from the same model
                source (with matching deployment configuration) and returns it instead
                of creating a duplicate. New endpoints are always tagged for future
                discovery regardless of this flag.

                Note: this flag must be set on ``deploy()`` for it to reuse an endpoint;
                reuse is not inherited from ``build()``. Passing ``reuse_resources=True``
                here only avoids creating a new *endpoint* — the ``Model`` is created by
                ``build()``, which runs first. To also avoid creating a new Model on a
                reuse hit, pass ``reuse_resources=True`` to ``build()`` as well (build
                then sets ``built_model`` to the existing Model backing the endpoint).
                Inference-component deployments (``inference_config`` is a
                ``ResourceRequirements``, or a ``modelbuilder_list`` build) are not
                intercepted by this flag — they manage their own reuse by inference
                component name (create vs. in-place update).
            use_recommendation (bool, optional): Controls the recommendation deploy path.
                None (default) deploys the recommendation when a recommendation job is
                attached, else the built model. False forces the built-model path even if a
                job is attached. True requires an attached job and errors otherwise.
            recommendation (optional): Recommendation deploy only. A recommendation row to
                deploy, e.g. ``mb.recommendations.best`` or ``mb.recommendations[i]``. Use
                this instead of ``recommendation_index`` / ``recommendation_spec_name`` to
                deploy a row without hand-copying its index. Mutually exclusive with those two.
            recommendation_index (int): Recommendation deploy only. Index of the recommendation
                row to deploy. (Default: 0, the top-ranked row). Ignored when deploying a
                normally-built model.
            recommendation_spec_name (str, optional): Recommendation deploy only. Deploy the row
                with this inference specification name instead of by index. Ignored when
                deploying a normally-built model.
            auto_approve (bool): Recommendation deploy only. If True, approve the recommendation's
                ModelPackage in place when it is not already Approved (bypassing manual-approval
                governance on its model package group); if False (default), an unapproved package
                raises. Ignored when deploying a normally-built model.
            role (str, optional): Recommendation deploy only. Execution role ARN for the Model
                created from the recommendation's ModelPackage; defaults to the builder's role_arn.
                Ignored when deploying a normally-built model (that path uses the builder's role).
            model_name (str, optional): Recommendation deploy only. Name for the created Model;
                auto-generated if omitted. Ignored when deploying a normally-built model.
            endpoint_config_name (str, optional): Recommendation deploy only. Name for the created
                EndpointConfig; auto-generated if omitted. Ignored when deploying a normally-built
                model.
            capacity_reservation_config (Union[dict,
                sagemaker.core.shapes.ProductionVariantCapacityReservationConfig], optional):
                Launches the endpoint's instances on reserved capacity instead of the
                On-Demand pool. ``ml_reservation_arn`` is either the ARN of a SageMaker
                training plan purchased with target resource ``endpoint`` (Flexible Training
                Plans), or the ARN of an ML reservation backed by On-Demand Capacity
                Reservations (ODCRs). With ``capacity_reservation_preference=
                "capacity-reservations-only"``, instances launch only into the reservation
                and the deployment fails if it has no free capacity; this setting is
                required for training plans. A dict must use the API keys
                ``CapacityReservationPreference`` and ``MlReservationArn``. The
                ``instance_type`` must match the reservation's instance type. Not supported
                with serverless inference. (Default: None).
            tracing_config (sagemaker.core.shapes.TracingConfig, optional): Trace capture
                configuration for the endpoint, passed through ``**kwargs``. Applies to a
                deployment that creates a new endpoint configuration: model customization
                (fine-tuned) deployments, and model-based deployments of other models such as
                JumpStart models. Set ``enable_tracing`` and ``initial_sampling_percentage``.
                Enabled tracing captures inputs and outputs for sampled requests. To archive
                large payloads in S3, set ``large_payload_delivery_s3_uri``. The optional
                ``kms_key_id`` encrypts those payloads and requires an S3 destination.
                (Default: None).
            tags (Optional[Tags]): Tags passed through ``**kwargs``. For model customization
                (fine-tuned) deployments, they are merged with any tags already supplied via
                :meth:`add_tags` and applied to every resource the deployment creates: the
                endpoint configuration and endpoint when a new endpoint is created, and each
                inference component it creates. An existing endpoint or base inference
                component that is reused is not tagged. Accepts a ``{key: value}`` dict, or a
                list of ``{"Key": ..., "Value": ...}`` dicts, ``{"key": ..., "value": ...}``
                dicts or ``sagemaker.core.shapes.Tag`` objects. (Default: None).
            endpoint_type (sagemaker.core.enums.EndpointType, optional): Passed through
                ``**kwargs``. For a model customization (fine-tuned) deployment,
                ``EndpointType.MODEL_BASED`` serves the model on a production variant of a new
                endpoint, with no inference components. A LoRA model is served, here and with
                ``shadow``, from a new model of its merged weights at
                :meth:`get_merged_weights_s3_uri`; if that prefix is empty, the deployment raises
                ``ValueError`` before it creates anything. (Default: inference components).
            shadow (bool, optional): Passed through ``**kwargs``. For a model customization
                deployment or a JumpStart model, deploy the model as the shadow variant of the
                existing model-based endpoint ``endpoint_name``, next to its one production
                variant (replacing any current shadow), so it receives a copy of production
                traffic. A JumpStart model's shadow variant serves the Model that build()
                created, on ``instance_type`` and ``initial_instance_count``. ``tracing_config``
                defaults to the endpoint's current one. The production variant keeps its current
                instance count and weight, and an endpoint's deployment configuration (rollout
                policy and auto-rollback alarms) applies to the update. Afterwards,
                ``shadow_endpoint_config_name`` and ``previous_endpoint_config_name`` on this
                ModelBuilder name the new endpoint configuration and the one it replaced, and
                ``merged_model_name`` names the model created from a LoRA model's merged weights,
                also for ``EndpointType.MODEL_BASED`` (each None for other deployments). The new
                endpoint configuration and model get names that are unique to the deployment, at
                most 63 characters and containing ``-shadow`` and ``-merged``, so read them from
                these attributes rather than deriving them. SageMaker
                rolls a failed update back to the previous configuration, which raises a
                ``RuntimeError`` when ``wait`` is True; with ``wait=False``, check that the
                endpoint's ``endpoint_config_name`` is ``shadow_endpoint_config_name`` once it is
                ``InService``. :meth:`remove_shadow` undoes it. An endpoint that
                :meth:`shadow_ineligibility_reason` refuses raises ``ValueError`` before anything
                is created. Nova models, restricted model packages and other models raise
                ``ValueError`` before anything is created. (Default: False).
            shadow_variant_name (str, optional): Passed through ``**kwargs``. Name of the
                shadow variant. (Default: ``shadow-<timestamp>``).
            fallback_instance_types (List[str], optional): Passed through ``**kwargs``. Instance
                types that SageMaker falls back to, in this order, when it lacks capacity for the
                deployment's instance type: the variant gets instance pools, with the
                deployment's instance type at priority 1 and each fallback at the next priority
                (a variant has at most 5 instance pools). Each fallback is served with the hosting
                configuration published for it (JumpStart's for that instance type, the recipe
                hosting config that offers it, or Nova's). Where that configuration's image or
                environment differs from the model on the variant, a model is created for the
                fallback, named after the variant's model with a marker such as ``-g5-12xlarge``
                and a unique suffix, and that pool's ``ModelNameOverride`` names it. Afterwards,
                ``instance_pool_model_names`` on this ModelBuilder maps each fallback instance type
                that got its own model to that model's name (``{}`` when none did) so that you can
                delete them; they are not deleted if the endpoint fails. Applies only to a
                deployment that creates a new single-model endpoint: a JumpStart model
                (:meth:`from_jumpstart_config`), a fine-tuned model with
                ``endpoint_type=EndpointType.MODEL_BASED``, and a Nova model; other deployments
                ignore it. (Default: None).
            variant_instance_provision_timeout_in_seconds (int, optional): Passed through
                ``**kwargs``. Total time, from 300 to 3600 seconds, that SageMaker spends
                provisioning the variant's instances across its instance pools. Applies only with
                ``fallback_instance_types``, to the same deployments; other deployments ignore it.
                (Default: None, SageMaker's default).
        Returns:
            Union[Endpoint, LocalEndpoint, Transformer]: A ``sagemaker.core.resources.Endpoint``
                resource representing the deployed endpoint, a ``LocalEndpoint`` for local mode,
                or a ``Transformer`` for batch transform inference.

        Raises:
            UnexpectedStatusException: If ``wait`` is True and the endpoint finishes in a
                state other than ``InService`` (``CapacityError`` for capacity failures).
                Model customization and recommendation deployments raise
                ``FailedStatusError`` instead.

        Example:
            >>> model_builder = ModelBuilder(model=my_model, role_arn=role, instance_type="ml.m5.xlarge")
            >>> model = model_builder.build()  # Creates Model resource
            >>> endpoint = model_builder.deploy(endpoint_name="my-endpoint")  # Creates Endpoint resource
            >>> result = endpoint.invoke(data=input_data)  # Make predictions

            Deploy onto a training plan reserved for endpoints:

            >>> from sagemaker.core.shapes import ProductionVariantCapacityReservationConfig
            >>> endpoint = model_builder.deploy(
            ...     instance_type="ml.p5.48xlarge",
            ...     capacity_reservation_config=ProductionVariantCapacityReservationConfig(
            ...         capacity_reservation_preference="capacity-reservations-only",
            ...         ml_reservation_arn=training_plan_arn,
            ...     ),
            ... )
        """
        if capacity_reservation_config is not None:
            # Validate up front, then carry it to every deploy path through kwargs.
            _resolve_capacity_reservation_config(capacity_reservation_config)
            kwargs["capacity_reservation_config"] = capacity_reservation_config

        if hasattr(self, "_deployed") and self._deployed:
            logger.warning(
                "ModelBuilder.deploy() has already been called. "
                "Reusing ModelBuilder objects for multiple deployments is not recommended. "
                "Please create a new ModelBuilder instance for additional deployments."
            )
        self._deployed = True
        self.instance_pool_model_names = {}

        # Recommendation-mode deploy: when a recommendation job is attached
        # (from a prior generate_deployment_recommendations call, or because the
        # builder was hydrated via ModelBuilder.from_recommendation_job), deploy
        # the recommended config from its ModelPackage instead of a built model
        # (this skips the build() requirement). Precedence: use_recommendation
        # defaults to auto (use the recommendation when one is attached);
        # use_recommendation=False forces the built-model path even if a job is
        # attached; use_recommendation=True requires a job and errors otherwise.
        has_recommendation = getattr(self, "_recommendation_job", None) is not None
        if use_recommendation and not has_recommendation:
            raise ValueError(
                "use_recommendation=True but no recommendation job is attached. "
                "Call generate_deployment_recommendations(...) or build via "
                "ModelBuilder.from_recommendation_job(...) first."
            )
        # A recommendation row (mb.recommendations.best or [i]) may be passed
        # directly. Pass its underlying shape straight through so the exact row
        # deploys — not a positional index, which can go stale or point into a
        # different job.
        recommendation_row = None
        if recommendation is not None:
            if recommendation_spec_name is not None or recommendation_index:
                raise ValueError(
                    "Pass only one of `recommendation`, `recommendation_spec_name`, "
                    "or `recommendation_index` to deploy()."
                )
            recommendation_row = getattr(recommendation, "raw", None)
            if recommendation_row is None or not hasattr(recommendation_row, "model_details"):
                raise TypeError(
                    "recommendation must be a recommendation row from "
                    "mb.recommendations (e.g. mb.recommendations.best or "
                    f"mb.recommendations[i]); got {type(recommendation).__name__}. "
                    "To select by index or spec name, use recommendation_index= "
                    "or recommendation_spec_name= instead."
                )
        if has_recommendation and use_recommendation is not False:
            return self._deploy_recommendation(
                recommendation_index=recommendation_index,
                recommendation_spec_name=recommendation_spec_name,
                recommendation_row=recommendation_row,
                endpoint_name=endpoint_name,
                model_name=model_name,
                endpoint_config_name=endpoint_config_name,
                role=role,
                instance_type=instance_type,
                initial_instance_count=initial_instance_count,
                tags=kwargs.get("tags"),
                tracing_config=kwargs.get("tracing_config"),
                wait=wait,
                auto_approve=auto_approve,
                capacity_reservation_config=capacity_reservation_config,
            )

        if not hasattr(self, "built_model") and not hasattr(self, "_deployables"):
            raise ValueError("Model needs to be built before deploying")

        # Popped here so that they reach only the deployments that support instance pools, which
        # read them from these attributes; other deployments ignore them.
        self._fallback_instance_types = list(kwargs.pop("fallback_instance_types", None) or [])
        _check_capacity_reservation_with_fallbacks(
            kwargs.get("capacity_reservation_config"), self._fallback_instance_types
        )
        self._variant_provision_timeout = kwargs.pop(
            "variant_instance_provision_timeout_in_seconds", None
        )

        if instance_type:
            self.instance_type = instance_type

        # Inference component deployments manage their own reuse by IC name
        # (create vs. in-place update in _deploy_for_ic). The endpoint-return
        # reuse gate must not intercept them, or an intended IC create/update
        # would be silently skipped.
        is_inference_component_deploy = isinstance(inference_config, ResourceRequirements) or bool(
            getattr(self, "_deployables", None)
        )

        if reuse_resources and is_inference_component_deploy:
            logger.warning(
                "reuse_resources has no effect for inference component "
                "deployments. Inference components manage their own reuse by "
                "endpoint_name (infrastructure reuse) and "
                "inference_component_name (IC update). The flag is ignored."
            )

        # Resource reuse is opt-in per call. Endpoint discovery happens here at
        # deploy() time, where the deploy-time context (instance_type) is known;
        # build() does not look for or cache an endpoint.
        if reuse_resources and not is_inference_component_deploy:
            requested_instance_type = instance_type or self.instance_type
            reusable_endpoint = self._find_reusable_endpoint(
                instance_type=requested_instance_type,
                capacity_reservation_config=capacity_reservation_config,
            )
            if reusable_endpoint:
                if endpoint_name and endpoint_name != reusable_endpoint:
                    logger.warning(
                        "Requested endpoint name %r is ignored; reusing existing "
                        "endpoint %r which matches the model source and deployment "
                        "configuration.",
                        endpoint_name,
                        reusable_endpoint,
                    )
                logger.info(
                    "Reusing existing endpoint %r (matched model-source tag and "
                    "deployment configuration). No new resources were created. "
                    "Pass reuse_resources=False to force a new endpoint.",
                    reusable_endpoint,
                )
                return Endpoint.get(
                    endpoint_name=reusable_endpoint,
                    session=self.sagemaker_session.boto_session,
                    region=self.region,
                )

        source_id = self._resolve_model_source_id()

        if source_id:
            tag = build_source_tag(source_id)
            # Pass as a single-element list; a bare {"Key":..., "Value":...} dict
            # is ambiguous and gets expanded by format_tags into two junk tags
            # keyed "Key" and "Value".
            self.add_tags([{"Key": MODEL_SOURCE_TAG_KEY, "Value": tag["value"]}])

        # Handle model customization deployment
        if self._is_model_customization():
            logger.info("Deploying Model Customization model")
            if not self.instance_type and not instance_type:
                self.instance_type = self._fetch_default_instance_type_for_custom_model()

            # Pass inference_config if it's ResourceRequirements
            inference_config_param = None
            if isinstance(inference_config, ResourceRequirements):
                inference_config_param = inference_config

            return self._deploy_model_customization(
                endpoint_name=endpoint_name,
                initial_instance_count=initial_instance_count,
                inference_component_name=kwargs.pop("inference_component_name", None),
                wait=wait,
                container_timeout_in_seconds=container_timeout_in_seconds,
                inference_config=inference_config_param,
                **kwargs,
            )

        # A JumpStart model's shadow variant serves the Model that build() created. Any other
        # model would get a new endpoint instead, so it raises before deploy() creates anything.
        if kwargs.get("shadow"):
            if self.mode != Mode.SAGEMAKER_ENDPOINT or not self._jumpstart_model_id():
                raise ValueError(
                    "shadow=True is supported only for model customization (fine-tuned) models "
                    "and JumpStart models in Mode.SAGEMAKER_ENDPOINT. Deploy without shadow=True "
                    "to serve the model on a new endpoint."
                )
            return self._deploy_built_model_as_shadow(
                endpoint_name=endpoint_name,
                initial_instance_count=initial_instance_count or 1,
                wait=wait,
                **kwargs,
            )

        if not update_endpoint:
            if not endpoint_name or endpoint_name == "endpoint":
                endpoint_name = (endpoint_name or "endpoint") + "-" + str(uuid.uuid4())[:8]
            self.endpoint_name = endpoint_name

        if not hasattr(self, "_deployables"):

            if not inference_config:
                deploy_kwargs = {
                    "instance_type": self.instance_type,
                    "initial_instance_count": initial_instance_count,
                    "endpoint_name": endpoint_name,
                    "update_endpoint": update_endpoint,
                    "container_timeout_in_seconds": container_timeout_in_seconds,
                    "wait": wait,
                    "endpoint_type": EndpointType.MODEL_BASED,
                }

                deploy_kwargs.update(kwargs)
                return self._deploy(**deploy_kwargs)

            if isinstance(inference_config, ServerlessInferenceConfig):
                deploy_kwargs = {
                    "serverless_inference_config": inference_config,
                    "endpoint_name": endpoint_name,
                    "update_endpoint": update_endpoint,
                    "container_timeout_in_seconds": container_timeout_in_seconds,
                    "wait": wait,
                    "endpoint_type": EndpointType.MODEL_BASED,
                }

                deploy_kwargs.update(kwargs)
                return self._deploy(**deploy_kwargs)

            if isinstance(inference_config, AsyncInferenceConfig):
                deploy_kwargs = {
                    "instance_type": self.instance_type,
                    "initial_instance_count": initial_instance_count,
                    "async_inference_config": inference_config,
                    "endpoint_name": endpoint_name,
                    "update_endpoint": update_endpoint,
                    "container_timeout_in_seconds": container_timeout_in_seconds,
                    "wait": wait,
                    "endpoint_type": EndpointType.MODEL_BASED,
                }

                deploy_kwargs.update(kwargs)
                return self._deploy(**deploy_kwargs)

            if isinstance(inference_config, BatchTransformInferenceConfig):
                return self.transformer(
                    instance_type=inference_config.instance_type,
                    output_path=inference_config.output_path,
                    instance_count=inference_config.instance_count,
                )

        if isinstance(inference_config, ResourceRequirements):
            if update_endpoint:
                raise ValueError(
                    "update_endpoint is not supported for inference component deployments"
                )
            deploy_kwargs = {
                "instance_type": self.instance_type,
                "mode": Mode.SAGEMAKER_ENDPOINT,
                "endpoint_type": EndpointType.INFERENCE_COMPONENT_BASED,
                "resources": inference_config,
                "initial_instance_count": initial_instance_count,
                "role": self.role_arn,
                "update_endpoint": update_endpoint,
                "container_timeout_in_seconds": container_timeout_in_seconds,
                "wait": wait,
            }

            deploy_kwargs.update(kwargs)
            return self._deploy(**deploy_kwargs)

        if hasattr(self, "_deployables") and self._deployables:
            endpoints = []
            # The reservation belongs to the endpoint, which only a new component's deploy can
            # create. Pass the config to the first component that doesn't exist yet; existing
            # components are updated in place and later ones join that endpoint.
            pending_capacity_kwargs = {}
            if kwargs.get("capacity_reservation_config") is not None:
                pending_capacity_kwargs["capacity_reservation_config"] = kwargs[
                    "capacity_reservation_config"
                ]
            orchestrator_kwargs = {
                k: v for k, v in kwargs.items() if k != "capacity_reservation_config"
            }
            for ic in self._deployables.get("InferenceComponents", []):
                # Only look the component up here when a reservation is pending; the result is
                # passed on so _deploy_for_ic doesn't describe it again.
                ic_exists = self._does_ic_exist(ic.get("Name")) if pending_capacity_kwargs else None
                creates_component = bool(pending_capacity_kwargs) and not ic_exists
                endpoints.append(
                    self._deploy_for_ic(
                        ic_data=ic,
                        endpoint_name=endpoint_name,
                        ic_exists=ic_exists,
                        **(pending_capacity_kwargs if creates_component else {}),
                    )
                )
                if creates_component:
                    pending_capacity_kwargs = {}
            if pending_capacity_kwargs and not self._deployables.get("CustomOrchestrator"):
                logger.warning(
                    "capacity_reservation_config is ignored because every inference component "
                    "already exists on endpoint %s; capacity is reserved when the endpoint is "
                    "created.",
                    endpoint_name,
                )
            # The orchestrator gets the config only if no component created the endpoint.
            orchestrator_kwargs.update(pending_capacity_kwargs)

            # Handle custom orchestrator if present
            if self._deployables.get("CustomOrchestrator"):
                custom_orchestrator = self._deployables.get("CustomOrchestrator")
                if not custom_orchestrator_instance_type and not instance_type:
                    logger.warning(
                        "Deploying custom orchestrator as an endpoint but no instance type was "
                        "set. Defaulting to `ml.c5.xlarge`."
                    )
                    custom_orchestrator_instance_type = "ml.c5.xlarge"
                    custom_orchestrator_initial_instance_count = 1
                if custom_orchestrator["Mode"] == "Endpoint":
                    logger.info(
                        "Deploying custom orchestrator on instance type %s.",
                        custom_orchestrator_instance_type,
                    )
                    deploy_kwargs = {
                        "built_model": custom_orchestrator["Model"],
                        "instance_type": custom_orchestrator_instance_type,
                        "initial_instance_count": custom_orchestrator_initial_instance_count,
                        "endpoint_name": endpoint_name,
                        "container_timeout_in_seconds": container_timeout_in_seconds,
                        "wait": wait,
                        "endpoint_type": EndpointType.INFERENCE_COMPONENT_BASED,
                    }

                    deploy_kwargs.update(orchestrator_kwargs)
                    endpoints.append(self._deploy(**deploy_kwargs))
                elif custom_orchestrator["Mode"] == "InferenceComponent":
                    logger.info(
                        "Deploying custom orchestrator as an inference component "
                        f"to endpoint {endpoint_name}"
                    )
                    endpoints.append(
                        self._deploy_for_ic(
                            ic_data=custom_orchestrator,
                            container_timeout_in_seconds=container_timeout_in_seconds,
                            instance_type=custom_orchestrator_instance_type or instance_type,
                            initial_instance_count=custom_orchestrator_initial_instance_count
                            or initial_instance_count,
                            endpoint_name=endpoint_name,
                            **orchestrator_kwargs,
                        )
                    )

            return endpoints[0] if len(endpoints) == 1 else endpoints

        raise ValueError("Deployment Options not supported")

    def _deploy_model_customization(
        self,
        endpoint_name: str,
        initial_instance_count: int = 1,
        inference_component_name: Optional[str] = None,
        inference_config: Optional[ResourceRequirements] = None,
        **kwargs,
    ) -> Endpoint:
        """Deploy a model customization (fine-tuned) model to an endpoint with inference components.

        This method handles the special deployment flow for fine-tuned models, creating:
        1. EndpointConfig and Endpoint
        2. Base model InferenceComponent (for LORA: from JumpStart base model)
        3. Adapter InferenceComponent (for LORA: referencing base IC with adapter weights)

        Args:
            endpoint_name (str): Name of the endpoint to create or update
            initial_instance_count (int): Number of instances (default: 1)
            inference_component_name (Optional[str]): Name for the inference component
            inference_config (Optional[ResourceRequirements]): Inference configuration including
                resource requirements (accelerator count, memory, CPU cores)
            **kwargs: Additional deployment parameters

        Returns:
            Endpoint: The deployed sagemaker.core.resources.Endpoint
        """
        from sagemaker.core.resources import Tag as CoreTag

        tags = kwargs.get("tags")
        if tags:
            # add_tags() matches existing tags on "Key", so merge in that form.
            if isinstance(self._tags, list):
                self._tags = _normalize_tags(self._tags, "Key", "Value")
            self.add_tags(_normalize_tags(tags, "Key", "Value"))
        tags = _normalize_tags(self._tags)
        tags_kwargs = {"tags": tags} if tags else {}
        shadow = bool(kwargs.get("shadow"))
        self.shadow_endpoint_config_name = None
        self.previous_endpoint_config_name = None
        self.merged_model_name = None

        # An inference_config of ResourceRequirements requests an inference
        # component deployment; otherwise the model is placed directly on the
        # production variant.
        is_ic_deploy = isinstance(inference_config, ResourceRequirements)
        capacity_reservation_shape = _capacity_reservation_config_shape(
            kwargs.get("capacity_reservation_config")
        )

        # Nova models without IC resources use the direct model-on-variant path.
        # Nova models WITH a ResourceRequirements inference_config fall through to
        # the shared single-IC path below: each Nova checkpoint is hosted as one
        # inference component referencing the built Model, which carries the
        # image, escrow artifacts, and env.
        is_nova = self._is_nova_model()
        if is_nova and not is_ic_deploy:
            if shadow:
                raise ValueError(
                    "Nova models cannot be deployed as a shadow variant. Deploy without "
                    "shadow=True to serve the model on a new endpoint."
                )
            return self._deploy_nova_model(
                endpoint_name=endpoint_name,
                initial_instance_count=initial_instance_count,
                wait=kwargs.get("wait", True),
                capacity_reservation_config=capacity_reservation_shape,
                tags=tags,
                tracing_config=kwargs.get("tracing_config"),
            )

        # The model package may be absent (e.g. a Nova CPTTrainer or raw-S3
        # checkpoint), restricted (e.g. a Nova MTRL Serverless job), or a normal
        # package (e.g. a Nova SFTTrainer serverless job).
        model_package = self._fetch_model_package()

        # Restricted model packages deploy model-on-variant, but only when an
        # inference component was not explicitly requested.
        from sagemaker.serve.utils.model_package_utils import is_restricted_model_package

        if not is_ic_deploy and is_restricted_model_package(model_package):
            if shadow:
                raise ValueError(
                    "Restricted model packages cannot be deployed as a shadow variant. Deploy "
                    "without shadow=True to serve the model on a new endpoint."
                )
            if not endpoint_name:
                endpoint_name = f"endpoint-{uuid.uuid4().hex[:8]}"
            EndpointConfig.create(
                endpoint_config_name=endpoint_name,
                production_variants=[
                    ProductionVariant(
                        variant_name="AllTraffic",
                        model_name=self.built_model.model_name,
                        instance_type=self.instance_type,
                        initial_instance_count=initial_instance_count or 1,
                        capacity_reservation_config=capacity_reservation_shape,
                    )
                ],
                **tags_kwargs,
                **(
                    {"tracing_config": kwargs["tracing_config"]}
                    if kwargs.get("tracing_config") is not None
                    else {}
                ),
            )
            endpoint = Endpoint.create(
                endpoint_name=endpoint_name, endpoint_config_name=endpoint_name, **tags_kwargs
            )
            if kwargs.get("wait", True):
                endpoint.wait_for_status("InService")
            return endpoint

        # A model-based endpoint hosts the fine-tuned model on a production variant, with no
        # inference components; shadow=True adds it as the shadow variant of an existing one.
        if kwargs.get("endpoint_type") == EndpointType.MODEL_BASED or shadow:
            return self._deploy_model_customization_model_based(
                endpoint_name=endpoint_name,
                initial_instance_count=initial_instance_count or 1,
                tracing_config=kwargs.get("tracing_config"),
                shadow=shadow,
                shadow_variant_name=kwargs.get("shadow_variant_name"),
                tags=tags,
                wait=kwargs.get("wait", True),
                capacity_reservation_config=capacity_reservation_shape,
            )

        # Package-backed Nova models with explicit requirements continue through
        # the single-IC path without generic LoRA or recipe preparation.
        peft_type = self._fetch_peft() if model_package is not None and not is_nova else None
        base_model_recipe_name = None
        if peft_type == "LORA":
            container = model_package.inference_specification.containers[0]
            base_model_recipe_name = getattr(
                getattr(container, "base_model", None), "recipe_name", None
            )
            if not base_model_recipe_name:
                raise ValueError(
                    "Cannot resolve the base model recipe for LoRA deployment. "
                    "Ensure the model package contains base model metadata."
                )

        if not endpoint_name:
            endpoint_name = f"endpoint-{uuid.uuid4().hex[:8]}"

        self._prepare_reused_model_customization_deployment_state(
            model_package=model_package,
            peft_type=peft_type,
            inference_config=inference_config,
        )

        if inference_config is not None:
            compute_requirements = InferenceComponentComputeResourceRequirements(
                min_memory_required_in_mb=inference_config.min_memory,
                max_memory_required_in_mb=inference_config.max_memory,
                number_of_cpu_cores_required=inference_config.num_cpus,
                number_of_accelerator_devices_required=inference_config.num_accelerators,
            )
            copy_count = inference_config.copy_count
        else:
            compute_requirements = getattr(self, "_cached_compute_requirements", None)
            if compute_requirements is None:
                raise ValueError(
                    "Cannot resolve compute requirements for model customization deployment. "
                    "Provide ResourceRequirements explicitly."
                )
            copy_count = 1

        adapter_s3_uri = None
        if peft_type == "LORA":
            adapter_s3_uri = getattr(self, "_adapter_s3_uri", None)
            if not adapter_s3_uri and isinstance(
                self.model, (TrainingJob, ModelTrainer, AgentRFTJob, ModelPackage)
            ):
                adapter_s3_uri = self._resolve_lora_adapter_s3_uri(model_package)
                self._adapter_s3_uri = adapter_s3_uri
            if not adapter_s3_uri and getattr(self, "_built_model_was_reused", False):
                raise ValueError(
                    "Cannot resolve the LoRA adapter artifact URI from the model source."
                )

        # The endpoint config's network isolation must match the built Model, or
        # CreateInferenceComponent rejects the mismatch. Nova models are always
        # created with network isolation enabled; for other models honor the
        # value on the built Model (falling back to the builder's setting).
        enable_network_isolation = bool(
            is_nova
            or getattr(self.built_model, "enable_network_isolation", None)
            or self._enable_network_isolation
        )

        tracing_config = kwargs.get("tracing_config")

        # Check if endpoint exists
        is_existing_endpoint = self._does_endpoint_exist(endpoint_name)

        # Instance pools are an endpoint-config property, so they can only be set when this
        # deployment creates the endpoint. When fallbacks are requested against an existing
        # endpoint, the variant already exists and cannot be re-pooled, so the base IC must
        # stay a single-spec component on that variant rather than a pooled per-type one.
        use_instance_pools = bool(self._fallback_instance_types) and not is_existing_endpoint
        if use_instance_pools:
            self._validate_fallback_gpu_counts()
            if peft_type == "LORA":
                self._validate_pooled_base_ic_containers()
        elif self._fallback_instance_types and is_existing_endpoint:
            logger.warning(
                "fallback_instance_types is ignored for endpoint '%s' because it already exists; "
                "instance pools are set only when this deployment creates the endpoint.",
                endpoint_name,
            )

        if not is_existing_endpoint:
            endpoint_config_kwargs = dict(tags_kwargs)
            if tracing_config is not None:
                endpoint_config_kwargs["tracing_config"] = tracing_config
            # An inference-component endpoint hosts no model on its variant, so when
            # fallback instance types are requested the pools carry no
            # ModelNameOverride (each pool entry's override is None). The pools give
            # the endpoint priority-ordered ICE fallback across instance types; the
            # per-instance-type container and compute live on the base IC's
            # Specifications (built below), not on a variant model.
            variant_kwargs = dict(
                instance_type=self.instance_type,
                initial_instance_count=initial_instance_count or 1,
            )
            if use_instance_pools:
                variant_kwargs = dict(
                    initial_instance_count=initial_instance_count or 1,
                    **self._instance_pool_variant(
                        self.instance_type,
                        {ft: None for ft in self._fallback_instance_types},
                    ),
                )
            if capacity_reservation_shape is not None:
                variant_kwargs["capacity_reservation_config"] = capacity_reservation_shape
            EndpointConfig.create(
                endpoint_config_name=endpoint_name,
                production_variants=[
                    ProductionVariant(variant_name=endpoint_name, **variant_kwargs)
                ],
                execution_role_arn=self.role_arn,
                enable_network_isolation=enable_network_isolation,
                **endpoint_config_kwargs,
            )
            logger.info("Endpoint core call starting")
            # Apply tags accumulated via add_tags (e.g. the model-source reuse
            # tag) to the endpoint so it is discoverable. Stored tags are in
            # {"Key":..,"Value":..} form; normalize to the key/value form the
            # core resource expects.
            endpoint_tags = [
                {"key": tag["Key"], "value": tag["Value"]}
                for tag in format_tags(getattr(self, "_tags", None) or [])
            ]
            endpoint = Endpoint.create(
                endpoint_name=endpoint_name,
                endpoint_config_name=endpoint_name,
                tags=endpoint_tags or None,
            )
            endpoint.wait_for_status("InService")
        else:
            if capacity_reservation_shape is not None:
                logger.warning(
                    "capacity_reservation_config is ignored because endpoint %s already "
                    "exists; the inference component is added to the endpoint's existing "
                    "capacity.",
                    endpoint_name,
                )
            if tracing_config is not None:
                logger.warning(
                    "tracing_config applies only to a new endpoint's configuration. "
                    "Endpoint '%s' already exists and keeps its own tracing configuration.",
                    endpoint_name,
                )
            endpoint = Endpoint.get(endpoint_name=endpoint_name)

        if peft_type == "LORA":
            # LORA deployment: base IC + adapter IC

            # Find or create base IC
            base_ic_name = None
            for component in InferenceComponent.get_all(
                endpoint_name_equals=endpoint_name, status_equals="InService"
            ):
                component_tags = CoreTag.get_all(resource_arn=component.inference_component_arn)
                if any(
                    t.key == "Base" and t.value == base_model_recipe_name for t in component_tags
                ):
                    base_ic_name = component.inference_component_name
                    break

            if not base_ic_name:
                # Deploy base model IC
                base_ic_name = f"{endpoint_name}-inference-component"

                base_ic_kwargs = dict(
                    inference_component_name=base_ic_name,
                    endpoint_name=endpoint_name,
                    variant_name=endpoint_name,
                    runtime_config=InferenceComponentRuntimeConfig(copy_count=copy_count),
                    tags=_merge_tags([{"key": "Base", "value": base_model_recipe_name}], tags),
                )
                if use_instance_pools:
                    # One specification per instance type (primary + fallbacks, in
                    # pool priority order). Each pins its instance_type (required by
                    # the plural Specifications form), the built model and that type's
                    # compute. The adapter IC below
                    # inherits placement from this base IC, so the per-instance-type
                    # specs live here, not on the adapter. This matches the variant's
                    # pools, which are only built on a new endpoint.
                    base_ic_kwargs["specifications"] = self._base_ic_specifications(
                        compute_requirements
                    )
                else:
                    base_ic_kwargs["specification"] = InferenceComponentSpecification(
                        model_name=self.built_model.model_name,
                        compute_resource_requirements=compute_requirements,
                    )

                InferenceComponent.create(**base_ic_kwargs)
                logger.info("Created base model InferenceComponent: '%s'", base_ic_name)

                # Wait for base IC to be InService before creating adapter
                base_ic = InferenceComponent.get(inference_component_name=base_ic_name)
                base_ic.wait_for_status("InService")

                # Wait for endpoint to stabilize after base IC creation
                endpoint.wait_for_status("InService")

            # Deploy adapter IC
            adapter_ic_name = inference_component_name or f"{endpoint_name}-adapter"

            adapter_ic_spec = InferenceComponentSpecification(
                base_inference_component_name=base_ic_name,
                container=InferenceComponentContainerSpecification(
                    artifact_url=adapter_s3_uri,
                ),
            )

            InferenceComponent.create(
                inference_component_name=adapter_ic_name,
                endpoint_name=endpoint_name,
                specification=adapter_ic_spec,
                **tags_kwargs,
            )
            logger.info("Created adapter InferenceComponent: '%s'", adapter_ic_name)

        else:
            # Non-LORA deployment: single IC
            if not inference_component_name:
                inference_component_name = f"{endpoint_name}-inference-component"

            ic_spec = InferenceComponentSpecification(
                model_name=self.built_model.model_name,
                compute_resource_requirements=compute_requirements,
            )

            InferenceComponent.create(
                inference_component_name=inference_component_name,
                endpoint_name=endpoint_name,
                variant_name=endpoint_name,
                specification=ic_spec,
                runtime_config=InferenceComponentRuntimeConfig(copy_count=copy_count),
                **tags_kwargs,
            )

        # Create lineage tracking for new endpoints. Lineage is keyed off the
        # model package, so it is only created when one is available (a Nova
        # CPTTrainer / raw-S3 checkpoint has no package).
        if not is_existing_endpoint and model_package is not None:
            try:
                from sagemaker.core.resources import Action, Association, Artifact
                from sagemaker.core.shapes import ActionSource

                ic_name = inference_component_name if not peft_type == "LORA" else adapter_ic_name
                inference_component = InferenceComponent.get(inference_component_name=ic_name)

                action = Action.create(
                    source=ActionSource(
                        source_uri=self._fetch_model_package_arn(), source_type="SageMaker"
                    ),
                    action_name=f"{endpoint_name}-action",
                    action_type="ModelDeployment",
                    properties={"EndpointConfigName": endpoint_name},
                    metadata_properties=MetadataProperties(
                        generated_by=inference_component.inference_component_arn
                    ),
                )

                artifacts = Artifact.get_all(source_uri=model_package.model_package_arn)
                for artifact in artifacts:
                    Association.add(
                        source_arn=artifact.artifact_arn, destination_arn=action.action_arn
                    )
                    break
            except Exception as e:
                logger.warning(f"Failed to create lineage tracking: {e}")

        logger.info("✅ Model customization deployment successful: Endpoint '%s'", endpoint_name)
        return endpoint

    def _fetch_peft(self) -> Optional[str]:
        """Fetch the PEFT (Parameter-Efficient Fine-Tuning) type from the training job or model package."""
        if isinstance(self.model, TrainingJob):
            training_job = self.model
        elif isinstance(self.model, ModelTrainer):
            training_job = self.model._latest_training_job
        elif isinstance(self.model, (ModelPackage, BaseTrainer, AgentRFTJob)):
            model_package = self._fetch_model_package()
            if model_package:
                container = model_package.inference_specification.containers[0]
                if getattr(container, "is_checkpoint", None) is False:
                    return None
                recipe_name = (
                    getattr(getattr(container, "base_model", None), "recipe_name", "") or ""
                )
                if "lora" in recipe_name.lower():
                    return "LORA"
            return None
        else:
            return None

        from sagemaker.core.utils.utils import Unassigned

        if training_job.serverless_job_config != Unassigned():
            peft = getattr(training_job.serverless_job_config, "peft", None)
            if peft and not isinstance(peft, Unassigned):
                return peft
        return None

    def _lora_adapter_s3_uri(self, model_package: Optional[ModelPackage]) -> Optional[str]:
        """Return the S3 prefix of a LoRA fine-tuned model's adapter, read from its source.

        build() serves this adapter on an inference component, and the merged weights sit next
        to it. ``model_package`` is the source's model package (:meth:`_fetch_model_package`).
        Returns None for a source whose adapter location is not known, such as a trainer other
        than ModelTrainer.
        """
        if isinstance(self.model, TrainingJob):
            return f"{self.model.model_artifacts.s3_model_artifacts}/checkpoints/hf/"
        if isinstance(self.model, ModelTrainer):
            return (
                f"{self.model._latest_training_job.model_artifacts.s3_model_artifacts}"
                "/checkpoints/hf/"
            )
        if isinstance(self.model, (AgentRFTJob, ModelPackage)):
            s3_uri = model_package.inference_specification.containers[
                0
            ].model_data_source.s3_data_source.s3_uri
            if isinstance(self.model, AgentRFTJob):
                return s3_uri.rstrip("/") + "/checkpoints/hf/"
            return s3_uri.rstrip("/") + "/model/checkpoints/hf/"
        return None

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.get_merged_weights_s3_uri"
    )
    def get_merged_weights_s3_uri(self) -> Optional[str]:
        """Return the S3 prefix of the merged weights that a single-model deployment serves.

        A LoRA fine-tuned model is built to serve its adapter on the base model, on inference
        components. A single-model deployment (``deploy(endpoint_type=EndpointType.MODEL_BASED)``)
        or a shadow deployment (``deploy(shadow=True)``) instead serves the merged weights that the
        training job writes next to the adapter, under ``checkpoints/hf_merged/`` in place of
        ``checkpoints/hf/``. This returns that prefix without reading S3; use
        :meth:`merged_weights_exist` to check that it holds the weights.

        It works before build(), to plan a deployment: it reads the source model and, through
        DescribeModelPackage, its model package, and creates nothing. After build() it returns the
        same prefix, from the adapter location build() records.

        Returns:
            Optional[str]: The merged weights' S3 prefix for a LoRA fine-tuned model. None when a
                single-model deployment needs no merged weights: the built model already serves
                full or merged weights (a full fine-tune, or a model package whose container has
                ``IsCheckpoint`` false), the model is a Nova model or a restricted model package,
                or it is not a fine-tuned model.

        Raises:
            ValueError: If the adapter location of a LoRA model is not known: its source is not a
                training job, ModelTrainer, AgentRFTJob or model package.
        """
        return self._merged_weights_s3_uri()

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.merged_weights_exist"
    )
    def merged_weights_exist(self) -> Optional[bool]:
        """Return whether the merged weights that a single-model deployment serves are in S3.

        The check lists the prefix that :meth:`get_merged_weights_s3_uri` returns (S3
        ``ListObjectsV2`` with ``MaxKeys=1``) with this ModelBuilder's session, so it needs
        ``s3:ListBucket`` on the bucket. It is separate from :meth:`get_merged_weights_s3_uri` so
        that reading the location needs no S3 access. Like that method, it works before build().

        Returns:
            Optional[bool]: True if the prefix holds at least one object, False if it holds none,
                and None when no merged weights are needed (:meth:`get_merged_weights_s3_uri`
                returns None).

        Raises:
            ValueError: As :meth:`get_merged_weights_s3_uri`.
            botocore.exceptions.ClientError: If S3 refuses the listing.
        """
        merged_s3_uri = self._merged_weights_s3_uri()
        if merged_s3_uri is None:
            return None
        return self._s3_prefix_has_objects(merged_s3_uri)

    def _merged_weights_s3_uri(self) -> Optional[str]:
        """Return :meth:`get_merged_weights_s3_uri`'s result without emitting telemetry."""
        if not self._is_model_customization() or self._fetch_peft() != "LORA":
            return None
        from sagemaker.serve.utils.model_package_utils import is_restricted_model_package

        model_package = self._fetch_model_package()
        if self._is_nova_model() or is_restricted_model_package(model_package):
            return None
        if getattr(self, "built_model", None) is not None:
            # The adapter build() serves, which it read with _lora_adapter_s3_uri().
            adapter_s3_uri = getattr(self, "_adapter_s3_uri", None)
        else:
            adapter_s3_uri = self._lora_adapter_s3_uri(model_package)
        if "/checkpoints/hf/" not in (adapter_s3_uri or ""):
            raise ValueError(
                "Cannot locate the merged weights for this LoRA model: no adapter path under "
                "checkpoints/hf/ is known for it."
            )
        return adapter_s3_uri.replace("/checkpoints/hf/", "/checkpoints/hf_merged/")

    def _s3_prefix_has_objects(self, s3_uri: str) -> bool:
        """Return whether the S3 prefix ``s3_uri`` holds at least one object."""
        from urllib.parse import urlparse

        parsed = urlparse(s3_uri)
        response = self.sagemaker_session.boto_session.client("s3").list_objects_v2(
            Bucket=parsed.netloc, Prefix=parsed.path.lstrip("/"), MaxKeys=1
        )
        return response.get("KeyCount", 0) > 0

    def _base_ic_specifications(
        self,
        primary_compute: InferenceComponentComputeResourceRequirements,
    ) -> List[InferenceComponentSpecification]:
        """Build one base-IC specification per instance type for a pooled multi-adapter deploy.

        Returns a specification for each instance type in ``[primary] + fallbacks``, in pool
        priority order. Each pins its ``instance_type`` (required by the plural ``Specifications``
        form), the built model, and that instance type's compute. A specification names either a
        model or a container, never both (``CreateInferenceComponent`` rejects the pair), so the
        serving image and environment come from the built model on every instance type;
        :meth:`_validate_pooled_base_ic_containers` refuses, before anything is created, a pool
        whose hosting configs would need a different image or environment. The hosting config
        that sizes each fallback's compute is resolved as in
        :meth:`_recipe_fallback_containers`: the applied
        (build-selected) hosting config serves the primary and any instance type it offers; an
        instance type offered by exactly one other config is served by that config; one offered by
        no config falls back to the applied (Default) config with a warning; and one offered by
        more than one config raises ``ValueError`` because its container is ambiguous.
        """
        hosting_configs = self._resolve_recipe_hosting_configs()
        applied = self._select_recipe_hosting_config(hosting_configs)

        def config_for(instance_type: str) -> Dict[str, Any]:
            if instance_type in self._raw_config_offered_instances(applied):
                return applied
            offering = [
                cfg
                for cfg in hosting_configs
                if instance_type in self._raw_config_offered_instances(cfg)
            ]
            if not offering:
                published = sorted(
                    set().union(
                        *(self._raw_config_offered_instances(cfg) for cfg in hosting_configs)
                    )
                )
                logger.warning(
                    "Fallback instance type %s does not match any published hosting config for "
                    "this recipe; falling back to the applied (Default) hosting config's container "
                    "image and environment. Published instance types: %s",
                    instance_type,
                    published,
                )
                return applied
            if len(offering) > 1:
                raise ValueError(
                    f"Fallback instance type '{instance_type}' matches "
                    f"{len(offering)} published hosting configs for this recipe "
                    f"({[self._hosting_config_name(cfg) for cfg in offering]}), so its container "
                    "image and environment are ambiguous."
                )
            return offering[0]

        specifications = []
        for index, instance_type in enumerate([self.instance_type, *self._fallback_instance_types]):
            if index == 0:
                # The primary instance type is sized by the build-selected config directly,
                # matching _recipe_fallback_containers; routing it through config_for would emit
                # a spurious "no published config" warning when the primary resolved to Default.
                compute = primary_compute
            else:
                config = config_for(instance_type)
                compute = self._resolve_compute_requirements_from_config(
                    instance_type=instance_type, config=config
                )
            specifications.append(
                InferenceComponentSpecification(
                    instance_type=instance_type,
                    # Model only, no container: CreateInferenceComponent rejects a specification
                    # that sets both ("may specify either a Model Name or a Container
                    # Specification"). The built model carries the applied hosting config's image
                    # and environment, which _validate_pooled_base_ic_containers has confirmed
                    # every instance type in the pool shares.
                    model_name=self.built_model.model_name,
                    compute_resource_requirements=compute,
                )
            )
        return specifications

    def _validate_pooled_base_ic_containers(self) -> None:
        """Refuse a pooled LoRA deploy whose instance types need different serving containers.

        A pooled base inference component's specifications name the built model, which carries
        the applied hosting config's image and environment, and a specification cannot also set
        a container. So every fallback must resolve (as in :meth:`_recipe_fallback_containers`)
        to the same image and environment as the primary. Raises ``ValueError`` naming the first
        fallback that does not, before the endpoint or any inference component is created.
        """
        primary_container, fallback_containers = self._recipe_fallback_containers()
        primary_image, primary_environment = primary_container
        for fallback in self._fallback_instance_types:
            image, environment = fallback_containers[fallback]
            differs = []
            if image != primary_image:
                differs.append("image")
            if environment != primary_environment:
                differs.append("environment")
            if differs:
                raise ValueError(
                    f"Fallback instance type '{fallback}' is served by a hosting config with a "
                    f"different container {' and '.join(differs)} than the primary instance "
                    f"type '{self.instance_type}'. A pooled base inference component serves the "
                    "built model's container on every instance type in the pool, so each "
                    "fallback must use the same container image and environment as the primary."
                )

    def _validate_fallback_gpu_counts(self) -> None:
        """Validate the fallback instance types for a pooled deployment.

        A pooled base inference component serves every instance type in the pool with the same
        tensor-parallel degree, so each fallback must have the same accelerator (GPU) count as the
        primary instance type. When the primary is a CPU instance, each fallback must likewise be
        a CPU instance (matching zero accelerators). Raises ``ValueError`` on the first mismatch.

        The fallback list must also be distinct from the primary and free of duplicates: the
        variant builds one pool per entry and the base IC one specification per entry, so a repeat
        (including the primary itself) would create two pools / two specifications for the same
        instance type, which the service rejects. Raises ``ValueError`` up front instead.

        Each instance type's accelerator count is resolved once (one ``ec2:describe_instance_types``
        per type). ``_infer_accelerator_count_from_instance_type`` returns a positive count for a
        GPU instance and ``None`` for a CPU instance or an unresolved lookup, so the GPU/CPU class
        is ``count is not None and count > 0`` (the same rule as ``_is_gpu_instance``). A GPU-vs-CPU
        class mismatch raises; two GPU instances with different counts raise; two CPU instances
        (both ``None``) match. A genuine lookup failure is indistinguishable from a CPU instance,
        so a mismatch that EC2 could not resolve is left for the service to reject.
        """
        if self.instance_type in self._fallback_instance_types:
            raise ValueError(
                f"Primary instance type '{self.instance_type}' must not also appear in "
                "fallback_instance_types; the primary is always the first pool entry."
            )
        seen = set()
        duplicates = set()
        for ft in self._fallback_instance_types:
            if ft in seen:
                duplicates.add(ft)
            seen.add(ft)
        if duplicates:
            raise ValueError(
                f"fallback_instance_types has duplicate entries {sorted(duplicates)}; each "
                "instance type maps to one pool and one inference-component specification."
            )

        primary_count = self._infer_accelerator_count_from_instance_type(self.instance_type)
        primary_is_gpu = primary_count is not None and primary_count > 0
        for fallback in self._fallback_instance_types:
            fallback_count = self._infer_accelerator_count_from_instance_type(fallback)
            fallback_is_gpu = fallback_count is not None and fallback_count > 0
            if primary_is_gpu != fallback_is_gpu:
                raise ValueError(
                    f"Fallback instance type '{fallback}' is "
                    f"{'a GPU' if fallback_is_gpu else 'a CPU'} instance but the primary instance "
                    f"type '{self.instance_type}' is {'a GPU' if primary_is_gpu else 'a CPU'} "
                    "instance; a pooled base inference component needs a matching accelerator "
                    "count across the pool."
                )
            if primary_is_gpu and fallback_count != primary_count:
                raise ValueError(
                    f"Fallback instance type '{fallback}' has {fallback_count} accelerators but "
                    f"the primary instance type '{self.instance_type}' has {primary_count}; a "
                    "pooled base inference component needs a matching accelerator count across "
                    "the pool."
                )

    def _recipe_fallback_containers(self):
        """Resolve a fine-tuned model's recipe hosting on each fallback instance type.

        The deployment's instance type is served with the hosting config that build applied
        (:meth:`_select_recipe_hosting_config`). A fallback is served with that config if it
        offers the fallback, else with the one config that does. A fallback offered by no config
        falls back to the applied (Default) config, mirroring the primary instance-type path; a
        fallback offered by several configs is ambiguous and raises ``ValueError``. This creates
        nothing.

        Returns:
            Tuple: ``(primary_container, fallback_containers)``, the ``(image, environment)``
                arguments of :meth:`_create_instance_pool_models`.
        """
        hosting_configs = self._resolve_recipe_hosting_configs()
        applied = self._select_recipe_hosting_config(hosting_configs)
        fallback_containers = {}
        for fallback in self._fallback_instance_types:
            if fallback in self._raw_config_offered_instances(applied):
                config = applied
            else:
                offering = [
                    cfg
                    for cfg in hosting_configs
                    if fallback in self._raw_config_offered_instances(cfg)
                ]
                if not offering:
                    # Mirror _select_recipe_hosting_config's constructor-instance_type path: an
                    # instance type not published by any hosting config is served with the applied
                    # (Default-resolved) config's container image and environment rather than
                    # refused. This lets a caller add a capacity-rich borrowed instance to the
                    # fallback list for ICE resilience; the caller is responsible for the instance
                    # being compatible with the Default config's compute (e.g. matching GPU count),
                    # exactly as it already is on the primary path.
                    published = sorted(
                        set().union(
                            *(self._raw_config_offered_instances(cfg) for cfg in hosting_configs)
                        )
                    )
                    logger.warning(
                        "Fallback instance type %s does not match any published hosting config "
                        "for this recipe; falling back to the applied (Default) hosting config's "
                        "container image and environment. Published instance types: %s",
                        fallback,
                        published,
                    )
                    config = applied
                elif len(offering) > 1:
                    raise ValueError(
                        f"Fallback instance type '{fallback}' matches "
                        f"{len(offering)} published hosting configs for this recipe "
                        f"({[self._hosting_config_name(cfg) for cfg in offering]}), so its "
                        "container image and environment are ambiguous."
                    )
                else:
                    config = offering[0]
            fallback_containers[fallback] = (
                config.get("EcrAddress"),
                dict(config.get("Environment") or {}),
            )
        primary_container = (applied.get("EcrAddress"), dict(applied.get("Environment") or {}))
        return primary_container, fallback_containers

    def _create_model_based_model(self, tags: Optional[List[Dict[str, Any]]] = None) -> str:
        """Return the name of a model that serves the fine-tuned weights on a production variant.

        A full fine-tune's built model already points at its weights. A LoRA build points at the
        base model and keeps the adapter for an inference component, so this creates a model from
        the merged weights at :meth:`get_merged_weights_s3_uri`, with the same hosting image and
        environment, and records its name on ``merged_model_name``. The name is unique, so builds
        whose model names share a prefix do not collide: the built model's name, shortened, then
        ``-merged-<epoch seconds>-<4 hex digits>``, at most 63 characters. It first checks that
        the merged weights exist, and raises ``ValueError`` before creating anything if they do
        not.
        """
        merged_s3_uri = self._merged_weights_s3_uri()
        if merged_s3_uri is None:
            return self.built_model.model_name
        if not self._s3_prefix_has_objects(merged_s3_uri):
            raise ValueError(
                f"No merged weights at {merged_s3_uri}: a single-model or shadow deployment of "
                "this LoRA model needs them. Deploy to a Multi-Adapter endpoint instead."
            )
        model = Model.create(
            model_name=_unique_marked_name(self.built_model.model_name, "-merged"),
            execution_role_arn=self.role_arn,
            primary_container=ContainerDefinition(
                image=self.image_uri,
                environment=self.env_vars,
                model_data_source={
                    "s3_data_source": {
                        "s3_uri": merged_s3_uri,
                        "s3_data_type": "S3Prefix",
                        "compression_type": "None",
                    }
                },
            ),
            **({"tags": tags} if tags else {}),
        )
        self.merged_model_name = model.model_name
        logger.info("Created model '%s' from merged weights %s", model.model_name, merged_s3_uri)
        return model.model_name

    def _deploy_model_customization_model_based(
        self,
        endpoint_name: str,
        initial_instance_count: int = 1,
        tracing_config: Optional[Any] = None,
        shadow: bool = False,
        shadow_variant_name: Optional[str] = None,
        tags: Optional[List[Dict[str, Any]]] = None,
        wait: bool = True,
        capacity_reservation_config: Optional[ProductionVariantCapacityReservationConfig] = None,
    ) -> Endpoint:
        """Deploy a fine-tuned model on a production variant, with no inference components.

        Without ``shadow``, this creates a new endpoint whose ``AllTraffic`` variant serves the
        model; an existing endpoint of that name is an error. With ``shadow``, the endpoint must
        be one that :meth:`shadow_ineligibility_reason` accepts: a new endpoint configuration
        keeps its production variant and the current configuration's settings, adds this model
        as its shadow variant (in place of any current one), and the endpoint is updated to it,
        so the shadow receives a copy of production traffic. The update keeps the production
        variant's current instance count and weight, and the endpoint's last deployment
        configuration, if it has one, applies to the update. The new configuration's name is
        unique: the endpoint name, shortened, then ``-shadow-<epoch seconds>-<4 hex digits>``, at
        most 63 characters. The new and previous configuration names are recorded on
        ``shadow_endpoint_config_name`` and ``previous_endpoint_config_name``. With ``wait``, an
        update that SageMaker rolls back raises ``RuntimeError``; without it, the caller must
        check that the endpoint serves ``shadow_endpoint_config_name`` once it is ``InService``.
        ``tracing_config`` is set on the new endpoint configuration; for a shadow it defaults to
        the current configuration's, so tracing covers both variants. Without ``shadow``,
        ``deploy(fallback_instance_types=...)`` gives the variant instance pools, each fallback
        served with the recipe hosting config that offers it (:meth:`_recipe_fallback_containers`)
        by a copy of the variant's model where that config's container differs
        (:meth:`_create_instance_pool_models`); a shadow ignores them.
        ``capacity_reservation_config`` is set on the variant this deploys, the production
        variant of a new endpoint or the shadow variant.
        """
        from sagemaker.core.shapes import ProductionVariant

        tags_kwargs = {"tags": tags} if tags else {}
        variant = dict(
            instance_type=self.instance_type, initial_instance_count=initial_instance_count
        )

        if not shadow:
            if not endpoint_name:
                endpoint_name = f"endpoint-{uuid.uuid4().hex[:8]}"
            if self._does_endpoint_exist(endpoint_name):
                raise ValueError(
                    f"Endpoint '{endpoint_name}' already exists. Pass shadow=True to deploy this "
                    "model as its shadow variant, or choose a new endpoint name."
                )
            # Fallbacks are resolved before _create_model_based_model, which may create a model.
            pool_containers = (
                self._recipe_fallback_containers() if self._fallback_instance_types else None
            )
            model_name = self._create_model_based_model(tags)
            if pool_containers:
                overrides = self._create_instance_pool_models(model_name, *pool_containers, tags)
                variant = dict(
                    initial_instance_count=initial_instance_count,
                    **self._instance_pool_variant(self.instance_type, overrides),
                )
            if capacity_reservation_config is not None:
                variant["capacity_reservation_config"] = capacity_reservation_config
            EndpointConfig.create(
                endpoint_config_name=endpoint_name,
                production_variants=[
                    ProductionVariant(variant_name="AllTraffic", model_name=model_name, **variant)
                ],
                **tags_kwargs,
                **({"tracing_config": tracing_config} if tracing_config is not None else {}),
            )
            endpoint = Endpoint.create(
                endpoint_name=endpoint_name, endpoint_config_name=endpoint_name, **tags_kwargs
            )
            if wait:
                endpoint.wait_for_status("InService")
            return endpoint

        if capacity_reservation_config is not None:
            variant["capacity_reservation_config"] = capacity_reservation_config
        # The checks run before _create_model_based_model, which may create a model.
        return self._add_shadow_variant(
            endpoint_name=endpoint_name,
            get_model_name=lambda: self._create_model_based_model(tags),
            variant=variant,
            shadow_variant_name=shadow_variant_name,
            tracing_config=tracing_config,
            tags=tags,
            wait=wait,
        )

    def _add_shadow_variant(
        self,
        endpoint_name: str,
        get_model_name: Callable[[], str],
        variant: Dict[str, Any],
        shadow_variant_name: Optional[str] = None,
        tracing_config: Optional[Any] = None,
        tags: Optional[List[Dict[str, Any]]] = None,
        wait: bool = True,
    ) -> Endpoint:
        """Update an endpoint to a new configuration that adds a model as its shadow variant.

        This is the shadow deployment of :meth:`_deploy_model_customization_model_based`, for any
        model: the endpoint must be one that :meth:`shadow_ineligibility_reason` accepts and
        ``shadow_variant_name`` must not name one of its variants, or it raises ``ValueError``
        before anything is created. Only then does it call ``get_model_name``, which returns the
        name of the model that the shadow variant serves and may create that model. ``variant``
        holds the shadow variant's ``ProductionVariant`` fields other than its variant and model
        names. ``tags`` are applied to the new endpoint configuration.
        """
        from sagemaker.core.utils.exceptions import FailedStatusError
        from sagemaker.core.utils.utils import Unassigned

        def is_set(value):
            return value is not None and not isinstance(value, Unassigned)

        tags_kwargs = {"tags": tags} if tags else {}
        reason = ModelBuilder._shadow_ineligibility_reason(endpoint_name, self.sagemaker_session)
        if reason:
            raise ValueError(f"Endpoint '{endpoint_name}' cannot take a shadow variant: {reason}.")
        endpoint = Endpoint.get(endpoint_name=endpoint_name)
        previous_config_name = endpoint.endpoint_config_name
        current = EndpointConfig.get(endpoint_config_name=previous_config_name)
        production = list(current.production_variants or [])
        stamp = time.strftime("%Y%m%d%H%M%S")
        shadow_variant_name = shadow_variant_name or f"shadow-{stamp}"
        existing = production + list(getattr(current, "shadow_production_variants", None) or [])
        if shadow_variant_name in [v.variant_name for v in existing]:
            raise ValueError(
                f"Endpoint '{endpoint_name}' already has a variant named '{shadow_variant_name}'. "
                "Choose a new shadow_variant_name: the update keeps an existing variant's "
                "instance count and weight, so the shadow would not get its own."
            )
        config_kwargs = dict(tags_kwargs)
        for name in (
            "data_capture_config",
            "kms_key_id",
            "vpc_config",
            "enable_network_isolation",
            "metrics_config",
            "execution_role_arn",
        ):
            value = getattr(current, name, None)
            if is_set(value):
                config_kwargs[name] = value
        if tracing_config is None:
            tracing_config = getattr(current, "tracing_config", None)
        if is_set(tracing_config):
            config_kwargs["tracing_config"] = tracing_config
        config_name = _unique_marked_name(endpoint_name, "-shadow")
        EndpointConfig.create(
            endpoint_config_name=config_name,
            production_variants=production,
            shadow_production_variants=[
                ProductionVariant(
                    variant_name=shadow_variant_name,
                    model_name=get_model_name(),
                    **variant,
                )
            ],
            **config_kwargs,
        )
        self.shadow_endpoint_config_name = config_name
        self.previous_endpoint_config_name = previous_config_name
        logger.info(
            "Updating endpoint '%s' from %s to %s with a shadow variant",
            endpoint_name,
            previous_config_name,
            config_name,
        )
        endpoint.endpoint_config_name = config_name
        # The shadow variant is new to the endpoint, so it has nothing to retain and starts at its
        # configured initial instance count.
        endpoint.update(
            **self._shadow_update_flags(getattr(endpoint, "last_deployment_config", None))
        )
        if not wait:
            return endpoint

        try:
            endpoint.wait_for_status("InService")
        except FailedStatusError as e:
            raise RuntimeError(
                f"Endpoint '{endpoint_name}' failed while updating from endpoint config "
                f"'{previous_config_name}' to shadow endpoint config '{config_name}'; production "
                f"may be affected. {e}"
            ) from e
        endpoint.refresh()
        if endpoint.endpoint_config_name != config_name:
            reason = getattr(endpoint, "failure_reason", None)
            raise RuntimeError(
                f"Endpoint '{endpoint_name}' did not move to shadow endpoint config "
                f"'{config_name}': it still serves '{endpoint.endpoint_config_name}', so "
                "production is unaffected and the shadow variant is not deployed."
                + (f" Failure reason: {reason}" if is_set(reason) else "")
            )
        return endpoint

    def _deploy_built_model_as_shadow(
        self, endpoint_name: str, initial_instance_count: int = 1, wait: bool = True, **kwargs
    ) -> Endpoint:
        """Deploy the Model that build() created as the shadow variant of an endpoint.

        :meth:`_add_shadow_variant` does the deployment. The shadow variant serves
        ``built_model`` on ``instance_type`` and ``initial_instance_count``, with the volume size,
        timeouts and inference AMI that :meth:`_deploy_core_endpoint` gives the production
        variant of a new endpoint. :meth:`deploy` sends only JumpStart models here. Tags are
        merged as for a model customization deployment and applied to the new endpoint
        configuration.
        """
        if getattr(self, "built_model", None) is None:
            raise ValueError("Must call build() before deploy()")
        tags = kwargs.get("tags")
        if tags:
            # add_tags() matches existing tags on "Key", so merge in that form.
            if isinstance(self._tags, list):
                self._tags = _normalize_tags(self._tags, "Key", "Value")
            self.add_tags(_normalize_tags(tags, "Key", "Value"))
        tags = _normalize_tags(self._tags)
        self.shadow_endpoint_config_name = None
        self.previous_endpoint_config_name = None
        self.merged_model_name = None
        variant = dict(
            instance_type=self.instance_type,
            initial_instance_count=initial_instance_count,
            volume_size_in_gb=kwargs.get("volume_size", getattr(self, "volume_size", None)),
            model_data_download_timeout_in_seconds=kwargs.get(
                "model_data_download_timeout", getattr(self, "model_data_download_timeout", None)
            ),
            container_startup_health_check_timeout_in_seconds=kwargs.get(
                "container_startup_health_check_timeout",
                getattr(self, "container_startup_health_check_timeout", None),
            ),
            inference_ami_version=self._resolve_inference_ami_version(
                instance_type=self.instance_type,
                inference_ami_version=kwargs.get(
                    "inference_ami_version", getattr(self, "inference_ami_version", None)
                ),
            ),
            capacity_reservation_config=_capacity_reservation_config_shape(
                kwargs.get("capacity_reservation_config")
            ),
        )
        return self._add_shadow_variant(
            endpoint_name=endpoint_name,
            get_model_name=lambda: self.built_model.model_name,
            variant={name: value for name, value in variant.items() if value is not None},
            shadow_variant_name=kwargs.get("shadow_variant_name"),
            tracing_config=kwargs.get("tracing_config"),
            tags=tags,
            wait=wait,
        )

    @staticmethod
    def _shadow_update_flags(last_deployment_config: Any) -> Dict[str, bool]:
        """Return the flags of an endpoint update that adds or removes a shadow variant.

        Retaining variant properties keeps the production variant at its current (possibly
        autoscaled) instance count and weight, not its endpoint configuration's initial values.
        An endpoint that was given a deployment configuration (a canary or linear rollout,
        auto-rollback alarms), which ``DescribeEndpoint`` reports as ``LastDeploymentConfig``,
        keeps it for the update; otherwise SageMaker would not apply it. The keys are
        ``Endpoint.update`` arguments.
        """
        from sagemaker.core.utils.utils import Unassigned

        flags = {"retain_all_variant_properties": True}
        if last_deployment_config is not None and not isinstance(
            last_deployment_config, Unassigned
        ):
            flags["retain_deployment_config"] = True
        return flags

    @staticmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.shadow_ineligibility_reason"
    )
    def shadow_ineligibility_reason(
        endpoint_name: str, sagemaker_session: Optional[Session] = None
    ) -> Optional[str]:
        """Return why ``deploy(shadow=True)`` cannot add a shadow variant to an endpoint, or None.

        ``deploy(shadow=True)`` makes this check itself before it creates anything, and refuses
        an endpoint for exactly these reasons, checked in this order:

        - ``"not InService (<status>)"``: SageMaker updates only an ``InService`` endpoint.
        - ``"has inference components"``: it is not a single-model endpoint, so there is no
          production model for a shadow to mirror.
        - ``"has <n> production variants"`` and ``"its production variant has no ModelName"``:
          the shadow mirrors exactly one production model, so the endpoint needs one production
          variant that names its model.
        - ``"serverless"``, ``"asynchronous inference"`` and ``"has an explainer"``: serverless,
          asynchronous inference and explainer endpoints cannot take a shadow variant.

        An existing shadow variant is not a reason: ``deploy(shadow=True)`` replaces it.

        It reads the endpoint (DescribeEndpoint), its current endpoint configuration
        (DescribeEndpointConfig) and, if a production variant names no model, its inference
        components (ListInferenceComponents). It changes nothing.

        Args:
            endpoint_name (str): The endpoint to check.
            sagemaker_session (Session, optional): The session to call SageMaker with.
                (Default: a new ``Session()``).

        Returns:
            Optional[str]: None if the endpoint can take a shadow variant, else the reason.
        """
        return ModelBuilder._shadow_ineligibility_reason(endpoint_name, sagemaker_session)

    @staticmethod
    def _shadow_ineligibility_reason(
        endpoint_name: str, sagemaker_session: Optional[Session] = None
    ) -> Optional[str]:
        """Return :meth:`shadow_ineligibility_reason`'s result without emitting telemetry."""
        client = (sagemaker_session or Session()).sagemaker_client
        described = client.describe_endpoint(EndpointName=endpoint_name)
        status = described.get("EndpointStatus")
        if status != "InService":
            return f"not InService ({status})"
        config = client.describe_endpoint_config(
            EndpointConfigName=described.get("EndpointConfigName")
        )
        production = config.get("ProductionVariants") or []
        if any(not variant.get("ModelName") for variant in production):
            components = client.list_inference_components(
                EndpointNameEquals=endpoint_name, MaxResults=1
            )
            if components.get("InferenceComponents"):
                return "has inference components"
        if len(production) != 1:
            return f"has {len(production)} production variants"
        if not production[0].get("ModelName"):
            return "its production variant has no ModelName"
        if production[0].get("ServerlessConfig"):
            return "serverless"
        if config.get("AsyncInferenceConfig"):
            return "asynchronous inference"
        if config.get("ExplainerConfig"):
            return "has an explainer"
        return None

    @staticmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.list_shadow_eligibility"
    )
    def list_shadow_eligibility(
        sagemaker_session: Optional[Session] = None,
    ) -> List[Tuple[str, str]]:
        """List the account's endpoints, each with whether ``deploy(shadow=True)`` can use it.

        It pages ListEndpoints and checks each endpoint with :meth:`shadow_ineligibility_reason`
        on its own. It does not use ``Endpoint.get_all()``, which describes every endpoint while
        it lists them, so that one endpoint deleted or throttled mid-listing would end the whole
        listing. Here such an endpoint is reported as ``not checked``, and the others are still
        checked. A failed ListEndpoints call still raises.

        It is read-only: ListEndpoints, and the Describe and List calls of
        :meth:`shadow_ineligibility_reason` for each endpoint, all with one session.

        Args:
            sagemaker_session (Session, optional): The session to call SageMaker with.
                (Default: a new ``Session()``).

        Returns:
            List[Tuple[str, str]]: ``(endpoint_name, status)`` for each endpoint, in
            ListEndpoints order, where ``status`` is one of:

            - ``"eligible"``: the endpoint can take a shadow variant.
            - ``"not eligible: <reason>"``: the reason :meth:`shadow_ineligibility_reason`
              gives.
            - ``"not checked: <code>"``: reading the endpoint raised a ``ClientError`` with this
              error code, for example because it was deleted while the listing ran, the call was
              throttled, or the endpoint configuration it uses was deleted.

        Raises:
            botocore.exceptions.ClientError: If ListEndpoints fails.
        """
        sagemaker_session = sagemaker_session or Session()
        paginator = sagemaker_session.sagemaker_client.get_paginator("list_endpoints")
        eligibility = []
        for page in paginator.paginate():
            for summary in page.get("Endpoints") or []:
                endpoint_name = summary["EndpointName"]
                try:
                    reason = ModelBuilder._shadow_ineligibility_reason(
                        endpoint_name, sagemaker_session
                    )
                except ClientError as e:
                    code = e.response.get("Error", {}).get("Code")
                    eligibility.append((endpoint_name, f"not checked: {code}"))
                    continue
                eligibility.append(
                    (endpoint_name, f"not eligible: {reason}" if reason else "eligible")
                )
        return eligibility

    @staticmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.remove_shadow"
    )
    def remove_shadow(
        endpoint_name: str,
        shadow_endpoint_config_name: str,
        previous_endpoint_config_name: str,
        sagemaker_session: Optional[Session] = None,
        wait: bool = False,
    ) -> None:
        """Undo ``deploy(shadow=True)``: return the endpoint to its configuration before it.

        It needs no ModelBuilder, only the names that the shadow deployment recorded on
        ``shadow_endpoint_config_name`` and ``previous_endpoint_config_name``. It updates the
        endpoint only while it is ``InService`` on ``shadow_endpoint_config_name`` with a shadow
        variant, and only if ``previous_endpoint_config_name`` still exists; otherwise it raises
        ``ValueError`` and changes nothing.

        The update retains all variant properties, so the production variant keeps its current
        (possibly autoscaled) instance count and weight rather than the previous configuration's
        initial values. An endpoint that has a deployment configuration (a canary or linear
        rollout, auto-rollback alarms) keeps it for the update, so its rollout guardrails apply.
        If the previous configuration has shadow variants (the shadow deployment replaced one),
        the update brings them back.

        It deletes nothing: delete the shadow endpoint configuration and the models the shadow
        deployment created (such as ``merged_model_name``) once the endpoint no longer uses them.

        Args:
            endpoint_name (str): The endpoint that serves the shadow variant.
            shadow_endpoint_config_name (str): The endpoint configuration with the shadow
                variant, which the endpoint must currently serve.
            previous_endpoint_config_name (str): The endpoint configuration to return to.
            sagemaker_session (Session, optional): The session to call SageMaker with.
                (Default: a new ``Session()``).
            wait (bool): Wait for the update to finish. (Default: False: return once SageMaker
                accepts the update, and check on it with :meth:`shadow_removal_status`).

        Raises:
            ValueError: If the endpoint is not ``InService`` on ``shadow_endpoint_config_name``
                with a shadow variant, or ``previous_endpoint_config_name`` does not exist.
            RuntimeError: With ``wait``, if the endpoint does not end ``InService`` on
                ``previous_endpoint_config_name`` with exactly that configuration's shadow
                variants, usually none (SageMaker rolled the update back): if
                :meth:`shadow_removal_status` reports ``failed``.
        """
        from sagemaker.core.utils.utils import snake_to_pascal

        sagemaker_session = sagemaker_session or Session()
        client = sagemaker_session.sagemaker_client
        described = client.describe_endpoint(EndpointName=endpoint_name)
        status = described.get("EndpointStatus")
        current = described.get("EndpointConfigName")
        shadows = described.get("ShadowProductionVariants") or []
        if status != "InService" or current != shadow_endpoint_config_name or not shadows:
            raise ValueError(
                f"Endpoint '{endpoint_name}' is {status} on endpoint config '{current}' with "
                f"{len(shadows)} shadow variant(s), not InService on shadow endpoint config "
                f"'{shadow_endpoint_config_name}' with a shadow variant. Another shadow deployment "
                "or a promotion may have changed the endpoint. Nothing was changed."
            )
        try:
            previous = client.describe_endpoint_config(
                EndpointConfigName=previous_endpoint_config_name
            )
        except ClientError as e:
            if e.response["Error"]["Code"] != "ValidationException":
                raise
            raise ValueError(
                f"Previous endpoint config '{previous_endpoint_config_name}' of endpoint "
                f"'{endpoint_name}' does not exist, so the endpoint cannot return to it. Nothing "
                "was changed."
            ) from e

        # The shadow variants that the endpoint serves again once it is back on the previous config.
        expected_shadows = ModelBuilder._shadow_variant_names(previous)
        flags = ModelBuilder._shadow_update_flags(described.get("LastDeploymentConfig"))
        logger.info(
            "Updating endpoint '%s' from shadow endpoint config %s back to %s",
            endpoint_name,
            shadow_endpoint_config_name,
            previous_endpoint_config_name,
        )
        client.update_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=previous_endpoint_config_name,
            **{snake_to_pascal(name): value for name, value in flags.items()},
        )
        if not wait:
            return

        def settled():
            removal = ModelBuilder._shadow_removal_status(
                endpoint_name, previous_endpoint_config_name, sagemaker_session
            )
            return None if removal[0] == "in_progress" else removal

        state, detail = _wait_until(settled, poll=30)
        if state != "complete":
            raise RuntimeError(
                f"Endpoint '{endpoint_name}' did not return to endpoint config "
                f"'{previous_endpoint_config_name}' with its shadow variants "
                f"({', '.join(expected_shadows) or 'none'}): it is {detail}"
                + ("" if detail.endswith(".") else ".")
            )

    @staticmethod
    def _shadow_variant_names(description: Dict[str, Any]) -> List[str]:
        """Return the sorted shadow variant names of a DescribeEndpoint(Config) response."""
        return sorted(
            variant.get("VariantName")
            for variant in description.get("ShadowProductionVariants") or []
        )

    @staticmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.shadow_removal_status"
    )
    def shadow_removal_status(
        endpoint_name: str,
        previous_endpoint_config_name: str,
        sagemaker_session: Optional[Session] = None,
    ) -> Tuple[str, str]:
        """Return how far a :meth:`remove_shadow` update of an endpoint has got.

        After ``remove_shadow(wait=False)``, call this until it is no longer ``in_progress``, and
        delete the shadow endpoint configuration and its models only once it is ``complete``.
        ``remove_shadow(wait=True)`` waits on this same check.

        It reads the endpoint (DescribeEndpoint) and, once the endpoint is ``InService`` on
        ``previous_endpoint_config_name``, that configuration's shadow variants
        (DescribeEndpointConfig). It changes nothing.

        Args:
            endpoint_name (str): The endpoint that ``remove_shadow`` updated.
            previous_endpoint_config_name (str): The endpoint configuration it returns to.
            sagemaker_session (Session, optional): The session to call SageMaker with.
                (Default: a new ``Session()``).

        Returns:
            Tuple[str, str]: ``(state, detail)``, one of:

            - ``("complete", "InService on '<config>' with shadow variants (<names>)")``: the
              endpoint is ``InService`` on ``previous_endpoint_config_name`` with exactly that
              configuration's shadow variants, so the removal is done.
            - ``("in_progress", "<EndpointStatus>")``: the endpoint is ``Creating``,
              ``Updating``, ``SystemUpdating`` or ``RollingBack``.
            - ``("failed", "<EndpointStatus> on '<config>' with shadow variants (<names>)")``,
              followed by ``". Failure reason: <reason>"`` when the endpoint reports one: anything
              else, such as an update that SageMaker rolled back to the shadow configuration.

            ``<names>`` are the endpoint's shadow variant names, comma-separated, or ``none``.
        """
        return ModelBuilder._shadow_removal_status(
            endpoint_name, previous_endpoint_config_name, sagemaker_session
        )

    @staticmethod
    def _shadow_removal_status(
        endpoint_name: str,
        previous_endpoint_config_name: str,
        sagemaker_session: Optional[Session] = None,
    ) -> Tuple[str, str]:
        """Return :meth:`shadow_removal_status`'s result without emitting telemetry."""
        client = (sagemaker_session or Session()).sagemaker_client
        described = client.describe_endpoint(EndpointName=endpoint_name)
        status = described.get("EndpointStatus")
        if status in ("Creating", "Updating", "SystemUpdating", "RollingBack"):
            return "in_progress", status
        current = described.get("EndpointConfigName")
        shadows = ModelBuilder._shadow_variant_names(described)
        detail = f"{status} on '{current}' with shadow variants ({', '.join(shadows) or 'none'})"
        if status == "InService" and current == previous_endpoint_config_name:
            previous = client.describe_endpoint_config(
                EndpointConfigName=previous_endpoint_config_name
            )
            if shadows == ModelBuilder._shadow_variant_names(previous):
                return "complete", detail
        reason = described.get("FailureReason")
        return "failed", detail + (f". Failure reason: {reason}" if reason else "")

    def _does_endpoint_exist(self, endpoint_name: str) -> bool:
        """Check if an endpoint exists with the given name."""
        try:
            Endpoint.get(endpoint_name=endpoint_name)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "ValidationException":
                return False
            raise

    def _resolve_nova_escrow_uri(self) -> str:
        """Resolve the escrow S3 URI for Nova model artifacts from manifest.json.

        Nova training jobs write artifacts to an escrow S3 bucket. The location
        is recorded in manifest.json in the training job output directory.
        """
        # Raw S3 checkpoint: the provided URI is itself the escrow location.
        if self._is_raw_s3_model():
            return self.model.rstrip("/")

        if isinstance(self.model, TrainingJob):
            training_job = self.model
        elif isinstance(self.model, ModelTrainer):
            training_job = self.model._latest_training_job
        elif isinstance(self.model, BaseTrainer) and hasattr(self.model, "_latest_training_job"):
            # SFTTrainer / RLVRTrainer / DPOTrainer expose the job via _latest_training_job.
            training_job = self.model._latest_training_job
        else:
            raise ValueError("Nova escrow URI resolution requires a TrainingJob or ModelTrainer")

        # Resolve the checkpoint URI from the job's manifest.json, which may be a
        # raw object or packaged inside output.tar.gz.
        return resolve_nova_checkpoint_uri(
            self.sagemaker_session.boto_session.client("s3"),
            training_job.output_data_config.s3_output_path,
            training_job.training_job_name,
        )

    def _deploy_nova_model(
        self,
        endpoint_name: str,
        initial_instance_count: int = 1,
        wait: bool = True,
        capacity_reservation_config: Optional[ProductionVariantCapacityReservationConfig] = None,
        tags: Optional[List[Dict[str, Any]]] = None,
        tracing_config: Optional[Any] = None,
    ) -> Endpoint:
        """Deploy a Nova model directly to an endpoint without inference components.

        Nova models use a model-on-variant architecture:
        - ModelName is embedded in the ProductionVariant
        - No InferenceComponents are created
        - EnableNetworkIsolation is set on the Model (during build)

        ``tags`` (``{"key": ..., "value": ...}`` dicts) are applied to the endpoint configuration
        and added to the endpoint's JumpStart tags. ``tracing_config`` (a
        ``sagemaker.core.shapes.TracingConfig``) is set on the endpoint configuration.
        ``deploy(fallback_instance_types=...)`` gives the variant instance pools, each fallback
        served with its Nova hosting config by a copy of the built model where that config's
        container differs (:meth:`_create_instance_pool_models`).
        """
        if not endpoint_name:
            endpoint_name = f"endpoint-{uuid.uuid4().hex[:8]}"

        variant = dict(instance_type=self.instance_type)
        if self._fallback_instance_types:
            # Each lookup raises for an instance type Nova does not support, before any model is
            # created.
            primary = self._get_nova_hosting_config(instance_type=self.instance_type)
            fallback_configs = {
                fallback: self._get_nova_hosting_config(instance_type=fallback)
                for fallback in self._fallback_instance_types
            }
            overrides = self._create_instance_pool_models(
                self.built_model.model_name,
                (primary["image_uri"], primary["env_vars"]),
                {
                    fallback: (config["image_uri"], config["env_vars"])
                    for fallback, config in fallback_configs.items()
                },
                tags,
            )
            variant = self._instance_pool_variant(self.instance_type, overrides)

        EndpointConfig.create(
            endpoint_config_name=endpoint_name,
            production_variants=[
                ProductionVariant(
                    variant_name="AllTraffic",
                    model_name=self.built_model.model_name,
                    initial_instance_count=initial_instance_count,
                    capacity_reservation_config=capacity_reservation_config,
                    **variant,
                )
            ],
            **({"tags": tags} if tags else {}),
            **({"tracing_config": tracing_config} if tracing_config is not None else {}),
        )

        # The jumpstart-model-id tag always applies (resolved from the model
        # package or the trainer's base_model_name). The recipe-name tag is only
        # available when a model package is present.
        jumpstart_tags = [
            {"key": "sagemaker-sdk:jumpstart-model-id", "value": self._base_model_name()},
        ]
        model_package = self._fetch_model_package()
        if model_package is not None:
            base_model = model_package.inference_specification.containers[0].base_model
            if base_model is not None and base_model.recipe_name:
                jumpstart_tags.append(
                    {"key": "sagemaker-sdk:recipe-name", "value": base_model.recipe_name}
                )

        # Merge tags accumulated via add_tags (e.g. the model-source reuse tag).
        # Those are stored in {"Key": ..., "Value": ...} form, so normalize to the
        # {"key": ..., "value": ...} form Endpoint.create expects and de-duplicate.
        existing_keys = {tag["key"] for tag in jumpstart_tags}
        for tag in format_tags(getattr(self, "_tags", None) or []):
            key = tag["Key"]
            if key not in existing_keys:
                jumpstart_tags.append({"key": key, "value": tag["Value"]})
                existing_keys.add(key)

        endpoint = Endpoint.create(
            endpoint_name=endpoint_name,
            endpoint_config_name=endpoint_name,
            tags=_merge_tags(jumpstart_tags, tags or []),
        )

        if wait:
            endpoint.wait_for_status("InService")

        return endpoint

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.deploy_local")
    def deploy_local(
        self, endpoint_name: str = "endpoint", container_timeout_in_seconds: int = 300, **kwargs
    ) -> LocalEndpoint:
        """Deploy the built model to local mode for testing.

        Deploys the model locally using either LOCAL_CONTAINER mode (runs in a Docker container)
        or IN_PROCESS mode (runs in the current Python process). This is useful for testing and
        development before deploying to SageMaker endpoints. The model must be built with
        mode=Mode.LOCAL_CONTAINER or mode=Mode.IN_PROCESS before calling this method.

        Note: This returns a ``LocalEndpoint`` object for local inference, not a SageMaker
        Endpoint resource. Use local_endpoint.invoke() to make predictions.

        Args:
            endpoint_name (str): The name for the local endpoint. (Default: "endpoint").
            container_timeout_in_seconds (int): The timeout value, in seconds, for the container
                to respond to requests. (Default: 300).
        Returns:
            LocalEndpoint: A ``LocalEndpoint`` object for making local predictions.

        Raises:
            ValueError: If the model was not built with LOCAL_CONTAINER or IN_PROCESS mode.

        Example:
            >>> model_builder = ModelBuilder(
            ...     model=my_model,
            ...     role_arn=role,
            ...     mode=Mode.LOCAL_CONTAINER
            ... )
            >>> model = model_builder.build()
            >>> local_endpoint = model_builder.deploy_local()
            >>> result = local_endpoint.invoke(data=input_data)
        """
        if self.mode not in [Mode.LOCAL_CONTAINER, Mode.IN_PROCESS]:
            raise ValueError(
                f"deploy_local() only supports LOCAL_CONTAINER and IN_PROCESS modes, got {self.mode}"
            )

        return self.deploy(
            endpoint_name=endpoint_name,
            container_timeout_in_seconds=container_timeout_in_seconds,
            **kwargs,
        )

    def _base_model_container_def(self, base_model: CoreBaseModel) -> Dict[str, Any]:
        """Build a model package container for uncompressed weights of ``base_model``."""
        container = {"BaseModel": serialize(base_model), "IsCheckpoint": False}
        model_data = self._model_data_for_package()
        if model_data is None:
            return container
        if not isinstance(model_data, dict):
            if (
                isinstance(model_data, Properties)
                and model_data.path == "ModelArtifacts.S3ModelArtifacts"
            ):
                # The service writes S3ModelArtifacts without a trailing "/".
                model_data = Join(on="", values=[model_data, "/"])
            elif not is_pipeline_variable(model_data) and not model_data.endswith("/"):
                model_data += "/"
            model_data = {
                "S3DataSource": {
                    "S3Uri": model_data,
                    "S3DataType": "S3Prefix",
                    "CompressionType": "None",
                }
            }
        return {"ModelDataSource": model_data, **container}

    @staticmethod
    def _training_job_arn_of(model_data) -> Optional[Properties]:
        """Return the ``TrainingJobArn`` property of the step whose output is ``model_data``."""
        if not isinstance(model_data, Properties) or model_data.path != (
            "ModelArtifacts.S3ModelArtifacts"
        ):
            return None
        step_properties = getattr(get_step(model_data), "properties", None)
        training_job_arn = getattr(step_properties, "TrainingJobArn", None)
        return training_job_arn if isinstance(training_job_arn, Properties) else None

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="model_builder.register")
    @runnable_by_pipeline
    def register(
        self,
        model_package_name: Optional[StrPipeVar] = None,
        model_package_group_name: Optional[StrPipeVar] = None,
        content_types: List[StrPipeVar] = None,
        response_types: List[StrPipeVar] = None,
        inference_instances: Optional[List[StrPipeVar]] = None,
        transform_instances: Optional[List[StrPipeVar]] = None,
        model_metrics: Optional[ModelMetrics] = None,
        metadata_properties: Optional[MetadataProperties] = None,
        marketplace_cert: bool = False,
        approval_status: Optional[StrPipeVar] = None,
        description: Optional[str] = None,
        drift_check_baselines: Optional[DriftCheckBaselines] = None,
        customer_metadata_properties: Optional[Dict[str, StrPipeVar]] = None,
        validation_specification: Optional[StrPipeVar] = None,
        domain: Optional[StrPipeVar] = None,
        task: Optional[StrPipeVar] = None,
        sample_payload_url: Optional[StrPipeVar] = None,
        nearest_model_name: Optional[StrPipeVar] = None,
        data_input_configuration: Optional[StrPipeVar] = None,
        skip_model_validation: Optional[StrPipeVar] = None,
        source_uri: Optional[StrPipeVar] = None,
        model_card: Optional[Union[ModelPackageModelCard, ModelCard]] = None,
        model_life_cycle: Optional[ModelLifeCycle] = None,
        accept_eula: Optional[bool] = None,
        model_type: Optional[JumpStartModelType] = None,
        tags: Optional[Tags] = None,
        base_model: Optional[CoreBaseModel] = None,
        model_package_registration_type: Optional[StrPipeVar] = None,
    ) -> Union[ModelPackage, ModelPackageGroup]:
        """Creates a model package for creating SageMaker models or listing on Marketplace.

        Args:
            content_types (list[str] or list[PipelineVariable]): The supported MIME types
                for the input data. When omitted, any value supplied to an earlier
                ``register()`` call is reused, otherwise it is left out of the request
                (default: None).
            response_types (list[str] or list[PipelineVariable]): The supported MIME types
                for the output data. When omitted, any value supplied to an earlier
                ``register()`` call is reused, otherwise it is left out of the request
                (default: None).
            inference_instances (list[str] or list[PipelineVariable]): A list of the instance
                types that are used to generate inferences in real-time (default: None).
            transform_instances (list[str] or list[PipelineVariable]): A list of the instance
                types on which a transformation job can be run or on which an endpoint can be
                deployed (default: None).
            model_package_name (str or PipelineVariable): Model Package name, exclusive to
                `model_package_group_name`, using `model_package_name` makes the Model Package
                un-versioned (default: None).
            model_package_group_name (str or PipelineVariable): Model Package Group name,
                exclusive to `model_package_name`, using `model_package_group_name` makes
                the Model Package versioned (default: None).
            model_metrics (ModelMetrics): ModelMetrics object (default: None).
            metadata_properties (MetadataProperties): MetadataProperties object (default: None).
            marketplace_cert (bool): A boolean value indicating if the Model Package is certified
                for AWS Marketplace (default: False).
            approval_status (str or PipelineVariable): Model Approval Status, values can be
                "Approved", "Rejected", or "PendingManualApproval"
                (default: "PendingManualApproval").
            description (str): Model Package description (default: None).
            drift_check_baselines (DriftCheckBaselines): DriftCheckBaselines object (default: None).
            customer_metadata_properties (dict[str, str] or dict[str, PipelineVariable]):
                A dictionary of key-value paired metadata properties (default: None).
            domain (str or PipelineVariable): Domain values can be "COMPUTER_VISION",
                "NATURAL_LANGUAGE_PROCESSING", "MACHINE_LEARNING" (default: None).
            task (str or PipelineVariable): Task values which are supported by Inference Recommender
                are "FILL_MASK", "IMAGE_CLASSIFICATION", "OBJECT_DETECTION", "TEXT_GENERATION",
                "IMAGE_SEGMENTATION", "CLASSIFICATION", "REGRESSION", "OTHER" (default: None).
            sample_payload_url (str or PipelineVariable): The S3 path where the sample
                payload is stored (default: None).
            nearest_model_name (str or PipelineVariable): Name of a pre-trained machine learning
                benchmarked by Amazon SageMaker Inference Recommender (default: None).
            data_input_configuration (str or PipelineVariable): Input object for the model
                (default: None).
            skip_model_validation (str or PipelineVariable): Indicates if you want to skip model
                validation. Values can be "All" or "None" (default: None).
            source_uri (str or PipelineVariable): The URI of the source for the model package
                (default: None).
            model_card (ModeCard or ModelPackageModelCard): document contains qualitative and
                quantitative information about a model (default: None).
            model_life_cycle (ModelLifeCycle): ModelLifeCycle object (default: None).
            accept_eula (bool): For models that require a Model Access Config, specify True or
                False to indicate whether model terms of use have been accepted (default: None).
            model_type (JumpStartModelType): Type of JumpStart model (default: None).
            tags (Optional[Tags]): Tags applied to the created model package. Merged with any
                tags already supplied via :meth:`add_tags` (default: None).
            base_model (sagemaker.core.shapes.shapes.BaseModel): The hub model the weights
                were fine-tuned from. When set, the package holds uncompressed weights for
                that model's hosting instead of a serving image. The weights are the first of
                the repacked model data, the uploaded model data and ``s3_model_data_url``
                that is set, given as the S3 folder of the weights or a ``ModelDataSource``
                dict; with none set, the package records only the base model. A trailing
                ``/`` is added to a string and to a training step's
                ``ModelArtifacts.S3ModelArtifacts``. Any other pipeline variable, including
                another step property, is used as given, so its value must end with ``/``.
                When the weights are a training step's
                ``ModelArtifacts.S3ModelArtifacts`` and ``customer_metadata_properties`` has
                no ``trainingJobArn``, that step's ``TrainingJobArn`` is added to it so the
                package is linked to the training job in lineage. Requires
                ``model_package_group_name`` or ``model_package_name``, and does not accept
                ``nearest_model_name`` or ``data_input_configuration`` (default: None).
            model_package_registration_type (str or PipelineVariable): "Logged" or
                "Registered". Defaults to "Logged" when ``base_model`` is set; otherwise it
                is left out of the request and the service registers the package as
                "Registered" (default: None).

        Returns:
            A `sagemaker.model.ModelPackage` instance or pipeline step arguments
            in case the Model instance is built with
            :class:`~sagemaker.workflow.pipeline_context.PipelineSession`

        Note:
            The following parameters are inherited from ModelBuilder.__init__ and do not need
            to be passed to register():
            - image_uri: Use self.image_uri (defined in __init__)
            - framework: Use self.framework (defined in __init__)
            - framework_version: Use self.framework_version (defined in __init__)
        """
        if content_types is not None:
            self.content_types = content_types

        if response_types is not None:
            self.response_types = response_types

        if base_model is not None and isinstance(self.model, BaseTrainer):
            # A serverful trainer's output is registered from the builder, so carry what the
            # trainer knows: its model package group (when none is passed) and the technique.
            if model_package_group_name is None and model_package_name is None:
                trainer_group = getattr(self.model, "model_package_group", None)
                model_package_group_name = (
                    trainer_group
                    if isinstance(trainer_group, str)
                    else getattr(trainer_group, "model_package_group_name", None)
                )
            technique = getattr(self.model, "_customization_technique", None)
            if isinstance(technique, str) and "technique" not in (
                customer_metadata_properties or {}
            ):
                customer_metadata_properties = {
                    **(customer_metadata_properties or {}),
                    "technique": technique,
                }

        if base_model is not None:
            if model_package_group_name is None and model_package_name is None:
                raise ValueError(
                    "register() with base_model needs a model_package_group_name or "
                    "model_package_name."
                )
            ignored = [
                name
                for name, value in (
                    ("nearest_model_name", nearest_model_name),
                    ("data_input_configuration", data_input_configuration),
                )
                if value is not None
            ]
            if ignored:
                raise ValueError(f"register() with base_model does not accept {ignored}.")

        if model_package_group_name is None and model_package_name is None:
            # If model package group and model package name is not set
            # then register to auto-generated model package group
            model_package_group_name = base_name_from_image(
                self.image_uri, default_base_name=ModelPackage.__name__
            )
        if base_model is not None:
            container_def = self._base_model_container_def(base_model)
            if model_package_registration_type is None:
                model_package_registration_type = "Logged"
            training_job_arn = self._training_job_arn_of(self._model_data_for_package())
            if training_job_arn is not None and "trainingJobArn" not in (
                customer_metadata_properties or {}
            ):
                customer_metadata_properties = {
                    **(customer_metadata_properties or {}),
                    "trainingJobArn": training_job_arn,
                }
        elif (
            model_package_group_name is not None
            and model_type is not JumpStartModelType.PROPRIETARY
        ):
            container_def = self._prepare_container_def()
            # Handle pipeline models with multiple containers
            if isinstance(container_def, list):
                container_def = update_container_with_inference_params(
                    framework=self.framework,
                    framework_version=self.framework_version,
                    nearest_model_name=nearest_model_name,
                    data_input_configuration=data_input_configuration,
                    container_list=container_def,
                )
            else:
                container_def = update_container_with_inference_params(
                    framework=self.framework,
                    framework_version=self.framework_version,
                    nearest_model_name=nearest_model_name,
                    data_input_configuration=data_input_configuration,
                    container_def=container_def,
                )
        else:
            container_def = {
                "Image": self.image_uri,
            }

            if isinstance(self.s3_model_data_url, dict):
                raise ValueError(
                    "Un-versioned SageMaker Model Package currently cannot be "
                    "created with ModelDataSource."
                )

            if self.s3_model_data_url is not None:
                container_def["ModelDataUrl"] = self.s3_model_data_url

        # Ensure container_def_list is always a list
        container_def_list = container_def if isinstance(container_def, list) else [container_def]

        if tags:
            self.add_tags(tags)
        tags = format_tags(self._tags)

        model_pkg_args = get_model_package_args(
            getattr(self, "content_types", None),
            getattr(self, "response_types", None),
            inference_instances=inference_instances,
            transform_instances=transform_instances,
            model_package_name=model_package_name,
            model_package_group_name=model_package_group_name,
            model_metrics=model_metrics,
            metadata_properties=metadata_properties,
            marketplace_cert=marketplace_cert,
            approval_status=approval_status,
            description=description,
            tags=tags,
            container_def_list=container_def_list,
            drift_check_baselines=drift_check_baselines,
            customer_metadata_properties=customer_metadata_properties,
            validation_specification=validation_specification,
            domain=domain,
            sample_payload_url=sample_payload_url,
            task=task,
            skip_model_validation=skip_model_validation,
            source_uri=source_uri,
            model_card=model_card,
            model_life_cycle=model_life_cycle,
            model_package_registration_type=model_package_registration_type,
        )

        model_package_response = create_model_package_from_containers(
            self.sagemaker_session, **model_pkg_args
        )

        if isinstance(self.sagemaker_session, PipelineSession):
            return

        # cannot return a ModelPackage object here as ModelPackage.get() needs model
        # package name, but versioned model package does not have a name
        logger.info(
            "ModelPackage created with model_package_arn=%s",
            model_package_response.get("ModelPackageArn"),
        )

        return model_package_response.get("ModelPackageArn")
