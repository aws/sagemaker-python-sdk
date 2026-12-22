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
"""Deploy APO's target endpoint from a JumpStart model (Decision 4, option A).

Used when ``optimize_prompt`` gets a JumpStart hub-content model ARN and no
``endpoint=``. The work is split by where ``sagemaker.serve`` can run:

* :func:`prepare_deploy` -- submit side, at ``start()``, before the pipeline
  launches. For the instance type and each backup instance type,
  ``ModelBuilder.from_jumpstart_config(...).build()`` resolves the JumpStart
  hosting config for that instance (serving image, model data, environment). The
  container definition is read back and that Model is deleted again: it is only the
  resolution artifact. Each container's context window is checked against what APO
  will send, so a window that is too small fails here, before anything is billed.
  The result is a plain-data ``deploy_spec`` that the pipeline carries to its steps.
* :func:`deploy_endpoint` -- pipeline setup step. The step image ships only
  boto3, so plain boto3 creates the Model(s), endpoint config and endpoint from
  ``deploy_spec`` and waits for InService. With backups, the endpoint config uses
  ``InstancePools`` (priority order) so SageMaker moves to the next instance type
  on an insufficient-capacity error; a backup whose container differs from the
  primary's (e.g. a different tensor-parallel degree) gets its own Model through
  ``ModelNameOverride``, as ``ModelBuilder.deploy(fallback_instance_types=...)`` does.
* :func:`delete_deployed` -- deletes the endpoint, endpoint config and every Model
  of the deployment, and only names this module created (``po-`` prefix).
  The cleanup step calls it, and so do the setup / evaluate steps when they fail
  (the cleanup step never runs then).
* :func:`sweep_stale` -- submit side, at the next ``start()``: deletes run-owned
  deployments a stopped / timed-out run left behind.

Every call here goes to the run's plane (design section 4): the SageMaker
control plane SDK setup picked (``ctx.sagemaker_endpoint_url``, else the default
client, which follows ``AWS_ENDPOINT_URL_SAGEMAKER``). The pipeline, the eval jobs
and the target endpoint all sit on that one plane; nothing is pinned to prod.
The endpoint itself is made by native ``ModelStep`` / ``EndpointConfigStep`` /
``EndpointStep`` steps, built from :func:`deploy_model_step_args`,
:func:`deploy_config_step_args` and :func:`deploy_endpoint_step_args`;
:func:`deploy_endpoint` is the plain-boto3 equivalent ``provision_target`` calls.
"""

from __future__ import absolute_import

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .tags import PROJECT_TAG
from .target import EndpointSource

_logger = logging.getLogger(__name__)

# Names the run deploys: ``po-<run id>`` (a run id already reading ``po-...`` is used
# as is).
DEPLOY_PREFIX = "po-"
DEPLOY_PREFIXES = (DEPLOY_PREFIX,)
OWNED_TAG = "apo-skeleton-owned"  # historical name; resources of earlier runs carry it
RUN_ID_TAG = "apo-run-id"
PIPELINE_TAG = "apo-pipeline"
# On a deployment the caller keeps (cleanup_after_run=False): the sweep leaves it.
KEEP_TAG = "apo-keep-endpoint"
MAX_INSTANCE_POOLS = 5  # SageMaker's InstancePools cap
# What APO sends the target as maxTokens when the job's inferenceConfig has none
# (observed on run po-efd330d1: every row was rejected with max_tokens=8192).
APO_DEFAULT_TARGET_MAX_TOKENS = 8192
# Room for the prompt itself: APO's rewrites grow the prompt (a winning rewrite in
# APO job 14ce1a84edab was ~1,300 tokens), and each row adds its question.
PROMPT_TOKEN_BUDGET = 4096
# Container environment keys that carry the served context window (LMI/vLLM, TGI).
_CONTEXT_ENV_KEYS = (
    "OPTION_MAX_MODEL_LEN",
    "MAX_TOTAL_TOKENS",
    "SM_SGLANG_CONTEXT_LENGTH",
    "SM_VLLM_MAX_MODEL_LEN",
)
# Production-variant settings ModelBuilder resolves from the JumpStart spec, carried
# so the boto3 endpoint config matches what ``ModelBuilder.deploy`` would create.
_VARIANT_ATTRS = (
    ("model_data_download_timeout", "ModelDataDownloadTimeoutInSeconds"),
    ("container_startup_health_check_timeout", "ContainerStartupHealthCheckTimeoutInSeconds"),
    ("volume_size", "VolumeSizeInGB"),
    ("inference_ami_version", "InferenceAmiVersion"),
)
_HUB_MODEL_ARN = re.compile(
    r"^arn:aws[a-z-]*:sagemaker:[^:]+:[^:]*:hub-content/([^/]+)/Model/([^/]+)/([^/]+)$"
)
_MODEL_PACKAGE_ARN = re.compile(r"^arn:aws[a-z-]*:sagemaker:[^:]+:\d{12}:model-package/.+$")
# from_model_package: the endpoint has no model of its own; one inference component
# serves the package (not live-tested).
PACKAGE_KIND = "model_package"
COMPONENT_COPY_COUNT = 1
COMPONENT_MIN_MEMORY_MB = 1024
ROUTING_STRATEGY = "LEAST_OUTSTANDING_REQUESTS"  # SageMaker's default routing
# Accelerators per instance size, for the component's compute requirements; an
# instance not listed sends no accelerator count (SageMaker then decides).
_ACCELERATORS = {
    "xlarge": 1,
    "2xlarge": 1,
    "4xlarge": 1,
    "8xlarge": 1,
    "16xlarge": 1,
    "12xlarge": 4,
    "24xlarge": 4,
    "48xlarge": 8,
}
_GPU_FAMILIES = ("g4dn", "g5", "g6", "g6e")
_EIGHT_GPU = ("p4d.24xlarge", "p4de.24xlarge", "p5.48xlarge", "p5e.48xlarge")
_NOT_FOUND = ("Could not find", "does not exist")
_NOT_FOUND_CODES = ("ValidationException", "ResourceNotFound", "ResourceNotFoundException")


def _is_not_found(exc) -> bool:
    """True when ``exc`` is the service saying the resource does not exist.

    SageMaker reports a missing endpoint / config / model as a ``ValidationException``
    whose message says "Could not find ..." (``DescribeProject``: "... does not
    exist."); some planes use ``ResourceNotFound``. We check the ``ClientError`` code
    AND the message, so an unrelated validation error (or a message wording change on
    its own) is not mistaken for "already gone".
    """
    error = (getattr(exc, "response", None) or {}).get("Error") or {}
    code, message = error.get("Code"), str(error.get("Message") or exc)
    if code in ("ResourceNotFound", "ResourceNotFoundException"):
        return True
    return code in _NOT_FOUND_CODES and any(text in message for text in _NOT_FOUND)


def parse_hub_model_arn(model) -> Optional[Tuple[str, str, str]]:
    """``(hub_name, model_id, version)`` for a hub-content Model ARN, else None."""
    match = _HUB_MODEL_ARN.match(str(model or ""))
    return match.groups() if match else None


def is_model_package_arn(model) -> bool:
    """True for a SageMaker model package ARN (``from_model_package``)."""
    return bool(_MODEL_PACKAGE_ARN.match(str(model or "")))


def needs_deploy(ctx) -> bool:
    """True when the run must deploy its own target: a hub model or a model package, and no endpoint."""
    model = getattr(ctx, "model", None)
    return bool(parse_hub_model_arn(model) or is_model_package_arn(model)) and not getattr(
        ctx, "endpoint_name", None
    )


def is_package_deploy(ctx) -> bool:
    """True when the run deploys a model package behind one inference component."""
    return needs_deploy(ctx) and is_model_package_arn(ctx.model)


def deploy_name(run_id) -> str:
    """Endpoint / endpoint-config / Model name for a run: ``po-<run id>``.

    A run id that already starts with ``po-`` is not prefixed twice (SageMaker caps names at 63).
    """
    rid = str(run_id or "run").lower()
    return (rid if rid.startswith(DEPLOY_PREFIX) else DEPLOY_PREFIX + rid)[:63]


def is_deploy_name(name) -> bool:
    """True for a name this module deploys under (``po-`` prefix)."""
    return str(name or "").startswith(DEPLOY_PREFIXES)


def _with_suffix(base: str, suffix: str) -> str:
    """``base-suffix`` within SageMaker's 63-character name cap (the suffix is kept)."""
    return "%s-%s" % (base[: 62 - len(suffix)], suffix)


def instance_marker(instance_type: str) -> str:
    """``ml.g5.12xlarge`` -> ``g5-12xlarge`` (name-safe)."""
    return re.sub(r"[^a-z0-9]+", "-", instance_type.lower().replace("ml.", "", 1)).strip("-")


def plane_sagemaker_client(region: str, endpoint_url: Optional[str] = None, source=None):
    """A SageMaker client on the run's plane.

    ``endpoint_url`` is SDK setup's plane URL; ``None`` gives the default client,
    which follows ``AWS_ENDPOINT_URL_SAGEMAKER`` (set in every step container).
    ``source`` (a run context or a SageMaker Session) supplies the caller's boto
    session (D10); without one the default session is used.
    """
    from .aws_clients import client

    return client(source, "sagemaker", region, endpoint_url=endpoint_url)


def _ctx_client(ctx, sagemaker_client=None):
    """The caller's client, else one on the run's plane (from the run's session)."""
    if sagemaker_client is not None:
        return sagemaker_client
    return plane_sagemaker_client(
        ctx.region or "us-west-2", getattr(ctx, "sagemaker_endpoint_url", None), ctx
    )


def required_context_tokens(ctx) -> int:
    """Smallest served context window that fits what APO will send the target."""
    if getattr(ctx, "max_tokens", None) is not None:
        answer_cap = int(ctx.max_tokens)
    else:
        answer_cap = APO_DEFAULT_TARGET_MAX_TOKENS
    return answer_cap + PROMPT_TOKEN_BUDGET


def context_window(environment: Optional[Dict[str, str]]) -> Optional[int]:
    """The served context window a container's environment declares, if any.

    When several keys are set, the smallest wins: the tightest limit is what the
    server enforces. A value that is not an integer is ignored.
    """
    windows = []
    for key in _CONTEXT_ENV_KEYS:
        value = (environment or {}).get(key)
        if value in (None, ""):
            continue
        try:
            windows.append(int(value))
        except (TypeError, ValueError):
            continue
    return min(windows) if windows else None


def hosting_specs(hub_model_arn: str, region: str):
    """The JumpStart model specs of a hub model ARN (hosting configs live on them)."""
    from sagemaker.core.jumpstart.accessors import JumpStartModelsAccessor

    _hub, model_id, version = parse_hub_model_arn(hub_model_arn)
    try:
        return JumpStartModelsAccessor.get_model_specs(
            region=region, model_id=model_id, version=version or "*"
        )
    except Exception as exc:  # noqa: BLE001 -- name what could not be read
        raise RuntimeError(
            "[PySDK Error] could not read the JumpStart specs of %s %s in %s: %r"
            % (model_id, version, region, exc)
        )


def check_hosting_config(
    specs, model_id: str, config_name: Optional[str], instance_type: Optional[str] = None
) -> None:
    """Refuse a hosting config name the model lacks, or an instance it does not support.

    JumpStart itself only logs "Overriding instance type" for the second case, so a
    named config is checked here, before any Model is created. No name: nothing to check.
    """
    if not config_name:
        return
    configs = getattr(getattr(specs, "inference_configs", None), "configs", None) or {}
    if config_name not in configs:
        raise ValueError(
            "[PySDK Error] %s has no hosting config %r (%s)"
            % (
                model_id,
                config_name,
                (
                    ("valid hosting_config_name values: " + ", ".join(sorted(configs)))
                    if configs
                    else "this model has no named hosting configs"
                ),
            )
        )
    if not instance_type:
        return
    try:
        resolved = configs[config_name].resolved_config or {}
    except Exception as exc:  # noqa: BLE001 -- a malformed config is not silently accepted
        raise ValueError(
            "[PySDK Error] hosting config %r of %s cannot be resolved: %r"
            % (config_name, model_id, exc)
        )
    supported = list(resolved.get("supported_inference_instance_types") or [])
    if not supported:
        # The config lists none: the spec-level list applies.
        supported = list(getattr(specs, "supported_inference_instance_types", None) or [])
    if not supported:
        _logger.warning(
            "hosting config %r of %s lists no supported instance types; %r is not checked",
            config_name,
            model_id,
            instance_type,
        )
    elif instance_type not in supported:
        raise ValueError(
            "[PySDK Error] hosting config %r of %s does not support instance type %r "
            "(supported: %s)" % (config_name, model_id, instance_type, ", ".join(sorted(supported)))
        )


def default_instance_type(model_id: str, version: Optional[str], config_name, region) -> str:
    """The instance type the JumpStart spec defaults to.

    With no ``config_name`` this is the top-ranked inference config's default: the
    spec's base fields are that config, resolved. With one, that config's default.
    """
    from sagemaker.core.jumpstart.accessors import JumpStartModelsAccessor

    specs = JumpStartModelsAccessor.get_model_specs(
        region=region, model_id=model_id, version=version or "*"
    )
    if config_name:
        check_hosting_config(specs, model_id, config_name)
        configs = specs.inference_configs.configs
        resolved = configs[config_name].resolved_config or {}
        if resolved.get("default_inference_instance_type"):
            return resolved["default_inference_instance_type"]
    if not getattr(specs, "default_inference_instance_type", None):
        raise ValueError(
            "[PySDK Error] %s has no default instance type; pass deploy_instance_type=" % model_id
        )
    return specs.default_inference_instance_type


def _jumpstart_model_builder(ctx, model_id, version, config_name, instance_type, role):
    try:
        from sagemaker.core.jumpstart.configs import JumpStartConfig
        from sagemaker.core.training.configs import Compute
        from sagemaker.serve import ModelBuilder
    except ImportError as exc:
        raise RuntimeError(
            "[PySDK Error] deploying the APO target needs ModelBuilder (sagemaker.serve), "
            "which is not importable here (%r). The target is prepared on the submit side "
            "at start(); pass deploy_spec= when rebuilding a run elsewhere." % exc
        )
    return ModelBuilder.from_jumpstart_config(
        jumpstart_config=JumpStartConfig(
            model_id=model_id,
            model_version=version,
            inference_config_name=config_name,
            accept_eula=bool(getattr(ctx, "deploy_accept_eula", False)),
        ),
        compute=Compute(instance_type=instance_type, instance_count=1),
        role_arn=role,
        **_session_kwargs(ctx),
    )


def _session_kwargs(ctx) -> Dict[str, Any]:
    """``sagemaker_session=`` for ModelBuilder when the run has the caller's (D10)."""
    session = getattr(ctx, "sagemaker_session", None)
    return {"sagemaker_session": session} if session is not None else {}


def _describe_model(name: str, region: str, client=None, endpoint_url=None):
    """Describe the Model ``build()`` created, on the run's plane (no prod first)."""
    client = client or plane_sagemaker_client(region, endpoint_url)
    try:
        return client.describe_model(ModelName=name), client
    except Exception as exc:  # noqa: BLE001 -- name what went wrong
        raise RuntimeError(
            "[PySDK Error] ModelBuilder.build() created %s, but the run's plane does not "
            "describe it: %r" % (name, exc)
        )


def _resolve_container(builder, resolve_name, region, sagemaker_client, endpoint_url=None):
    """Build a throwaway Model with ``builder`` and return ``(describe_model, container)``.

    The Model is deleted again (it is only the resolution artifact).
    """
    builder.build(model_name=resolve_name)
    desc, client = _describe_model(resolve_name, region, sagemaker_client, endpoint_url)
    try:
        container = desc.get("PrimaryContainer") or (desc.get("Containers") or [None])[0]
        if not container:
            raise RuntimeError("[PySDK Error] ModelBuilder.build() produced no container")
        return desc, container
    finally:
        try:
            client.delete_model(ModelName=resolve_name)
        except Exception as exc:  # noqa: BLE001 -- a stray Model costs nothing
            _logger.warning("PROVISIONING_TARGET: could not delete %s: %r", resolve_name, exc)


def _too_small(model_id, instance_type, window, need) -> str:
    return (
        "%s on %s serves a %d-token context window; APO needs at least %d (%d for the "
        "answer + %d for the prompt)"
        % (model_id, instance_type, window, need, need - PROMPT_TOKEN_BUDGET, PROMPT_TOKEN_BUDGET)
    )


def prepare_deploy(
    ctx,
    model_builder=None,
    sagemaker_client=None,
    builder_factory: Optional[Callable[[str], Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Submit side: resolve the target's hosting config(s) and check each context window.

    Returns None (and does nothing) unless :func:`needs_deploy` and not offline.
    Returns the existing ``ctx.deploy_spec`` when already prepared, so a resumed
    launch resolves nothing twice. A backup instance type whose window is too small,
    or that cannot be resolved, is dropped with a warning; the primary failing the
    check is an error. ``model_builder`` (primary), ``builder_factory`` (instance
    type -> builder, for backups) and ``sagemaker_client`` are test seams.
    """
    if getattr(ctx, "offline", False) or not needs_deploy(ctx):
        return None
    if getattr(ctx, "deploy_spec", None):
        return ctx.deploy_spec
    if is_package_deploy(ctx):
        return prepare_package_deploy(ctx, sagemaker_client, model_builder)
    _hub, model_id, version = parse_hub_model_arn(ctx.model)
    region = ctx.region or "us-west-2"
    role = getattr(ctx, "deploy_role", None) or ctx.role
    if not role:
        raise ValueError(
            "[PySDK Error] deploying the APO target needs deploy_role= (the execution "
            "role the endpoint's Model runs as)"
        )
    config_name = getattr(ctx, "deploy_config_name", None)
    if config_name:
        # Before any Model is built: an unknown name or an unsupported instance type.
        check_hosting_config(
            hosting_specs(ctx.model, region),
            model_id,
            config_name,
            getattr(ctx, "deploy_instance_type", None),
        )
    instance_type = getattr(ctx, "deploy_instance_type", None) or default_instance_type(
        model_id, version, config_name, region
    )
    backups = []
    for fallback in getattr(ctx, "deploy_fallback_instance_types", None) or []:
        if fallback != instance_type and fallback not in backups:
            backups.append(fallback)
    if len(backups) > MAX_INSTANCE_POOLS - 1:
        raise ValueError(
            "[PySDK Error] at most %d deploy_fallback_instance_types (SageMaker allows %d "
            "instance pools)" % (MAX_INSTANCE_POOLS - 1, MAX_INSTANCE_POOLS)
        )
    if builder_factory is None:

        def builder_factory(itype):
            return _jumpstart_model_builder(ctx, model_id, version, config_name, itype, role)

    name = deploy_name(ctx.run_id)
    need = required_context_tokens(ctx)
    resolve_base = _with_suffix(name, "r")  # never a name the pipeline creates

    builder = model_builder if model_builder is not None else builder_factory(instance_type)
    plane = getattr(ctx, "sagemaker_endpoint_url", None)
    sagemaker_client = _ctx_client(ctx, sagemaker_client)  # the caller's session (D10)
    desc, container = _resolve_container(builder, resolve_base, region, sagemaker_client, plane)
    window = context_window(container.get("Environment"))
    if window is not None and window < need:
        raise ValueError(
            "[PySDK Error] %s. Leave hosting_config_name unset (the top-ranked config) or "
            "pick a config / instance with a larger window."
            % _too_small(model_id, instance_type, window, need)
        )
    if window is None:
        # Debug, not warning: most hub documents list no window, and a modern model's
        # window is far above what APO needs, so a warning here is almost always noise
        # that callers relay to users. A declared window that is too small still raises.
        _logger.debug(
            "PROVISIONING_TARGET: %s declares no context window (%s); APO may exceed the "
            "endpoint's limit",
            model_id,
            "/".join(_CONTEXT_ENV_KEYS),
        )

    fallbacks = []
    for fallback in backups:
        marker = instance_marker(fallback)
        try:
            _fdesc, fcontainer = _resolve_container(
                builder_factory(fallback),
                _with_suffix(resolve_base, marker),
                region,
                sagemaker_client,
                plane,
            )
        except Exception as exc:  # noqa: BLE001 -- a backup is optional
            _logger.warning("PROVISIONING_TARGET: dropping backup %s: %r", fallback, exc)
            continue
        fwindow = context_window(fcontainer.get("Environment"))
        if fwindow is not None and fwindow < need:
            _logger.warning(
                "PROVISIONING_TARGET: dropping backup %s: %s",
                fallback,
                _too_small(model_id, fallback, fwindow, need),
            )
            continue
        same = fcontainer.get("Image") == container.get("Image") and (
            fcontainer.get("Environment") or {}
        ) == (container.get("Environment") or {})
        fallbacks.append(
            {
                "instance_type": fallback,
                # None => the pool serves the primary Model (same container).
                "model_name": None if same else _with_suffix(name, marker),
                "primary_container": None if same else fcontainer,
                "context_window": fwindow,
            }
        )

    variant = {}
    for attr, key in _VARIANT_ATTRS:
        value = getattr(builder, attr, None)
        if value:
            variant[key] = value
    ctx.deploy_spec = {
        "name": name,
        "model_id": model_id,
        "model_version": version,
        "config_name": config_name,
        "instance_type": instance_type,
        "execution_role_arn": desc.get("ExecutionRoleArn") or role,
        "primary_container": container,
        "enable_network_isolation": bool(desc.get("EnableNetworkIsolation", False)),
        "variant": variant,
        "context_window": window,
        "fallbacks": fallbacks,
        "provision_timeout_s": getattr(ctx, "deploy_provision_timeout_s", None),
    }
    _logger.info(
        "PROVISIONING_TARGET: will deploy %s %s as %s on %s (window %s)%s; need %d",
        model_id,
        version,
        name,
        instance_type,
        window,
        "".join(
            ", then %s (window %s)" % (f["instance_type"], f["context_window"]) for f in fallbacks
        ),
        need,
    )
    return ctx.deploy_spec


def accelerator_count(instance_type: str) -> Optional[int]:
    """The GPU count of a common GPU instance type, else None (not sent)."""
    itype = str(instance_type or "").replace("ml.", "", 1)
    if itype in _EIGHT_GPU:
        return 8
    family, _, size = itype.partition(".")
    if family in _GPU_FAMILIES:
        return _ACCELERATORS.get(size)
    return None


def component_compute(instance_type: str) -> Dict[str, Any]:
    """The inference component's ``ComputeResourceRequirements`` (the whole instance)."""
    compute: Dict[str, Any] = {"MinMemoryRequiredInMb": COMPONENT_MIN_MEMORY_MB}
    gpus = accelerator_count(instance_type)
    if gpus:
        compute["NumberOfAcceleratorDevicesRequired"] = gpus
    return compute


PUBLIC_HUB = "SageMakerPublicHub"


def _package_base_model(desc: Dict[str, Any]) -> Dict[str, Any]:
    """``BaseModel`` of a package's first inference container ({} for none)."""
    containers = (desc.get("InferenceSpecification") or {}).get("Containers") or []
    return (containers[0].get("BaseModel") if containers else None) or {}


def _hub_document(sm, base_model: Dict[str, Any]) -> Dict[str, Any]:
    """The base model's public hub content document, else {} (logged)."""
    name = base_model.get("HubContentName")
    if not name:
        return {}
    kwargs = {"HubName": PUBLIC_HUB, "HubContentType": "Model", "HubContentName": name}
    if base_model.get("HubContentVersion"):
        kwargs["HubContentVersion"] = base_model["HubContentVersion"]
    try:
        return json.loads(sm.describe_hub_content(**kwargs).get("HubContentDocument") or "{}")
    except Exception as exc:  # noqa: BLE001 -- only a default is lost
        _logger.warning("PROVISIONING_TARGET: could not read hub content %s: %r", name, exc)
        return {}


def recipe_hosting_instance_types(doc: Dict[str, Any], recipe_name: Optional[str]) -> List[str]:
    """Instance types the base model publishes for ``recipe_name``, ``Default`` profile first.

    They come from its recipe's ``HostingConfigs``, else the top-level ones. This is what
    ``ModelBuilder`` reads for a fine-tuned package.
    """
    configs = []
    for recipe in doc.get("RecipeCollection") or []:
        if recipe.get("Name") == recipe_name:
            configs = recipe.get("HostingConfigs") or []
            break
    configs = configs or doc.get("HostingConfigs") or []
    ordered = [c for c in configs if c.get("Profile") == "Default"]
    ordered += [c for c in configs if c.get("Profile") != "Default"]
    types: List[str] = []
    for cfg in ordered:
        itype = (
            cfg.get("InstanceType")
            or cfg.get("DefaultInstanceType")
            or min(cfg.get("SupportedInstanceTypes") or [], default=None)
        )
        if itype and itype not in types:
            types.append(itype)
    return types


def _package_instance_type(sm, package_arn: str, desc: Optional[Dict[str, Any]] = None) -> str:
    """The instance type a package deploys on when the caller names none.

    In order: the first realtime type the package lists; the base model's recipe
    hosting types (a fine-tuned package lists none); the hub content's
    ``DefaultInferenceInstanceType``.
    """
    if desc is None:
        desc = sm.describe_model_package(ModelPackageName=package_arn)
    spec = desc.get("InferenceSpecification") or {}
    types = spec.get("SupportedRealtimeInferenceInstanceTypes") or []
    if types:
        return types[0]
    base_model = _package_base_model(desc)
    doc = _hub_document(sm, base_model)
    types = recipe_hosting_instance_types(doc, base_model.get("RecipeName"))
    if types:
        _logger.info(
            "PROVISIONING_TARGET: %s lists no instance type; using %s, the first hosting "
            "type of recipe %s (%s)",
            package_arn,
            types[0],
            base_model.get("RecipeName"),
            ", ".join(types),
        )
        return types[0]
    if doc.get("DefaultInferenceInstanceType"):
        return doc["DefaultInferenceInstanceType"]
    raise ValueError(
        "[PySDK Error] model package %s lists no realtime instance type, and its base "
        "model publishes no hosting instance type; pass "
        "from_model_package(..., instance_type=...)" % package_arn
    )


def package_deploy_spec(
    ctx,
    instance_type: str,
    role: str,
    container: Dict[str, Any],
    enable_network_isolation: bool = False,
) -> Dict[str, Any]:
    """The deploy spec of a model package.

    A ``Model`` with the package's resolved ``container`` (image, model data, environment), an
    endpoint config with no model (inference components), and one component of one copy.
    """
    name = deploy_name(ctx.run_id)
    return {
        "kind": PACKAGE_KIND,
        "name": name,
        "model_package_arn": ctx.model,
        "instance_type": instance_type,
        "execution_role_arn": role,
        "primary_container": dict(container),
        "enable_network_isolation": bool(enable_network_isolation),
        "variant": {},
        "fallbacks": [],
        "component": {
            "name": name,
            "copy_count": COMPONENT_COPY_COUNT,
            "compute": component_compute(instance_type),
        },
        "provision_timeout_s": getattr(ctx, "deploy_provision_timeout_s", None),
    }


def _is_lora_adapter(container: Dict[str, Any]) -> bool:
    """A LoRA package whose artifacts are an adapter (not merged weights).

    This is the case ``ModelBuilder`` serves as a base component + an adapter component.
    """
    recipe = str((container.get("BaseModel") or {}).get("RecipeName") or "")
    return "lora" in recipe.lower() and container.get("IsCheckpoint") is not False


def describe_deployable_package(sm, package_arn: str) -> Dict[str, Any]:
    """``DescribeModelPackage``, rejecting at submit a package the run cannot deploy.

    This fails at submit instead of inside the pipeline.
    """
    try:
        desc = sm.describe_model_package(ModelPackageName=package_arn)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "[PySDK Error] cannot describe model package %s: %s" % (package_arn, exc)
        ) from exc
    containers = (desc.get("InferenceSpecification") or {}).get("Containers") or []
    if not containers:
        raise ValueError(
            "[PySDK Error] model package %s has no inference container to deploy" % package_arn
        )
    container = containers[0]
    if len(containers) > 1:
        raise ValueError(
            "[PySDK Error] model package %s has %d inference containers; from_model_package "
            "deploys a single-container package" % (package_arn, len(containers))
        )
    if _is_lora_adapter(container):
        raise ValueError(
            "[PySDK Error] model package %s is a LoRA adapter checkpoint (recipe %s), which "
            "is served as a base-model inference component plus an adapter component. "
            "from_model_package does not support that yet; deploy it with ModelBuilder and "
            "pass from_endpoint(endpoint, inference_component=<adapter component>), or use a "
            "package with merged weights." % (package_arn, container["BaseModel"].get("RecipeName"))
        )
    if not container.get("BaseModel"):
        if not container.get("Image"):
            raise ValueError(
                "[PySDK Error] model package %s has neither a container image nor a base "
                "model to resolve one from" % package_arn
            )
        status = desc.get("ModelApprovalStatus")
        if status != "Approved":
            raise ValueError(
                "[PySDK Error] model package %s is %s; SageMaker creates a Model only from an "
                "Approved package. Approve it first." % (package_arn, status or "not approved")
            )
    return desc


# Container environment keys that carry the GPUs a model is sharded over (LMI/vLLM, TGI).
_TP_ENV_KEYS = ("OPTION_TENSOR_PARALLEL_DEGREE", "TENSOR_PARALLEL_DEGREE", "SM_NUM_GPUS")


def _positive_int(value) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None  # e.g. "max", or an Unassigned shape field
    return number if number > 0 else None


def required_accelerators(container: Dict[str, Any], builder=None) -> Optional[int]:
    """The GPU count the resolved model needs.

    It is its tensor-parallel degree, or ModelBuilder's compute requirements, whichever is larger;
    None when neither says.
    """
    env = (container or {}).get("Environment") or {}
    needs = [n for n in (_positive_int(env.get(key)) for key in _TP_ENV_KEYS) if n]
    requirements = getattr(builder, "_cached_compute_requirements", None)
    from_builder = _positive_int(
        getattr(requirements, "number_of_accelerator_devices_required", None)
    )
    if from_builder:
        needs.append(from_builder)
    return max(needs) if needs else None


def check_accelerators(model: str, instance_type: str, need: Optional[int]) -> None:
    """Reject at submit an instance type with fewer GPUs than the model is sharded over.

    Otherwise the inference component would only fail when its container starts.
    """
    if not need:
        return
    gpus = accelerator_count(instance_type)
    if gpus is None:
        _logger.warning(
            "PROVISIONING_TARGET: %s needs %d GPU(s); the GPU count of %s is unknown here",
            model,
            need,
            instance_type,
        )
        return
    if gpus < need:
        raise ValueError(
            "[PySDK Error] %s is served with tensor parallel degree %d (needs %d GPUs), but "
            "%s has %d GPU(s). Pass from_model_package(..., instance_type=...) with at least "
            "%d GPUs." % (model, need, need, instance_type, gpus, need)
        )


def _package_model_builder(ctx, instance_type: str, role: str):
    """``ModelBuilder(model=ModelPackage)``, for a (fine-tuned) package.

    It resolves the package's serving image, model data and environment from its base model's recipe
    hosting config.
    """
    try:
        from sagemaker.core.resources import ModelPackage
        from sagemaker.serve import ModelBuilder
    except ImportError as exc:
        raise RuntimeError(
            "[PySDK Error] deploying a model package needs ModelBuilder (sagemaker.serve), "
            "which is not importable here (%r). The target is prepared on the submit side "
            "at start(); pass deploy_spec= when rebuilding a run elsewhere." % exc
        )
    get_kwargs = {"model_package_name": ctx.model}
    if getattr(ctx, "region", None):
        get_kwargs["region"] = ctx.region
    boto_session = getattr(getattr(ctx, "sagemaker_session", None), "boto_session", None)
    if boto_session is not None:
        get_kwargs["session"] = boto_session
    return ModelBuilder(
        model=ModelPackage.get(**get_kwargs),
        role_arn=role,
        instance_type=instance_type,
        **_session_kwargs(ctx),
    )


def prepare_package_deploy(ctx, sagemaker_client=None, model_builder=None) -> Dict[str, Any]:
    """Submit side for ``from_model_package``: pick the instance type and the role.

    Also resolve the package's container.

    ``CreateModel(PrimaryContainer={"ModelPackageName": arn})`` only works for an
    Approved package that has an ``Image``; a fine-tuned package has no image (and is
    often only ``Logged``). So, as for a hub model, ``ModelBuilder(model=ModelPackage)``
    builds a throwaway Model whose container (image, model data, environment) the
    pipeline's ``Model`` step then creates. ``model_builder`` is a test seam.
    """
    role = getattr(ctx, "deploy_role", None) or ctx.role
    if not role:
        raise ValueError(
            "[PySDK Error] deploying the model package needs model_execution_role (the "
            "role the endpoint's Model runs as)"
        )
    sm = _ctx_client(ctx, sagemaker_client)
    package = describe_deployable_package(sm, ctx.model)
    instance_type = getattr(ctx, "deploy_instance_type", None)
    if not instance_type:
        instance_type = _package_instance_type(sm, ctx.model, package)
    if not _package_base_model(package):
        # A package with its own image (not a fine-tune): CreateModel resolves it.
        ctx.deploy_spec = package_deploy_spec(
            ctx, instance_type, role, {"ModelPackageName": ctx.model}
        )
        _log_package_deploy(ctx, instance_type)
        return ctx.deploy_spec
    try:
        builder = model_builder
        if builder is None:
            builder = _package_model_builder(ctx, instance_type, role)
        desc, container = _resolve_container(
            builder,
            _with_suffix(deploy_name(ctx.run_id), "r"),  # never a name the pipeline creates
            ctx.region or "us-west-2",
            sm,
            getattr(ctx, "sagemaker_endpoint_url", None),
        )
    except Exception as exc:  # noqa: BLE001 -- fail at submit, naming the package
        if str(exc).startswith("[PySDK Error]"):
            raise
        raise ValueError(
            "[PySDK Error] could not resolve a serving container for model package %s on %s "
            "(ModelBuilder): %s" % (ctx.model, instance_type, exc)
        ) from exc
    check_accelerators(ctx.model, instance_type, required_accelerators(container, builder))
    ctx.deploy_spec = package_deploy_spec(
        ctx,
        instance_type,
        desc.get("ExecutionRoleArn") or role,
        container,
        enable_network_isolation=desc.get("EnableNetworkIsolation", False),
    )
    _log_package_deploy(ctx, instance_type)
    return ctx.deploy_spec


def _log_package_deploy(ctx, instance_type: str) -> None:
    _logger.info(
        "PROVISIONING_TARGET: will deploy model package %s as %s on %s (one inference "
        "component, image %s)",
        ctx.model,
        ctx.deploy_spec["name"],
        instance_type,
        ctx.deploy_spec["primary_container"].get("Image") or "from the package",
    )


def _is_package_spec(spec: Optional[Dict[str, Any]]) -> bool:
    return bool(spec) and spec.get("kind") == PACKAGE_KIND


def spec_model_names(spec: Optional[Dict[str, Any]]) -> List[str]:
    """Every Model name a deployment spec creates (primary first)."""
    if not spec or not spec.get("name"):
        return []
    names = [spec["name"]]
    for fallback in spec.get("fallbacks") or []:
        if fallback.get("model_name") and fallback["model_name"] not in names:
            names.append(fallback["model_name"])
    return names


def owned_tags(ctx) -> List[Dict[str, str]]:
    """Tags on every resource this module creates.

    They are the cleanup ownership marker, then the project and caller tags.
    """
    tags = [{"Key": OWNED_TAG, "Value": "true"}]
    if ctx.run_id:
        tags.append({"Key": RUN_ID_TAG, "Value": str(ctx.run_id)})
    pipeline = (getattr(ctx, "deploy_spec", None) or {}).get("pipeline_name")
    if pipeline:
        tags.append({"Key": PIPELINE_TAG, "Value": str(pipeline)[:256]})
    if not getattr(ctx, "cleanup_after_run", True):
        tags.append({"Key": KEEP_TAG, "Value": "true"})
    from .tags import run_tags

    return tags + run_tags(ctx)  # sagemaker:project-id + the caller's tags (S17)


def _exists(describe, **kwargs) -> bool:
    try:
        describe(**kwargs)
        return True
    except Exception as exc:  # noqa: BLE001
        if _is_not_found(exc):
            return False
        raise


def _endpoint_status(sm, name) -> Optional[str]:
    try:
        return sm.describe_endpoint(EndpointName=name).get("EndpointStatus")
    except Exception as exc:  # noqa: BLE001
        if _is_not_found(exc):
            return None
        raise


def _production_variant(spec) -> Dict[str, Any]:
    if _is_package_spec(spec):
        # Managed by inference components: no model on the variant.
        return {
            "VariantName": "AllTraffic",
            "InstanceType": spec["instance_type"],
            "InitialInstanceCount": 1,
            "RoutingConfig": {"RoutingStrategy": ROUTING_STRATEGY},
        }
    variant = {"VariantName": "AllTraffic", "ModelName": spec["name"], "InitialInstanceCount": 1}
    fallbacks = spec.get("fallbacks") or []
    if fallbacks:
        pools = [{"InstanceType": spec["instance_type"], "Priority": 1}]
        for priority, fallback in enumerate(fallbacks, start=2):
            pool = {"InstanceType": fallback["instance_type"], "Priority": priority}
            if fallback.get("model_name"):
                pool["ModelNameOverride"] = fallback["model_name"]
            pools.append(pool)
        variant["InstancePools"] = pools  # InstanceType is omitted with pools
        if spec.get("provision_timeout_s"):
            variant["VariantInstanceProvisionTimeoutInSeconds"] = int(spec["provision_timeout_s"])
    else:
        variant["InstanceType"] = spec["instance_type"]
    variant.update(spec.get("variant") or {})
    return variant


EXECUTION_TAG = "apo-execution-arn"


class _StepModel:
    """The model handle ``ModelStep`` expects on captured ``create_model`` args."""

    def __init__(self, sagemaker_session):
        self.sagemaker_session = sagemaker_session


def pipeline_owned_tags(ctx) -> List[Dict[str, Any]]:
    """``owned_tags`` plus the execution ARN, resolved by the service at run time.

    The sweep reads that tag to tell whether the run that made a resource is over.
    """
    from sagemaker.core.workflow.execution_variables import ExecutionVariables

    return owned_tags(ctx) + [
        {"Key": EXECUTION_TAG, "Value": ExecutionVariables.PIPELINE_EXECUTION_ARN}
    ]


def _spec(ctx):
    if not getattr(ctx, "deploy_spec", None):
        raise ValueError("[PySDK Error] the deploy steps need ctx.deploy_spec (prepare_deploy)")
    return ctx.deploy_spec


def deploy_model_step_args(ctx, pipeline_session):
    """``[(spec model name, ModelStep args), ...]``.

    The primary, then one per backup instance type whose container differs (captured
    ``create_model`` requests).
    """
    spec = _spec(ctx)
    tags = pipeline_owned_tags(ctx)
    models = [(spec["name"], spec["primary_container"])] + [
        (f["model_name"], f["primary_container"])
        for f in spec.get("fallbacks") or []
        if f.get("model_name")
    ]
    out = []
    for model_name, container in models:
        # Each create_model needs a fresh _ModelStepArguments context.
        pipeline_session.context = None
        pipeline_session.init_model_step_arguments(_StepModel(pipeline_session))
        pipeline_session.create_model(
            name=model_name,
            role=spec["execution_role_arn"],
            container_defs=dict(container),
            enable_network_isolation=bool(spec.get("enable_network_isolation", False)),
            tags=list(tags),
        )
        out.append((model_name, pipeline_session.context))
        pipeline_session.context = None
    return out


def deploy_config_step_args(ctx, pipeline_session, name, model_refs=None):
    """``EndpointConfigStep`` args: one variant, ``InstancePools`` kept (Req 4.3).

    ``model_refs`` maps each spec model name to the expression to use for it (a
    ``ModelStep``'s ``properties.ModelName``); missing names stay literal.
    """
    spec = _spec(ctx)
    refs = dict(model_refs or {})
    variant = _production_variant(spec)
    if _is_package_spec(spec):
        # An inference-component endpoint config names a role, not a model.
        args = pipeline_session.create_endpoint_config(
            name=name,
            production_variants=[variant],
            tags=pipeline_owned_tags(ctx),
            role=spec["execution_role_arn"],
        )
        pipeline_session.context = None
        return args
    variant["ModelName"] = refs.get(spec["name"], spec["name"])
    for pool in variant.get("InstancePools") or []:
        if pool.get("ModelNameOverride"):
            pool["ModelNameOverride"] = refs.get(
                pool["ModelNameOverride"], pool["ModelNameOverride"]
            )
    args = pipeline_session.create_endpoint_config(
        name=name, production_variants=[variant], tags=pipeline_owned_tags(ctx)
    )
    pipeline_session.context = None
    return args


def deploy_endpoint_step_args(ctx, pipeline_session, name, config_name):
    """``EndpointStep`` args (no wait here: the service waits for InService)."""
    args = pipeline_session.create_endpoint(
        endpoint_name=name, config_name=config_name, tags=pipeline_owned_tags(ctx), wait=False
    )
    pipeline_session.context = None
    return args


def deploy_endpoint(ctx, sagemaker_client=None, delay_s: int = 30, max_attempts: int = 120):
    """Pipeline side: create the Model(s), endpoint config and endpoint; wait for InService.

    Each resource is created only if it is missing, so a resumed setup step reuses
    what an earlier attempt made. An endpoint left Failed (or still Deleting) by an
    earlier attempt is replaced. Returns ``(endpoint_name, endpoint_arn)``.
    """
    spec = ctx.deploy_spec
    name = spec["name"]
    sm = _ctx_client(ctx, sagemaker_client)
    tags = owned_tags(ctx)
    models = [(name, spec["primary_container"])] + [
        (f["model_name"], f["primary_container"])
        for f in spec.get("fallbacks") or []
        if f.get("model_name")
    ]
    for model_name, container in models:
        if not _exists(sm.describe_model, ModelName=model_name):
            sm.create_model(
                ModelName=model_name,
                ExecutionRoleArn=spec["execution_role_arn"],
                PrimaryContainer=container,
                EnableNetworkIsolation=bool(spec.get("enable_network_isolation", False)),
                Tags=tags,
            )
    if not _exists(sm.describe_endpoint_config, EndpointConfigName=name):
        extra = {"ExecutionRoleArn": spec["execution_role_arn"]} if _is_package_spec(spec) else {}
        sm.create_endpoint_config(
            EndpointConfigName=name,
            ProductionVariants=[_production_variant(spec)],
            Tags=tags,
            **extra,
        )
    status = _endpoint_status(sm, name)
    if status == "Failed":
        _logger.info("PROVISIONING_TARGET: replacing Failed endpoint %s", name)
        sm.delete_endpoint(EndpointName=name)
        status = "Deleting"
    if status == "Deleting":
        sm.get_waiter("endpoint_deleted").wait(
            EndpointName=name, WaiterConfig={"Delay": 15, "MaxAttempts": 80}
        )
        status = None
    if status is None:
        sm.create_endpoint(EndpointName=name, EndpointConfigName=name, Tags=tags)
    _logger.info(
        "PROVISIONING_TARGET: waiting for %s to be InService (%s)",
        name,
        " -> ".join(
            [spec["instance_type"]] + [f["instance_type"] for f in spec.get("fallbacks") or []]
        ),
    )
    try:
        sm.get_waiter("endpoint_in_service").wait(
            EndpointName=name, WaiterConfig={"Delay": delay_s, "MaxAttempts": max_attempts}
        )
    except Exception as exc:  # noqa: BLE001 -- surface the endpoint's own reason
        reason = ""
        try:
            reason = sm.describe_endpoint(EndpointName=name).get("FailureReason") or ""
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            "[PySDK Error] target endpoint %s did not reach InService: %s"
            % (name, reason or repr(exc))
        )
    desc = sm.describe_endpoint(EndpointName=name)
    for pv in desc.get("ProductionVariants") or []:
        _logger.info(
            "PROVISIONING_TARGET: %s variant %s: %s",
            name,
            pv.get("VariantName"),
            {k: v for k, v in pv.items() if k not in ("DeployedImages",)},
        )
    return name, desc["EndpointArn"]


COMPONENT_POLL_S = 30
COMPONENT_TIMEOUT_S = 3600
COMPONENT_DELETE_POLLS = 60
COMPONENT_DELETE_POLL_S = 10


def component_arn(ctx, name: str) -> str:
    """The inference-component ARN for ``name`` in the run's region and account."""
    return "arn:aws:sagemaker:%s:%s:inference-component/%s" % (
        ctx.region or "us-west-2",
        ctx.account or "000000000000",
        name,
    )


def _component_status(sm, name) -> Optional[Dict[str, Any]]:
    try:
        return sm.describe_inference_component(InferenceComponentName=name)
    except Exception as exc:  # noqa: BLE001
        if _is_not_found(exc):
            return None
        raise


def _wait_component_gone(sm, name, sleep, polls=COMPONENT_DELETE_POLLS) -> bool:
    for _ in range(polls):
        if _component_status(sm, name) is None:
            return True
        sleep(COMPONENT_DELETE_POLL_S)
    return False


def deploy_component(
    ctx,
    endpoint_name: str,
    model_name: str,
    sagemaker_client=None,
    sleep: Optional[Callable[[float], None]] = None,
    clock: Optional[Callable[[], float]] = None,
    timeout_s: int = COMPONENT_TIMEOUT_S,
    extra_tags: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, str]:
    """``Prepare`` for ``from_model_package``: create the run's ONE inference component on its endpoint.

    It uses copy count 1 and the run's model, then waits for InService.

    Idempotent: a component already there is reused, one left ``Failed`` is replaced.
    Tagged owned + run id, so ``Release`` / ``release()`` delete it first. Returns
    ``(component_name, component_arn)``. Not live-tested.
    """
    import time

    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    spec = _spec(ctx)
    component = spec.get("component") or {}
    name = component.get("name") or deploy_name(ctx.run_id)
    sm = _ctx_client(ctx, sagemaker_client)
    desc = _component_status(sm, name)
    if desc is not None and desc.get("InferenceComponentStatus") == "Failed":
        _logger.info("PROVISIONING_TARGET: replacing Failed inference component %s", name)
        sm.delete_inference_component(InferenceComponentName=name)
        if not _wait_component_gone(sm, name, sleep):
            raise RuntimeError(
                "[PySDK Error] the Failed inference component %s was not deleted in time" % name
            )
        desc = None
    if desc is None:
        sm.create_inference_component(
            InferenceComponentName=name,
            EndpointName=endpoint_name,
            VariantName="AllTraffic",
            Specification={
                "ModelName": model_name,
                "ComputeResourceRequirements": dict(
                    component.get("compute") or component_compute(spec["instance_type"])
                ),
            },
            RuntimeConfig={"CopyCount": int(component.get("copy_count") or 1)},
            Tags=owned_tags(ctx) + list(extra_tags or []),
        )
    deadline = clock() + timeout_s
    while True:
        desc = _component_status(sm, name) or {}
        status = desc.get("InferenceComponentStatus")
        if status == "InService":
            arn = desc.get("InferenceComponentArn") or component_arn(ctx, name)
            _logger.info("PROVISIONING_TARGET: inference component %s is InService", name)
            return name, arn
        if status == "Failed":
            raise RuntimeError(
                "[PySDK Error] inference component %s failed: %s"
                % (name, desc.get("FailureReason") or "no reason given")
            )
        if clock() >= deadline:
            raise RuntimeError(
                "[PySDK Error] inference component %s was not InService after %ds (%s)"
                % (name, timeout_s, status)
            )
        sleep(COMPONENT_POLL_S)


def _delete_components(sm, endpoint_name, run_id, sleep=None) -> None:
    """Delete this run's inference components on ``endpoint_name`` (owned + run id).

    Then wait for them to go: an endpoint with components cannot be deleted.
    """
    import time

    sleep = sleep or time.sleep
    try:
        page = sm.list_inference_components(EndpointNameEquals=endpoint_name)
        names = [c["InferenceComponentName"] for c in page.get("InferenceComponents") or []]
    except Exception as exc:  # noqa: BLE001 -- no components / not listable
        _logger.info("CLEANING_UP: no inference components listed on %s: %r", endpoint_name, exc)
        return
    for name in names:
        try:
            desc = sm.describe_inference_component(InferenceComponentName=name)
            if not _owned_by_run(sm, desc["InferenceComponentArn"], run_id):
                _logger.warning("CLEANING_UP: component %s is not this run's; leaving it", name)
                continue
            sm.delete_inference_component(InferenceComponentName=name)
            _logger.info("CLEANING_UP: deleted inference component %s", name)
            _wait_component_gone(sm, name, sleep)
        except Exception as exc:  # noqa: BLE001 -- best-effort
            if not _is_not_found(exc):
                _logger.warning("CLEANING_UP: could not delete component %s: %r", name, exc)


def _delete_by_name(sm, name, extra_models=(), run_id=None) -> bool:
    """Delete endpoint ``name``, its config, and every Model the config names.

    Only resources carrying the owner tag and ``run_id``'s ``apo-run-id`` tag are deleted (the same
    rule as :func:`delete_by_names`). Without a ``run_id`` nothing is deleted.
    """
    if run_id is None:
        return False
    _delete_components(sm, name, run_id)  # a model package run's component goes first
    models = [name] + [m for m in extra_models if m and m != name]
    try:
        cfg = sm.describe_endpoint_config(EndpointConfigName=name)
        for pv in cfg.get("ProductionVariants") or []:
            for model in [pv.get("ModelName")] + [
                p.get("ModelNameOverride") for p in pv.get("InstancePools") or []
            ]:
                if model and model not in models:
                    models.append(model)
    except Exception:  # noqa: BLE001 -- config already gone: delete what we know
        pass
    deleted = False
    steps = [
        ("endpoint", name, sm.describe_endpoint, sm.delete_endpoint, "EndpointName", "EndpointArn"),
        (
            "endpoint config",
            name,
            sm.describe_endpoint_config,
            sm.delete_endpoint_config,
            "EndpointConfigName",
            "EndpointConfigArn",
        ),
    ]
    steps += [
        ("model", m, sm.describe_model, sm.delete_model, "ModelName", "ModelArn") for m in models
    ]
    for label, target, describe, call, key, arn_key in steps:
        try:
            if not _owned_by_run(sm, describe(**{key: target})[arn_key], run_id):
                _logger.warning("CLEANING_UP: %s %s is not this run's; leaving it", label, target)
                continue
            call(**{key: target})
            deleted = True
            _logger.info("CLEANING_UP: deleted %s %s", label, target)
        except Exception as exc:  # noqa: BLE001 -- best-effort, keep deleting the rest
            if not _is_not_found(exc):
                _logger.warning("CLEANING_UP: could not delete %s %s: %r", label, target, exc)
    return deleted


def _owned_by_run(sm, arn: str, run_id) -> bool:
    """True when the resource carries this module's owner tag and this run's id."""
    tags = {t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=arn).get("Tags", [])}
    return tags.get(OWNED_TAG) == "true" and tags.get(RUN_ID_TAG) == str(run_id)


def delete_by_names(
    sm,
    run_id,
    endpoint_name: Optional[str] = None,
    config_name: Optional[str] = None,
    model_names=(),
    component_name: Optional[str] = None,
    sleep: Optional[Callable[[float], None]] = None,
) -> Dict[str, List[str]]:
    """The pipeline ``delete`` step: delete a run's endpoint, endpoint config and models.

    The names come from the deploy steps' properties, so this works whether or not
    the service suffixed them. A resource is deleted only when it carries the owner
    tag AND this run's ``apo-run-id`` tag: anything the run did not create is never
    touched (Req 4.8). Each delete is best-effort; the step fails (``RuntimeError``)
    only when the endpoint itself could not be deleted, since only it bills by the
    hour. Returns ``{"deleted": [...], "skipped": [...]}``.

    ``component_name`` (``from_model_package``) is deleted FIRST, and waited on until
    it is gone, since an endpoint that still hosts a component cannot be deleted.
    """
    import time

    sleep = sleep or time.sleep
    plan = []
    if component_name:
        plan.append(
            (
                "inference component",
                component_name,
                sm.describe_inference_component,
                "InferenceComponentName",
                "InferenceComponentArn",
            )
        )
    if endpoint_name:
        plan.append(
            ("endpoint", endpoint_name, sm.describe_endpoint, "EndpointName", "EndpointArn")
        )
    if config_name:
        plan.append(
            (
                "endpoint config",
                config_name,
                sm.describe_endpoint_config,
                "EndpointConfigName",
                "EndpointConfigArn",
            )
        )
    for model in model_names or ():
        if model:
            plan.append(("model", model, sm.describe_model, "ModelName", "ModelArn"))
    deleters = {
        "inference component": sm.delete_inference_component,
        "endpoint": sm.delete_endpoint,
        "endpoint config": sm.delete_endpoint_config,
        "model": sm.delete_model,
    }
    deleted, skipped = [], []
    endpoint_error = None
    for label, name, describe, key, arn_key in plan:
        try:
            desc = describe(**{key: name})
        except Exception as exc:  # noqa: BLE001
            if _is_not_found(exc):
                _logger.info("delete: %s %s is already gone", label, name)
                continue
            if label == "endpoint":
                endpoint_error = exc
            _logger.warning("delete: could not describe %s %s: %r", label, name, exc)
            continue
        try:
            if not _owned_by_run(sm, desc[arn_key], run_id):
                _logger.warning("delete: %s %s is not this run's; leaving it", label, name)
                skipped.append(name)
                continue
            deleters[label](**{key: name})
            deleted.append(name)
            _logger.info("delete: deleted %s %s", label, name)
            if label == "inference component" and not _wait_component_gone(sm, name, sleep):
                _logger.warning("delete: inference component %s is still deleting", name)
        except Exception as exc:  # noqa: BLE001 -- keep deleting the rest
            if _is_not_found(exc):
                continue
            if label == "endpoint":
                endpoint_error = exc
            _logger.warning("delete: could not delete %s %s: %r", label, name, exc)
    if endpoint_error is not None:
        raise RuntimeError(
            "[PySDK Error] could not delete the target endpoint %s: %r"
            % (endpoint_name, endpoint_error)
        )
    return {"deleted": deleted, "skipped": skipped}


def delete_deployed(ctx, sagemaker_client=None) -> bool:
    """Delete the endpoint, endpoint config and Model(s) this run deployed.

    Uses the run-owned ``target_ref``; when setup failed before recording one, falls
    back to ``deploy_spec`` so a half-made deployment is still swept. Only names with
    the ``po-`` prefix AND the owner + run-id tags are
    touched. Returns True if
    anything was deleted.
    """
    ref = ctx.target_ref
    name = None
    if ref is not None and ref.owned and ref.source == EndpointSource.DEPLOYED:
        name = ref.endpoint_name
    elif getattr(ctx, "deploy_spec", None):
        name = ctx.deploy_spec.get("name")
    if not name or not is_deploy_name(name):
        return False
    sm = _ctx_client(ctx, sagemaker_client)
    return _delete_by_name(
        sm, name, spec_model_names(getattr(ctx, "deploy_spec", None)), run_id=ctx.run_id
    )


FINISHED_EXECUTION = ("Succeeded", "Failed", "Stopped")
# D7: a failed run keeps its endpoint so retry() can reuse it; the sweep deletes it
# only once the run has been over this long without a retry.
SWEEP_FAILED_RUN_TTL_S = 24 * 3600


def _age_s(when, now) -> Optional[float]:
    """Seconds since ``when`` (a datetime or ISO string); None when unknown."""
    import datetime

    if when is None:
        return None
    if isinstance(when, str):
        try:
            when = datetime.datetime.fromisoformat(when.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(when, datetime.datetime):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    return (now - when).total_seconds()


def _ended_long_ago(name, when, now) -> Optional[bool]:
    age = _age_s(when, now)
    if age is None:
        _logger.warning("sweep: keeping %s: its run's end time is unknown", name)
        return None
    if age < SWEEP_FAILED_RUN_TTL_S:
        _logger.info("sweep: keeping %s: its run ended %.0fs ago (retry window)", name, age)
        return False
    return True


ACTIVE_EXECUTION = ("Executing", "Stopping")
SERVICE_EXECUTION_TAG = "sagemaker:pipeline-execution-arn"


def _run_is_over(sm, name, tags, is_run_active, endpoint=None, now=None) -> Optional[bool]:
    """True when the run that made an endpoint is over and ended long enough ago.

    Over means terminal AND ended more than ``SWEEP_FAILED_RUN_TTL_S`` ago. False when it is active
    or ended recently (a retry may still use it, D7), None when that cannot be told (the sweep keeps
    the endpoint then, Req 4.7).
    """
    import datetime

    now = now or datetime.datetime.now(datetime.timezone.utc)
    execution = tags.get(SERVICE_EXECUTION_TAG) or tags.get(EXECUTION_TAG)
    if execution:
        try:
            desc = sm.describe_pipeline_execution(PipelineExecutionArn=execution)
        except Exception as exc:  # noqa: BLE001
            _logger.warning("sweep: keeping %s: could not describe %s: %r", name, execution, exc)
            return None
        status = desc.get("PipelineExecutionStatus")
        if status in FINISHED_EXECUTION:
            # A retry moves the execution back to Executing and bumps this time.
            return _ended_long_ago(name, desc.get("LastModifiedTime"), now)
        if status in ACTIVE_EXECUTION:
            return False
        _logger.warning("sweep: keeping %s: execution %s is %r", name, execution, status)
        return None
    if is_run_active is not None:  # endpoints tagged by earlier SDK versions
        try:
            active = is_run_active(tags)
        except Exception as exc:  # noqa: BLE001 -- unknown => keep
            _logger.warning("sweep: could not tell whether %s's run is over: %r", name, exc)
            return None
        if active is None or active:
            return None if active is None else False
        # No execution to read an end time from: the endpoint's own last change.
        return _ended_long_ago(name, (endpoint or {}).get("LastModifiedTime"), now)
    _logger.warning("sweep: keeping %s: it names no pipeline execution", name)
    return None


_EXECUTION_PIPELINE = re.compile(r":pipeline/([^/]+)/execution/")
_ENDPOINT_IN_ARN = re.compile(r":endpoint/([^/]+)$")
_IN_USE_PAGES = 4  # x 50 newest executions of the pipeline read for in-use targets


def endpoint_pipeline(tags: Dict[str, str]) -> Optional[str]:
    """The pipeline whose run made an endpoint.

    Taken from its execution ARN tag (the service's ``sagemaker:pipeline-execution-arn`` or our
    ``apo-execution-arn``), else our ``apo-pipeline`` tag; None when it names none.
    """
    execution = tags.get(SERVICE_EXECUTION_TAG) or tags.get(EXECUTION_TAG) or ""
    match = _EXECUTION_PIPELINE.search(execution)
    if match:
        return match.group(1)
    return tags.get(PIPELINE_TAG) or None


def _targets_in_use(sm, pipeline_name: str, now=None) -> Optional[set]:
    """Endpoint names (lower case) that the pipeline's executions name as ``TargetModel``.

    That is its running or recently ended executions (a ``from_endpoint`` run, or one a ``retry()``
    may still resume). None when that cannot be read.
    """
    import datetime

    from .pipeline_graph import TARGET_MODEL_PARAM

    now = now or datetime.datetime.now(datetime.timezone.utc)
    names = set()
    kwargs: Dict[str, Any] = {
        "PipelineName": pipeline_name,
        "SortBy": "CreationTime",
        "SortOrder": "Descending",
        "MaxResults": 50,
    }
    try:
        for _page in range(_IN_USE_PAGES):
            resp = sm.list_pipeline_executions(**kwargs)
            for summary in resp.get("PipelineExecutionSummaries", []) or []:
                arn = summary.get("PipelineExecutionArn")
                if summary.get("PipelineExecutionStatus") not in ACTIVE_EXECUTION:
                    desc = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
                    age = _age_s(desc.get("LastModifiedTime"), now)
                    if age is not None and age >= SWEEP_FAILED_RUN_TTL_S:
                        continue
                params = sm.list_pipeline_parameters_for_execution(PipelineExecutionArn=arn)
                for param in params.get("PipelineParameters", []) or []:
                    if param.get("Name") != TARGET_MODEL_PARAM:
                        continue
                    match = _ENDPOINT_IN_ARN.search(str(param.get("Value") or ""))
                    if match:
                        names.add(match.group(1).lower())
            token = resp.get("NextToken")
            if not token:
                break
            kwargs["NextToken"] = token
    except Exception as exc:  # noqa: BLE001 -- unknown => keep every endpoint
        _logger.warning("sweep: could not read %s's executions' targets: %r", pipeline_name, exc)
        return None
    return names


def sweep_stale(
    ctx,
    is_run_active: Optional[Callable[[Dict[str, str]], Optional[bool]]] = None,
    sagemaker_client=None,
    now=None,
    pipeline_name: Optional[str] = None,
) -> List[str]:
    """Delete run-owned deployments that earlier runs of THIS project's pipeline left behind.

    Runs on the submit side.

    Scope (S4): an endpoint is a candidate only when it carries the ownership tags,
    its ``sagemaker:project-id`` tag equals this run's ``project_id`` (both absent
    counts as equal), and its run belongs to ``pipeline_name`` (from its execution
    ARN tag, else ``apo-pipeline``). Other projects' and users' endpoints are never
    touched; without ``pipeline_name`` nothing is swept. An endpoint that a running
    or recently ended (retry window) execution of the pipeline names as its
    ``TargetModel`` is kept; when those targets cannot be read, everything is kept.

    No failure deletes the run's endpoint (D7), and a stopped or timed-out
    execution never runs ``Release``, so an endpoint can outlive its run.
    Candidates are endpoints on the run's plane named ``po-*``
    AND tagged ``apo-skeleton-owned=true`` with an ``apo-run-id`` other than this
    run's -- endpoints made outside this module carry neither and are never touched
    (Req 4.8). A ``Creating`` / ``Updating`` / ``Deleting`` endpoint is skipped. The owning
    execution (``Failed`` endpoints included: their run may still be retrying) is
    read from the endpoint's ``sagemaker:pipeline-execution-arn`` (or our
    ``apo-execution-arn``) tag: ``Succeeded`` / ``Failed`` / ``Stopped`` AND ended
    more than ``SWEEP_FAILED_RUN_TTL_S`` (24 h) ago -> delete, so a ``retry()`` has
    time; ``Executing`` / ``Stopping`` or ended recently -> keep; unknown -> keep
    and log why (Req 4.6-4.7). An endpoint tagged ``apo-keep-endpoint``
    (``cleanup_after_run=False``) is never deleted. ``is_run_active(tags)`` covers
    endpoints tagged by earlier SDK versions (their age is the endpoint's own).
    Best-effort: never raises. Returns the deleted endpoint names.

    The name prefix is a cheap filter only: the endpoint steps request the name as
    is (live check C4 confirms the service keeps it); ownership is always the tags.
    """
    if getattr(ctx, "offline", False):
        return []
    if not pipeline_name:
        _logger.warning("sweep: skipped: no pipeline name to scope it to")
        return []
    deleted = []
    in_use: Any = False  # read once, when the first endpoint qualifies
    try:
        sm = _ctx_client(ctx, sagemaker_client)
        candidates = []
        # List by the ``po-`` name prefix; ownership is confirmed by the tags below.
        for page in sm.get_paginator("list_endpoints").paginate(NameContains=DEPLOY_PREFIX):
            candidates += [
                e for e in page.get("Endpoints", []) if is_deploy_name(e["EndpointName"])
            ]
        for ep in candidates:
            name, status = ep["EndpointName"], ep.get("EndpointStatus")
            if name == deploy_name(ctx.run_id) or status in ("Creating", "Updating", "Deleting"):
                continue
            try:
                tags = {
                    t["Key"]: t["Value"]
                    for t in sm.list_tags(ResourceArn=ep["EndpointArn"]).get("Tags", [])
                }
            except Exception as exc:  # noqa: BLE001
                _logger.warning("sweep: could not read tags of %s: %r", name, exc)
                continue
            if tags.get(OWNED_TAG) != "true" or not tags.get(RUN_ID_TAG):
                continue
            if tags[RUN_ID_TAG] == str(ctx.run_id) or tags.get(KEEP_TAG) == "true":
                continue
            if tags.get(PROJECT_TAG) != getattr(ctx, "project_id", None):
                continue  # another project's (or a project-less run's) endpoint
            owner = endpoint_pipeline(tags)
            if not owner or owner.lower() != pipeline_name.lower():
                continue  # not a run of this project's pipeline
            # A Failed endpoint serves nothing, but its run may still be retrying it: only
            # delete it once the run is over (or when that cannot be told, keep it).
            over = _run_is_over(sm, name, tags, is_run_active, endpoint=ep, now=now)
            if not over:
                continue
            if in_use is False:
                in_use = _targets_in_use(sm, pipeline_name, now)
                if getattr(ctx, "endpoint_name", None) and in_use is not None:
                    in_use.add(str(ctx.endpoint_name).lower())
            if in_use is None or name.lower() in in_use:
                _logger.info("sweep: keeping %s: a run may still target it", name)
                continue
            _logger.info("sweep: deleting %s (%s) left by run %s", name, status, tags[RUN_ID_TAG])
            _delete_by_name(sm, name, run_id=tags[RUN_ID_TAG])
            deleted.append(name)
    except Exception as exc:  # noqa: BLE001 -- the sweep must never block a start
        _logger.warning("sweep: skipped: %r", exc)
    return deleted
