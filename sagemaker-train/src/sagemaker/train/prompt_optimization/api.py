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
"""Builds a prompt optimization run: ``optimize_prompt`` (internal; callers use ``PromptOptimizer``).

This builds (but does not start) a run. It defaults to the REAL backends: with
``offline=False`` (the default) it resolves the caller's account via STS and wires
a grader-Lambda deployer, Bedrock Prompt Management, the endpoint pre-flight probe
and the dataset registrar. Any seam may be overridden by passing it explicitly;
``offline=True`` keeps every seam on its offline stub (for tests / the no-AWS
harness). ``apo_mock=True`` makes the pipeline's ``optimize`` step the mock
(``EchoAPOBackend``: optimized == initial) while every other backend stays real.

The backend builders import ``boto3`` and the concrete backends lazily (inside the
function bodies, only when ``offline=False``), so importing this module stays light
and the package remains testable without AWS.
"""

from __future__ import absolute_import

import logging
import os
import tempfile
import uuid
from typing import Any, Dict, List, Optional, Union

from .context import EVAL_KEYS, RunContext
from .manifest import RunManifest
from .orchestrator import Orchestrator
from .prompt_template import PromptTemplate
from .run import PromptOptimizationRun
from .tags import check_tags
from .telemetry import (
    OPTIMIZE_PROMPT_TELEMETRY_PARAMS,
    call_emitter,
    describe_optimize_prompt,
)

_logger = logging.getLogger(__name__)


def _normalize_endpoint(endpoint: Any) -> Optional[str]:
    """Resolve the ``endpoint`` arg to an endpoint name (CONTRACTS entry point).

    Accepts a plain name, an endpoint ARN, or a ``sagemaker.core.resources.Endpoint``
    (duck-typed via ``endpoint_name``). DescribeEndpoint needs the name, so an ARN
    is reduced to its ``endpoint/<name>`` suffix.
    """
    if endpoint is None:
        return None
    name = getattr(endpoint, "endpoint_name", None)  # sagemaker.core Endpoint
    if name:
        return name
    text = str(endpoint)
    if text.startswith("arn:aws:sagemaker") and ":endpoint/" in text:
        return text.split(":endpoint/", 1)[1]
    return text


def _resolve_region_account(region: Optional[str], sagemaker_session: Any = None):
    """Resolve the effective region and the caller's account id via STS.

    Uses the caller's boto session when given (D10), else the default session.
    """
    import boto3

    from .aws_clients import boto_session, client

    session = boto_session(sagemaker_session) or boto3.session.Session()
    resolved_region = region or session.region_name or "us-west-2"
    sts = client(sagemaker_session, "sts", resolved_region)
    return resolved_region, sts.get_caller_identity()["Account"]


def _build_real_backends(
    region: str,
    role: Optional[str],
    grader_spec: Any,
    injected: Dict[str, Any],
    sagemaker_session: Any = None,
) -> Dict[str, Any]:
    """Construct the real backend seams the caller did not inject.

    Only fills seams left as ``None`` so callers can override any single one. Raises
    a clear error when a role for a code grader is missing rather than silently falling
    back to a stub. All imports are local so the
    module stays import-light when ``offline=True``.
    """
    from .dataset_source import RegistryDatasetRegistrar
    from .grader_bridge import BedrockLambdaDeployer, GraderBridge
    from .prompt_store import BedrockPromptStore
    from .target_probe import SageMakerTargetProbe

    built: Dict[str, Any] = {}

    if injected.get("grader_bridge") is None:
        kind = getattr(grader_spec, "kind", "default") if grader_spec is not None else "default"
        if kind == "code":
            lambda_role = getattr(grader_spec, "lambda_role", None) or role
            if not lambda_role:
                raise ValueError(
                    "[PySDK Error] a code evaluator needs a Lambda execution role; "
                    "pass role= to optimize_prompt(...), or inject grader_bridge."
                )
            built["grader_bridge"] = GraderBridge(BedrockLambdaDeployer(lambda_role, region=region))
        # judge / default kinds deploy nothing -> the default GraderBridge (offline
        # stub deployer) is correct; leave it None so the phase builds it.

    if injected.get("prompt_store") is None:
        built["prompt_store"] = BedrockPromptStore(region=region)

    if injected.get("target_probe") is None:
        built["target_probe"] = SageMakerTargetProbe(
            region=region, sagemaker_session=sagemaker_session
        )

    if injected.get("dataset_registrar") is None:
        # Held-out + train splits -> AI Registry DataSet versions (2.2 lineage).
        built["dataset_registrar"] = RegistryDatasetRegistrar(region=region)

    return built


@call_emitter("optimize_prompt", describe_optimize_prompt, OPTIMIZE_PROMPT_TELEMETRY_PARAMS)
def optimize_prompt(
    project_name: str,
    model: str,
    prompt: Union[str, PromptTemplate, None] = None,
    endpoint: Optional[Any] = None,
    inference_component: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    region: Optional[str] = None,
    s3_base: Optional[str] = None,
    account: Optional[str] = None,
    role: Optional[str] = None,
    offline: bool = False,
    apo_mock: bool = False,
    apo_endpoint_url: Optional[str] = None,
    deploy_instance_type: Optional[str] = None,
    deploy_config_name: Optional[str] = None,
    deploy_role: Optional[str] = None,
    deploy_accept_eula: bool = False,
    deploy_fallback_instance_types: Optional[List[str]] = None,
    deploy_provision_timeout_s: Optional[int] = None,
    deploy_spec: Optional[Dict[str, Any]] = None,
    evaluation_criteria: Optional[str] = None,
    eval_role_arn: Optional[str] = None,
    mlflow_resource_arn: Optional[str] = None,
    leaderboard_arn: Optional[str] = None,
    project_id: Optional[str] = None,
    eval_judge_model: Optional[str] = None,
    eval_primary_metric: Optional[str] = None,
    eval_sample_record_count: Optional[int] = None,
    orchestrator: Optional[Orchestrator] = None,
    dataset_source: Optional[Any] = None,
    dataset_registrar: Optional[Any] = None,
    prompt_variable: str = "query",
    reference_field: str = "response",
    grader_spec: Optional[Any] = None,
    grader_bridge: Optional[Any] = None,
    prompt_store: Optional[Any] = None,
    target_probe: Optional[Any] = None,
    run_id: Optional[str] = None,
    optimize_step: Optional[str] = None,
    eval_keys: Optional[List[str]] = None,
    cleanup_after_run: bool = True,
    apo_input_file: Optional[str] = None,
    tags: Optional[List[Dict[str, str]]] = None,
    sagemaker_session: Optional[Any] = None,
) -> PromptOptimizationRun:
    """Build (but do not start) a prompt optimization run.

    Defaults to real backends (see the module docstring). Pass ``offline=True`` to
    keep every seam on its stub, ``apo_mock=True`` to echo the initial prompt instead
    of calling Bedrock APO, or inject any individual backend to override it.
    APO runs on the regional prod Bedrock control plane, which accepts Bedrock model
    ids and SageMaker endpoint / inference-component targets; ``apo_endpoint_url``
    overrides it only to test a pre-release Bedrock stage. SageMaker calls (the
    pipeline, the held-out eval, Hub reads) use the default client, so they follow
    ``AWS_ENDPOINT_URL_SAGEMAKER`` when the caller sets it, and the pipeline steps
    inherit the same plane.
    ``sagemaker_session`` (the caller's, D10): this process's boto3 clients come from
    its ``boto_session``; it is not sent to the pipeline steps, which use their role.
    ``tags`` (``[{Key, Value}]``) go, beside ``sagemaker:project-id``, on every
    resource the run creates (see ``tags.py``).
    ``apo_input_file`` (pipeline mode) is a caller-built APO input file on S3: the
    ``Prepare`` step checks it and copies it into the run as is, with no rendering
    and no grader of its own (the file names its grader).
    ``max_tokens`` / ``temperature`` (D1): a value set here goes to APO
    (``inferenceConfig.maxTokens`` / ``.temperature``), the pre-flight and the eval
    jobs (``inference_params``). Unset (``None``): APO and the pre-flight get
    temperature 0, ``maxTokens`` is not sent to APO, the pre-flight uses 16 tokens,
    and the eval jobs use the model's defaults. APO applies ``maxTokens`` to its own
    optimizer model as well as to the target, and the optimizer needs ~1-3k output
    tokens per rewrite, so a cap sized for the target (e.g. 512) truncates every
    rewrite and APO returns the initial prompt unchanged.

    A JumpStart hub-content Model ARN as ``model`` with no ``endpoint`` makes the run
    deploy its own target (``target_deploy``): at ``start()`` ModelBuilder resolves
    the hosting config and its context window is checked against what APO sends;
    the setup step creates the endpoint on the prod plane and cleanup deletes it.
    ``deploy_config_name`` (None => the top-ranked config), ``deploy_instance_type``
    (None => that config's default), ``deploy_role`` (the endpoint Model's execution
    role, None => ``role``) and ``deploy_accept_eula`` shape it.
    ``deploy_fallback_instance_types`` lists backup instance types, in priority order,
    that SageMaker moves to on an insufficient-capacity error (endpoint
    ``InstancePools``; each is resolved and length-checked too, and one that fails is
    dropped); ``deploy_provision_timeout_s`` (300-3600) bounds the capacity wait
    across them. ``deploy_spec`` is
    the resolved result a pipeline step is rebuilt with. Call
    ``.start()`` / ``.wait()`` on the returned run to execute it.

    APO optimizes against ONE metric, given as ``grader_spec`` and sent to APO as is
    (the SDK deploys nothing for it): ``GraderSpec(kind="lambda", lambda_arn=...,
    name=<metric>)`` for an APO grader Lambda the caller already validated and
    deployed (``evaluationMetricLambdaArn``), or ``GraderSpec(kind="judge",
    rubric=..., judge_model=..., name=<metric>)`` for one judge metric's rubric
    (``customLLMJConfig``; the judge model must be one APO accepts, checked here).
    With no ``grader_spec`` APO uses its default judge. ``evaluation_criteria``
    scores the held-out evaluation with every project metric; it does not pick
    APO's grader.

    ``optimize_step`` picks the pipeline's ``optimize`` step (pipeline mode only):
    ``"container"`` (default: ``None`` keeps the orchestrator's choice, which defaults to
    ``"container"``) runs a real Bedrock APO job from a ProcessingStep that waits for it
    (up to 6 h) and stops it if the pipeline is stopped; ``"mock"`` runs
    ``EchoAPOBackend`` in a ProcessingStep and makes no Bedrock APO call (for tests; also
    chosen when ``apo_mock=True`` or ``offline=True`` and no step is named). The run
    state is the pipeline execution; no
    manifest is kept. ``orchestrator`` defaults to ``PipelineOrchestrator()``.
    """
    if optimize_step is not None and optimize_step not in ("container", "mock"):
        raise ValueError(
            "[PySDK Error] optimize_step must be 'container' or 'mock', not %r" % (optimize_step,)
        )
    from .orchestrator import PipelineOrchestrator

    if orchestrator is None:
        orchestrator = PipelineOrchestrator()
    pipeline_mode = isinstance(orchestrator, PipelineOrchestrator)
    if optimize_step is not None and not pipeline_mode:
        raise ValueError(
            "[PySDK Error] optimize_step=%r needs a PipelineOrchestrator" % (optimize_step,)
        )
    if pipeline_mode:
        # None keeps the orchestrator's own choice (default "container"), except that
        # apo_mock=True or offline=True means no real APO call, so it picks the mock step.
        if optimize_step is None and (apo_mock or offline):
            optimize_step = "mock"
        if optimize_step is not None:
            orchestrator.optimize_step = optimize_step
    if isinstance(prompt, str):
        prompt = PromptTemplate(prompt)
    endpoint = _normalize_endpoint(endpoint)

    # A judge grader APO would reject fails here, before start() bills anything.
    from .grader_bridge import check_judge_spec

    check_judge_spec(grader_spec)
    if grader_spec is None and evaluation_criteria and not offline and not apo_input_file:
        _logger.warning(
            "optimize_prompt: no grader_spec, so APO optimizes against its default "
            "judge, not evaluation_criteria. Pass grader_spec= with the one metric "
            "to optimize."
        )

    # Real backends by default. Resolve the account via STS and fill only the seams
    # the caller did not inject. offline=True skips this entirely (stubs are used).
    if not offline:
        if account is None:
            region, account = _resolve_region_account(region, sagemaker_session)
        built = _build_real_backends(
            region=region,
            role=role,
            grader_spec=grader_spec,
            sagemaker_session=sagemaker_session,
            injected={
                "grader_bridge": grader_bridge,
                "prompt_store": prompt_store,
                "target_probe": target_probe,
                "dataset_registrar": dataset_registrar,
            },
        )
        grader_bridge = grader_bridge or built.get("grader_bridge")
        prompt_store = prompt_store or built.get("prompt_store")
        target_probe = target_probe or built.get("target_probe")
        dataset_registrar = dataset_registrar or built.get("dataset_registrar")

    ctx = RunContext(
        project_name=project_name,
        model=model,
        prompt=prompt,
        endpoint_name=endpoint,
        inference_component=inference_component,
        target_probe=target_probe,
        max_tokens=max_tokens,
        temperature=temperature,
        region=region,
        s3_base=s3_base,
        account=account,
        role=role,
        offline=offline,
        apo_mock=apo_mock,
        apo_endpoint_url=apo_endpoint_url,
        deploy_instance_type=deploy_instance_type,
        deploy_config_name=deploy_config_name,
        deploy_role=deploy_role,
        deploy_accept_eula=deploy_accept_eula,
        deploy_fallback_instance_types=list(deploy_fallback_instance_types or []),
        deploy_provision_timeout_s=deploy_provision_timeout_s,
        deploy_spec=deploy_spec,
        evaluation_criteria=evaluation_criteria,
        eval_role_arn=eval_role_arn,
        mlflow_resource_arn=mlflow_resource_arn,
        leaderboard_arn=leaderboard_arn,
        project_id=project_id,
        eval_judge_model=eval_judge_model,
        eval_primary_metric=eval_primary_metric,
        eval_sample_record_count=eval_sample_record_count,
        eval_keys=list(EVAL_KEYS if eval_keys is None else eval_keys),
        cleanup_after_run=cleanup_after_run,
        apo_input_file=apo_input_file,
        tags=check_tags(tags, project_id),
        dataset_source=dataset_source,
        dataset_registrar=dataset_registrar,
        prompt_variable=prompt_variable,
        reference_field=reference_field,
        grader_spec=grader_spec,
        grader_bridge=grader_bridge,
        prompt_store=prompt_store,
        run_id=run_id or uuid.uuid4().hex[:12],
        sagemaker_session=sagemaker_session,
    )
    # Never written: the run state is the pipeline execution. PromptOptimizationRun
    # still holds a manifest object for the phase functions' record() calls.
    manifest = RunManifest(
        os.path.join(tempfile.gettempdir(), "apo-run-%s.json" % uuid.uuid4().hex[:8])
    )
    return PromptOptimizationRun(ctx, manifest, orchestrator=orchestrator)
