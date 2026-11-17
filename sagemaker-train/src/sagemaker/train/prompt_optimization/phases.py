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
"""Phase functions the pipeline step groups (``job_runner``) call.

Each reads/writes ``RunContext`` and records a transition on the object it is given
(a ``StepLog`` inside a pipeline step). The run itself is the pipeline execution:
``job_runner`` runs ``prep`` / ``optimize`` / ``finalize`` / ``delete`` as pipeline
steps and builds on the data, target and prompt-publishing functions here.
"""

from __future__ import absolute_import

import logging

from .context import RunContext, apo_temperature, preflight_max_tokens
from .manifest import RunManifest, RunStatus
from .prompt_template import PromptTemplate
from .target import EndpointSource, TargetRef

_logger = logging.getLogger(__name__)

_ACCOUNT = "000000000000"  # offline fallback only; real ARNs use the resolved account


def _account(ctx: RunContext) -> str:
    """Resolve the caller's account id once, lazily, for ARN construction.

    Prefers ``ctx.account`` (set by ``Project`` from STS). Falls back to a live STS
    call, then to the offline placeholder so the package stays importable and the
    offline harness (no credentials) still runs.
    """
    if ctx.account:
        return ctx.account
    try:
        from .aws_clients import client

        ctx.account = client(ctx, "sts", ctx.region or "us-west-2").get_caller_identity()["Account"]
    except Exception:  # noqa: BLE001 -- offline / no creds -> placeholder
        ctx.account = _ACCOUNT
    return ctx.account


def prepare_data(ctx: RunContext, manifest: RunManifest) -> None:
    """Load the dataset, build APO evaluation samples, and keep a held-out set.

    Reads rows via ``ctx.dataset_source`` (InlineDatasetSource by default -> offline).
    The train/held-out split is produced here for the self-splitting sources, or
    supplied upstream (``PreSplitDatasetSource``, e.g. the Verse dataset-transformation
    skill) -- either way the training rows become APO ``evaluationSamples`` bound to
    the prompt template's variables and the held-out set is kept for final scoring.
    """
    from .dataset_source import (
        InlineDatasetSource,
        StubDatasetRegistrar,
        rows_to_apo_samples,
    )
    from .prompt_template import resolve_baseline_prompt

    source = ctx.dataset_source or InlineDatasetSource([])
    prepared = source.prepare(holdout_ratio=0.2)
    if ctx.prompt is None:
        # Baseline order (2.2): no caller prompt -> resolve from a shared ``system``
        # field across rows, else an agent draft. Rows are available only here (after
        # the split), so the resolution happens at PREPARING_DATA. (Spec-file source
        # ``specs/system_prompt.json`` is a follow-up; see the resolver's ``spec_prompt``.)
        ctx.prompt = resolve_baseline_prompt(None, rows=prepared.train_rows + prepared.heldout_rows)
        _logger.info("PREPARING_DATA: resolved baseline prompt (source=%s)", ctx.prompt.source)
    # APO fills a ``{{variable}}`` per sample and the reshape binds it; a prompt with
    # no placeholder yields an evaluationSamples/promptTemplate key mismatch APO
    # rejects at OPTIMIZING. The ``prompt=None`` resolution above also produces no
    # placeholder, so this guards both. Stubs never call real APO, so warn (don't
    # fail) offline / apo_mock to keep the harness alive.
    if not ctx.prompt or not ctx.prompt.variables:
        msg = (
            "[PySDK Error] optimize_prompt needs a prompt containing a {{variable}} "
            "placeholder (e.g. '...{{input}}'); pass prompt=... explicitly."
        )
        if getattr(ctx, "offline", False) or getattr(ctx, "apo_mock", False):
            _logger.warning(msg)
        else:
            raise ValueError(msg)
    template_vars = list(ctx.prompt.variables)
    ctx.apo_samples = rows_to_apo_samples(
        prepared.train_rows,
        template_vars,
        query_field=ctx.prompt_variable,
        reference_field=getattr(ctx, "reference_field", "response"),
    )
    ctx.heldout_rows = prepared.heldout_rows
    # Register each split as a project DataSet version (2.2): the held-out set is the
    # lineage anchor whose ARN W3/W4 cite; train is registered too for the
    # train -> APO-job lineage edge. Offline uses the stub (no AWS). When the split
    # was owned upstream (versions_final), reuse the carried handles and do NOT
    # re-register -- re-registering would duplicate the skill's DataSet versions.
    if prepared.versions_final:
        ctx.heldout_version = prepared.heldout_version
        ctx.dataset_version = prepared.train_version
    else:
        registrar = ctx.dataset_registrar or StubDatasetRegistrar()
        ctx.heldout_version = registrar.register("heldout", prepared.heldout_rows, ctx)
        ctx.dataset_version = registrar.register("train", prepared.train_rows, ctx)
    _logger.info(
        "PREPARING_DATA: %d train samples, %d held-out rows",
        len(ctx.apo_samples),
        len(ctx.heldout_rows),
    )
    manifest.record(
        RunStatus.PREPARING_DATA,
        run_id=ctx.run_id,
        account=ctx.account,
        inference_config=_apo_inference_config(ctx),
        dataset_version=ctx.dataset_version,
        heldout_version=ctx.heldout_version,
        apo_samples=ctx.apo_samples,
        heldout_rows=ctx.heldout_rows,
        train_ids=prepared.train_ids,
        heldout_ids=prepared.heldout_ids,
        split_seed=prepared.seed,
        n_train=len(ctx.apo_samples),
        n_heldout=len(ctx.heldout_rows),
    )


def provision_target(ctx: RunContext, manifest: RunManifest) -> None:
    """Resolve the target APO will invoke (Decision 4).

    Three cases: a passed-in endpoint (option E); a JumpStart hub-content Model ARN,
    for which the run deploys its own endpoint (option A, see ``target_deploy``); or
    a bare Bedrock model id -- which needs no endpoint at all, so ``target_ref``
    stays None and OPTIMIZING targets the model directly. Any other SageMaker ARN
    without ``endpoint=`` is rejected.
    """
    from .target_deploy import is_model_package_arn, parse_hub_model_arn

    if ctx.endpoint_name:
        # Option E: the customer's existing endpoint (Decision 4-E + Decision 7).
        # DescribeEndpoint + inference-component resolution + a single pre-flight
        # invocation, so a misconfigured endpoint fails now (with a named reason)
        # rather than after APO has been billed. owned=False -> never deleted.
        result = _preflight(ctx, ctx.endpoint_name, ctx.inference_component)
        ctx.target_ref = TargetRef(
            identifier=result.identifier,
            endpoint_name=ctx.endpoint_name,
            component_name=result.component_name,
            owned=False,
            source=EndpointSource.EXISTING,
        )
        _logger.info(
            "PROVISIONING_TARGET: %s pre-flight ok -> %s",
            ctx.endpoint_name,
            ctx.target_ref.identifier,
        )
        manifest.record(
            RunStatus.PROVISIONING_TARGET,
            target_ref=ctx.target_ref.to_dict(),
            preflight=result.reason.value,
        )
        return
    if parse_hub_model_arn(ctx.model) or is_model_package_arn(ctx.model):
        _provision_deployed(ctx, manifest)
        return
    if str(ctx.model).startswith("arn:aws:sagemaker"):
        # Endpoint / model-package ARNs are not deployable targets (yet). Fail now
        # instead of pointing APO at an endpoint that does not exist.
        raise ValueError(
            "[PySDK Error] model=%s: only a JumpStart hub-content Model ARN can be "
            "deployed as the APO target; pass endpoint=... to use an existing endpoint" % ctx.model
        )
    # Bare Bedrock model id: APO targets the model directly, no endpoint.
    ctx.target_ref = None
    _logger.info("PROVISIONING_TARGET: bedrock model target %s (no endpoint)", ctx.model)
    manifest.record(RunStatus.PROVISIONING_TARGET, target="bedrock-model:%s" % ctx.model)


def _apo_inference_config(ctx: RunContext) -> dict:
    from .apo_backend import apo_inference_config

    return apo_inference_config(ctx)


def _preflight(ctx: RunContext, endpoint_name: str, component_name):
    """One real invocation of the target (Decision 7); raise with a named reason."""
    from .target_probe import StubTargetProbe

    probe = ctx.target_probe or StubTargetProbe()
    result = probe.probe(
        endpoint_name=endpoint_name,
        component_name=component_name,
        region=ctx.region or "us-west-2",
        account=_account(ctx),
        max_tokens=preflight_max_tokens(ctx),
        temperature=apo_temperature(ctx),
    )
    if not result.ok:
        raise RuntimeError(
            "[PySDK Error] endpoint pre-flight failed [%s]: %s"
            % (result.reason.value, result.detail)
        )
    return result


def _provision_deployed(ctx: RunContext, manifest: RunManifest) -> None:
    """Option A: deploy a run-owned endpoint for a JumpStart model (target_deploy).

    The submit side resolved the hosting config into ``ctx.deploy_spec`` at start();
    here plain boto3 creates the endpoint and waits for it. owned=True -> cleanup
    deletes it. Offline records the would-be endpoint and calls no AWS.
    """
    from .target_deploy import (
        deploy_component,
        deploy_endpoint,
        deploy_name,
        is_package_deploy,
        prepare_deploy,
    )

    region = ctx.region or "us-west-2"
    if getattr(ctx, "offline", False):
        name = deploy_name(ctx.run_id)
        ctx.target_ref = TargetRef(
            identifier="arn:aws:sagemaker:%s:%s:endpoint/%s" % (region, _account(ctx), name),
            endpoint_name=name,
            owned=True,
            source=EndpointSource.DEPLOYED,
        )
        _logger.info("PROVISIONING_TARGET: offline, would deploy %s for %s", name, ctx.model)
        manifest.record(RunStatus.PROVISIONING_TARGET, target_ref=ctx.target_ref.to_dict())
        return
    if not getattr(ctx, "deploy_spec", None):
        prepare_deploy(ctx)  # not resolved at start(): this process has ModelBuilder
    name, arn = deploy_endpoint(ctx)
    component = None
    if is_package_deploy(ctx):
        # One inference component serves the model package (not live-tested).
        component, arn = deploy_component(ctx, name, ctx.deploy_spec["name"])
    result = _preflight(ctx, name, component)
    ctx.target_ref = TargetRef(
        identifier=arn if component else (result.identifier or arn),
        endpoint_name=name,
        component_name=component or result.component_name,
        owned=True,
        source=EndpointSource.DEPLOYED,
        instance_type=ctx.deploy_spec.get("instance_type"),
    )
    _logger.info("PROVISIONING_TARGET: deployed %s -> %s", name, ctx.target_ref.identifier)
    manifest.record(
        RunStatus.PROVISIONING_TARGET,
        target_ref=ctx.target_ref.to_dict(),
        preflight=result.reason.value,
        context_window=ctx.deploy_spec.get("context_window"),
    )


def _publish_target(ctx: RunContext):
    """``(model_id, metadata)`` for a Prompt Management variant (Decision 8).

    The variant's ``modelId`` is the model the prompt was optimized for: the Bedrock
    model id, or for a SageMaker target the endpoint / inference-component ARN APO
    invoked. A SageMaker target also keeps the ARN as ``targetArn`` metadata, which
    existing readers use.
    """
    arn = str(ctx.target_ref.identifier) if ctx.target_ref else ""
    if arn.startswith("arn:aws:sagemaker"):
        return arn, {"targetArn": arn}
    return ctx.model, None


def publish_prompt(ctx: RunContext, key: str, template_text: str, suffix: str) -> str:
    """Publish one prompt (``key`` is ``initial`` or ``optimized``); return its version ARN.

    The name is fixed per (run, key), and ``BedrockPromptStore`` reuses a version
    whose text already matches, so a retried step publishes nothing twice.
    """
    from .prompt_store import StubPromptStore

    store = ctx.prompt_store or StubPromptStore()
    model_id, metadata = _publish_target(ctx)
    variables = list(PromptTemplate(template_text).variables)
    from .tags import policy_tags

    # The managed policy requires these tags on CreatePrompt / CreatePromptVersion and
    # admits no other key: the caller's tags go on the SageMaker resources, not here.
    return store.publish(
        "%s-%s-%s" % (ctx.project_name, key, suffix),
        template_text,
        variables,
        model_id=model_id,
        metadata=metadata,
        tags=policy_tags(ctx),
    )


def publish_initial(ctx: RunContext, suffix: str) -> str:
    """The ``prep`` half of PUBLISHING: the initial prompt's version."""
    ctx.initial_prompt_version_arn = publish_prompt(ctx, "initial", ctx.prompt.template, suffix)
    return ctx.initial_prompt_version_arn


def publish_optimized(ctx: RunContext, suffix: str) -> str:
    """The ``finalize`` half of PUBLISHING: the optimized prompt's version."""
    text = ctx.optimized_template or ctx.prompt.template
    ctx.optimized_prompt_version_arn = publish_prompt(ctx, "optimized", text, suffix)
    return ctx.optimized_prompt_version_arn


def write_eval_dataset(ctx: RunContext, key: str) -> str:
    """Write one prompt's held-out eval dataset (fixed key under the run); return its URI."""
    from .evaluation import render_and_upload

    if key == "optimized" and ctx.optimized_template:
        template = PromptTemplate(ctx.optimized_template)
    else:
        template = ctx.prompt
    ctx.responses_s3[key] = render_and_upload(
        template,
        ctx.heldout_rows,
        key,
        ctx,
        reference_field=getattr(ctx, "reference_field", "response"),
    )
    return ctx.responses_s3[key]
