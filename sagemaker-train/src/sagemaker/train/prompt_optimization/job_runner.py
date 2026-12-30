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
"""Entry point the pipeline step containers run.

A step container stages the package + ``RunConfig`` from S3, imports this module and
calls :func:`cli` with a group (``prep`` / ``optimize`` / ``finalize`` / ``delete``,
design 5.6). A group builds its ``RunContext`` from ``config.json`` plus the
``--in-*`` flags its upstream steps fill, and writes one state JSON file; it never
reads or writes a ``RunManifest``.

Every group is idempotent: a pipeline resume (a re-execution with the same ``run_id``)
recreates nothing, so there is no second APO job and one lineage.

This module is never imported by the package ``__init__`` (it is an entry point),
so it introduces no import-time cycle.
"""

from __future__ import absolute_import

import argparse
import logging
import os

_logger = logging.getLogger(__name__)


def _build_run(config, offline):
    """Rebuild the (un-started) run from a ``RunConfig`` with real or stub backends.

    Calls ``optimize_prompt`` directly: with ``offline=False`` it wires the same real
    backends the public entry does, so the in-step run matches the submit-side run.
    """
    from .api import optimize_prompt
    from .orchestrator import PipelineOrchestrator

    return optimize_prompt(
        project_name=config.project_name,
        model=config.model,
        prompt=config.prompt_template,
        region=config.region,
        s3_base=config.s3_base,
        role=config.role,
        offline=offline,
        dataset_source=config.dataset_source(),
        grader_spec=config.grader_spec(),
        endpoint=config.endpoint,
        inference_component=config.inference_component,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        apo_mock=config.apo_mock,
        apo_endpoint_url=config.apo_endpoint_url,
        deploy_instance_type=config.deploy_instance_type,
        deploy_config_name=config.deploy_config_name,
        deploy_role=config.deploy_role,
        deploy_accept_eula=config.deploy_accept_eula,
        deploy_fallback_instance_types=config.deploy_fallback_instance_types,
        deploy_provision_timeout_s=config.deploy_provision_timeout_s,
        deploy_spec=config.deploy_spec,
        evaluation_criteria=config.evaluation_criteria,
        eval_role_arn=config.eval_role_arn,
        mlflow_resource_arn=config.mlflow_resource_arn,
        leaderboard_arn=config.leaderboard_arn,
        project_id=config.project_id,
        eval_judge_model=config.eval_judge_model,
        eval_primary_metric=config.eval_primary_metric,
        eval_sample_record_count=config.eval_sample_record_count,
        eval_keys=getattr(config, "eval_keys", None),
        cleanup_after_run=getattr(config, "cleanup_after_run", True),
        apo_input_file=getattr(config, "apo_input_file", None),
        tags=getattr(config, "tags", None),
        prompt_variable=config.prompt_variable,
        reference_field=config.reference_field,
        run_id=config.run_id,
        orchestrator=PipelineOrchestrator(mode="pipeline"),
    )


# =========================================================================== #
# Pipeline step groups (design 5.6). No RunManifest: each group builds its
# RunContext from config.json plus the --in-* flags its upstream steps fill
# (JsonGet / step properties), and writes its outputs to one small state JSON file
# that later steps read with JsonGet.
# =========================================================================== #
PIPELINE_GROUPS = ("prep", "optimize", "finalize", "delete")
STOP_EXIT_CODE = 143  # 128 + SIGTERM

# --in-* flag -> RunContext / inputs key. Every flag is optional; a group checks
# the ones it needs.
_IN_FLAGS = (
    "target-endpoint-name",
    "target-endpoint-arn",
    "target-identifier",
    "apo-input-s3",
    "apo-job-arn",
    "apo-output-s3",
    "initial-prompt-version-arn",
    "initial-dataset-s3",
    "endpoint-name",
    "endpoint-config-name",
    "grader-lambda-arn",
    "apo-mode",
    "pipeline-execution-arn",
    "component-model-name",
    "inference-component-name",
)


class StepLog:
    """Stand-in for ``RunManifest`` inside a pipeline step.

    The phase functions record transitions; in a pipeline step these go to the log
    only. Nothing is persisted, and nothing crosses to another step this way.
    """

    def __init__(self):
        self.status = None
        self.data = {}
        self.history = []

    def record(self, status, **data):
        """Record the step's status, add it to the history and log it."""
        self.status = status
        self.history.append({"status": getattr(status, "value", status)})
        _logger.info("step: %s", getattr(status, "value", status))


_STOPPERS = []


def install_stop_handler(stoppers=None):
    """On SIGTERM, ask every registered stopper to stop its job, then exit 143.

    A stop request that fails is logged with the job and the error, and the rest are
    still tried (Req 5.2-5.3). ``stoppers`` (default: the module registry, which a
    group appends to for each job it starts) are ``(label, callable)`` pairs or bare
    callables, each called once. Returns the handler (for tests).
    """
    import signal
    import sys

    registry = _STOPPERS if stoppers is None else stoppers

    def _handler(signum=None, frame=None):
        _logger.warning("step: SIGTERM; stopping %d started job(s)", len(registry))
        for entry in list(registry):
            label, stop = entry if isinstance(entry, tuple) else (repr(entry), entry)
            try:
                stop()
                _logger.info("step: requested stop of %s", label)
            except Exception as exc:  # noqa: BLE001 -- keep stopping the rest
                _logger.error("step: could not stop %s: %r", label, exc)
        sys.exit(STOP_EXIT_CODE)

    signal.signal(signal.SIGTERM, _handler)
    return _handler


def register_stopper(label, stop):
    """Register a job the step started so SIGTERM stops it."""
    _STOPPERS.append((label, stop))


def _pipeline_context(config, offline):
    """The step's RunContext, from config.json (no manifest)."""
    run = _build_run(config, offline)
    ctx = run.context
    ctx.sagemaker_endpoint_url = getattr(config, "sagemaker_endpoint_url", None)
    return ctx


def _s3_client(ctx):
    import boto3

    return boto3.client("s3", region_name=ctx.region or "us-west-2")


def _layout(ctx):
    from .pipeline_layout import S3Layout

    return S3Layout(ctx.s3_base)


def _load_split(ctx):
    """The held-out rows and the baseline prompt, without registering anything.

    ``finalize`` needs the held-out rows that ``prep`` already checked; reading the
    split again is deterministic and registers no DataSet version a second time.
    """
    from .dataset_source import InlineDatasetSource
    from .prompt_template import resolve_baseline_prompt

    if getattr(ctx, "apo_input_file", None):
        # The run's copy of the caller's APO file (Prepare checked it) names the prompt.
        from .contract_rules import check_apo_file

        input_uri, _out = _layout(ctx).apo_paths(ctx.run_id)
        apply_apo_doc(ctx, check_apo_file(_read_s3_text(_s3_client(ctx), input_uri), input_uri))
        ctx.heldout_rows = heldout_rows(ctx) if getattr(ctx, "eval_keys", None) else []
        return
    source = ctx.dataset_source or InlineDatasetSource([])
    prepared = source.prepare(holdout_ratio=0.2)
    if ctx.prompt is None:
        ctx.prompt = resolve_baseline_prompt(None, rows=prepared.train_rows + prepared.heldout_rows)
    ctx.heldout_rows = prepared.heldout_rows


def _target_from_inputs(ctx, inputs):
    """Rebuild the TargetRef a deploy step made, from the flags prep received."""
    from .target import EndpointSource, TargetRef

    if inputs.get("target_endpoint_name"):
        ctx.target_ref = TargetRef(
            identifier=inputs.get("target_identifier") or inputs.get("target_endpoint_arn"),
            endpoint_name=inputs["target_endpoint_name"],
            owned=True,
            source=EndpointSource.DEPLOYED,
        )
    elif str(inputs.get("target_identifier") or "").startswith("arn:aws:sagemaker"):
        ctx.target_ref = TargetRef(
            identifier=inputs["target_identifier"],
            endpoint_name=ctx.endpoint_name,
            owned=False,
            source=EndpointSource.EXISTING,
        )


def group_prep(ctx, inputs, log=None):
    """Check the split, call the target once and write APO's input.

    Also publish the initial prompt and write its held-out eval dataset. Returns ``prep.json``.
    """
    from .apo_backend import write_apo_input
    from .grader_bridge import GraderBridge
    from .phases import prepare_data

    log = log or StepLog()
    if getattr(ctx, "apo_input_file", None):
        return _prep_from_file(ctx, inputs, log)
    prepare_data(ctx, log)  # reads the existing split; never makes one
    _prep_target(ctx, inputs, log)
    region = ctx.region or "us-west-2"
    bridge = ctx.grader_bridge or GraderBridge()
    grader = bridge.build(ctx.grader_spec, region=region, run_id=ctx.run_id)
    ctx.grader_fields = grader.fields
    ctx.grader_arn = grader.lambda_arn
    ctx.grader_lambda_owned = grader.lambda_owned
    input_uri, _out = _layout(ctx).apo_paths(ctx.run_id)
    ctx.apo_input_s3 = write_apo_input(ctx, _s3_client(ctx), input_uri)
    return _prep_publish(ctx)


def _prep_publish(ctx):
    """Publish the initial prompt, write its eval dataset; return ``prep.json``."""
    from .phases import publish_initial, write_eval_dataset

    publish_initial(ctx, ctx.run_id)
    # Only a prompt that gets an eval job needs its held-out eval dataset.
    keys = getattr(ctx, "eval_keys", None) or ()
    initial_dataset = write_eval_dataset(ctx, "initial") if "initial" in keys else ""
    return {
        "apo_input_s3": ctx.apo_input_s3,
        "initial_prompt_version_arn": ctx.initial_prompt_version_arn,
        "initial_dataset_s3": initial_dataset,
        "target_identifier": ctx.target_ref.identifier if ctx.target_ref else ctx.model,
        "grader_lambda_arn": (ctx.grader_arn or "") if ctx.grader_lambda_owned else "",
    }


def _read_s3_text(s3, uri):
    bucket, _, key = str(uri)[len("s3://") :].partition("/")
    return s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")


def apply_apo_doc(ctx, doc):
    """Take the run's prompt and grader from a caller-built APO input document."""
    from .contract_rules import APO_GRADER_KEYS
    from .prompt_template import PromptTemplate

    ctx.prompt = PromptTemplate(doc["promptTemplate"])
    names = ctx.prompt.variables
    # A single placeholder reads its own column (the contract), not "query".
    ctx.prompt_variable = names[0] if len(names) == 1 else "query"
    ctx.grader_fields = {key: doc[key] for key in APO_GRADER_KEYS if doc.get(key)}


def heldout_rows(ctx):
    """The evaluation rows alone (a run on an APO file has no optimization rows)."""
    from .dataset_source import _read_jsonl_ref

    ref = getattr(ctx.dataset_source, "heldout", None)
    if not ref:
        return []
    return _read_jsonl_ref(ref, region=ctx.region)


def _prep_from_file(ctx, inputs, log):
    """``Prepare`` for ``task="s3://..."``: check the caller's APO file and copy it into the run prefix.

    The file is copied as is (no rendering). Its ``promptTemplate`` is published as the initial
    prompt, and the eval rows are rendered with that template.
    """
    from .contract_rules import check_apo_file, check_file_eval_rows

    s3 = _s3_client(ctx)
    text = _read_s3_text(s3, ctx.apo_input_file)
    doc = check_apo_file(text, ctx.apo_input_file)
    apply_apo_doc(ctx, doc)
    keys = getattr(ctx, "eval_keys", None) or ()
    ctx.heldout_rows = heldout_rows(ctx) if keys else []
    if keys:
        check_file_eval_rows(
            ctx.heldout_rows, ctx.prompt.variables, getattr(ctx, "reference_field", "response")
        )
    _prep_target(ctx, inputs, log)
    layout = _layout(ctx)
    input_uri, _out = layout.apo_paths(ctx.run_id)
    s3.put_object(Bucket=layout.bucket, Key=layout.key(input_uri), Body=text.encode("utf-8"))
    ctx.apo_input_s3 = input_uri
    ctx.grader_lambda_owned = False
    _logger.info("prep: copied %s to %s", ctx.apo_input_file, input_uri)
    return _prep_publish(ctx)


def _prep_target(ctx, inputs, log):
    """The target ``Prepare`` calls once: the run's endpoint, the caller's, or Bedrock."""
    from .phases import _preflight, provision_target
    from .target import EndpointSource, TargetRef
    from .target_deploy import is_package_deploy, needs_deploy

    if inputs.get("target_endpoint_name") and is_package_deploy(ctx):
        _prep_component(ctx, inputs)
    elif inputs.get("target_endpoint_name"):
        # The endpoint the run's deploy steps made: one test request (Decision 7).
        name = inputs["target_endpoint_name"]
        result = _preflight(ctx, name, None)
        ctx.target_ref = TargetRef(
            identifier=result.identifier or inputs.get("target_endpoint_arn"),
            endpoint_name=name,
            component_name=result.component_name,
            owned=True,
            source=EndpointSource.DEPLOYED,
        )
    elif needs_deploy(ctx):
        raise ValueError(
            "[PySDK Error] prep needs --in-target-endpoint-name for a JumpStart target"
        )
    else:
        provision_target(ctx, log)  # existing endpoint pre-flight, or a Bedrock model


def _prep_component(ctx, inputs):
    """``from_model_package``: create the run's ONE inference component on the deploy steps' endpoint.

    Wait for InService and call it once. APO's ``modelId`` is then the component ARN (not
    live-tested).
    """
    from .phases import _preflight
    from .target import EndpointSource, TargetRef
    from .target_deploy import component_arn, deploy_component, deploy_name

    endpoint = inputs["target_endpoint_name"]
    model_name = inputs.get("component_model_name")
    if not model_name:
        raise ValueError("[PySDK Error] prep needs --in-component-model-name for a model package")
    if getattr(ctx, "offline", False):
        name = deploy_name(ctx.run_id)
        arn = component_arn(ctx, name)
    else:
        name, arn = deploy_component(ctx, endpoint, model_name)
    _preflight(ctx, endpoint, name)
    ctx.target_ref = TargetRef(
        identifier=arn,
        endpoint_name=endpoint,
        component_name=name,
        owned=True,
        source=EndpointSource.DEPLOYED,
    )


def group_optimize(ctx, inputs, log=None, s3=None, bedrock=None):
    """``optimize``: the mock, or with ``--in-apo-mode container`` a real Bedrock APO job.

    The mock echoes the initial prompt as APO-shaped output with no Bedrock call (Req 2.1). Returns
    ``optimize.json``.
    """
    from .apo_backend import EchoAPOBackend

    if not inputs.get("apo_input_s3"):
        raise ValueError("[PySDK Error] optimize needs --in-apo-input-s3")
    _input, out = _layout(ctx).apo_paths(ctx.run_id)
    if inputs.get("apo_mode") == "container":
        return _run_container_apo(ctx, inputs, out, bedrock=bedrock)
    backend = EchoAPOBackend(output_s3=out, input_s3=inputs["apo_input_s3"], s3=s3)
    result = backend.optimize(ctx)
    return {
        "apo_job_arn": result.apo_job_arn,
        "apo_output_s3": result.apo_output_s3,
        "job_status": result.job_status,
    }


# CreateAdvancedPromptOptimizationJob validates a SageMaker target by calling it, on
# every call (even with a reused clientToken). A busy endpoint makes that check time
# out ("Validation of SageMaker target ... timed out", seen live), so retry those,
# and throttling, with backoff before failing the step.
_APO_CREATE_ATTEMPTS = 6
# Both seen live when the target endpoint was busy serving another APO job (a chat
# call took ~18 s). prep's pre-flight already proved the endpoint answers chat
# calls, so by the time optimize runs these mean "busy", not "wrong endpoint".
_APO_BUSY_TARGET_MARKERS = ("timed out", "rejected the chat completions probe")
_APO_CREATE_RETRYABLE = (
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
)


def _create_apo_with_retry(bedrock, sleep=None, **request):
    import random
    import time

    from botocore.exceptions import ClientError

    sleep = sleep or time.sleep
    for attempt in range(1, _APO_CREATE_ATTEMPTS + 1):
        try:
            return bedrock.create_advanced_prompt_optimization_job(**request)
        except ClientError as exc:
            err = exc.response.get("Error", {})
            code, message = err.get("Code"), str(err.get("Message", ""))
            transient = code in _APO_CREATE_RETRYABLE or (
                code == "ValidationException"
                and any(marker in message for marker in _APO_BUSY_TARGET_MARKERS)
            )
            if not transient or attempt == _APO_CREATE_ATTEMPTS:
                raise
            delay = min(30 * 2 ** (attempt - 1), 300) * (0.75 + random.random() / 2)
            _logger.warning(
                "optimize: APO create failed (%s, attempt %d/%d); retrying in %.0fs: %s",
                code,
                attempt,
                _APO_CREATE_ATTEMPTS,
                delay,
                message[:200],
            )
            sleep(delay)


# A resumed run that fails APO again resubmits again; stop salting after this many.
_MAX_APO_RESUBMITS = 10
_APO_FAILED = ("Failed", "Stopped", "Expired")


def _submit_apo(bedrock, ctx, input_uri, output_uri, model_id):
    """Create the run's APO job, or get back the one this run already created.

    The ``clientToken`` is ``apo_client_token(run_id)``, so a retried step (crash,
    retry policy) gets the same job back instead of a second billed one. A resume
    (``RetryPipelineExecution``) reruns this step with the same ``RunId``, which
    would hand back the job that already failed; so while the returned job has
    ended Failed / Stopped / Expired, resubmit with the token salted by that job's
    id. Each failed attempt therefore leads to exactly one new job.
    """
    from .apo_backend import apo_client_token, apo_inference_config, create_apo_job

    from .pipeline_layout import apo_job_base_name, apo_resubmit_name

    base_name = apo_job_base_name(ctx.project_name, ctx.run_id)
    replaces = None
    for _ in range(_MAX_APO_RESUBMITS + 1):
        # APO job names are unique per account, so a resubmit also needs a new name.
        # Derive it from the replaced job's id so a crashed-and-retried step still
        # sends the same name + token and gets the same job back.
        job_name = base_name if replaces is None else apo_resubmit_name(base_name, replaces)
        resp = create_apo_job(
            lambda **request: _create_apo_with_retry(bedrock, **request),
            ctx,
            jobName=job_name,
            clientToken=apo_client_token(ctx.run_id, replaces),
            inputConfig={"s3Uri": input_uri},
            outputConfig={"s3Uri": output_uri},
            modelConfigurations=[
                {"modelId": model_id, "inferenceConfig": apo_inference_config(ctx)}
            ],
        )
        job_arn = resp["jobArn"]
        status = bedrock.get_advanced_prompt_optimization_job(jobIdentifier=job_arn).get(
            "jobStatus"
        )
        if status not in _APO_FAILED:
            return job_arn
        _logger.info("optimize: APO job %s already ended %s; resubmitting", job_arn, status)
        replaces = job_arn
    raise RuntimeError(
        "[PySDK Error] APO failed %d times for run %s; start a new run"
        % (_MAX_APO_RESUBMITS + 1, ctx.run_id)
    )


def _run_container_apo(ctx, inputs, output_uri, bedrock=None):
    """``optimize_step="container"``: run a real APO job from this step and wait for it.

    The input file (with the grader fields) is the one ``prep`` wrote. The job is
    registered with the SIGTERM handler as soon as it exists, so stopping the
    pipeline stops the APO job too (it bills while it runs, and the sweep never
    cleans up APO jobs). The wait ends ``CONTAINER_APO_MARGIN_S`` before the step's
    cap, stopping the job, so a timed-out step never leaves it running.
    """
    import boto3

    from .apo_backend import BedrockAPOBackend
    from .pipeline_layout import CONTAINER_APO_MARGIN_S, CONTAINER_OPTIMIZE_CAP_S

    region = ctx.region or "us-west-2"
    if bedrock is None:
        url = getattr(ctx, "apo_endpoint_url", None)
        bedrock = boto3.client(
            "bedrock", region_name=region, **({"endpoint_url": url} if url else {})
        )
    model_id = inputs.get("target_identifier") or ctx.model
    job_arn = _submit_apo(bedrock, ctx, inputs["apo_input_s3"], output_uri, model_id)
    register_stopper(
        "APO job %s" % job_arn,
        lambda: bedrock.stop_advanced_prompt_optimization_job(jobIdentifier=job_arn),
    )
    _logger.info("optimize: waiting on APO job %s (target=%s)", job_arn, model_id)
    waiter = BedrockAPOBackend(
        bucket=_layout(ctx).bucket,
        region=region,
        timeout_s=CONTAINER_OPTIMIZE_CAP_S - CONTAINER_APO_MARGIN_S,
    )
    status = waiter._await(bedrock, job_arn)  # raises unless Completed / PartiallyCompleted
    return {"apo_job_arn": job_arn, "apo_output_s3": output_uri, "job_status": status}


def group_finalize(ctx, inputs, log=None, s3=None, sagemaker_client=None):
    """Read the APO output and publish the optimized prompt.

    Also write its held-out eval dataset and ``results.json`` at the run prefix, then the run's
    lineage (S18, fail-soft). Returns ``summary.json``.
    """
    import hashlib
    import json

    from .results import results_document

    from .apo_backend import read_apo_output
    from .phases import publish_optimized, write_eval_dataset

    for flag in ("apo_job_arn", "apo_output_s3"):
        if not inputs.get(flag):
            raise ValueError("[PySDK Error] finalize needs --in-%s" % flag.replace("_", "-"))
    _load_split(ctx)
    _target_from_inputs(ctx, inputs)
    ctx.apo_job_arn = inputs["apo_job_arn"]
    ctx.apo_output_s3 = inputs["apo_output_s3"]
    ctx.optimized_template, ctx.apo_scores = read_apo_output(
        s3 or _s3_client(ctx), ctx.apo_job_arn, ctx.apo_output_s3
    )
    publish_optimized(ctx, ctx.run_id)
    keys = getattr(ctx, "eval_keys", None) or ()
    optimized_dataset = write_eval_dataset(ctx, "optimized") if "optimized" in keys else ""
    text = ctx.optimized_template or ctx.prompt.template
    ctx.initial_prompt_version_arn = inputs.get("initial_prompt_version_arn") or None
    ctx.execution_arn = inputs.get("pipeline_execution_arn") or ctx.execution_arn
    layout = _layout(ctx)
    results_uri = layout.results_uri(ctx.run_id)
    document = results_document(ctx, inputs.get("pipeline_execution_arn"))
    (s3 or _s3_client(ctx)).put_object(
        Bucket=layout.bucket,
        Key=layout.key(results_uri),
        Body=json.dumps(document, indent=2).encode(),
    )
    _logger.info("finalize: wrote %s", results_uri)
    _record_lineage(ctx, layout, text, sagemaker_client)
    return {
        "apo_job_arn": ctx.apo_job_arn,
        "initial_prompt_version_arn": inputs.get("initial_prompt_version_arn") or "",
        "optimized_prompt_version_arn": ctx.optimized_prompt_version_arn,
        "initial_dataset_s3": inputs.get("initial_dataset_s3") or "",
        "optimized_dataset_s3": optimized_dataset,
        "optimized_template_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def _record_lineage(ctx, layout, optimized_text, sagemaker_client=None):
    """The APO job Action, the input and prompt Artifacts and their edges (S18).

    Fail-soft: lineage never fails ``Finalize``. Offline (no client given) it is skipped.
    """
    from .lineage import record_lineage
    from .target_deploy import _ctx_client

    if getattr(ctx, "offline", False) and sagemaker_client is None:
        return {}
    try:
        sm = _ctx_client(ctx, sagemaker_client)
    except Exception as exc:  # noqa: BLE001
        _logger.warning("lineage: no SageMaker client (%r); not recorded", exc)
        return {}
    input_uri, _out = layout.apo_paths(ctx.run_id)
    # A pipeline step rebuilds ctx from the step config, which carries the APO rows'
    # DataSet only on the dataset source.
    if not getattr(ctx, "dataset_version", None):
        ctx.dataset_version = getattr(ctx.dataset_source, "train_version", None)
    return record_lineage(
        sm,
        ctx,
        input_uri=input_uri,
        initial_prompt_arn=ctx.initial_prompt_version_arn,
        optimized_prompt_arn=ctx.optimized_prompt_version_arn,
        initial_text=ctx.prompt.template if ctx.prompt else None,
        optimized_text=optimized_text,
    )


def group_delete(ctx, inputs, log=None, sagemaker_client=None, lambda_client=None):
    """Delete the run's endpoint, endpoint config and models on the run's plane.

    The names are the ones the deploy steps report. It also deletes the grader Lambda the run made.
    Fails only when the endpoint delete fails.
    """
    from .grader_bridge import delete_owned_grader
    from .target_deploy import _ctx_client, delete_by_names

    sm = _ctx_client(ctx, sagemaker_client)
    delete_by_names(
        sm,
        ctx.run_id,
        endpoint_name=inputs.get("endpoint_name"),
        config_name=inputs.get("endpoint_config_name"),
        model_names=inputs.get("model_name") or [],
        component_name=inputs.get("inference_component_name"),
    )
    # Only a Lambda this run made is passed in (prep reports it only when owned), and
    # delete_owned_grader re-checks the name prefix and owner tag.
    delete_owned_grader(inputs.get("grader_lambda_arn"), ctx.region, lambda_client)
    return None


def _group_of(name):
    """The group for ``--phases``: a group name, or the step name that runs it (D9)."""
    from .pipeline_layout import STEP_GROUPS, canonical_step_name

    return STEP_GROUPS.get(canonical_step_name(name), name)


_GROUP_FUNCS = {
    "prep": group_prep,
    "optimize": group_optimize,
    "finalize": group_finalize,
    "delete": group_delete,
}


def write_state(state_dir, group, state):
    """Write a group's state JSON to the step's ``state`` output directory."""
    import json
    import os

    from .pipeline_layout import GROUP_STATE_FILES

    group = _group_of(group)
    if state is None or group not in GROUP_STATE_FILES:
        return None
    os.makedirs(state_dir, exist_ok=True)
    path = os.path.join(state_dir, GROUP_STATE_FILES[group])
    with open(path, "w") as handle:
        json.dump(state, handle)
    _logger.info("step %s: wrote %s", group, path)
    return path


def run_pipeline_group(config, group, inputs=None, state_dir=None, offline=None):
    """Run one pipeline step group and write its state file. Returns the state dict.

    A failing group deletes nothing (D7): the run's endpoint stays so ``retry()``
    can reuse it; ``Release`` (after a successful run), ``release()`` /
    ``stop()`` and the next start's sweep (after a TTL) delete it.
    """
    from .pipeline_layout import STATE_LOCAL_PATH

    group = _group_of(group)
    if group not in PIPELINE_GROUPS:
        raise ValueError("[PySDK Error] unknown pipeline group %r" % group)
    install_stop_handler()
    offline = config.offline if offline is None else offline
    inputs = dict(inputs or {})
    ctx = _pipeline_context(config, offline)
    state = _GROUP_FUNCS[group](ctx, inputs)
    write_state(state_dir or STATE_LOCAL_PATH, group, state)
    return state


def parse_cli(argv):
    """Parse the step container's arguments (``--config``, ``--phases``, ``--in-*``)."""
    parser = argparse.ArgumentParser(prog="job_runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--phases", default=None)
    parser.add_argument("--state-dir", default=None)
    for flag in _IN_FLAGS:
        parser.add_argument("--in-%s" % flag, dest=flag.replace("-", "_"), default=None)
    parser.add_argument("--in-model-name", dest="model_name", action="append", default=[])
    args = parser.parse_args(argv)
    inputs = {flag.replace("-", "_"): getattr(args, flag.replace("-", "_")) for flag in _IN_FLAGS}
    inputs = {k: v for k, v in inputs.items() if v not in (None, "")}
    inputs["model_name"] = [m for m in args.model_name if m]
    return args, inputs


EXIT_MESSAGE_PATH = "/opt/ml/output/message"
EXIT_MESSAGE_MAX_BYTES = 1024  # DescribeProcessingJob.ExitMessage keeps the first 1 KB


def write_exit_message(text, path=None):
    """Save ``text`` where SageMaker returns it as the job's ``ExitMessage``.

    Without it a failed step's reason is only ``AlgorithmError: , exit code: 1``.
    Best-effort: a write that fails never hides the original error.
    """
    path = path or EXIT_MESSAGE_PATH
    data = str(text).encode("utf-8")[:EXIT_MESSAGE_MAX_BYTES].decode("utf-8", "ignore")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(data)
    except OSError as exc:
        _logger.warning("job_runner: could not write %s: %r", path, exc)


def cli(argv=None):
    """Container entry point the pipeline bootstrap calls with every argument."""
    import sys

    from . import telemetry

    telemetry.disable()
    _configure_container_logging()
    args, inputs = parse_cli(sys.argv[1:] if argv is None else argv)
    if not args.phases or _group_of(args.phases) not in PIPELINE_GROUPS:
        raise ValueError(
            "[PySDK Error] --phases must name a pipeline group %s; got %r"
            % (PIPELINE_GROUPS, args.phases)
        )
    from .job_mode import RunConfig

    with open(args.config) as handle:
        config = RunConfig.from_json(handle.read())
    _logger.info("job_runner: pipeline group %s for run %s", args.phases, config.run_id)
    try:
        run_pipeline_group(config, args.phases, inputs, state_dir=args.state_dir)
    except Exception as exc:
        write_exit_message("%s: %s" % (type(exc).__name__, exc))
        raise
    return 0


def _configure_container_logging():
    """Emit INFO logs to the container's stderr so CloudWatch captures phase progress.

    The pipeline step containers run this module directly (via ``bootstrap.py``),
    where the root logger has no handlers and defaults to WARNING -- so every
    phase's ``_logger.info(...)`` is dropped and CloudWatch shows only the pip
    install stderr and uncaught tracebacks. That makes a successful step's logs
    look empty. Configure the root logger once at the container entry point so the
    phase/backend progress is captured.

    The top-level ``sagemaker`` logger carries only a ``NullHandler`` (added in
    ``sagemaker.core.__init__``) and still propagates, so records reach the root
    handler this installs. Honors ``SAGEMAKER_APO_LOG_LEVEL`` (default ``INFO``).
    """
    import os

    level_name = os.environ.get("SAGEMAKER_APO_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # ``basicConfig`` is a no-op if the root logger already has a handler (for
    # example if an imported module configured one), so force the level too.
    logging.getLogger().setLevel(level)


if __name__ == "__main__":  # pragma: no cover -- container entry point
    raise SystemExit(cli())
