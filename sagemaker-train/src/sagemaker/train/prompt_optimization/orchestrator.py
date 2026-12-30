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
"""Orchestration: one prompt optimization run is one execution of the project's pipeline.

``PipelineOrchestrator`` upserts the project's pipeline, starts the execution and
reads it back (status, wait, retry, attach, results). The steps run the phase
groups in ``job_runner``.
"""

from __future__ import absolute_import

import abc
import logging
from typing import Any, Dict, List, Optional

from .context import RunContext
from .manifest import RunManifest

_logger = logging.getLogger(__name__)

# One pipeline per project: runs of the same project that start together race on
# UpdatePipeline, and the loser gets ConflictException ("modified since your last
# read"; seen live on beta). Each retry re-sends this run's own definition.
_UPSERT_ATTEMPTS = 5


def _upsert_with_retry(pipeline, sleep=None, **kwargs):
    """``pipeline.upsert(**kwargs)``, retried on ConflictException with jittered backoff."""
    import random
    import time

    from botocore.exceptions import ClientError

    sleep = sleep or time.sleep
    for attempt in range(1, _UPSERT_ATTEMPTS + 1):
        try:
            return pipeline.upsert(**kwargs)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code != "ConflictException" or attempt == _UPSERT_ATTEMPTS:
                raise
            delay = min(2**attempt, 16) * (0.5 + random.random() / 2)
            _logger.info(
                "pipeline: upsert conflict (attempt %d/%d), retrying in %.1fs",
                attempt,
                _UPSERT_ATTEMPTS,
                delay,
            )
            sleep(delay)


_VERSION_LOOKBACK = 10  # recent pipeline versions searched for this run's graph


def _freeze_definition(pipeline) -> Optional[str]:
    """Render ``pipeline``'s graph once and make every later ``definition()`` return it.

    Each render gives the eval steps a new JobName suffix (``-<epoch>-<hex>``, which
    ``trim_request_dict`` keeps), so a second render never equals the version the
    upsert wrote, and ``_written_version`` would refuse a run whose own graph is
    there (seen live on beta). The upsert and the version lookup must read the
    same text.
    """
    render = getattr(pipeline, "definition", None)
    if not callable(render):
        return None
    definition = render()
    pipeline.definition = lambda: definition
    return definition


def _written_version(pipeline, upserted) -> Any:
    """The pipeline version the upsert wrote (S2).

    UpdatePipeline returns it. When the response has none (CreatePipeline, or a
    plane that omits it), the recent versions (``ListPipelineVersions``, newest
    first) are read and the one whose definition is this run's graph is used: the
    graph names the run id, so no other run's version matches. A new pipeline's
    version 1 is found this way too. No match, or the versions cannot be read:
    raise rather than start on another run's graph.
    """
    import json

    version_id = (upserted or {}).get("PipelineVersionId")
    if version_id:
        return version_id
    name = getattr(pipeline, "name", None)
    try:
        sm = pipeline.sagemaker_session.sagemaker_client
        ours = json.loads(pipeline.definition())
        summaries = sm.list_pipeline_versions(
            PipelineName=name, SortOrder="Descending", MaxResults=_VERSION_LOOKBACK
        ).get("PipelineVersionSummaries", [])
        for summary in summaries:
            candidate = summary.get("PipelineVersionId")
            desc = sm.describe_pipeline(PipelineName=name, PipelineVersionId=candidate)
            if json.loads(desc.get("PipelineDefinition") or "{}") == ours:
                _logger.info("pipeline: upsert gave no version; %s matches this run", candidate)
                return candidate
    except Exception as exc:  # noqa: BLE001 -- name the failure below
        raise RuntimeError(
            "[PySDK Error] the upsert of pipeline %s returned no PipelineVersionId and its "
            "versions could not be read (%r); not starting, since the run could execute "
            "another run's graph" % (name, exc)
        )
    raise RuntimeError(
        "[PySDK Error] the upsert of pipeline %s returned no PipelineVersionId and none of "
        "its %d newest versions holds this run's graph; not starting, since the run could "
        "execute another run's graph" % (name, _VERSION_LOOKBACK)
    )


class Orchestrator(abc.ABC):
    """Starts a run and reads it back; :class:`PipelineOrchestrator` is the implementation."""

    @abc.abstractmethod
    def execute(self, ctx: RunContext, manifest: RunManifest, resume: bool = False) -> None:
        """Start (or, with ``resume``, retry) the run."""

    def wait(self, manifest: RunManifest) -> None:
        """Block until the run is terminal (no-op until an execution exists)."""
        return None


class PipelineOrchestrator(Orchestrator):
    """Runs the run as one execution of the project's pipeline.

    The graph (design 3.1, D9 names): ``[Model -> EndpointConfig -> Endpoint] ->
    Prepare -> PromptOptimization -> Finalize -> EvaluateInitial | EvaluateOptimized
    -> [Release]``.
    One pipeline per project (``apo-<project_name>``), upserted at each ``start()``;
    one execution per run, with the Parameters ``RunId``, ``ConfigUri`` and
    ``TargetModel``. Steps pass values only through pipeline expressions; the run
    state is the execution, its step metadata and ``summary.json``
    (:mod:`pipeline_state`). No ``RunManifest`` is used.

    ``optimize_step`` picks the ``optimize`` step: ``"container"`` (default, a
    ProcessingStep that runs a real Bedrock APO job and waits for it) or ``"mock"``
    (a ProcessingStep running ``EchoAPOBackend``, for tests).
    """

    OPTIMIZE_STEPS = ("container", "mock")

    def __init__(
        self,
        mode: str = "pipeline",
        image_uri: Optional[str] = None,
        instance_type: str = "ml.m5.large",
        pipeline_name: Optional[str] = None,
        pipeline_endpoint_url: Optional[str] = None,
        poll_interval_s: int = 30,
        max_poll_interval_s: int = 120,
        optimize_step: str = "container",
        run_title: Optional[str] = None,
        sagemaker_session: Any = None,
    ):
        if optimize_step not in self.OPTIMIZE_STEPS:
            raise ValueError(
                "[PySDK Error] optimize_step must be 'container' or 'mock', not %r"
                % (optimize_step,)
            )
        if pipeline_name and not str(pipeline_name).startswith(PIPELINE_NAME_PREFIX):
            # The managed policy grants Retry/Stop/ListPipelineParametersForExecution on
            # pipeline/apo-*/execution/* only; a pipeline named otherwise cannot be
            # retried or stopped by the execution role.
            raise ValueError(
                "[PySDK Error] pipeline_name must start with %r (the managed policy's "
                "pipeline scope); got %r" % (PIPELINE_NAME_PREFIX, pipeline_name)
            )
        self.mode = mode
        self.image_uri = image_uri
        self.instance_type = instance_type
        self.pipeline_name = pipeline_name
        # The run's SageMaker plane: SDK setup's URL. None => the default client's
        # plane (``AWS_ENDPOINT_URL_SAGEMAKER`` when the caller set it). Every
        # resource of the run -- pipeline, steps, eval jobs, target endpoint -- goes
        # on this one plane.
        self.pipeline_endpoint_url = pipeline_endpoint_url
        # The caller's SageMaker Session (D10): this process's boto3 clients come from
        # its boto_session. None => the run context's, else the default session.
        self.sagemaker_session = sagemaker_session
        self.poll_interval_s = poll_interval_s
        self.max_poll_interval_s = max_poll_interval_s
        self.optimize_step = optimize_step
        self.run_title = run_title
        self._execution = None
        self._execution_arn = None
        self._ctx = None
        self._state = None

    def execute(self, ctx, manifest, resume=False):
        """Start the pipeline, or resume (retry) the same execution when ``resume`` is set."""
        # No RunManifest (design 5.5): the run state is the execution. resume()
        # retries that same execution.
        if resume:
            self.resume(ctx)
        else:
            self._start_pipeline(ctx)

    @property
    def execution_arn(self) -> Optional[str]:
        """The execution ARN: the one set here, else the execution object's ``arn``."""
        if self._execution_arn:
            return self._execution_arn
        return getattr(self._execution, "arn", None)

    def _region(self, ctx: Optional[RunContext]) -> str:
        return (getattr(ctx, "region", None) if ctx is not None else None) or "us-west-2"

    def _caller_session(self, ctx: Optional[RunContext] = None):
        """The caller's SageMaker Session for this process's clients (D10), or None."""
        if self.sagemaker_session is not None:
            return self.sagemaker_session
        return getattr(ctx if ctx is not None else self._ctx, "sagemaker_session", None)

    def _start_pipeline(self, ctx: RunContext) -> None:
        """``start()`` (design 5.2): sweep, prepare, stage, build, upsert, start."""
        from .aws_clients import client
        from .job_mode import RunConfig
        from .pipeline_graph import (
            CONFIG_URI,
            RUN_ID,
            TARGET_MODEL_PARAM,
            S3Layout,
            stage_code_once,
            stage_config,
        )
        from .target_deploy import needs_deploy, prepare_deploy, sweep_stale

        layout = S3Layout(ctx.s3_base)
        region = self._region(ctx)
        ctx.sagemaker_endpoint_url = self.pipeline_endpoint_url
        if self.sagemaker_session is None:
            self.sagemaker_session = getattr(ctx, "sagemaker_session", None)
        if needs_deploy(ctx) and not getattr(ctx, "offline", False):
            # A stopped / timed-out run never reaches its delete step; delete what
            # such runs left behind before deploying another endpoint (Req 4.6).
            self._sweep_region = region
            sweep_stale(
                ctx, is_run_active=self._run_is_active, pipeline_name=self._pipeline_name(ctx)
            )
        # Resolve the target's hosting config and check its context window HERE --
        # the step image has no ModelBuilder -- so a bad target fails before anything
        # is billed. The deploy steps are built from the result.
        prepare_deploy(ctx)
        s3 = client(self._caller_session(ctx), "s3", region)
        code_uri = stage_code_once(layout, s3)
        config = RunConfig.from_ctx(ctx, None, role=getattr(ctx, "role", None))
        config_uri = stage_config(layout, s3, ctx.run_id, config.to_json())
        pipeline = self._build_pipeline(ctx, layout.bucket, code_uri)
        # Render the graph once and use that text for the upsert and the version
        # lookup (``_freeze_definition``).
        _freeze_definition(pipeline)
        # Tag the pipeline in the upsert call (the pipelines skill's rule, Req 10.1).
        upserted = _upsert_with_retry(
            pipeline, role_arn=getattr(ctx, "role", None), tags=self._pipeline_tags(ctx) or None
        )
        # Start on the version this call wrote, not "latest": two runs of one project
        # starting together would otherwise run each other's graph (S2).
        version_id = _written_version(pipeline, upserted)
        self._execution = pipeline.start(
            parameters={
                RUN_ID: ctx.run_id,
                CONFIG_URI: config_uri,
                TARGET_MODEL_PARAM: self._target_model(ctx),
            },
            execution_display_name=self.display_name(ctx),
            pipeline_version_id=version_id,
        )
        self._execution_arn = getattr(self._execution, "arn", None)
        ctx.execution_arn = self._execution_arn
        try:
            ctx.pipeline_version_id = self._execution.describe().get("PipelineVersionId")
        except Exception as exc:  # noqa: BLE001 -- informational; the run is started
            _logger.warning("pipeline: could not read the execution's version: %r", exc)
        self._ctx = ctx
        _logger.info(
            "OPTIMIZING(pipeline): started %s (version %s)",
            self._execution_arn,
            getattr(ctx, "pipeline_version_id", None),
        )
        self._record_execution(ctx)

    def _record_execution(self, ctx: RunContext) -> None:
        """The run's node in the project's lineage, written here and not in a step.

        A run that fails early would never reach a step (the reference pipelines skill's rule).
        Fail-soft; offline runs skip it.
        """
        if getattr(ctx, "offline", False) or not self._execution_arn:
            return
        from .lineage import record_execution
        from .target_deploy import _ctx_client

        try:
            sm = _ctx_client(ctx)
        except Exception as exc:  # noqa: BLE001 -- the run is started; lineage is extra
            _logger.warning("lineage: no SageMaker client (%r); run not recorded", exc)
            return
        record_execution(sm, ctx, self._execution_arn)

    @staticmethod
    def _target_model(ctx: RunContext) -> str:
        """``TargetModel``: the Bedrock model id or the existing endpoint's ARN.

        For a run that deploys its own target, it is the hub-content or model-package ARN.

        Never ''. ``StartPipelineExecution`` rejects an empty parameter value, so an
        empty ``TargetModel`` made every JumpStart and model-package run fail to
        start. The steps never read this value (a deploying run's endpoint comes
        from its deploy steps); only the sweep does, and it looks only for an
        ``:endpoint/`` ARN, which a hub-content or model-package ARN is not.
        """
        from .target_deploy import needs_deploy

        if needs_deploy(ctx):
            return str(ctx.model)
        if ctx.endpoint_name:
            return "arn:aws:sagemaker:%s:%s:endpoint/%s" % (
                ctx.region or "us-west-2",
                ctx.account,
                ctx.endpoint_name,
            )
        return str(ctx.model)

    @staticmethod
    def _pipeline_tags(ctx: RunContext) -> List[Dict[str, str]]:
        """The tags upserted onto the project's SHARED pipeline.

        Only ``sagemaker:project-id`` (S3).

        Upsert merges a pipeline's old tags with the new ones, so per-run values
        (the caller's ``tags``, the run's Leaderboard) would pile up across runs and,
        past 50 tags, make every later ``start()`` of the project fail. They go on
        the run's own resources instead (:meth:`_step_tags`, the eval jobs, the
        endpoint, ...).
        """
        project_id = getattr(ctx, "project_id", None)
        return [{"Key": "sagemaker:project-id", "Value": project_id}] if project_id else []

    @staticmethod
    def _provenance_tags(ctx: RunContext) -> List[Dict[str, str]]:
        """Project-provenance tags of each of the run's step jobs.

        These are not pipeline tags: see :meth:`_pipeline_tags`.

        The execution cannot carry tags (AddTags on it is rejected); it stays
        attributable through the step jobs' auto-applied
        ``sagemaker:pipeline-execution-arn`` tag.

        Reuses the same keys the gen-2 eval job carries, so a resource-group / cost
        query can gather every resource for a project. On the pipeline these are
        descriptive only (nothing on the prod plane acts on them); the leaderboard
        routing stays load-bearing solely on the gen-2 eval job.
        """
        tags: List[Dict[str, str]] = []
        for key, value in (
            ("sagemaker:project-id", getattr(ctx, "project_id", None)),
            ("sagemaker:leaderboard-arn", getattr(ctx, "leaderboard_arn", None)),
        ):
            if value:
                tags.append({"Key": key, "Value": value})
        # The caller's own tags (S17), on every step job (not the shared pipeline).
        from .tags import caller_tags

        return tags + caller_tags(ctx)

    @staticmethod
    def _step_tags(ctx: RunContext) -> List[Dict[str, str]]:
        """Tags applied to every step's ProcessingJob at CreateProcessingJob create-time.

        The ownership marker (``apo-skeleton-owned``) plus the project provenance
        (``sagemaker:project-id`` / ``sagemaker:leaderboard-arn``), so a resource-group
        / cost query on the project catches each step job -- not just the pipeline
        definition. Create-time tagging is used (the reserved ``sagemaker:`` prefix is
        accepted there), so the provenance is part of the job spec and lands reliably.
        """
        return [
            {"Key": "apo-skeleton-owned", "Value": "true"}
        ] + PipelineOrchestrator._provenance_tags(ctx)

    def _pipeline_session(self, bucket, region):
        """Build the PipelineSession on the run's plane (design section 4).

        ``pipeline_endpoint_url`` is SDK setup's plane URL. The pipeline, every step,
        both eval ``JobStep``s and the endpoint steps go through this session, so they
        all land on that plane. ``None`` keeps the default client, which follows the
        caller's ``AWS_ENDPOINT_URL_SAGEMAKER``. The boto session is the caller's
        ``sagemaker_session.boto_session`` when the run has one (D10).
        """
        import boto3

        from sagemaker.core.workflow.pipeline_context import PipelineSession

        from .aws_clients import boto_session as caller_boto_session

        kwargs = {"endpoint_url": self.pipeline_endpoint_url} if self.pipeline_endpoint_url else {}
        boto_session = caller_boto_session(self._caller_session())
        if boto_session is not None:
            kwargs["region_name"] = region
        else:
            boto_session = boto3.session.Session(region_name=region)
        from sagemaker.core.utils.utils import SageMakerClient

        sm_client = SageMakerClient(session=boto_session, **kwargs).sagemaker_client
        return PipelineSession(
            boto_session=boto_session, default_bucket=bucket, sagemaker_client=sm_client
        )

    def _build_pipeline(self, ctx: RunContext, bucket, code_uri):
        """The run's graph as a ``Pipeline`` (design 3), shape picked by the target."""
        from sagemaker.mlops.workflow.pipeline import Pipeline

        from .job_mode import default_step_image, step_environment
        from .pipeline_graph import S3Layout, StepEnv, assemble_steps, pipeline_parameters

        region = self._region(ctx)
        session = self._pipeline_session(bucket, region)
        params = pipeline_parameters()
        env = StepEnv(
            session=session,
            image_uri=self.image_uri or default_step_image(region, self.instance_type),
            role=getattr(ctx, "role", None),
            instance_type=self.instance_type,
            environment=step_environment(region, self.pipeline_endpoint_url),
            # Every step job carries the owned marker plus the project provenance.
            tags=self._step_tags(ctx),
            code_uri=code_uri,
            layout=S3Layout(ctx.s3_base),
            params=params,
        )
        from .pipeline_graph import container_optimize_step, mock_optimize_step

        factory = (
            container_optimize_step if self.optimize_step == "container" else mock_optimize_step
        )
        steps = assemble_steps(
            ctx,
            env,
            optimize_factory=factory,
            plane_url=self.pipeline_endpoint_url,
        )
        from sagemaker.core.workflow.pipeline_definition_config import PipelineDefinitionConfig

        return Pipeline(
            name=self._pipeline_name(ctx),
            parameters=list(params.values()),
            steps=steps,
            sagemaker_session=session,
            # Keep each step's job name as a prefix, so the eval jobs (and so the
            # leaderboard rows) read apo-eval-<run>-<key> instead of pipelines-<id>-...
            pipeline_definition_config=PipelineDefinitionConfig(use_custom_job_prefix=True),
        )

    def _pipeline_name(self, ctx: RunContext) -> str:
        """``apo-<project_id>`` (name-safe, at most 82 characters) when the run names a project.

        Else ``apo-<project_name>``: one pipeline per project (Req 6.3).
        """
        if self.pipeline_name:
            return self.pipeline_name[:256]
        project_id = getattr(ctx, "project_id", None)
        if project_id:
            return _safe_name(PIPELINE_NAME_PREFIX + str(project_id), PIPELINE_NAME_MAX)
        return _safe_name(PIPELINE_NAME_PREFIX + str(ctx.project_name), 256)

    def display_name(self, ctx: RunContext) -> str:
        """Execution display name ``<run title or "run">-<RunId>`` (Req 6.7)."""
        title = self.run_title or getattr(ctx, "run_title", None) or "run"
        return _safe_name("%s-%s" % (title, ctx.run_id or "run"), 82)

    def _run_is_active(self, tags) -> Optional[bool]:
        """For sweep_stale: is the run that owns an endpoint (by its tags) still going?

        True while any execution of its pipeline is Executing or Stopping, False when
        none is, None when that cannot be told (no pipeline tag, pipeline not found,
        or the lookup failed) -- the sweep keeps the endpoint then.
        """
        pipeline = tags.get("apo-pipeline")
        if not pipeline:
            return None
        from .aws_clients import client

        sm = client(
            self._caller_session(),
            "sagemaker",
            getattr(self, "_sweep_region", None) or "us-west-2",
            endpoint_url=self.pipeline_endpoint_url,
        )
        try:
            summaries = sm.list_pipeline_executions(PipelineName=pipeline, MaxResults=20).get(
                "PipelineExecutionSummaries", []
            )
        except Exception as exc:  # noqa: BLE001
            _logger.warning("sweep: could not list executions of %s: %r", pipeline, exc)
            return None
        return any(s.get("PipelineExecutionStatus") in ("Executing", "Stopping") for s in summaries)

    def _run_state(self, ctx: Optional[RunContext] = None):
        from .pipeline_state import PipelineRunState

        if self._state is None or self._state.execution_arn != self.execution_arn:
            self._state = PipelineRunState(
                self.execution_arn,
                region=self._region(ctx or self._ctx),
                endpoint_url=self.pipeline_endpoint_url,
                sagemaker_session=self._caller_session(ctx),
            )
        return self._state

    def status(self, ctx: Optional[RunContext] = None) -> str:
        """The execution's status, as ``DescribePipelineExecution`` reports it."""
        return self._run_state(ctx).status()

    def wait(self, manifest: Optional[RunManifest] = None) -> None:
        """Poll the execution to a terminal status (backoff 30 s -> 120 s).

        Reads the execution only; no manifest (design 5.3). Raises with the failed
        steps and their reasons unless the execution ``Succeeded``.
        """
        if self.mode != "pipeline" or not self.execution_arn:
            return
        import time

        from .pipeline_state import TERMINAL

        state = self._run_state()
        delay = self.poll_interval_s
        status = state.status()
        while status not in TERMINAL:
            time.sleep(delay)
            delay = min(delay * 1.5, self.max_poll_interval_s)
            status = state.status()
        if status != "Succeeded":
            failed = state.failed_steps()
            detail = "; ".join("%s: %s" % (n, r or "no reason") for n, r in failed)
            raise RuntimeError(
                "[PySDK Error] pipeline execution %s ended %s%s"
                % (self.execution_arn, status, (" (%s)" % detail) if detail else "")
            )

    def resume(self, ctx: Optional[RunContext] = None) -> None:
        """Retry the run's execution (design 5.4, Req 7).

        Only a ``Failed`` execution is retried, with ``RetryPipelineExecution`` on the
        same ARN: no staging, no upsert, no new execution, so the retried steps run
        the version and code the execution started with. Any other status raises
        ``ValueError`` naming it, with no service call.
        """
        import hashlib

        if not self.execution_arn:
            raise ValueError("[PySDK Error] retry() needs a started (or attached) execution")
        state = self._run_state(ctx)
        desc = state.describe()
        status = desc.get("PipelineExecutionStatus")
        if status != "Failed":
            raise ValueError(
                "[PySDK Error] retry() needs a Failed execution; %s is %s"
                % (self.execution_arn, status)
            )
        # Stable for one failed state of the execution (a repeated resume() of the
        # same failure is one retry); a later failure has a new LastModifiedTime.
        token = hashlib.sha256(
            ("%s#%s" % (self.execution_arn, desc.get("LastModifiedTime"))).encode()
        ).hexdigest()
        state.sm.retry_pipeline_execution(
            PipelineExecutionArn=self.execution_arn, ClientRequestToken=token
        )
        _logger.info("resume: retrying %s", self.execution_arn)

    def attach(self, execution_arn: str) -> "PipelineOrchestrator":
        """Bind this orchestrator to an existing execution (``PromptOptimizationRun.attach``)."""
        self.mode = "pipeline"
        self._execution = None
        self._execution_arn = execution_arn
        self._state = None
        return self

    def load_results(self, ctx: RunContext) -> RunContext:
        """Fill ``ctx`` from ``summary.json``, the eval steps' job ARNs and their scores."""
        state = self._run_state(ctx)
        steps = state.steps()
        try:
            summary = state.summary(steps)
        except Exception as exc:  # noqa: BLE001 -- finalize may not have run
            _logger.warning("results: no summary.json yet: %r", exc)
            summary = {}
        for key in ("apo_job_arn", "initial_prompt_version_arn", "optimized_prompt_version_arn"):
            if summary.get(key):
                setattr(ctx, key, summary[key])
        for key, field in (
            ("initial", "initial_dataset_s3"),
            ("optimized", "optimized_dataset_s3"),
        ):
            if summary.get(field):
                ctx.responses_s3[key] = summary[field]
        ctx.eval_job_arns.update(state.eval_job_arns(steps))
        ctx.scores.update(state.eval_scores(getattr(ctx, "eval_primary_metric", None), steps))
        graded = {k: v for k, v in ctx.scores.items() if isinstance(v.get("quality"), (int, float))}
        # The leaderboard ranks; this is only the convenience pick results.winner shows.
        ctx.winner_key = max(graded, key=lambda k: graded[k]["quality"]) if graded else None
        ctx.execution_arn = self.execution_arn
        return ctx

    def preview(self, ctx: RunContext, bucket: Optional[str] = None, code_uri: str = "s3://code"):
        """The step graph this run would get (names, types, dependencies); no AWS write."""
        import json

        from .pipeline_graph import S3Layout, describe_graph

        from .target_deploy import needs_deploy

        layout = S3Layout(ctx.s3_base)
        restore = None
        if needs_deploy(ctx) and not getattr(ctx, "deploy_spec", None):
            # Shape only: resolving the real spec would create (and delete) a Model.
            restore = ctx.deploy_spec
            ctx.deploy_spec = _preview_spec(ctx)
        try:
            pipeline = self._build_pipeline(ctx, bucket or layout.bucket, code_uri)
            return describe_graph(json.loads(pipeline.definition()))
        finally:
            if restore is not None or (ctx.deploy_spec or {}).get("name") == "po-preview":
                ctx.deploy_spec = restore


PIPELINE_NAME_MAX = 82  # a pipeline named by project_id (contract)
PIPELINE_NAME_PREFIX = "apo-"  # the managed policy scopes execution control to pipeline/apo-*

# A placeholder deploy spec: preview() needs only the graph's shape.
_PREVIEW_DEPLOY_SPEC = {
    "name": "po-preview",
    "instance_type": "ml.g5.xlarge",
    "execution_role_arn": "arn:aws:iam::000000000000:role/preview",
    "primary_container": {"Image": "preview"},
    "fallbacks": [],
    "variant": {},
}


def _preview_spec(ctx) -> Dict[str, Any]:
    from .target_deploy import is_package_deploy, package_deploy_spec

    if not is_package_deploy(ctx):
        return _PREVIEW_DEPLOY_SPEC
    spec = package_deploy_spec(
        ctx,
        "ml.g5.xlarge",
        _PREVIEW_DEPLOY_SPEC["execution_role_arn"],
        _PREVIEW_DEPLOY_SPEC["primary_container"],
    )
    spec["name"] = spec["component"]["name"] = "po-preview"
    return spec


def _safe_name(raw: str, cap: int) -> str:
    """Fit the pipeline / display-name pattern ``[a-zA-Z0-9](-*[a-zA-Z0-9])*``."""
    import re

    name = re.sub(r"[^A-Za-z0-9-]+", "-", str(raw))
    name = re.sub(r"-{2,}", "-", name).strip("-")[:cap].rstrip("-")
    return name or "apo"
