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
"""PromptOptimizationRun: the handle ``PromptOptimizer.optimize()`` returns.

The contract is ``arn``, ``run_id``, ``run_prefix``, ``status``, ``current_step``,
``results``, ``wait``, ``retry``, ``stop``, ``release``, ``describe``, ``from_arn``.
"""

from __future__ import absolute_import

import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional

from .telemetry import T as _T

from .context import RunContext
from .manifest import RunManifest, RunStatus
from .orchestrator import Orchestrator, PipelineOrchestrator
from .results import PromptOptimizationResults
from .telemetry import emitter as _emitter

_logger = logging.getLogger(__name__)
# What from_arn accepts: a pipeline execution ARN (any partition / account form).
_EXECUTION_ARN = re.compile(
    r"^arn:aws[a-z-]*:sagemaker:[^:]+:[^:]+:pipeline/[^/]+/execution/[^/]+$"
)

# Read before the call, from attributes that make no AWS call.
_RUN_PARAMS = [
    ("_pipeline_mode", _T.ATTR_VALUE),
    ("execution_arn", _T.ATTR_VALUE),
]

_EXEC_TERMINAL = ("Succeeded", "Failed", "Stopped")
_EXEC_ACTIVE = ("Executing", "Stopping")
_EVAL_JOB_TERMINAL = ("Completed", "Failed", "Stopped", "DeleteFailed")
_APO_JOB_ACTIVE = ("InProgress", "Stopping", "Submitted", "Starting")
GENAI_JOB_CATEGORY = "GenAIEvaluation"
STOP_WAIT_S = 15 * 60  # how long stop() waits for the execution and its jobs
STOP_POLL_S = 15


class PromptOptimizationFailed(RuntimeError):
    """The run ended without succeeding: ``step`` failed (or None) with ``reason``."""

    def __init__(self, step: Optional[str], reason: Optional[str], execution_arn=None):
        self.step = step
        self.reason = reason
        self.execution_arn = execution_arn
        # Telemetry sends this, never the reason (a step's reason can quote data).
        safe_step = re.sub(r"[^A-Za-z0-9_-]", "", step or "")
        self.telemetry_rule = "run.failed.%s" % (safe_step or "execution")
        where = ("%s: %s" % (step, reason or "no reason")) if step else (reason or "no reason")
        super().__init__(
            "[PySDK Error] pipeline execution %s ended without succeeding (%s)"
            % (execution_arn, where)
        )


def apo_job_name_prefix(project_name: Optional[str], run_id: Optional[str]) -> Optional[str]:
    """The name the ``PromptOptimization`` step gives its first APO job.

    A resubmit appends ``-r<id>``; it always holds the whole run id.
    """
    from .pipeline_layout import apo_job_base_name

    if not project_name or not run_id:
        return None
    return apo_job_base_name(project_name, run_id)


# RunConfig field -> RunContext field, where the names differ.
_CONFIG_TO_CTX = {"endpoint": "endpoint_name"}
# RunConfig fields that do not land on the context as plain values.
_CONFIG_SKIP = ("manifest_s3", "prompt_template", "dataset", "grader")


def apply_run_config(ctx: RunContext, config: Any) -> None:
    """Copy every setting of ``config`` (a ``RunConfig``) onto ``ctx``.

    A context field that already holds a non-default value (e.g. one a step's
    state filled) keeps it; the config only fills the rest. The prompt, the
    dataset source and the grader spec are rebuilt from their serialized form.
    """
    import dataclasses

    defaults = {}
    for spec in dataclasses.fields(RunContext):
        if spec.default is not dataclasses.MISSING:
            defaults[spec.name] = spec.default
        elif spec.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            defaults[spec.name] = spec.default_factory()  # type: ignore[misc]
        else:
            defaults[spec.name] = ""  # project_name / model: attach() sets ""

    def _fill(name: str, value: Any) -> None:
        if value is None or name not in defaults:
            return
        if getattr(ctx, name, None) in (None, defaults[name]):
            setattr(ctx, name, value)

    for spec in dataclasses.fields(config):
        if spec.name in _CONFIG_SKIP:
            continue
        _fill(_CONFIG_TO_CTX.get(spec.name, spec.name), getattr(config, spec.name))
    if ctx.prompt is None and config.prompt_template is not None:
        from .prompt_template import PromptTemplate

        ctx.prompt = PromptTemplate(config.prompt_template)
    try:
        if ctx.grader_spec is None:
            ctx.grader_spec = config.grader_spec()
        if ctx.dataset_source is None:
            ctx.dataset_source = config.dataset_source()
    except Exception as exc:  # noqa: BLE001 -- the settings above are restored
        _logger.warning("from_arn: could not rebuild the grader / dataset: %r", exc)


class PromptOptimizationRun:
    """A started (or resumable) run and its results.

    The run is one pipeline execution (``PipelineOrchestrator``) and keeps no
    manifest: ``status``, ``wait()``, ``results`` and ``retry()`` read it from
    ``DescribePipelineExecution``,
    ``ListPipelineExecutionSteps`` and the steps' ``summary.json`` (design 5.3).
    ``attach(execution_arn)`` rebuilds the handle in a new process.

    **Experimental** (added in 3.31.0): part of the prompt-optimization API, which may change
    or be removed in a later minor release without a deprecation cycle. The SDK builds this
    object for you, so it does not warn; the classes you build do.
    """

    def __init__(
        self, ctx: RunContext, manifest: RunManifest, orchestrator: Optional[Orchestrator] = None
    ):
        self._ctx = ctx
        self._manifest = manifest
        self._orchestrator = orchestrator or PipelineOrchestrator(mode="pipeline")
        self._started = False
        self._results_loaded = False
        self._results: Optional[PromptOptimizationResults] = None

    @classmethod
    @_emitter("PromptOptimizationRun.attach")
    def attach(
        cls,
        execution_arn: str,
        ctx: Optional[RunContext] = None,
        orchestrator: Optional[PipelineOrchestrator] = None,
        pipeline_endpoint_url: Optional[str] = None,
        sagemaker_session: Any = None,
    ) -> "PromptOptimizationRun":
        """The run handle for an existing pipeline execution (e.g. in a new process).

        ``status``, ``wait()``, ``results`` and ``resume()`` then read that execution.
        ``pipeline_endpoint_url`` is the run's SageMaker plane (SDK setup's URL);
        ``sagemaker_session`` (the caller's) supplies this process's boto3 clients.
        """
        region = str(execution_arn).split(":")[3] if str(execution_arn).count(":") > 3 else None
        ctx = ctx or RunContext(project_name="", model="", region=region)
        ctx.execution_arn = execution_arn
        if sagemaker_session is not None:
            ctx.sagemaker_session = sagemaker_session
        orchestrator = orchestrator or PipelineOrchestrator(
            mode="pipeline",
            pipeline_endpoint_url=pipeline_endpoint_url,
            sagemaker_session=sagemaker_session,
        )
        orchestrator.attach(execution_arn)
        import os
        import tempfile
        import uuid

        # Pipeline mode keeps no manifest; this local one is never written.
        manifest = RunManifest(
            os.path.join(tempfile.gettempdir(), "apo-attach-%s.json" % uuid.uuid4().hex[:8])
        )
        run = cls(ctx, manifest, orchestrator=orchestrator)
        run._started = True
        return run

    @classmethod
    @_emitter("PromptOptimizationRun.from_arn")
    def from_arn(cls, arn: str, sagemaker_session: Any = None) -> "PromptOptimizationRun":
        """The same handle for an existing execution, from any process (contract).

        The SageMaker plane is ``AWS_ENDPOINT_URL_SAGEMAKER`` when set, else the custom
        endpoint URL of ``sagemaker_session``'s client, else the regional default (D10,
        the same rule as ``optimize()``). This process's boto3 clients come from
        ``sagemaker_session.boto_session`` when given. The run's ``config.json`` (found
        from the execution's ``ConfigUri``) restores its run id, S3 base and settings.
        """
        from .aws_clients import run_plane

        if not _EXECUTION_ARN.match(str(arn or "")):
            raise ValueError(
                "[PySDK Error] from_arn needs a pipeline execution ARN "
                "(arn:aws:sagemaker:<region>:<account>:pipeline/<name>/execution/<id>); "
                "got %r" % (arn,)
            )
        run = cls.attach(
            arn,
            pipeline_endpoint_url=run_plane(sagemaker_session),
            sagemaker_session=sagemaker_session,
        )
        try:
            run._state().describe()
        except Exception as exc:  # noqa: BLE001 -- only "does not exist" refuses
            from .target_deploy import _is_not_found

            if _is_not_found(exc):
                raise ValueError(
                    "[PySDK Error] no pipeline execution %s on this plane (%s)" % (arn, exc)
                )
            _logger.warning("from_arn: could not read %s (%r); not checked", arn, exc)
        run._restore_config()
        return run

    def _restore_config(self) -> None:
        """Fill the context from the run's ``config.json`` (best-effort)."""
        from .job_mode import RunConfig

        state = self._state()
        try:
            params = state.parameters()
        except Exception as exc:  # noqa: BLE001 -- an older plane / no permission
            _logger.warning("from_arn: could not read the execution's parameters: %r", exc)
            return
        self._ctx.run_id = self._ctx.run_id or params.get("RunId")
        config_uri = str(params.get("ConfigUri") or "").rstrip("/")
        if not config_uri.startswith("s3://"):
            return
        try:
            bucket, _, key = (config_uri + "/config.json")[len("s3://") :].partition("/")
            body = state.s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            config = RunConfig.from_json(body)
        except Exception as exc:  # noqa: BLE001 -- the handle still works without it
            _logger.warning("from_arn: could not read %s/config.json: %r", config_uri, exc)
            return
        apply_run_config(self._ctx, config)

    def _state(self):
        return self._orchestrator._run_state(self._ctx)

    @property
    def _pipeline_mode(self) -> bool:
        return (
            isinstance(self._orchestrator, PipelineOrchestrator)
            and self._orchestrator.mode == "pipeline"
        )

    @property
    def status(self):
        """Pipeline mode: ``PipelineExecutionStatus`` as the service returns it.

        That is ``Executing``, ``Stopping``, ``Stopped``, ``Failed`` or ``Succeeded``; None before
        ``start()``. Other modes: the manifest's ``RunStatus``.
        """
        if self._pipeline_mode:
            if not self.execution_arn:
                return None
            return self._state().status()
        return self._manifest.status

    @property
    def run_status(self) -> RunStatus:
        """The run's phase as a ``RunStatus`` (every mode)."""
        if self._pipeline_mode:
            if not self.execution_arn:
                return RunStatus.CREATED
            return self._state().run_status()
        return self._manifest.status

    @property
    def arn(self) -> Optional[str]:
        """The pipeline execution ARN (contract ``arn``)."""
        return self.execution_arn

    @property
    def run_id(self) -> Optional[str]:
        """The run id from the run's context."""
        return self._ctx.run_id

    @property
    def run_prefix(self) -> Optional[str]:
        """``s3://.../prompt-optimization/<run id>/``: where every file of the run lives."""
        if self._ctx.s3_base and self._ctx.run_id:
            from .pipeline_layout import S3Layout

            return S3Layout(self._ctx.s3_base).run_prefix(self._ctx.run_id)
        if self._pipeline_mode and self.execution_arn:
            return self._state().run_prefix()
        return None

    @property
    def current_step(self) -> Optional[str]:
        """The step now Executing (``Prepare``, ``Endpoint``, ...), else None."""
        if not (self._pipeline_mode and self.execution_arn):
            return None
        return self._state().current_step()

    @property
    def execution_status(self) -> Optional[str]:
        """The raw pipeline execution status in pipeline mode, else None."""
        if self._pipeline_mode and self.execution_arn:
            return self._orchestrator.status(self._ctx)
        return None

    @property
    def sagemaker_session(self) -> Any:
        """The caller's session (telemetry reads it for the account and region)."""
        return getattr(self._ctx, "sagemaker_session", None)

    @property
    def manifest(self) -> RunManifest:
        """The run's manifest."""
        return self._manifest

    @property
    def context(self) -> RunContext:
        """The run's RunContext (lets the pipeline step runner drive a phase group)."""
        return self._ctx

    @property
    def execution_arn(self) -> Optional[str]:
        """The pipeline execution ARN after ``start()`` in pipeline mode, else None."""
        arn = getattr(self._orchestrator, "execution_arn", None)
        if arn:
            return arn
        execution = getattr(self._orchestrator, "_execution", None)
        return getattr(execution, "arn", None)

    def steps(self):
        """Pipeline mode: ``{step_name: {status, failure_reason, metadata, attempts}}``."""
        if not self._pipeline_mode:
            raise ValueError("[PySDK Error] steps() is for pipeline mode")
        return self._orchestrator._run_state(self._ctx).steps()

    @_emitter("PromptOptimizationRun.start", _RUN_PARAMS)
    def start(self) -> "PromptOptimizationRun":
        """Kick off the run: upsert the project's pipeline and start one execution."""
        self._started = True
        self._orchestrator.execute(self._ctx, self._manifest, resume=False)
        return self

    @_emitter("PromptOptimizationRun.retry", _RUN_PARAMS)
    def retry(self) -> "PromptOptimizationRun":
        """Rerun the failed step and its dependents; nothing is recreated (contract).

        Pipeline mode: ``RetryPipelineExecution`` on the same, ``Failed`` execution
        (no new execution, no new code); any other status raises ``ValueError``
        naming it. The run's endpoint is still there: no failure deletes it (D7).
        """
        self._started = True
        self._results_loaded = False
        self._results = None
        self._orchestrator.execute(self._ctx, self._manifest, resume=True)
        return self

    @_emitter("PromptOptimizationRun.resume", _RUN_PARAMS)
    def resume(self) -> "PromptOptimizationRun":
        """Alias of :meth:`retry` (kept for one release)."""
        return self.retry()

    @_emitter(
        "PromptOptimizationRun.wait",
        _RUN_PARAMS
        + [
            ("timeout", _T.KWARG_EXISTS),
            ("release_on_failure", _T.KWARG_EXISTS),
        ],
    )
    def wait(
        self,
        timeout: Optional[float] = None,
        release_on_failure: bool = False,
        poll_interval_s: Optional[float] = None,
        sleep: Optional[Callable[[float], None]] = None,
        clock: Optional[Callable[[], float]] = None,
    ):
        """Block until the run is terminal (contract).

        Pipeline mode: returns the ``PromptOptimizationResults`` when the execution
        ``Succeeded``; raises :class:`PromptOptimizationFailed` (the failed step and
        its reason) when it ``Failed`` or was ``Stopped``, after :meth:`release` when
        ``release_on_failure=True`` (default False, D7: keep the endpoint so
        :meth:`retry` can reuse it). After ``timeout`` seconds raises ``TimeoutError``
        and leaves the run running; nothing is released.
        """
        if not self._started:
            self.start()
        if not self._pipeline_mode:
            self._orchestrator.wait(self._manifest)
            return self
        if not self.execution_arn:
            raise ValueError("[PySDK Error] wait() needs a started (or attached) execution")
        sleep = sleep or time.sleep
        clock = clock or time.monotonic
        delay = poll_interval_s or self._orchestrator.poll_interval_s
        deadline = None if timeout is None else clock() + timeout
        state = self._state()
        status = state.status()
        while status not in _EXEC_TERMINAL:
            if deadline is not None and clock() + delay > deadline:
                remaining = deadline - clock()
                if remaining > 0:
                    sleep(remaining)
                status = state.status()
                if status in _EXEC_TERMINAL:
                    break
                raise TimeoutError(
                    "[PySDK Error] run %s is still %s after %ss; it keeps running "
                    "(wait() again, or stop())" % (self.execution_arn, status, timeout)
                )
            sleep(delay)
            delay = min(delay * 1.5, self._orchestrator.max_poll_interval_s)
            status = state.status()
        if status == "Succeeded":
            return self.results
        failed = state.failed_steps()
        step, reason = failed[0] if failed else (None, "execution %s" % status)
        if release_on_failure:
            try:
                self.release()
            except Exception as exc:  # noqa: BLE001 -- keep the run's own error
                _logger.warning("wait: release after the failure did not finish: %r", exc)
        raise PromptOptimizationFailed(step, reason, self.execution_arn)

    @property
    def results(self) -> Optional[PromptOptimizationResults]:
        """Pipeline mode: the run's results, ``results.json`` plus the eval part.

        None until the execution ``Succeeded``. Other modes: read from the context.
        """
        if not self._pipeline_mode:
            return PromptOptimizationResults(self._ctx)
        if not self.execution_arn:
            return None
        if getattr(self, "_results", None) is not None:
            return self._results
        state = self._state()
        if state.status() != "Succeeded":
            return None
        steps = state.steps()
        if not self._results_loaded:  # keep the context filled for older readers
            self._orchestrator.load_results(self._ctx)
            self._results_loaded = True
        document = state.results_document(
            steps=steps, primary_metric=getattr(self._ctx, "eval_primary_metric", None)
        )
        self._results = PromptOptimizationResults(self._ctx, document=document)
        return self._results

    # --- stop / release / describe (pipeline mode) ---------------------------- #
    def _require_pipeline(self, what: str) -> None:
        if not (self._pipeline_mode and self.execution_arn):
            raise ValueError("[PySDK Error] %s() needs a started (or attached) pipeline run" % what)

    @_emitter("PromptOptimizationRun.release", _RUN_PARAMS)
    def release(self) -> None:
        """Delete what this run deployed: its inference component (a model package run).

        Then its endpoint, endpoint config and models.

        Only resources carrying this module's owner tag and this run's id are
        deleted, so a caller's endpoint is never touched; the per-hash grader
        Lambda is never deleted (D2). Idempotent. Refused (``ValueError`` naming the
        status) while the execution is ``Executing`` or ``Stopping``.
        """
        from .target_deploy import delete_by_names, deploy_name, is_model_package_arn

        self._require_pipeline("release")
        state = self._state()
        status = state.status()
        if status in _EXEC_ACTIVE:
            raise ValueError(
                "[PySDK Error] release() needs a finished run; %s is %s (stop() it first)"
                % (self.execution_arn, status)
            )
        steps = state.steps()
        names = state.deployed_names(steps)
        if not (names["endpoint"] or names["config"] or names["models"]):
            if not any(n.startswith("Model") or n == "Endpoint" for n in steps):
                _logger.info("release: run %s deployed nothing", self.execution_arn)
                return
            # A deploy step that left no metadata: try the name the run requests.
            name = deploy_name(self.run_id)
            names = {"endpoint": name, "config": name, "models": [name]}
        run_id = self.run_id or state.parameters().get("RunId")
        # A model package run's one component carries the endpoint's name (po-<run id>).
        component = deploy_name(run_id) if is_model_package_arn(self._ctx.model) else None
        result = delete_by_names(
            state.sm,
            run_id,
            endpoint_name=names["endpoint"],
            config_name=names["config"],
            model_names=names["models"],
            component_name=component,
        )
        _logger.info("release: deleted %s", result["deleted"] or "nothing (already gone)")

    @_emitter("PromptOptimizationRun.stop", _RUN_PARAMS)
    def stop(
        self,
        wait_s: float = STOP_WAIT_S,
        sleep: Optional[Callable[[float], None]] = None,
        clock: Optional[Callable[[], float]] = None,
        bedrock_client: Any = None,
    ) -> None:
        """Stop the run, then release its endpoint (contract, D8).

        1. ``StopPipelineExecution`` (only while ``Executing``);
        2. ``StopJob`` on each eval job still running (pipeline stop does not reach
           them);
        3. ``StopAdvancedPromptOptimizationJob`` on the run's APO job if running;
        4. wait (at most ``wait_s``) until the execution and those jobs are
           terminal, so no eval still calls the endpoint;
        5. :meth:`release`, unless the candidate had ``cleanup_after_run=False``.

        Idempotent: an already-stopped run only gets steps 2-5.
        """
        import uuid

        self._require_pipeline("stop")
        sleep = sleep or time.sleep
        clock = clock or time.monotonic
        state = self._state()
        if state.status() == "Executing":
            state.sm.stop_pipeline_execution(
                PipelineExecutionArn=self.execution_arn, ClientRequestToken=uuid.uuid4().hex
            )
            _logger.info("stop: requested stop of %s", self.execution_arn)
        bedrock = bedrock_client or self._bedrock_client()
        deadline = clock() + wait_s
        while True:
            pending = self._stop_jobs(state, bedrock)
            status = state.status()
            if status in _EXEC_TERMINAL and not pending:
                break
            if clock() >= deadline:
                _logger.warning(
                    "stop: %s is %s and %s still running after %ss; not releasing",
                    self.execution_arn,
                    status,
                    pending or "no job",
                    wait_s,
                )
                return
            sleep(STOP_POLL_S)
        if getattr(self._ctx, "cleanup_after_run", True):
            self.release()
        else:
            _logger.info("stop: cleanup_after_run=False; keeping the run's endpoint")

    def _stop_jobs(self, state, bedrock) -> List[str]:
        """Ask every still-running eval / APO job of the run to stop; return them."""
        pending: List[str] = []
        for key, arn in state.eval_job_arns().items():
            name = arn.rsplit("/", 1)[-1]
            try:
                desc = state.sm.describe_job(JobName=name, JobCategory=GENAI_JOB_CATEGORY)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("stop: could not describe eval job %s: %r", name, exc)
                continue
            job_status = desc.get("JobStatus")
            if job_status in _EVAL_JOB_TERMINAL:
                continue
            pending.append(name)
            if job_status != "Stopping":
                try:
                    state.sm.stop_job(JobName=name, JobCategory=GENAI_JOB_CATEGORY)
                    _logger.info("stop: requested stop of eval job %s (%s)", name, key)
                except Exception as exc:  # noqa: BLE001 -- keep stopping the rest
                    _logger.warning("stop: could not stop eval job %s: %r", name, exc)
        for job in self._running_apo_jobs(state, bedrock):
            pending.append(job["jobName"])
            if job.get("jobStatus") != "Stopping":
                try:
                    bedrock.stop_advanced_prompt_optimization_job(jobIdentifier=job["jobArn"])
                    _logger.info("stop: requested stop of APO job %s", job["jobArn"])
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("stop: could not stop APO job %s: %r", job["jobArn"], exc)
        return pending

    def _running_apo_jobs(self, state, bedrock) -> List[Dict[str, Any]]:
        """The run's APO jobs still running.

        Found by the ARN ``PromptOptimization`` wrote, else by job name (``apo-<project>-<run id>``,
        newest first).
        """
        from .pipeline_layout import OPTIMIZE, is_apo_job_of

        if bedrock is None or not self.run_id:
            return []
        try:
            arn = state.state_file(OPTIMIZE, "optimize.json").get("apo_job_arn")
        except Exception:  # noqa: BLE001 -- the step has not written it (still running)
            arn = None
        try:
            if arn:
                job = bedrock.get_advanced_prompt_optimization_job(jobIdentifier=arn)
                row = {
                    "jobArn": arn,
                    "jobName": job.get("jobName") or arn.rsplit("/", 1)[-1],
                    "jobStatus": job.get("jobStatus"),
                }
                return [row] if row["jobStatus"] in _APO_JOB_ACTIVE else []
            prefix = apo_job_name_prefix(self._ctx.project_name, self.run_id)
            found: List[Dict[str, Any]] = []
            kwargs: Dict[str, Any] = {"sortBy": "CreationTime", "sortOrder": "Descending"}
            for _page in range(20):
                resp = bedrock.list_advanced_prompt_optimization_jobs(**kwargs)
                for job in resp.get("jobSummaries", []):
                    name = job.get("jobName") or ""
                    ours = is_apo_job_of(name, prefix) if prefix else str(self.run_id) in name
                    if ours and job.get("jobStatus") in _APO_JOB_ACTIVE:
                        found.append(job)
                if not resp.get("nextToken"):
                    break
                kwargs["nextToken"] = resp["nextToken"]
            return found
        except Exception as exc:  # noqa: BLE001 -- the execution stop still applies
            _logger.warning("stop: could not look up the run's APO job: %r", exc)
            return []

    def _bedrock_client(self):
        from .aws_clients import client

        return client(
            self._ctx,
            "bedrock",
            self._ctx.region or "us-west-2",
            endpoint_url=getattr(self._ctx, "apo_endpoint_url", None),
        )

    @_emitter("PromptOptimizationRun.describe", _RUN_PARAMS)
    def describe(self) -> Dict[str, Any]:
        """``{execution, steps: {name: {status, start, end, failure_reason}}, results}``."""
        self._require_pipeline("describe")
        state = self._state()
        desc = dict(state.describe())
        desc.pop("ResponseMetadata", None)
        steps = {
            name: {
                "status": step.get("status"),
                "start": step.get("start"),
                "end": step.get("end"),
                "failure_reason": step.get("failure_reason"),
            }
            for name, step in state.steps().items()
        }
        results = self.results if desc.get("PipelineExecutionStatus") == "Succeeded" else None
        return {
            "execution": desc,
            "steps": steps,
            "results": results.document if results is not None else None,
        }

    @_emitter("PromptOptimizationRun.preview", _RUN_PARAMS)
    def preview(self, print_graph: bool = True):
        """Pipeline mode: the step graph this run would get (names, types, dependencies).

        Builds the definition locally (no upsert, no upload) and prints it. Returns
        the rows.
        """
        if not self._pipeline_mode:
            raise ValueError("[PySDK Error] preview() is for pipeline mode")
        from .pipeline_graph import format_graph

        rows = self._orchestrator.preview(self._ctx)
        if print_graph:
            print(format_graph(rows))
        return rows
