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
"""``PromptOptimizer``: the contract's request object and its ``optimize()``.

``optimize()`` checks the cross-field rules (:mod:`contract_rules`), builds the same
``RunContext`` ``optimize_prompt`` builds, starts one execution of the project's
pipeline (``PipelineOrchestrator(mode="pipeline")``, container APO step) and
returns the run handle at once. It is pipeline-only (D12); ``_offline=True`` (tests
only, not in the contract) keeps every backend on its stub and picks the mock APO
step.

``task`` may be the ``s3://`` URI of a caller-built APO input file (S15): it is
checked here when the caller's session can read it, else in ``Prepare``, which
copies it into the run as is (no rendering; the file names its grader).

Decoding (D1): a ``max_tokens`` / ``temperature`` the caller sets goes to APO, the
pre-flight and the evaluation jobs. Unset: temperature 0 to APO and the pre-flight,
max_tokens not sent to APO (the pre-flight uses 16), and the eval jobs use the
model's defaults. A set ``max_tokens`` below 4000 warns (``check_decoding``).

Plane and clients (D10): the SageMaker plane is ``AWS_ENDPOINT_URL_SAGEMAKER`` when
set, else the custom endpoint URL of ``sagemaker_session.sagemaker_client``; this
process's boto3 clients come from ``sagemaker_session.boto_session``.
"""

from __future__ import absolute_import

import json
import logging
import re
import warnings
from typing import Any, Callable, Dict, List, Optional

from .candidate import KIND_BEDROCK, KIND_ENDPOINT, KIND_HUB, PromptOptimizationCandidate
from .aws_clients import run_plane
from .contract_keys import reject_unknown
from .contract_rules import check_apo_file, check_request
from .pipeline_layout import new_run_id
from .evaluation_config import PromptOptimizationEvalConfig
from .prompt_template import PromptTemplate
from .tags import check_tags
from .task import PromptOptimizationTask, read_rows, resolve_dataset
from . import telemetry as _telemetry
from ._experimental import SINCE as _SINCE, experimental as _experimental

_logger = logging.getLogger(__name__)

_NO_PROJECT_NAME = "prompt-optimization"
_OFFLINE_REGION = "us-west-2"
# A task given as an APO file has no reference_field key: eval rows use the default.
_FILE_REFERENCE_FIELD = "response"
# A SageMaker ProjectId (what CreateProject returns and project tags carry).
_PROJECT_ID_RE = re.compile(r"^p-[a-z0-9]{6,}$")
# Endpoint statuses that still answer InvokeEndpoint.
_SERVING_STATUSES = ("InService", "Updating", "SystemUpdating", "UpdateRollbackFailed")


@_experimental(since=_SINCE)
class PromptOptimizer:
    """The request: candidate, task, evaluation and run-wide settings (contract)."""

    @_telemetry.emit_on_failure("PromptOptimizer.__init__", rule="optimizer.init")
    def __init__(
        self,
        candidate: PromptOptimizationCandidate,
        task: Any,
        evaluation: Optional[PromptOptimizationEvalConfig] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        project_id: Optional[str] = None,
        tags: Optional[List[Dict[str, str]]] = None,
        role: Optional[str] = None,
        sagemaker_session: Any = None,
        _offline: bool = False,
        **unknown: Any,
    ):
        reject_unknown("PromptOptimizer", unknown, PromptOptimizer.__init__)
        if not isinstance(candidate, PromptOptimizationCandidate):
            raise ValueError(
                "[PySDK Error] candidate must be a PromptOptimizationCandidate (use a from_* "
                "constructor)"
            )
        if isinstance(task, str):
            task = task.strip()
            if not task.startswith("s3://") or len(task) <= len("s3://"):
                raise ValueError(
                    "[PySDK Error] a string task must be the s3:// URI of an APO input file; "
                    "got %r" % (task,)
                )
        elif not isinstance(task, PromptOptimizationTask):
            raise ValueError(
                "[PySDK Error] task must be a PromptOptimizationTask or an s3:// APO input file"
            )
        if evaluation is not None and not isinstance(evaluation, PromptOptimizationEvalConfig):
            raise ValueError("[PySDK Error] evaluation must be a PromptOptimizationEvalConfig")
        if project_id is not None and not str(project_id).strip():
            raise ValueError("[PySDK Error] project_id must not be empty")
        tags = check_tags(tags, project_id)
        self.candidate = candidate
        self.task = task
        self.evaluation = evaluation
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.project_id = project_id
        self.tags = list(tags) if tags else []
        self.role = role
        self.sagemaker_session = sagemaker_session
        self._offline = _offline
        self.run_id: Optional[str] = None  # minted by build_run / optimize
        # Seams for tests: Hub reads at optimize() (evaluator / DataSet by ARN).
        self._evaluator_resolver: Optional[Callable[[str], Any]] = None
        self._dataset_resolver: Optional[Callable[[str], Any]] = None
        # Seam for tests: DescribeProject (the project Leaderboard default).
        self._project_describer: Optional[Callable[[str], Dict[str, Any]]] = None
        # Seam for tests: ListProjects summaries (ProjectId -> ProjectName).
        self._project_lister: Optional[Callable[[], List[Dict[str, Any]]]] = None
        # Seam for tests: DescribeHubContent (the held-out criteria exists).
        self._criteria_reader: Optional[Callable[..., Dict[str, Any]]] = None
        # Seam for tests: DescribeEndpoint (a from_endpoint target exists).
        self._endpoint_describer: Optional[Callable[[str], Dict[str, Any]]] = None

    # --- session-derived values -------------------------------------------------- #
    def _session(self):
        if self.sagemaker_session is None and not self._offline:
            from sagemaker.core.helper.session_helper import Session

            self.sagemaker_session = Session()
        return self.sagemaker_session

    def _region(self) -> str:
        session = self._session()
        region = getattr(session, "boto_region_name", None) if session is not None else None
        return region or _OFFLINE_REGION

    def _s3_base(self) -> Optional[str]:
        session = self._session()
        if session is None:
            return "s3://offline-bucket" if self._offline else None
        base = "s3://%s" % session.default_bucket()
        prefix = (getattr(session, "default_bucket_prefix", None) or "").strip("/")
        return "%s/%s" % (base, prefix) if prefix else base

    def _account(self) -> Optional[str]:
        session = self._session()
        if session is None or not hasattr(session, "account_id"):
            return "000000000000" if self._offline else None
        return session.account_id()

    def _role(self) -> Optional[str]:
        if self.role:
            return self.role
        session = self._session()
        if session is not None and hasattr(session, "get_caller_identity_arn"):
            return session.get_caller_identity_arn()
        return None

    def _s3_reader(self) -> Optional[Callable[[str], str]]:
        session = self._session()
        if self._offline or session is None:
            return None
        client = session.boto_session.client("s3", region_name=self._region())

        def read(uri: str) -> str:
            bucket, _, key = uri[len("s3://") :].partition("/")
            return client.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")

        return read

    def _component_lister(self) -> Optional[Callable[[str], List[str]]]:
        session = self._session()
        if self._offline or session is None or self.candidate.kind != KIND_ENDPOINT:
            return None
        client = session.sagemaker_client

        def list_components(endpoint_name: str) -> List[str]:
            names: List[str] = []
            kwargs: Dict[str, Any] = {"EndpointNameEquals": endpoint_name}
            while True:
                page = client.list_inference_components(**kwargs)
                names += [c["InferenceComponentName"] for c in page.get("InferenceComponents", [])]
                if not page.get("NextToken"):
                    return names
                kwargs["NextToken"] = page["NextToken"]

        return list_components

    def _hosting_specs_reader(self) -> Optional[Callable[[str], Any]]:
        """Hub model ARN -> the JumpStart model specs (hosting-config pre-check).

        None offline, for a non-hub candidate, or when no hosting config is named: the
        rule then reads nothing.
        """
        if (
            self._offline
            or self.candidate.kind != KIND_HUB
            or not getattr(self.candidate, "hosting_config_name", None)
        ):
            return None
        from .target_deploy import hosting_specs

        region = self._region()

        def read(arn: str) -> Any:
            return hosting_specs(arn, region)

        return read

    def _hub_document_reader(self) -> Optional[Callable[[str], Dict[str, Any]]]:
        """``DescribeHubContent`` -> the parsed hub model document (EULA pre-check)."""
        session = self._session()
        if self._offline or session is None or self.candidate.kind != KIND_HUB:
            return None
        from .target_deploy import parse_hub_model_arn

        client = session.sagemaker_client

        def read(arn: str) -> Dict[str, Any]:
            hub, model_id, version = parse_hub_model_arn(arn)
            desc = client.describe_hub_content(
                HubName=hub,
                HubContentType="Model",
                HubContentName=model_id,
                HubContentVersion=version,
            )
            return json.loads(desc.get("HubContentDocument") or "{}")

        return read

    def _criteria_describer(self) -> Optional[Callable[..., Dict[str, Any]]]:
        """``DescribeHubContent`` for the held-out criteria check, as the caller."""
        if self._criteria_reader is not None:
            return self._criteria_reader
        session = self._session()
        if self._offline or session is None or self.evaluation is None:
            return None
        client = getattr(session, "sagemaker_client", None)
        return getattr(client, "describe_hub_content", None)

    # --- optimize ----------------------------------------------------------------- #
    def _check_buildable(self) -> None:
        if self.evaluation is not None:
            self.evaluation.check_buildable()
            if self.evaluation.leaderboard_omitted and self.project_id is None:
                raise ValueError(
                    "[PySDK Error] evaluation.leaderboard_arn may be omitted only when "
                    "project_id is given (it defaults to the project's Leaderboard); pass "
                    "leaderboard_arn=<ARN>, or leaderboard_arn=None to skip ingestion"
                )

    def _check_project_exists(self) -> None:
        """With an evaluation, ``project_id`` must name a project that exists.

        The eval jobs carry ``sagemaker:project-id``; ``CreateJob`` answers a tag naming
        no project with an unknown 5xx, and the step then reports ``Rate exceeded``
        after its retries. An omitted Leaderboard already reads the project
        (:meth:`_leaderboard_arn`); here only "does not exist" refuses, any other read
        error is logged and the check skipped.
        """
        if self.evaluation is None or self.project_id is None or self._offline:
            return
        if self.evaluation.leaderboard_omitted:
            return  # _leaderboard_arn reads (and refuses) the project
        try:
            self._describe_project(self._project_name(self.project_id))
        except LookupError as exc:
            raise ValueError("[PySDK Error] %s; pass an existing project_id" % exc)
        except Exception as exc:  # noqa: BLE001 -- only "does not exist" refuses
            from .target_deploy import _is_not_found  # the package's one "not found" rule

            if _is_not_found(exc):
                error = (getattr(exc, "response", None) or {}).get("Error") or {}
                raise ValueError(
                    "[PySDK Error] project %r does not exist (%s); the evaluation jobs "
                    "are tagged with it. Pass an existing project_id."
                    % (self.project_id, error.get("Message") or exc)
                )
            _logger.warning(
                "optimize: could not read project %r (%r); not checked", self.project_id, exc
            )

    def _check_endpoint_exists(self) -> None:
        """A ``from_endpoint`` target must exist and serve, checked before launch.

        ``ListInferenceComponents`` returns nothing for a missing endpoint, so without
        this a typo only fails in ``Prepare``'s pre-flight. Only "does not exist" or a
        status that cannot serve refuses; any other read error is logged and skipped
        (the pre-flight still checks).
        """
        if self._offline or self.candidate.kind != KIND_ENDPOINT:
            return
        name = self.candidate.identifier
        try:
            if self._endpoint_describer is not None:
                desc = self._endpoint_describer(name)
            else:
                desc = self._session().sagemaker_client.describe_endpoint(EndpointName=name)
        except Exception as exc:  # noqa: BLE001 -- only "does not exist" refuses
            from .target_deploy import _is_not_found

            if _is_not_found(exc):
                raise ValueError(
                    "[PySDK Error] endpoint %r does not exist on this plane (%s); pass "
                    "the name of an InService endpoint" % (name, exc)
                )
            _logger.warning("optimize: could not read endpoint %r (%r); not checked", name, exc)
            return
        status = desc.get("EndpointStatus") if isinstance(desc, dict) else None
        if isinstance(status, str) and status not in _SERVING_STATUSES:
            raise ValueError(
                "[PySDK Error] endpoint %r is %s; it must be InService to be optimized "
                "against" % (name, status)
            )

    def _describe_project(self, project_name: str) -> Dict[str, Any]:
        """``DescribeProject(ProjectName=...)`` (the API takes a name, not an id)."""
        if self._project_describer is not None:
            return self._project_describer(project_name)
        if self._offline:
            arn = "arn:aws:sagemaker:%s:%s:project/%s" % (
                self._region(),
                self._account(),
                project_name,
            )
            return {"ProjectArn": arn, "ProjectName": project_name, "ProjectId": "offline"}
        return self._session().sagemaker_client.describe_project(ProjectName=project_name)

    def _list_projects(self) -> List[Dict[str, Any]]:
        """Every ``ProjectSummaryList`` entry (``ListProjects`` has no paginator)."""
        if self._project_lister is not None:
            return list(self._project_lister())
        if self._offline:
            return []
        client = self._session().sagemaker_client
        out: List[Dict[str, Any]] = []
        kwargs: Dict[str, Any] = {"MaxResults": 100}
        while True:
            page = client.list_projects(**kwargs)
            out += page.get("ProjectSummaryList", [])
            if not page.get("NextToken"):
                return out
            kwargs["NextToken"] = page["NextToken"]

    def _project_name(self, project_id: str) -> str:
        """The ProjectName for ``project_id``.

        A ProjectId (``p-...``, what project tags carry) is matched in ``ListProjects``; anything
        else is the name.
        """
        if not _PROJECT_ID_RE.match(project_id):
            return project_id
        for summary in self._list_projects():
            if summary.get("ProjectId") == project_id and summary.get("ProjectName"):
                return summary["ProjectName"]
        raise LookupError("no project with ProjectId %r in ListProjects" % project_id)

    def _leaderboard_arn(self) -> Optional[str]:
        """The eval jobs' Leaderboard: the caller's, None (no ingestion), or the project's.

        The project's: ``project_id`` (a ProjectId ``p-...`` is resolved to its name
        through ``ListProjects``) -> ``DescribeProject`` ->
        ``ProjectConfigDetails.LeaderboardArn``. Only when that field is absent is
        the ARN derived as ``leaderboard/<ProjectName>-<ProjectId>`` (the name the
        SageMaker project gives an auto-provisioned board), with a warning.
        """
        evaluation = self.evaluation
        if not evaluation.leaderboard_omitted:
            if evaluation.leaderboard_arn is None:
                warnings.warn(
                    "PromptOptimizer: evaluation.leaderboard_arn=None, so the evaluation "
                    "jobs write no Leaderboard rows",
                    UserWarning,
                    stacklevel=4,
                )
            return evaluation.leaderboard_arn
        try:
            project = self._describe_project(self._project_name(self.project_id))
        except Exception as exc:  # noqa: BLE001 -- name the fix
            raise ValueError(
                "[PySDK Error] could not read project %r for its Leaderboard (%r); pass "
                "evaluation.leaderboard_arn=<ARN>, or None to skip ingestion"
                % (self.project_id, exc)
            )
        field = (project.get("ProjectConfigDetails") or {}).get("LeaderboardArn")
        if field:
            _logger.info("optimize: Leaderboard %s from DescribeProject", field)
            return field
        parts = str(project.get("ProjectArn") or "").split(":")
        name, pid = project.get("ProjectName"), project.get("ProjectId")
        if len(parts) < 6 or not name or not pid:
            raise ValueError(
                "[PySDK Error] DescribeProject(%r) returned no LeaderboardArn and no "
                "ProjectArn / ProjectName / ProjectId to derive it from; pass "
                "evaluation.leaderboard_arn" % (self.project_id,)
            )
        arn = "%s:leaderboard/%s-%s" % (":".join(parts[:5]), name, pid)
        warnings.warn(
            "PromptOptimizer: project %r has no ProjectConfigDetails.LeaderboardArn; "
            "using the derived %s (rows are lost if no such board exists)" % (self.project_id, arn),
            UserWarning,
            stacklevel=4,
        )
        return arn

    def _read_apo_file(self, reader) -> Optional[Dict[str, Any]]:
        """The checked document of ``task="s3://..."`` when the caller can read it.

        Unreadable from here (offline, or no access for the caller's credentials):
        ``None``, and ``Prepare`` checks it with the pipeline role. A readable file
        that breaks a rule raises.
        """
        if reader is None:
            return None
        try:
            text = reader(self.task)
        except Exception as exc:  # noqa: BLE001 -- the pipeline role may still read it
            _logger.info(
                "optimize: %s is not readable here (%r); Prepare checks it", self.task, exc
            )
            return None
        return check_apo_file(text, self.task)

    @staticmethod
    def _source_ref(ref, rows):
        """What the pipeline's Prepare step reads: S3 refs as is, local files inline."""
        if isinstance(ref.ref, str) and not ref.ref.startswith("s3://"):
            if rows is None:
                raise ValueError("[PySDK Error] cannot read the dataset at %r" % ref.ref)
            return rows
        return ref.ref

    def build_run(self):
        """Validate and build the (un-started) run; :meth:`optimize` starts it."""
        from .api import optimize_prompt
        from .dataset_source import PreSplitDatasetSource
        from .orchestrator import PipelineOrchestrator

        if self.project_id is None:
            warnings.warn(
                "PromptOptimizer: no project_id, so the run's outputs belong to no project",
                UserWarning,
                stacklevel=3,
            )
        self._check_buildable()
        self._check_project_exists()
        self._check_endpoint_exists()
        file_task = isinstance(self.task, str)
        eval_ref = (
            resolve_dataset(self.evaluation.dataset, self._dataset_resolver, "evaluation.dataset")
            if self.evaluation is not None
            else None
        )
        reader = self._s3_reader()
        apo_doc, task_ref, task_rows = None, None, None
        if file_task:
            apo_doc = self._read_apo_file(reader)
        else:
            task_ref = resolve_dataset(self.task.dataset, self._dataset_resolver, "task.dataset")
            task_rows = read_rows(task_ref, reader)
        eval_rows = read_rows(eval_ref, reader) if eval_ref is not None else None
        hosted: List[str] = []
        lister = self._component_lister()
        if lister is not None:

            def list_components(name: str, _list=lister) -> List[str]:
                hosted[:] = list(_list(name))
                return hosted

        check_request(
            self.candidate,
            self.task,
            self.evaluation,
            self.max_tokens,
            self.temperature,
            task_rows=task_rows,
            eval_rows=eval_rows,
            list_components=list_components if lister is not None else None,
            apo_doc=apo_doc,
            reference_field=_FILE_REFERENCE_FIELD,
            read_hub_document=self._hub_document_reader(),
            read_hosting_specs=self._hosting_specs_reader(),
            describe_hub_content=self._criteria_describer(),
        )
        role = self._role()
        region = self._region()
        account = self._account()
        target = self.candidate.run_fields(role=role)
        if self.candidate.kind == KIND_ENDPOINT and not target["inference_component"]:
            # A single-component endpoint: the pre-flight would pick that one; name it
            # now so APO, the pre-flight and the eval jobs all target it (B2).
            target["inference_component"] = hosted[0] if len(hosted) == 1 else None
        if file_task:
            grader_spec = None  # the file names its grader
            prompt = PromptTemplate(apo_doc["promptTemplate"]) if apo_doc else None
            names = prompt.variables if prompt is not None else []
            prompt_variable = names[0] if len(names) == 1 else "query"
            reference_field = _FILE_REFERENCE_FIELD
        else:
            grader_spec = self.task.grader.to_grader_spec(
                role=role,
                evaluator_resolver=self._evaluator_resolver,
                project_id=self.project_id,
                tags=self.tags,
                text_reader=reader,
            )
            # The folded text keeps a system half: RunConfig carries the template only.
            prompt = PromptTemplate(self.task.prompt.text)
            prompt_variable = self.task.prompt_variable
            reference_field = self.task.reference_field
        # No evaluation: no held-out rows and no eval steps (no Leaderboard rows). An
        # APO file brings its own optimization rows: the source holds no train rows.
        source = PreSplitDatasetSource(
            train=self._source_ref(task_ref, task_rows) if task_ref is not None else [],
            heldout=self._source_ref(eval_ref, eval_rows) if eval_ref is not None else [],
            train_version=(
                (task_ref.version or getattr(self.task, "dataset_arn", None))
                if task_ref is not None
                else None
            ),
            heldout_version=eval_ref.version if eval_ref is not None else None,
            require_heldout=eval_ref is not None,
            sagemaker_session=None if self._offline else self._session(),
        )
        eval_fields = (
            self.evaluation.run_fields(role=role, leaderboard_arn=self._leaderboard_arn())
            if self.evaluation is not None
            else {}
        )
        eval_fields.setdefault("eval_keys", [])
        # Last: every build_run refusal (rules, dataset reads, the Leaderboard) is
        # above, so a refused request creates no grader Lambda (CONTRACTS 2.9).
        self._deploy_shared_grader(grader_spec, region)
        self.run_id = new_run_id()
        session = None if self._offline else self._session()
        # optimize() reports this call; build_run() alone sends nothing, as before.
        with _telemetry.emitting():
            return optimize_prompt(
                run_id=self.run_id,
                project_name=self.project_id or _NO_PROJECT_NAME,
                project_id=self.project_id,
                model=target["model"],
                endpoint=target["endpoint_name"],
                inference_component=target["inference_component"],
                deploy_accept_eula=target.get("deploy_accept_eula", False),
                deploy_instance_type=target.get("deploy_instance_type"),
                deploy_config_name=target.get("deploy_config_name"),
                deploy_role=target.get("deploy_role"),
                cleanup_after_run=self.candidate.cleanup_after_run,
                prompt=prompt,
                prompt_variable=prompt_variable,
                reference_field=reference_field,
                apo_input_file=self.task if file_task else None,
                tags=self.tags,
                dataset_source=source,
                grader_spec=grader_spec,
                max_tokens=self.max_tokens,  # None => unset (D1)
                temperature=None if self.temperature is None else float(self.temperature),
                region=region,
                account=account,
                s3_base=self._s3_base(),
                role=role,
                offline=self._offline,
                sagemaker_session=session,
                # D10: the plane is AWS_ENDPOINT_URL_SAGEMAKER, else the session's custom
                # endpoint URL; this process's clients come from the session.
                orchestrator=PipelineOrchestrator(
                    mode="pipeline",
                    pipeline_endpoint_url=run_plane(session),
                    sagemaker_session=session,
                ),
                **eval_fields,
            )

    def _deploy_shared_grader(self, grader_spec, region) -> None:
        """Create (or reuse) a per-hash ``SageMakerPromptOptimization-<hash>`` Lambda now, as the caller.

        The pipeline role needs no Lambda write access: ``Prepare`` gets the ARN and
        only passes it to APO. Offline runs deploy nothing.
        """
        if (
            self._offline
            or grader_spec is None
            or grader_spec.kind != "code"
            or not grader_spec.function_name
            or grader_spec.lambda_arn
        ):
            return
        from .grader_bridge import BedrockLambdaDeployer, GraderBridge

        lambda_role = grader_spec.lambda_role or self._role()
        if not lambda_role:
            raise ValueError(
                "[PySDK Error] a code grader needs a Lambda execution role; pass "
                "Grader(lambda_role=...) or PromptOptimizer(role=...)."
            )
        config = GraderBridge(BedrockLambdaDeployer(lambda_role, region=region)).build(
            grader_spec, region=region
        )
        grader_spec.lambda_arn = config.lambda_arn

    def optimize(self):
        """Check the rules, upsert the project's pipeline and start one execution.

        Returns its run handle at once (the existing ``PromptOptimizationRun``).

        Sends one ``PROMPT_OPTIMIZATION`` telemetry event (unless opted out) with the
        request's shape (:data:`telemetry.APO_TELEMETRY_PARAMS`) and, on failure, the
        refused rule's id only. ``_offline`` runs (tests) send nothing.
        """
        if not self._offline:
            try:
                self._session()  # so the event names the caller's account and region
            except Exception:  # pylint: disable=W0703 -- build_run reports it, with telemetry
                pass
        return self._optimize_with_telemetry()

    @_telemetry.emitter("PromptOptimizer.optimize", _telemetry.APO_TELEMETRY_PARAMS)
    def _optimize_with_telemetry(self):
        return self._optimize()

    def _optimize(self):
        run = self.build_run()
        run.start()
        return run

    # --- telemetry dimensions: enums, bools, counts, public model ids only ------ #
    def _candidate_kind(self) -> str:
        return self.candidate.kind

    def _candidate_model_id(self) -> Optional[str]:
        """Public model names only (see :func:`telemetry.public_model_id`)."""
        kind = self.candidate.kind
        return _telemetry.public_model_id(
            kind if kind in (KIND_HUB, KIND_BEDROCK) else "", self.candidate.identifier
        )

    def _candidate_has_ic(self) -> bool:
        return bool(self.candidate.inference_component)

    def _candidate_cleanup(self) -> bool:
        return bool(self.candidate.cleanup_after_run)

    def _task_type(self) -> str:
        return "s3_file" if isinstance(self.task, str) else "task"

    def _dataset_source(self) -> str:
        if isinstance(self.task, str):
            return "s3_file"
        return _telemetry.dataset_source(self.task.dataset)

    def _row_bucket(self) -> str:
        """Inline rows only: S3 and DataSet rows are not read just for telemetry."""
        dataset = None if isinstance(self.task, str) else self.task.dataset
        count = len(dataset) if isinstance(dataset, (list, tuple)) else None
        return _telemetry.row_bucket(count)

    def _placeholder_count(self) -> Optional[int]:
        return None if isinstance(self.task, str) else len(self.task.placeholders)

    def _grader(self):
        return None if isinstance(self.task, str) else self.task.grader

    def _grader_form(self) -> str:
        if isinstance(self.task, str):
            return "apo_file"
        grader = self._grader()
        return grader.form if grader is not None else "none"

    def _grader_count(self) -> int:
        grader = self._grader()
        if grader is None:
            return 0
        return len(grader.evaluators) if grader.evaluators else 1

    def _grader_has_judge(self) -> bool:
        grader = self._grader()
        return bool(grader is not None and grader.judge_model)

    def _eval_mode(self) -> str:
        if self.evaluation is None:
            return "none"
        return "both" if self.evaluation.compare_with_initial_prompt else "optimized_only"

    def _eval_has_judge(self) -> bool:
        return bool(self.evaluation is not None and self.evaluation.judge_model)

    def _eval_has_mlflow(self) -> bool:
        return bool(self.evaluation is not None and self.evaluation.mlflow_resource_arn)

    def __repr__(self):
        """A short description with the candidate, task and project id."""
        return "PromptOptimizer(candidate=%r, task=%r, project_id=%r)" % (
            self.candidate,
            self.task,
            self.project_id,
        )
