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
"""The run's lineage (S18), written by ``Finalize``; shape copied from the reference skill.

::

    APO input (Artifact) --ContributedTo--> APO job (Action, SourceUri = job ARN)
    APO rows DataSet (its Dataset node) --ContributedTo--> APO job
    PromptOptimization step job (trial component) --ContributedTo--> APO job
    initial prompt (Artifact) --ContributedTo--> APO job --Produced--> optimized prompt
    Action and both prompt Artifacts --AssociatedWith--> the project's Context

Prompt Artifacts have ``SourceUri`` = their Prompt Management version ARN; the input
Artifact has the run's copy of the APO input file. The DataSet and step-job nodes are
the ones the Lineage service already made; they are looked up, never created. Every
call is idempotent (a retried ``Finalize`` finds what it made) and
:func:`record_lineage` is fail-soft: it logs and never raises, so lineage never
fails a run.

:func:`record_execution` is the pipeline run's own node, written by the caller right
after ``start()`` (a run has no lineage node and cannot be tagged): a
``PipelineExecution`` Artifact --ContributedTo--> the project's Context, as the
reference pipelines skill does for every run it starts.
"""

from __future__ import absolute_import

import hashlib
import logging
import re
from typing import Any, Dict, Optional

from .pipeline_layout import OPTIMIZE as OPTIMIZE_STEP

_logger = logging.getLogger(__name__)

ACTION_TYPE = "PromptOptimization"
ACTION_SOURCE_TYPE = "BedrockAdvancedPromptOptimizationJob"
PROMPT_TYPE = "Prompt"
INPUT_TYPE = "PromptOptimizationInput"
PROJECT_CONTEXT_TYPE = "Project"
# The project's auto-created Context, as the reference skill's tests name it (unverified).
PROJECT_CONTEXT_SUFFIX = "-aws-project"
EXECUTION_TYPE = "PipelineExecution"
# The Lineage service names a processing job's trial component ``<job>-aws-processing-job``.
PROCESSING_TC_SUFFIX = "-aws-processing-job"


def lineage_name(*parts: Any) -> str:
    """A name matching ``[a-zA-Z0-9](-*[a-zA-Z0-9]){0,119}``."""
    raw = re.sub(r"[^a-zA-Z0-9-]+", "-", "-".join(str(p) for p in parts if p))
    name = re.sub(r"-{2,}", "-", raw).strip("-")
    if not name or not name[0].isalnum():
        name = "x" + name
    return name[:120].rstrip("-")


def _props(mapping: Dict[str, Any]) -> Dict[str, str]:
    """At most 30 one-line string properties of at most 2500 characters each."""
    out: Dict[str, str] = {}
    for key, value in mapping.items():
        if value is None or isinstance(value, (dict, list)) or len(out) == 30:
            continue
        out[str(key)[:2500]] = re.sub(r"[\r\n]+", " ", str(value))[:2500]
    return out


def _already_exists(exc) -> bool:
    error = (getattr(exc, "response", None) or {}).get("Error") or {}
    return error.get("Code") == "ResourceInUse" or (
        error.get("Code") == "ValidationException"
        and "already exist" in str(error.get("Message") or "").lower()
    )


def _meta(ctx) -> Dict[str, Any]:
    from .tags import run_tags

    out: Dict[str, Any] = {}
    if getattr(ctx, "project_id", None):
        out["MetadataProperties"] = {"ProjectId": str(ctx.project_id)}
    tags = run_tags(ctx)
    if tags:
        out["Tags"] = tags
    return out


def ensure_action(sm, ctx, job_arn: str, properties: Dict[str, Any]) -> str:
    """The APO job as a lineage Action (``SourceUri`` = the job ARN)."""
    job_id = str(job_arn).rstrip("/").rsplit("/", 1)[-1]
    name = lineage_name("po", job_id)
    try:
        return sm.create_action(
            ActionName=name,
            ActionType=ACTION_TYPE,
            Status="Completed",
            Source={"SourceUri": job_arn, "SourceType": ACTION_SOURCE_TYPE, "SourceId": job_id},
            Properties=_props(properties),
            Description="Bedrock APO job %s for run %s" % (job_id, ctx.run_id),
            **_meta(ctx),
        )["ActionArn"]
    except Exception as exc:  # noqa: BLE001 -- a retried Finalize: reuse it
        if not _already_exists(exc):
            raise
        return sm.describe_action(ActionName=name)["ActionArn"]


def ensure_artifact(sm, ctx, label: str, artifact_type: str, source_uri: str, text=None) -> str:
    """An Artifact keyed by ``source_uri`` (reused when one already has it)."""
    for summary in sm.list_artifacts(SourceUri=source_uri).get("ArtifactSummaries", []):
        if summary.get("ArtifactType") == artifact_type:
            return summary["ArtifactArn"]
    props: Dict[str, Any] = {"label": label, "runId": ctx.run_id}
    if text is not None:
        props.update(
            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            chars=len(text),
            preview=text[:200],
        )
    name = lineage_name("po", ctx.run_id, label)
    try:
        return sm.create_artifact(
            ArtifactName=name,
            ArtifactType=artifact_type,
            Source={"SourceUri": source_uri},
            Properties=_props(props),
            **_meta(ctx),
        )["ArtifactArn"]
    except Exception as exc:  # noqa: BLE001
        if not _already_exists(exc):
            raise
        for summary in sm.list_artifacts(ArtifactType=artifact_type).get("ArtifactSummaries", []):
            if summary.get("ArtifactName") == name:
                return summary["ArtifactArn"]
        raise


def associate(sm, source_arn: str, destination_arn: str, edge: str) -> None:
    """``AddAssociation``; an edge already there is a no-op."""
    try:
        sm.add_association(
            SourceArn=source_arn, DestinationArn=destination_arn, AssociationType=edge
        )
    except Exception as exc:  # noqa: BLE001
        if not _already_exists(exc):
            raise


def project_context_arn(sm, project_id: Optional[str]) -> Optional[str]:
    """The project's lineage Context: ``<project id>-aws-project`` by name.

    Otherwise a ``Project`` Context whose source names the project. None when not found.
    """
    if not project_id:
        return None
    try:
        return sm.describe_context(ContextName=str(project_id) + PROJECT_CONTEXT_SUFFIX)[
            "ContextArn"
        ]
    except Exception as exc:  # noqa: BLE001 -- fall back to a listing
        _logger.info("lineage: no context %s%s: %r", project_id, PROJECT_CONTEXT_SUFFIX, exc)
    for summary in sm.list_contexts(ContextType=PROJECT_CONTEXT_TYPE, MaxResults=100).get(
        "ContextSummaries", []
    ):
        source = str((summary.get("Source") or {}).get("SourceUri") or "")
        name = str(summary.get("ContextName") or "")
        if source.endswith("/" + str(project_id)) or name.startswith(str(project_id)):
            return summary["ContextArn"]
    _logger.warning("lineage: no Context for project %s; project edges skipped", project_id)
    return None


def dataset_node_arn(sm, dataset_version: Optional[str]) -> Optional[str]:
    """The Lineage service's node for a registered DataSet version.

    ``SourceUri`` is its hub-content ARN. None for any other handle (an S3 URI, an inline marker) or
    when the service made no node; never created here.
    """
    if not dataset_version or ":hub-content/" not in str(dataset_version):
        return None
    for summary in sm.list_artifacts(SourceUri=str(dataset_version)).get("ArtifactSummaries", []):
        return summary["ArtifactArn"]
    _logger.info("lineage: no node for DataSet %s; its edge is skipped", dataset_version)
    return None


def optimize_step_node_arn(sm, execution_arn: Optional[str]) -> Optional[str]:
    """The ``PromptOptimization`` step's processing job, as a trial component.

    It is the trial component the Lineage service made for the job. None outside a pipeline run or
    before the step ran.
    """
    if not execution_arn:
        return None
    pages = sm.get_paginator("list_pipeline_execution_steps").paginate(
        PipelineExecutionArn=execution_arn
    )
    for page in pages:
        for step in page.get("PipelineExecutionSteps", []):
            if step.get("StepName") != OPTIMIZE_STEP:
                continue
            job_arn = ((step.get("Metadata") or {}).get("ProcessingJob") or {}).get("Arn")
            if not job_arn or ":processing-job/" not in job_arn:
                return None
            prefix, name = job_arn.split(":processing-job/", 1)
            return "%s:experiment-trial-component/%s%s" % (prefix, name, PROCESSING_TC_SUFFIX)
    return None


def _edge(made: Dict[str, str], key: str, find, edge_to: str, sm) -> None:
    """One optional inbound edge to the Action; its failure skips only this edge."""
    try:
        source = find()
        if source:
            associate(sm, source, made["action"], edge_to)
            made[key] = source
    except Exception as exc:  # noqa: BLE001 -- lineage never fails the run
        _logger.warning("lineage: %s edge not recorded (%r)", key, exc)


def record_lineage(
    sm,
    ctx,
    input_uri: Optional[str],
    initial_prompt_arn: Optional[str],
    optimized_prompt_arn: Optional[str],
    initial_text: Optional[str] = None,
    optimized_text: Optional[str] = None,
) -> Dict[str, str]:
    """Write the run's lineage; return the ARNs made. Fail-soft: logs, never raises."""
    made: Dict[str, str] = {}
    try:
        job_arn = ctx.apo_job_arn
        if not job_arn:
            _logger.warning("lineage: no APO job ARN; nothing recorded")
            return made
        scores = getattr(ctx, "apo_scores", None) or {}
        made["action"] = ensure_action(
            sm,
            ctx,
            job_arn,
            {
                "runId": ctx.run_id,
                "modelId": (ctx.target_ref.identifier if ctx.target_ref else ctx.model),
                "pipelineExecutionArn": getattr(ctx, "execution_arn", None),
                "metricLabel": scores.get("metric_label"),
                "apoInitialScore": (scores.get("initial") or {}).get("quality"),
                "apoOptimizedScore": (scores.get("optimized") or {}).get("quality"),
            },
        )
        if input_uri:
            made["input"] = ensure_artifact(sm, ctx, "input", INPUT_TYPE, input_uri)
            associate(sm, made["input"], made["action"], "ContributedTo")
        if initial_prompt_arn:
            made["initial"] = ensure_artifact(
                sm, ctx, "initial", PROMPT_TYPE, initial_prompt_arn, initial_text
            )
            associate(sm, made["initial"], made["action"], "ContributedTo")
        if optimized_prompt_arn:
            made["optimized"] = ensure_artifact(
                sm, ctx, "optimized", PROMPT_TYPE, optimized_prompt_arn, optimized_text
            )
            associate(sm, made["action"], made["optimized"], "Produced")
        context = project_context_arn(sm, getattr(ctx, "project_id", None))
        if context:
            made["context"] = context
            for key in ("action", "initial", "optimized"):
                if key in made:
                    associate(sm, made[key], context, "AssociatedWith")
        # The nodes the Lineage service already made: the APO rows' DataSet and the
        # step job that submitted the APO job. Looked up, never created.
        _edge(
            made,
            "dataset",
            lambda: dataset_node_arn(sm, getattr(ctx, "dataset_version", None)),
            "ContributedTo",
            sm,
        )
        _edge(
            made,
            "optimize_step",
            lambda: optimize_step_node_arn(sm, getattr(ctx, "execution_arn", None)),
            "ContributedTo",
            sm,
        )
        _logger.info("lineage: recorded %s", made)
    except Exception as exc:  # noqa: BLE001 -- lineage never fails the run
        _logger.warning("lineage: not recorded (%r); the run is unaffected. Made: %s", exc, made)
    return made


def record_execution(sm, ctx, execution_arn: Optional[str]) -> Optional[str]:
    """The pipeline run's node: a ``PipelineExecution`` Artifact.

    ``SourceUri`` is the execution ARN, with no name since names are account-unique. It
    --ContributedTo--> the project's Context. Returns the Artifact ARN. Fail-soft; skipped with no
    project.

    A missing project Context is logged as a warning: the run is live and correct,
    but it is not listed in the project until it is associated.
    """
    project_id = getattr(ctx, "project_id", None)
    if not project_id or not execution_arn:
        return None
    try:
        context = project_context_arn(sm, project_id)
        if not context:
            _logger.warning(
                "lineage: run %s is not in project %s's lineage (no Context)",
                execution_arn,
                project_id,
            )
            return None
        artifact = None
        for summary in sm.list_artifacts(SourceUri=execution_arn).get("ArtifactSummaries", []):
            if summary.get("ArtifactType") == EXECUTION_TYPE:
                artifact = summary["ArtifactArn"]
                break
        if artifact is None:
            artifact = sm.create_artifact(
                ArtifactType=EXECUTION_TYPE,
                Source={"SourceUri": execution_arn},
                Properties=_props({"runId": ctx.run_id}),
                **_meta(ctx),
            )["ArtifactArn"]
        associate(sm, artifact, context, "ContributedTo")
        _logger.info("lineage: run %s -> %s", execution_arn, context)
        return artifact
    except Exception as exc:  # noqa: BLE001 -- lineage never fails the run
        _logger.warning("lineage: run %s not recorded (%r)", execution_arn, exc)
        return None
