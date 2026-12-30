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
"""Results of a prompt optimization run (contract ``PromptOptimizationResults``).

The durable record is ``results.json`` at the run prefix, written by the
``Finalize`` step (:func:`results_document`): ``optimized_prompt`` (a
``PromptTemplate`` dict), ``initial_prompt_version_arn``, ``apo_job_arn``,
``pipeline_execution_arn``, ``run_id`` and ``target`` (:func:`target_summary`).
The eval jobs run after ``Finalize``, so
their part -- ``scores``, ``eval_job_arns`` and ``winner`` (None when the run did
not compare the two prompts) -- is added from the eval steps when the run is read
(:func:`with_evaluation`). ``summary.json`` stays for the earlier readers.

This module is imported by the step containers: no SDK import at module level.
"""

from __future__ import absolute_import

from typing import Any, Dict, Optional

from .context import RunContext
from .prompt_template import PromptTemplate

RESULTS_FILE = "results.json"
RESULTS_VERSION = 1


def _as_number(value: Any) -> Optional[float]:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _target_model(ctx: RunContext) -> Optional[str]:
    return ctx.target_ref.identifier if ctx.target_ref else ctx.model


def _apo_quality(ctx: RunContext, key: str) -> Optional[float]:
    apo = ctx.apo_scores.get(key, {}) if isinstance(ctx.apo_scores, dict) else {}
    return _as_number(apo.get("quality")) if isinstance(apo, dict) else None


def target_summary(ctx: RunContext) -> Dict[str, Any]:
    """``results.target``: ``{kind, identifier, endpoint_name, inference_component, endpoint_kept}``.

    ``kind`` / ``identifier`` are the candidate's (``hub``, ``package``, ``bedrock``,
    ``endpoint``). ``endpoint_kept`` is the name of the endpoint the run deployed
    and keeps by design (``cleanup_after_run=False``) for the caller to use and
    release later; None when the run deployed nothing or releases what it deployed.
    """
    from .target_deploy import deploy_name, is_package_deploy, needs_deploy

    ref = ctx.target_ref
    spec = getattr(ctx, "deploy_spec", None) or {}
    component = (ref.component_name if ref else None) or ctx.inference_component
    if needs_deploy(ctx):
        kind = "package" if is_package_deploy(ctx) else "hub"
        # The deploy steps name everything po-<run id> (spec "name").
        endpoint_name = (ref.endpoint_name if ref else None) or spec.get("name")
        endpoint_name = endpoint_name or deploy_name(ctx.run_id)
        if kind == "package" and not component:
            component = (spec.get("component") or {}).get("name") or deploy_name(ctx.run_id)
    elif ctx.endpoint_name:
        kind, endpoint_name = "endpoint", ctx.endpoint_name
    else:
        kind, endpoint_name, component = "bedrock", None, None
    deployed = kind in ("hub", "package")
    kept = deployed and not getattr(ctx, "cleanup_after_run", True)
    return {
        "kind": kind,
        "identifier": ctx.model,
        "endpoint_name": endpoint_name,
        "inference_component": component,
        "endpoint_kept": endpoint_name if kept else None,
    }


def results_document(ctx: RunContext, pipeline_execution_arn: Optional[str] = None):
    """``results.json`` from what ``Finalize`` knows (no eval part yet)."""
    text = ctx.optimized_template or (ctx.prompt.template if ctx.prompt else "")
    optimized = PromptTemplate(
        text,
        source="optimized",
        prompt_version_arn=ctx.optimized_prompt_version_arn,
        target_model=_target_model(ctx),
        apo_train_score=_apo_quality(ctx, "optimized"),
        apo_initial_score=_apo_quality(ctx, "initial"),
    )
    return {
        "version": RESULTS_VERSION,
        "run_id": ctx.run_id,
        "pipeline_execution_arn": pipeline_execution_arn or ctx.execution_arn,
        "apo_job_arn": ctx.apo_job_arn,
        "initial_prompt_version_arn": ctx.initial_prompt_version_arn,
        "initial_prompt": ctx.prompt.template if ctx.prompt else None,
        "optimized_prompt": optimized.to_dict(),
        "evaluated": list(getattr(ctx, "eval_keys", None) or []),
        "target": target_summary(ctx),
    }


def pick_winner(scores: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """``initial`` / ``optimized`` by held-out quality; None unless both were scored."""
    graded = {
        k: v["quality"]
        for k, v in (scores or {}).items()
        if isinstance(v, dict) and _as_number(v.get("quality")) is not None
    }
    if set(graded) != {"initial", "optimized"}:
        return None
    return max(graded, key=lambda k: graded[k])


def with_evaluation(document: Dict[str, Any], scores, eval_job_arns) -> Dict[str, Any]:
    """``document`` plus the eval part: per-prompt scores, eval job ARNs, winner."""
    out = dict(document)
    if out.get("evaluated") or eval_job_arns:
        out["scores"] = dict(scores or {})
        out["eval_job_arns"] = dict(eval_job_arns or {})
        out["winner"] = pick_winner(out["scores"])
    return out


class PromptOptimizationResults:
    """Read view over a run: ``results.json`` (pipeline runs), or the run's context.

    Contract keys: ``optimized_prompt``, ``initial_prompt_version_arn``,
    ``apo_job_arn``, ``pipeline_execution_arn``, ``run_id``, ``target``; when
    evaluation ran,
    ``scores``, ``eval_job_arns`` and ``winner``.

    **Experimental** (added in 3.31.0): part of the prompt-optimization API, which may change
    or be removed in a later minor release without a deprecation cycle. The SDK builds this
    object for you, so it does not warn; the classes you build do.
    """

    def __init__(self, ctx: Optional[RunContext] = None, document: Optional[Dict] = None):
        if ctx is None and document is None:
            raise ValueError("[PySDK Error] results need a run context or a results document")
        self._ctx = ctx if ctx is not None else RunContext(project_name="", model="")
        self._doc = document

    @classmethod
    def from_document(cls, document: Dict[str, Any]) -> "PromptOptimizationResults":
        """Results read from ``results.json`` (plus its eval part)."""
        return cls(document=document)

    @property
    def document(self) -> Dict[str, Any]:
        """The ``results.json`` record (built from the context when there is none)."""
        if self._doc is None:
            doc = results_document(self._ctx)
            return with_evaluation(doc, self._ctx.scores, self._ctx.eval_job_arns)
        return self._doc

    @property
    def optimized_prompt(self) -> PromptTemplate:
        """The optimized prompt template."""
        return PromptTemplate.from_dict(
            self.document.get("optimized_prompt") or {"text": ""}, source="optimized"
        )

    @property
    def initial_prompt_version_arn(self) -> Optional[str]:
        """The ARN of the published initial prompt version, if any."""
        return self.document.get("initial_prompt_version_arn")

    @property
    def apo_job_arn(self) -> Optional[str]:
        """The ARN of the APO job, if any."""
        return self.document.get("apo_job_arn")

    @property
    def pipeline_execution_arn(self) -> Optional[str]:
        """The ARN of the pipeline execution, if any."""
        return self.document.get("pipeline_execution_arn")

    @property
    def run_id(self) -> Optional[str]:
        """The run id, if recorded."""
        return self.document.get("run_id")

    @property
    def target(self) -> Optional[Dict[str, Any]]:
        """``{kind, identifier, endpoint_name, inference_component, endpoint_kept}``.

        None for a ``results.json`` written before it existed.
        """
        target = self.document.get("target")
        return dict(target) if isinstance(target, dict) else None

    @property
    def eval_job_arns(self) -> Dict[str, str]:
        """The eval job ARNs, keyed ``initial`` and ``optimized``."""
        return dict(self.document.get("eval_job_arns") or {})

    @property
    def winner_key(self) -> Optional[str]:
        """``"initial"`` / ``"optimized"``, or None (not compared / no evaluation)."""
        if self._doc is None:
            return self._ctx.winner_key
        return self._doc.get("winner")

    @property
    def scores(self) -> Dict[str, Dict[str, Any]]:
        """The normalized scores per prompt, from the results document or the run context."""
        if self._doc is not None:
            return dict(self._doc.get("scores") or {})
        return self._ctx.scores

    def _winner_scores(self, key: str) -> Dict[str, Any]:
        """Held-out scores for ``key`` enriched with APO train score and delta."""
        held = dict(self._ctx.scores.get(key, {}))
        apo = self._ctx.apo_scores.get(key, {}) if isinstance(self._ctx.apo_scores, dict) else {}
        held["apo_train_score"] = apo.get("quality") if isinstance(apo, dict) else None
        # Delta vs the initial prompt, measured on the held-out set (same metric).
        init_q = _as_number(self._ctx.scores.get("initial", {}).get("quality"))
        win_q = _as_number(held.get("quality"))
        held["delta"] = (win_q - init_q) if (init_q is not None and win_q is not None) else None
        return held

    @property
    def winner(self) -> Optional[PromptTemplate]:
        """The better prompt as a populated ``PromptTemplate`` (Decision 8).

        Carries its ``source`` ("initial"/"optimized"), Prompt Management version
        ARN, the ``target_model`` it was optimized for, and held-out ``scores``
        enriched with ``apo_train_score`` and ``delta``.
        """
        key = self.winner_key
        if not key:
            return None
        if self._doc is not None:
            return self._document_winner(key)
        if key == "optimized":
            text = self._ctx.optimized_template or self._ctx.prompt.template
            arn = self._ctx.optimized_prompt_version_arn
        else:
            text = self._ctx.prompt.template
            arn = self._ctx.initial_prompt_version_arn
        target_model = self._ctx.target_ref.identifier if self._ctx.target_ref else self._ctx.model
        return PromptTemplate(
            text,
            source=key,
            prompt_version_arn=arn,
            target_model=target_model,
            scores=self._winner_scores(key),
            apo_train_score=self._apo_score(key),
            apo_initial_score=self._apo_score("initial"),
        )

    def _document_winner(self, key: str) -> PromptTemplate:
        held = dict(self.scores.get(key, {}))
        init_q = _as_number(self.scores.get("initial", {}).get("quality"))
        win_q = _as_number(held.get("quality"))
        held["delta"] = (win_q - init_q) if (init_q is not None and win_q is not None) else None
        optimized = self.optimized_prompt
        if key == "optimized":
            optimized.scores = held
            return optimized
        return PromptTemplate(
            self._doc.get("initial_prompt") or "",
            source="initial",
            prompt_version_arn=self.initial_prompt_version_arn,
            target_model=optimized.target_model,
            scores=held,
            apo_train_score=optimized.apo_initial_score,
            apo_initial_score=optimized.apo_initial_score,
        )

    def _apo_score(self, key: str) -> Optional[float]:
        """The average score APO reports for ``key`` on its optimization rows, if any."""
        apo = self._ctx.apo_scores.get(key, {}) if isinstance(self._ctx.apo_scores, dict) else {}
        return _as_number(apo.get("quality")) if isinstance(apo, dict) else None
