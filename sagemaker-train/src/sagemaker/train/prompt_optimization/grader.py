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
"""``Grader``: APO's one scoring method (contract ``Grader``).

Exactly one of four forms:

* ``evaluator`` -- a registered evaluator (object or hub-content ARN). A code scorer
  (``RewardFunction``) is embedded in APO's single-file scorer Lambda, named per
  source hash (``SageMakerPromptOptimization-<hash>``) and reused; a judge rubric (``RewardPrompt``)
  becomes ``customLLMJConfig``. A built-in judge with no rubric text is an error.
* ``lambda_arn`` -- an APO-shaped scorer Lambda the caller already deployed.
* ``rubric`` -- a judge rubric sent as ``customLLMJConfig``; ``judge_model``
  defaults to :data:`DEFAULT_JUDGE_MODEL` and must be one APO accepts.
* ``evaluators`` + ``weights`` -- code scorers only, combined by ONE generated
  scorer Lambda into ``score = sum(weight_i * component_i)``, each component also
  returned as an extra field APO's feedback analyzer reads (D2).

A ``Grader`` maps onto the existing :class:`GraderSpec`, which the pipeline's
``Prepare`` step bridges into APO's input fields (:class:`GraderBridge`).
"""

from __future__ import absolute_import

import ast
import hashlib
import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence

from .grader_bridge import (
    _DEFAULT_JUDGE_MODEL,
    APO_JUDGE_MODELS,
    GRADER_FUNCTION_PREFIX,
    GRADER_HASH_TAG,
    GraderSpec,
    build_wrapper_source,
    is_apo_judge_model,
    scan_scorer_source,
)
from .telemetry import emit_on_failure
from ._experimental import SINCE as _SINCE, experimental as _experimental

DEFAULT_JUDGE_MODEL = _DEFAULT_JUDGE_MODEL
WEIGHT_TOLERANCE = 1e-9
_RESERVED_FIELDS = ("score", "scores")
_HASH_TAG = GRADER_HASH_TAG


def _is_arn(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("arn:")


def _arn_name(arn: str) -> str:
    """The content name in a hub-content ARN (``.../<type>/<name>/<version>``)."""
    parts = arn.split("/")
    if ":hub-content/" in arn and len(parts) >= 4:
        return parts[3]
    return parts[-1]


def _evaluator_name(evaluator: Any) -> str:
    if _is_arn(evaluator):
        return _arn_name(evaluator)
    return str(getattr(evaluator, "name", None) or "")


def _evaluator_kind(evaluator: Any) -> Optional[str]:
    """``"code"`` for a RewardFunction, ``"judge"`` for a RewardPrompt, else None."""
    etype = str(getattr(evaluator, "type", "") or "").lower()
    if "function" in etype:
        return "code"
    if "prompt" in etype:
        return "judge"
    return None


def _evaluator_rubric(evaluator: Any) -> str:
    return str(getattr(evaluator, "rubric", None) or getattr(evaluator, "reference", None) or "")


def default_evaluator_resolver(arn: str) -> Any:
    """Load a registered evaluator by hub-content ARN (one Hub read, at ``optimize()``)."""
    from sagemaker.ai_registry.evaluator import Evaluator

    return Evaluator.get(_arn_name(arn))


def composite_label(metrics: Sequence[str], weights: Sequence[float]) -> str:
    """Default composite ``metric_label``: ``weighted-composite-<8 hex>``.

    The hash is sha256 of the sorted-keys, ASCII, no-whitespace JSON of
    ``[{metric, weight}]`` sorted by metric.
    """
    entries = sorted(
        ({"metric": m, "weight": float(w)} for m, w in zip(metrics, weights)),
        key=lambda e: e["metric"],
    )
    blob = json.dumps(entries, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return "weighted-composite-" + hashlib.sha256(blob.encode("ascii")).hexdigest()[:8]


def grader_function_name(source: str) -> str:
    """The reused scorer Lambda's name: ``SageMakerPromptOptimization-<16 hex of sha256(source)>``.

    The prefix is the one the managed policy grants on.
    """
    return GRADER_FUNCTION_PREFIX + hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


class _Renamer(ast.NodeTransformer):
    """Prefix a scorer's top-level names so several scorers share one module."""

    def __init__(self, names, prefix):
        self.names = set(names)
        self.prefix = prefix

    def _new(self, name):
        return self.prefix + name if name in self.names else name

    def visit_Name(self, node):
        node.id = self._new(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._new(node.arg)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        node.name = self._new(node.name)
        return self.generic_visit(node)

    def visit_ClassDef(self, node):
        node.name = self._new(node.name)
        return self.generic_visit(node)

    def visit_Global(self, node):
        node.names = [self._new(n) for n in node.names]
        return node


def _top_level_names(tree: ast.Module) -> List[str]:
    names: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        names.append(sub.id)
    return names


def _component_block(index: int, source: str) -> str:
    """One scorer, renamed with a ``_c<index>_`` prefix, plus its per-sample adapter."""
    funcs = scan_scorer_source(source)
    if "score" in funcs:
        call = "[float(_c%d_score(p, g)) for p, g in zip(preds, golds)]" % index
    elif "compute_score" in funcs:
        call = "_per_sample(_c%d_compute_score(preds, golds), %d)" % (index, index)
    else:
        raise ValueError(
            "[PySDK Error] composite scorer %d must define compute_score(preds, golds) "
            "or score(pred, gold)" % index
        )
    tree = ast.parse(source)
    prefix = "_c%d_" % index
    renamed = _Renamer(_top_level_names(tree), prefix).visit(tree)
    ast.fix_missing_locations(renamed)
    return "%s\n\n\ndef _component_%d(preds, golds):\n    return %s\n" % (
        ast.unparse(renamed),
        index,
        call,
    )


_COMPOSITE_RUNTIME = """

def _per_sample(out, index):
    if isinstance(out, dict) and isinstance(out.get("scores"), list):
        return [float(v) for v in out["scores"]]
    raise ValueError("composite component %d must return a dict with a 'scores' list" % index)


def _check(name, values, count):
    if len(values) != count:
        raise ValueError("component %s returned %d scores for %d samples" % (
            name, len(values), count))
    for value in values:
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError("component %s returned %r; each score must be finite, in [0, 1]" % (
                name, value))
    return values


def compute_score(preds, golds):
    count = len(preds)
    per_component = [
        (name, weight, _check(name, values, count))
        for name, weight, values in _run_components(preds, golds)
    ]
    scores = [
        sum(weight * values[i] for _name, weight, values in per_component)
        for i in range(count)
    ]
    out = {"score": sum(scores) / count if count else 0.0, "scores": scores}
    for name, _weight, values in per_component:
        out[name] = sum(values) / count if count else 0.0
    return out


def lambda_handler(event, context):
    return compute_score(event.get("preds", []), event.get("golds", []))
"""


def build_composite_source(components: Sequence[Dict[str, Any]]) -> str:
    """Generate ONE scorer ``.py`` that runs each code scorer and weights them (D2).

    ``components`` is ``[{"name", "weight", "source"}]``. The file imports only
    ``math`` beyond what the scorers import, has no ``os`` / ``subprocess``, and is
    run through APO's strict scan before it is returned. At run time each
    component's per-sample values must be finite and in [0, 1], else it raises.
    """
    blocks = [_component_block(i, c["source"]) for i, c in enumerate(components)]
    # APO's strict scan refuses calls through a variable, so each component is
    # called by name from one generated function.
    table = "".join(
        "        (%r, %r, _component_%d(preds, golds)),\n" % (c["name"], float(c["weight"]), i)
        for i, c in enumerate(components)
    )
    body = "import math\n\n\n" + "\n\n".join(blocks)
    body += "\n\ndef _run_components(preds, golds):\n    return [\n%s    ]\n" % table
    body += _COMPOSITE_RUNTIME
    from .grading.apo_scan import ScanError, scan_source

    try:
        scan_source(body)
    except ScanError as exc:
        raise ValueError("[PySDK Error] composite grader would be rejected by APO: %s" % exc)
    return body


@_experimental(since=_SINCE)
class Grader:
    """APO's one scoring method; exactly one of the four forms (contract ``Grader``)."""

    @emit_on_failure("Grader.__init__", rule="grader.init")
    def __init__(
        self,
        evaluator: Any = None,
        lambda_arn: Optional[str] = None,
        rubric: Optional[str] = None,
        evaluators: Optional[Sequence[Any]] = None,
        weights: Optional[Sequence[float]] = None,
        metric_label: Optional[str] = None,
        judge_model: Optional[str] = None,
        lambda_role: Optional[str] = None,
        **unknown: Any,
    ):
        from .contract_keys import reject_unknown

        reject_unknown("Grader", unknown, Grader.__init__)
        forms = [
            name
            for name, value in (
                ("evaluator", evaluator),
                ("lambda_arn", lambda_arn),
                ("rubric", rubric),
                ("evaluators", evaluators),
            )
            if value is not None
        ]
        if len(forms) != 1:
            raise ValueError(
                "[PySDK Error] Grader takes exactly one of evaluator, lambda_arn, rubric or "
                "evaluators+weights; got %s" % (forms or "none")
            )
        self.form = forms[0]
        if weights is not None and self.form != "evaluators":
            raise ValueError("[PySDK Error] Grader weights go with evaluators=[...] only")
        if metric_label is not None and not str(metric_label).strip():
            raise ValueError("[PySDK Error] Grader metric_label must not be empty")
        self.evaluator = evaluator
        self.lambda_arn = lambda_arn
        self.rubric = rubric
        self.evaluators = list(evaluators) if evaluators is not None else None
        self.weights = [float(w) for w in weights] if weights is not None else None
        self._metric_label = metric_label
        self.judge_model = judge_model
        self.lambda_role = lambda_role
        self._validate()

    # --- validation ------------------------------------------------------------ #
    def _validate(self) -> None:
        if self.form == "lambda_arn":
            if ":lambda:" not in str(self.lambda_arn) or ":function:" not in str(self.lambda_arn):
                raise ValueError(
                    "[PySDK Error] Grader lambda_arn must be a Lambda function ARN; got %r"
                    % (self.lambda_arn,)
                )
            self._no_extra(judge_model=self.judge_model, lambda_role=self.lambda_role)
        elif self.form == "rubric":
            if not str(self.rubric).strip():
                raise ValueError("[PySDK Error] Grader rubric must not be empty")
            self._no_extra(lambda_role=self.lambda_role)
        elif self.form == "evaluators":
            self._validate_composite()
            self._no_extra(judge_model=self.judge_model)
        elif not _is_arn(self.evaluator):
            self._check_evaluator(self.evaluator)
        if self.judge_model is not None and not is_apo_judge_model(self.judge_model):
            raise ValueError(
                "[PySDK Error] judge_model %r is not a judge model APO accepts. Use one of %s "
                "(optionally with a cross-region prefix such as 'us.'), or an application "
                "inference profile ARN." % (self.judge_model, ", ".join(APO_JUDGE_MODELS))
            )

    def _no_extra(self, **keys) -> None:
        for key, value in keys.items():
            if value is not None:
                raise ValueError(
                    "[PySDK Error] Grader %s does not apply to the %s form" % (key, self.form)
                )

    def _validate_composite(self) -> None:
        if not self.evaluators:
            raise ValueError("[PySDK Error] Grader evaluators must list at least one scorer")
        if self.weights is None or len(self.weights) != len(self.evaluators):
            raise ValueError(
                "[PySDK Error] Grader weights must give one weight per evaluator (%d); got %s"
                % (len(self.evaluators), self.weights)
            )
        for weight in self.weights:
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("[PySDK Error] Grader weights must be >= 0; got %r" % weight)
        total = sum(self.weights)
        if abs(total - 1.0) > WEIGHT_TOLERANCE:
            raise ValueError("[PySDK Error] Grader weights must sum to 1; they sum to %r" % total)
        names = [_evaluator_name(e) for e in self.evaluators]
        if any(not n for n in names):
            raise ValueError("[PySDK Error] every composite evaluator needs a name")
        if len(set(names)) != len(names):
            raise ValueError("[PySDK Error] composite evaluator names must be unique: %s" % names)
        clash = [n for n in names if n in _RESERVED_FIELDS]
        if clash:
            raise ValueError("[PySDK Error] composite evaluator names %s are reserved" % clash)
        for evaluator in self.evaluators:
            if not _is_arn(evaluator):
                self._check_code_scorer(evaluator)

    @staticmethod
    def _check_evaluator(evaluator: Any) -> str:
        """Return the evaluator's kind; raise for one APO cannot use as is."""
        name = _evaluator_name(evaluator) or repr(evaluator)
        kind = _evaluator_kind(evaluator)
        if kind == "judge":
            if not _evaluator_rubric(evaluator).strip():
                raise ValueError(
                    "[PySDK Error] evaluator %r is a built-in judge with no rubric text, which "
                    "APO cannot use. Pass Grader(rubric=...) with the rubric to optimize "
                    "against." % name
                )
            return kind
        if kind == "code":
            if not getattr(evaluator, "source", None):
                raise ValueError(
                    "[PySDK Error] evaluator %r is a code scorer without inline source to "
                    "embed in APO's scorer Lambda; pass Grader(lambda_arn=...) for an "
                    "APO-shaped scorer you deployed." % name
                )
            return kind
        raise ValueError(
            "[PySDK Error] evaluator %r has type %r; expected RewardFunction or RewardPrompt"
            % (name, getattr(evaluator, "type", None))
        )

    @classmethod
    def _check_code_scorer(cls, evaluator: Any) -> None:
        name = _evaluator_name(evaluator) or repr(evaluator)
        if _evaluator_kind(evaluator) != "code":
            raise ValueError(
                "[PySDK Error] composite evaluators must be code scorers (RewardFunction); "
                "%r is not" % name
            )
        cls._check_evaluator(evaluator)

    # --- contract ------------------------------------------------------------- #
    @property
    def metric_label(self) -> str:
        """The APO ``customEvaluationMetricLabel``; defaults per form."""
        if self._metric_label:
            return self._metric_label
        if self.form == "evaluator":
            return _evaluator_name(self.evaluator) or "Quality Score"
        if self.form == "lambda_arn":
            return str(self.lambda_arn).split(":function:", 1)[1].split(":")[0]
        if self.form == "evaluators":
            return composite_label([_evaluator_name(e) for e in self.evaluators], self.weights)
        return "Quality Score"

    def _resolve(self, evaluator: Any, resolver: Optional[Callable[[str], Any]]) -> Any:
        if not _is_arn(evaluator):
            return evaluator
        return (resolver or default_evaluator_resolver)(evaluator)

    def to_grader_spec(
        self,
        role: Optional[str] = None,
        evaluator_resolver: Optional[Callable[[str], Any]] = None,
        project_id: Optional[str] = None,
        tags: Optional[List[Dict[str, str]]] = None,
        text_reader: Optional[Callable[[str], str]] = None,
    ) -> GraderSpec:
        """The :class:`GraderSpec` the run's ``Prepare`` step bridges into APO fields.

        ``role`` is the default ``lambda_role`` (``PromptOptimizer.role``); under the
        SageMaker AI managed policies it must be named ``SageMakerForLambda*``.
        ``evaluator_resolver`` loads an evaluator given as an ARN (a Hub read).
        ``tags`` (the caller's) are accepted for compatibility but do not go on a
        generated grader Lambda: the managed policy admits only its own keys there
        (the grader hash and ``sagemaker:project-id``); the caller's tags go on the
        run's SageMaker resources instead.
        ``text_reader`` reads an ``s3://`` URI as text: a Hub judge (RewardPrompt)
        keeps its rubric in a file there.
        """
        label = self.metric_label
        lambda_role = self.lambda_role or role
        if self.form == "lambda_arn":
            return GraderSpec(kind="lambda", name=label, lambda_arn=self.lambda_arn)
        if self.form == "rubric":
            return GraderSpec(
                kind="judge",
                name=label,
                rubric=self.rubric,
                judge_model=self.judge_model or DEFAULT_JUDGE_MODEL,
            )
        if self.form == "evaluator":
            evaluator = self._resolve(self.evaluator, evaluator_resolver)
            kind = self._check_evaluator(evaluator)
            if not self._metric_label and _is_arn(self.evaluator):
                label = _evaluator_name(evaluator) or label
            if kind == "judge":
                rubric = _evaluator_rubric(evaluator)
                if rubric.strip().startswith("s3://"):
                    # A Hub RewardPrompt's reference is the S3 URI of its prompt file.
                    if text_reader is None:
                        raise ValueError(
                            "[PySDK Error] evaluator %r keeps its rubric at %s, which "
                            "cannot be read here; pass Grader(rubric=...) with its text."
                            % (_evaluator_name(evaluator), rubric.strip())
                        )
                    rubric = text_reader(rubric.strip())
                    if not rubric.strip():
                        raise ValueError(
                            "[PySDK Error] evaluator %r has an empty rubric file"
                            % _evaluator_name(evaluator)
                        )
                return GraderSpec(
                    kind="judge",
                    name=label,
                    rubric=rubric,
                    judge_model=(
                        self.judge_model
                        or getattr(evaluator, "judge_model", None)
                        or DEFAULT_JUDGE_MODEL
                    ),
                )
            source = build_wrapper_source(evaluator.source)
            return self._code_spec(label, source, lambda_role, project_id, tags)
        components = []
        for evaluator, weight in zip(self.evaluators, self.weights):
            resolved = self._resolve(evaluator, evaluator_resolver)
            self._check_code_scorer(resolved)
            components.append(
                {"name": _evaluator_name(evaluator), "weight": weight, "source": resolved.source}
            )
        source = build_composite_source(components)
        return self._code_spec(label, source, lambda_role, project_id, tags)

    @staticmethod
    def _code_spec(label, source, lambda_role, project_id, caller=None) -> GraderSpec:
        name = grader_function_name(source)
        # Only the managed policy's keys: the deployer adds the pinned marker. The
        # caller's tags (``caller``) would be denied by the policy's key allowlist.
        tags = {_HASH_TAG: name[len(GRADER_FUNCTION_PREFIX) :]}
        if project_id:
            tags["sagemaker:project-id"] = project_id
        return GraderSpec(
            kind="code",
            name=label,
            source=source,
            function_name=name,
            lambda_role=lambda_role,
            lambda_tags=tags,
            prebuilt=True,
        )

    def __repr__(self):
        """A short description with the grader form and metric label."""
        return "Grader(form=%s, metric_label=%r)" % (self.form, self.metric_label)
