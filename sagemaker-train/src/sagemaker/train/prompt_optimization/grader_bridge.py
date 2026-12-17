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
"""Grader bridge (Decision 5): turn the project's Evaluator into APO grader fields.

APO optimizes against the *project's own* evaluator so the optimization score and
the final Leaderboard score are the same measurement. The two evaluator kinds map
to two APO grader forms:

* a code scorer (Evaluator ``type="RewardFunction"``) -> a **Custom Lambda** grader
  (``evaluationMetricLambdaArn`` + ``customEvaluationMetricLabel``). APO downloads
  the Lambda's package and runs a strict allowlist scan on its single ``.py``
  (no ``boto3``, no network, no ``open()``, no multi-file zips), so we cannot have
  the wrapper call the project's registered Lambda -- the scorer code must be
  **embedded** into a fresh single-file wrapper (Decision 5).
* a judge rubric (Evaluator ``type="RewardPrompt"``) -> ``customLLMJConfig``
  (``customLLMJPrompt`` + ``customLLMJModelId``), no deploy needed.

``boto3`` is imported lazily in the real Lambda deployer so the module stays
import-light / offline.
"""

from __future__ import absolute_import

import abc

import logging
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .tags import GRADER_HASH_TAG as _GRADER_HASH_TAG
from .tags import MANAGED_TAG, RUN_ID_TAG

_logger = logging.getLogger(__name__)

# Default LLM-as-judge model (one of APO's supported judge models).
_DEFAULT_JUDGE_MODEL = "us.anthropic.claude-sonnet-4-6"
# Judge models APO accepts in customLLMJConfig (APO docs, 2026-10-29). Each is also valid
# with a cross-region inference-profile prefix; application inference profile ARNs are
# accepted as-is (cannot be checked offline).
APO_JUDGE_MODELS = (
    "anthropic.claude-opus-4-6-v1",
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-sonnet-4-6",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-sonnet-5-5",
)
_CRIS_PREFIX = re.compile(r"^(?!anthropic\.)[a-z]{2,6}(?:-[a-z]+)?\.")
_MODEL_ARN = re.compile(
    r"^arn:aws[a-z-]*:bedrock:[^:]*:\d*:(foundation-model|inference-profile|"
    r"application-inference-profile)/(.+)$"
)


def is_apo_judge_model(model_id: Optional[str]) -> bool:
    """True when APO accepts ``model_id`` as its ``customLLMJModelId``.

    A model id on :data:`APO_JUDGE_MODELS`, the same with a cross-region prefix
    (``us.``, ``eu.``, ``apac.``, ``global.``, ...), a foundation-model /
    inference-profile ARN naming one of those, or any application inference
    profile ARN (accepted as-is).
    """
    model_id = str(model_id or "").strip()
    if not model_id:
        return False
    arn = _MODEL_ARN.match(model_id)
    if arn:
        if arn.group(1) == "application-inference-profile":
            return True
        model_id = arn.group(2)
    if model_id in APO_JUDGE_MODELS:
        return True
    return _CRIS_PREFIX.sub("", model_id, count=1) in APO_JUDGE_MODELS


def check_judge_spec(spec: Optional["GraderSpec"]) -> None:
    """Raise a PySDK error for a judge ``GraderSpec`` APO would reject; no-op otherwise.

    ``optimize_prompt`` runs this so a bad judge grader fails before ``start()``,
    not inside the pipeline's setup step after the run is billed. A missing
    ``judge_model`` means :data:`_DEFAULT_JUDGE_MODEL`, which APO accepts.
    """
    if spec is None or getattr(spec, "kind", None) != "judge":
        return
    if not str(spec.rubric or "").strip():
        raise ValueError(
            "[PySDK Error] a judge grader needs a rubric (APO's customLLMJPrompt); got none"
        )
    model_id = spec.judge_model or _DEFAULT_JUDGE_MODEL
    if not is_apo_judge_model(model_id):
        raise ValueError(
            "[PySDK Error] judge_model %r is not a judge model APO accepts. Use one of %s "
            "(optionally with a cross-region prefix such as 'us.'), or an application "
            "inference profile ARN." % (model_id, ", ".join(APO_JUDGE_MODELS))
        )


def scan_scorer_source(scorer_source: str):
    """Scan scorer source with APO's strict rules; return its top-level function names.

    Delegates to :mod:`.grading.apo_scan` (an exact copy of the service's strict
    ``scan_metric_source``) so there is one rule set. ``compute_score`` is not
    required here (a per-item ``score`` is accepted and wrapped later). Raises
    ValueError on a violation or a syntax error, without executing the code.
    """
    import ast

    from .grading.apo_scan import scan_errors

    errors = [
        e for e in scan_errors(scorer_source) if e != "Missing required 'compute_score' function"
    ]
    if errors:
        raise ValueError("[PySDK Error] scorer fails APO's scan: " + "; ".join(errors))
    tree = ast.parse(scorer_source)
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


@dataclass
class GraderSpec:
    """A grader described independently of the heavy ai_registry Evaluator.

    It can be built and tested offline. Derive one from an Evaluator with
    ``grader_spec_from_evaluator`` or pass one directly.
    """

    kind: str = "default"  # "code" | "lambda" | "judge" | "steering" | "default"
    name: str = "Quality Score"
    source: Optional[str] = None  # code: the scorer .py source to embed
    lambda_arn: Optional[str] = None  # lambda: an already-deployed APO-shaped scorer
    rubric: Optional[str] = None  # judge: the rubric prompt
    judge_model: Optional[str] = None  # judge: Bedrock judge model id
    steering: Optional[List[str]] = None  # steering: criteria strings
    # code: the contract Grader's reused, per-hash scorer Lambda (D2/D3). A set
    # function_name is never deleted by the run (lambda_owned=False).
    function_name: Optional[str] = None
    lambda_role: Optional[str] = None  # code: the Lambda's execution role (None => role)
    lambda_tags: Optional[Dict[str, str]] = None  # code: extra tags on the Lambda
    prebuilt: bool = False  # code: ``source`` is already the finished scorer file


@dataclass
class GraderConfig:
    """The result of bridging: APO fields to merge into the input doc.

    Also holds any wrapper Lambda ARN that was deployed.
    """

    fields: Dict[str, Any] = field(default_factory=dict)
    lambda_arn: Optional[str] = None
    lambda_owned: bool = False  # True only when a REAL deployer created the Lambda
    kind: str = "default"


def build_wrapper_source(scorer_source: str) -> str:
    """Embed a project scorer into a single-file APO Custom-Lambda wrapper.

    APO's allowlist scan requires a top-level ``compute_score(preds, golds)`` and
    forbids ``globals()``. We detect the scorer's shape at BUILD time (never in the
    deployed code): if it already defines ``compute_score`` we keep it; if it
    defines a per-item ``score(pred, gold)`` we generate a ``compute_score`` that
    maps it. The deployed file ends up with a concrete ``compute_score`` +
    ``lambda_handler`` and no dynamic introspection. The embedded source must be
    allowlist-clean (no boto3/network/open/multi-file); the finished file is run
    through APO's strict scan before it is returned.
    """
    funcs = scan_scorer_source(scorer_source)  # ast parse + allowlist scan (no exec)
    body = scorer_source.rstrip() + "\n\n\n"
    if "compute_score" in funcs:
        pass
    elif "score" in funcs:
        body += (
            "def compute_score(preds, golds):\n"
            "    scores = [float(score(p, g)) for p, g in zip(preds, golds)]\n"
            "    avg = sum(scores) / len(scores) if scores else 0.0\n"
            '    return {"score": avg, "scores": scores}\n\n\n'
        )
    else:
        raise ValueError(
            "[PySDK Error] scorer must define compute_score(preds, golds) or score(pred, gold)"
        )
    body += (
        "def lambda_handler(event, context):\n"
        '    return compute_score(event.get("preds", []), event.get("golds", []))\n'
    )
    from .grading.apo_scan import ScanError, scan_source

    try:
        scan_source(body)
    except ScanError as exc:
        raise ValueError("[PySDK Error] wrapper would be rejected by APO: %s" % exc) from exc
    return body


class LambdaDeployer(abc.ABC):
    """Deploys the single-file wrapper Lambda and returns its ARN."""

    owned = False  # whether a deploy produces a real, run-owned function

    @abc.abstractmethod
    def deploy_wrapper(self, function_name: str, source: str, region: Optional[str]) -> str:
        """Create/update the wrapper Lambda and return its ARN.

        Deployers that support it also take ``tags=`` (extra Lambda tags).
        """


class StubLambdaDeployer(LambdaDeployer):
    """Offline default: returns a deterministic fake ARN, no AWS."""

    owned = False

    def deploy_wrapper(self, function_name, source, region=None, tags=None):
        """Log the deploy and return a stub Lambda ARN."""
        region = region or "us-west-2"
        _logger.info(
            "grader(stub): would deploy wrapper Lambda %s (%d chars)", function_name, len(source)
        )
        return "arn:aws:lambda:%s:000000000000:function:%s" % (region, function_name)


class BedrockLambdaDeployer(LambdaDeployer):
    """Real deployer: zip the single-file source and create or update the Lambda function.

    It creates the function (or updates an owned one) and waits for readiness. It sets no resource
    policy on the function: APO invokes the grader with the caller's own permissions.
    """

    owned = True

    def __init__(self, role_arn: str, region: Optional[str] = None):
        self.role_arn = role_arn
        self.region = region
        if role_arn and not lambda_role_matches_policy(role_arn):
            # Not an error: a role with its own IAM may pass any role. Under the
            # SageMaker AI managed policies, MCCA passes only SageMakerForLambda* roles
            # to Lambda, so CreateFunction will be denied at deploy time.
            message = (
                "grader Lambda execution role %s is not named SageMakerForLambda*; under "
                "the SageMaker AI managed policies iam:PassRole to Lambda is limited to "
                "role/SageMakerForLambda* and service-role/SageMakerForLambda*, so "
                "CreateFunction will be denied. Pass Grader(lambda_role=...) with such a "
                "role." % role_arn
            )
            _logger.warning(message)
            warnings.warn(message, UserWarning, stacklevel=2)

    @staticmethod
    def _shared(tags) -> bool:
        """A per-hash grader Lambda (tagged with the grader hash), reused across runs."""
        return GRADER_HASH_TAG in (tags or {})

    def _warn_on_role(self, function_name, role) -> None:
        if self.role_arn and role and role != self.role_arn:
            message = (
                "grader Lambda %s already exists and runs as %s, not the requested "
                "lambda_role %s; it is reused as is (its role is not changed). Delete "
                "the function to recreate it with the new role."
                % (function_name, role, self.role_arn)
            )
            _logger.warning(message)
            warnings.warn(message, UserWarning, stacklevel=3)

    def deploy_wrapper(self, function_name, source, region=None, tags=None):
        """Zip ``source``, create or update the Lambda function, wait for it to be ready and return its ARN."""
        import io
        import time
        import zipfile

        import boto3

        region = region or self.region or "us-west-2"
        lam = boto3.client("lambda", region_name=region)
        account = boto3.client("sts", region_name=region).get_caller_identity()["Account"]
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("lambda_function.py", source)
        zip_bytes = buf.getvalue()
        created = False
        try:
            resp = lam.create_function(
                FunctionName=function_name,
                Runtime="python3.12",
                Role=self.role_arn,
                Handler="lambda_function.lambda_handler",
                Code={"ZipFile": zip_bytes},
                Timeout=300,
                MemorySize=512,
                Publish=True,
                Tags=dict(tags or {}, **{GRADER_OWNED_TAG: "true"}),
            )
            arn = resp["FunctionArn"]
            created = True
        except lam.exceptions.ResourceConflictException:
            # It exists (or another run is creating it right now).
            fn_arn = "arn:aws:lambda:%s:%s:function:%s" % (region, account, function_name)
            existing = lam.list_tags(Resource=fn_arn).get("Tags", {})
            if existing.get(GRADER_OWNED_TAG) != "true":
                # Not created by this module (no marker): the managed policy would deny
                # the update anyway, and we never touch a customer's own function.
                raise RuntimeError(
                    "[PySDK Error] refusing to update un-owned Lambda %s" % function_name
                )
            config = lam.get_function(FunctionName=function_name)["Configuration"]
            arn = config["FunctionArn"]
            if self._shared(tags):
                # S5: the name is the hash of this exact code, so the function already
                # runs it: no code upload (two runs would race on the update).
                self._warn_on_role(function_name, config.get("Role"))
            else:
                lam.update_function_code(
                    FunctionName=function_name, ZipFile=zip_bytes, Publish=True
                )
        # Wait for State Active (a create, ours or a concurrent run's) and, after an
        # update, LastUpdateStatus Successful.
        checks = [("State", "Active")]
        if not created and not self._shared(tags):
            checks.append(("LastUpdateStatus", "Successful"))
        for _ in range(30):
            cfg = lam.get_function(FunctionName=function_name)["Configuration"]
            if any(cfg.get(f) == "Failed" for f, _ready in checks):
                raise RuntimeError("[PySDK Error] Lambda %s is Failed" % function_name)
            if all(cfg.get(f, r if f == "State" else None) == r for f, r in checks):
                break
            time.sleep(2)
        else:
            raise TimeoutError("[PySDK Error] Lambda %s not ready in time" % function_name)
        # No resource policy is set on the grader. APO invokes it with the CALLER's
        # permissions (a forwarded access session: lambda:InvokeFunction and
        # lambda:GetFunction on the function, which MCCA grants on *SageMaker* names),
        # not as the bedrock.amazonaws.com service principal; verified live against a
        # grader with no resource policy. The managed policy therefore grants no
        # lambda:AddPermission, and a caller in another account cannot reach the grader
        # through Bedrock because Bedrock only ever carries that caller's own identity.
        _logger.info("grader: deployed wrapper Lambda %s", arn)
        return arn


# The managed policy (AmazonSageMakerAIPromptOptimizationAccess) and MCCA fix the grader
# Lambda's shape: its name starts with ``SageMakerPromptOptimization`` (the policy's
# Lambda statements and MCCA's CreateFunction/DeleteFunction/InvokeFunction grants are
# scoped to it), it carries the pinned marker tag from creation (every later write
# requires it on the resource), its other tags come from the policy's allowlist only,
# and its execution role is named ``SageMakerForLambda*`` (MCCA's PassRole to Lambda).
GRADER_FUNCTION_PREFIX = "SageMakerPromptOptimization-"
GRADER_OWNED_TAG = MANAGED_TAG  # sagemaker:prompt-optimization-managed = true
GRADER_HASH_TAG = _GRADER_HASH_TAG  # on a per-hash Lambda (grader._HASH_TAG)
LAMBDA_ROLE_PREFIX = "SageMakerForLambda"


def lambda_role_matches_policy(role_arn: Optional[str]) -> bool:
    """True when ``role_arn`` names a role MCCA can pass to Lambda.

    That is ``role/SageMakerForLambda*`` or ``role/service-role/SageMakerForLambda*``.
    """
    name = str(role_arn or "").rsplit(":role/", 1)[-1]
    if name.startswith("service-role/"):
        name = name[len("service-role/") :]
    return name.startswith(LAMBDA_ROLE_PREFIX)


def delete_owned_grader(arn, region=None, lambda_client=None) -> bool:
    """Delete a grader Lambda this module made; leave anything else alone.

    The function name must start with ``SageMakerPromptOptimization-`` AND the function
    must carry the ``sagemaker:prompt-optimization-managed=true`` tag (set by
    ``deploy_wrapper``). Returns True when it was deleted; False when it was not ours,
    already gone, or the delete failed (best-effort: it costs nothing idle, so errors
    are logged, never raised).
    """
    if not arn or ":function:" not in str(arn):
        return False
    name = str(arn).split(":function:", 1)[1].split(":")[0]
    if not name.startswith(GRADER_FUNCTION_PREFIX):
        _logger.warning("grader: not deleting %s: name lacks %s", arn, GRADER_FUNCTION_PREFIX)
        return False
    try:
        if lambda_client is None:
            import boto3

            lambda_client = boto3.client("lambda", region_name=region or "us-west-2")
        tags = lambda_client.list_tags(Resource=arn).get("Tags", {}) or {}
        if tags.get(GRADER_OWNED_TAG) != "true":
            _logger.warning("grader: not deleting %s: it is not tagged as ours", arn)
            return False
        lambda_client.delete_function(FunctionName=arn)
        _logger.info("grader: deleted Lambda %s", arn)
        return True
    except Exception as exc:  # noqa: BLE001 -- best-effort
        _logger.warning("grader: could not delete Lambda %s: %r", arn, exc)
        return False


class GraderBridge:
    """Builds APO grader fields from a GraderSpec."""

    def __init__(self, lambda_deployer: Optional[LambdaDeployer] = None):
        self.lambda_deployer = lambda_deployer or StubLambdaDeployer()

    def build(
        self, spec: Optional[GraderSpec], region: Optional[str] = None, run_id: Optional[str] = None
    ) -> GraderConfig:
        """Bridge a ``GraderSpec`` to a ``GraderConfig``: the APO grader fields and any wrapper Lambda ARN."""
        if spec is None or spec.kind == "default":
            # APO uses its built-in default judge.
            return GraderConfig(fields={}, kind="default")

        if spec.kind == "steering":
            return GraderConfig(
                fields={"steeringCriteria": list(spec.steering or [])},
                kind="steering",
            )

        if spec.kind == "judge":
            return GraderConfig(
                fields={
                    "customLLMJConfig": {
                        "customLLMJPrompt": spec.rubric or "",
                        "customLLMJModelId": spec.judge_model or _DEFAULT_JUDGE_MODEL,
                    },
                    "customEvaluationMetricLabel": spec.name,
                },
                kind="judge",
            )

        if spec.kind == "lambda":
            # An APO-shaped scorer the caller already deployed (the prompt-optimization
            # skill wraps the project scorer's logic into one). Nothing is deployed
            # here, and the run does not own it, so cleanup never deletes it.
            if not spec.lambda_arn or ":function:" not in spec.lambda_arn:
                raise ValueError(
                    "[PySDK Error] a lambda grader needs lambda_arn, a Lambda function ARN; "
                    "got %r" % spec.lambda_arn
                )
            return GraderConfig(
                fields={
                    "evaluationMetricLambdaArn": spec.lambda_arn,
                    "customEvaluationMetricLabel": spec.name,
                },
                lambda_arn=spec.lambda_arn,
                lambda_owned=False,
                kind="lambda",
            )

        if spec.kind == "code":
            if not spec.source:
                raise ValueError("[PySDK Error] code grader requires scorer source to embed")
            if spec.prebuilt:
                from .grading.apo_scan import ScanError, scan_source

                try:
                    scan_source(spec.source)
                except ScanError as exc:
                    raise ValueError(
                        "[PySDK Error] scorer would be rejected by APO: %s" % exc
                    ) from exc
                wrapper = spec.source
            else:
                wrapper = build_wrapper_source(spec.source)
            if spec.function_name and spec.lambda_arn:
                # Deployed at submit by the caller (PromptOptimizer.optimize()): the
                # pipeline role only passes the ARN to APO, no Lambda writes.
                return GraderConfig(
                    fields={
                        "evaluationMetricLambdaArn": spec.lambda_arn,
                        "customEvaluationMetricLabel": spec.name,
                    },
                    lambda_arn=spec.lambda_arn,
                    lambda_owned=False,
                    kind="code",
                )
            if spec.function_name:
                # One Lambda per scorer hash, reused across runs and never deleted.
                fn_name = spec.function_name
                owned = False
                tags = dict(spec.lambda_tags or {})
            else:
                # Per-run function name so concurrent runs never overwrite each other.
                raw = run_id or spec.name
                fn_name = (GRADER_FUNCTION_PREFIX + re.sub(r"[^A-Za-z0-9_-]", "-", raw))[:64]
                owned = getattr(self.lambda_deployer, "owned", False)
                tags = dict(spec.lambda_tags or {})
                if run_id:
                    tags.setdefault(RUN_ID_TAG, str(run_id))
            if tags:
                arn = self.lambda_deployer.deploy_wrapper(fn_name, wrapper, region, tags=tags)
            else:
                arn = self.lambda_deployer.deploy_wrapper(fn_name, wrapper, region)
            return GraderConfig(
                fields={"evaluationMetricLambdaArn": arn, "customEvaluationMetricLabel": spec.name},
                lambda_arn=arn,
                lambda_owned=owned,
                kind="code",
            )

        raise ValueError("[PySDK Error] unknown grader kind: %r" % spec.kind)


def grader_spec_from_evaluator(evaluator: Any) -> GraderSpec:
    """Derive a GraderSpec from a project ai_registry Evaluator.

    Maps ``type`` -> kind: ``RewardFunction`` -> code, ``RewardPrompt`` -> judge,
    from inline attributes only.
    """
    etype = (getattr(evaluator, "type", "") or "").lower()
    name = getattr(evaluator, "name", None) or "Quality Score"
    if "prompt" in etype:  # RewardPrompt -> judge
        return GraderSpec(
            kind="judge",
            name=name,
            rubric=getattr(evaluator, "rubric", None) or getattr(evaluator, "reference", None),
            judge_model=getattr(evaluator, "judge_model", None),
        )
    if "function" in etype:  # RewardFunction -> code scorer (inline source only)
        return GraderSpec(kind="code", name=name, source=getattr(evaluator, "source", None))
    return GraderSpec(kind="default", name=name)
