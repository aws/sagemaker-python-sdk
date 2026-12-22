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
"""Prompt-optimization telemetry: config dimensions and failure rule ids.

Two kinds of event, both under ``Feature.PROMPT_OPTIMIZATION``:

* ``PromptOptimizer.optimize`` -- one event per call (success or failure) from the
  core ``@_telemetry_emitter``, carrying :data:`APO_TELEMETRY_PARAMS`.
* ``optimize_prompt`` -- one event per direct call (:func:`call_emitter`),
  carrying :data:`OPTIMIZE_PROMPT_TELEMETRY_PARAMS`. Called from ``build_run`` it
  sends nothing; ``optimize()`` reports that run.
* A failure-only event when a request object's constructor refuses its input
  (:func:`emit_on_failure`). A constructor runs outside ``optimize()``, so the
  decorator alone would never see these errors.

Nothing here sends free text. Every value is an enum, a bool, a count bucket or a
public model id; a failure sends its rule id (:func:`fail` / :func:`tag_rule`),
never the exception message, which can hold dataset rows or prompt text.
"""

from __future__ import absolute_import

import contextlib
import contextvars
import functools
from typing import Any, Callable, Optional

try:
    from sagemaker.core.telemetry.constants import Feature
    from sagemaker.core.telemetry.telemetry_logging import TelemetryParamType as T

    FEATURE = Feature.PROMPT_OPTIMIZATION
    _HAVE_CORE = True
except ImportError:  # a pipeline step container ships only prompt_optimization
    import enum

    class T(enum.Enum):  # type: ignore[no-redef]
        """Stand-in with the members this package reads at import time."""

        ATTR_CALL = "ATTR_CALL"
        ATTR_EXISTS = "ATTR_EXISTS"
        ATTR_VALUE = "ATTR_VALUE"
        KWARG_EXISTS = "KWARG_EXISTS"

    FEATURE = None
    _HAVE_CORE = False

# True while an APO call that emits its own event is on the stack, so a nested
# constructor failure (``optimize()`` building a Grader, ``from_hub_model`` calling
# ``__init__``) is counted once, by the outermost call.
_EMITTING = contextvars.ContextVar("sagemaker_apo_telemetry_emitting", default=False)

# Set by the step-container entry point (``job_runner``): the caller's opt-out
# config does not reach a job container, so no event is sent from one.
# Without sagemaker.core (a step container) no event is sent and the decorators pass
# calls through unchanged.
_DISABLED = not _HAVE_CORE


def disable() -> None:
    """Send no prompt-optimization events from this process (step containers)."""
    global _DISABLED  # pylint: disable=W0603
    _DISABLED = True


@contextlib.contextmanager
def emitting():
    """Mark the current call as the one that reports any failure inside it."""
    token = _EMITTING.set(True)
    try:
        yield
    finally:
        _EMITTING.reset(token)


def fail(rule: str, message: str, exc_type: type = ValueError) -> Exception:
    """The exception to raise for a refused input, tagged with its ``rule`` id.

    Usage: ``raise fail("rows.overlap", "[PySDK Error] ...")``. The message is
    unchanged for the caller; telemetry sends only ``rule``.
    """
    exc = exc_type(message)
    exc.telemetry_rule = rule
    return exc


def tag_rule(rule: str) -> Callable:
    """Tag any exception leaving the wrapped function with ``rule``.

    Unless a more specific rule (from :func:`fail` deeper down) is already set.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                if not getattr(exc, "telemetry_rule", None):
                    try:
                        exc.telemetry_rule = rule
                    except Exception:  # pylint: disable=W0703 -- immutable exception
                        pass
                raise

        return wrapper

    return decorator


def emit_on_failure(func_name: str, rule: Optional[str] = None) -> Callable:
    """Send one failure event when the wrapped constructor raises, then re-raise.

    ``rule`` tags an exception that carries none. A ``sagemaker_session`` keyword
    is used for the event's account and region; ``_offline=True`` (tests only)
    sends nothing.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if _DISABLED or kwargs.get("_offline"):
                return func(*args, **kwargs)
            outermost = not _EMITTING.get()
            with emitting():
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if rule and not getattr(exc, "telemetry_rule", None):
                        try:
                            exc.telemetry_rule = rule
                        except Exception:  # pylint: disable=W0703
                            pass
                    if outermost:
                        send_failure(func_name, exc, kwargs.get("sagemaker_session"))
                    raise

        return wrapper

    return decorator


def send_failure(func_name: str, exc: Exception, sagemaker_session: Any = None) -> None:
    """Best-effort failure event; never raises (a seam for tests)."""
    if not _HAVE_CORE:
        return
    from sagemaker.core.telemetry.telemetry_logging import _emit_failure_telemetry

    _emit_failure_telemetry(FEATURE, func_name, exc, sagemaker_session=sagemaker_session)


def _is_offline(owner: Any) -> bool:
    """A ``PromptOptimizer(_offline=True)`` or a run built from one (tests only)."""
    if getattr(owner, "_offline", False) is True:
        return True
    return getattr(getattr(owner, "_ctx", None), "offline", False) is True


def emitter(func_name: str, telemetry_params=None) -> Callable:
    """The core ``@_telemetry_emitter`` for this feature, counted once per user call.

    A call made inside another emitting APO call (``wait()`` starting the run,
    ``stop()`` releasing it, ``from_arn`` attaching, ``resume`` calling ``retry``,
    ``optimize()`` starting the run) runs without its own event, so the outer
    event is the only one. Offline objects send nothing. Without sagemaker.core the
    function is returned unchanged.
    """
    if not _HAVE_CORE:
        return lambda func: func
    from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter

    def decorator(func):
        tracked = _telemetry_emitter(FEATURE, func_name, telemetry_params)(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if _DISABLED or _EMITTING.get() or (args and _is_offline(args[0])):
                return func(*args, **kwargs)
            with emitting():
                return tracked(*args, **kwargs)

        return wrapper

    return decorator


# --- PromptOptimizer.optimize dimensions ------------------------------------- #
# Each name is a ``PromptOptimizer`` method (ATTR_CALL) or attribute; the event key
# is its camelCase form without the leading underscore (``_candidate_kind`` ->
# ``x-candidateKind``; ATTR_EXISTS adds ``has``: ``max_tokens`` -> ``x-hasMaxTokens``).
APO_TELEMETRY_PARAMS = [
    # target
    ("_candidate_kind", T.ATTR_CALL),
    ("_candidate_model_id", T.ATTR_CALL),
    ("_candidate_has_ic", T.ATTR_CALL),
    ("_candidate_cleanup", T.ATTR_CALL),
    # task
    ("_task_type", T.ATTR_CALL),
    ("_dataset_source", T.ATTR_CALL),
    ("_row_bucket", T.ATTR_CALL),
    ("_placeholder_count", T.ATTR_CALL),
    # grader
    ("_grader_form", T.ATTR_CALL),
    ("_grader_count", T.ATTR_CALL),
    ("_grader_has_judge", T.ATTR_CALL),
    # evaluation
    ("_eval_mode", T.ATTR_CALL),
    ("_eval_has_judge", T.ATTR_CALL),
    ("_eval_has_mlflow", T.ATTR_CALL),
    # run-wide
    ("max_tokens", T.ATTR_EXISTS),
    ("temperature", T.ATTR_EXISTS),
    ("project_id", T.ATTR_EXISTS),
    ("role", T.ATTR_EXISTS),
]


def dataset_source(dataset: Any) -> str:
    """``inline`` (rows in memory), ``dataset_arn``, ``s3``, ``local`` or ``other``."""
    if isinstance(dataset, (list, tuple)):
        return "inline"
    if isinstance(dataset, str):
        if dataset.startswith("arn:"):
            return "dataset_arn"
        if dataset.startswith("s3://"):
            return "s3"
        return "local"
    if getattr(dataset, "arn", None):  # a DataSet resource
        return "dataset_arn"
    return "other"


def row_bucket(count: Optional[int]) -> str:
    """A coarse row count: ``le10`` / ``le50`` / ``le100`` / ``gt100`` / ``unknown``."""
    if count is None:
        return "unknown"
    for limit in (10, 50, 100):
        if count <= limit:
            return "le%d" % limit
    return "gt100"


def public_model_id(kind: str, identifier: Any) -> Optional[str]:
    """Public model names only: a SageMakerPublicHub model id, or a Bedrock model / system inference-profile id.

    A private hub, an account-scoped Bedrock ARN, an endpoint or a model package is the customer's
    own, so None is returned.
    """
    from urllib.parse import quote

    from .target_deploy import parse_hub_model_arn

    identifier = str(identifier or "")
    model_id = None
    if kind == "hub":
        parts = parse_hub_model_arn(identifier)
        if parts and parts[0] == "SageMakerPublicHub":
            model_id = parts[1]
    elif kind == "bedrock" and identifier:
        if not identifier.startswith("arn:"):
            model_id = identifier
        elif ":foundation-model/" in identifier:
            model_id = identifier.rsplit("/", 1)[-1]
    return quote(model_id, safe="") if model_id else None


def call_emitter(func_name: str, describe: Callable, telemetry_params=None) -> Callable:
    """:func:`emitter` for a module-level function, which has no ``self`` to read.

    ``describe(arguments)`` gets the call's bound arguments (defaults applied) and
    returns an object whose attributes ``telemetry_params`` read (ATTR_VALUE /
    ATTR_EXISTS) plus its ``sagemaker_session``; None sends nothing (offline).
    Called inside another emitting APO call, the function runs with no event.
    """
    if not _HAVE_CORE:
        return lambda func: func
    import inspect

    from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter

    def decorator(func):
        signature = inspect.signature(func)

        def call(_info, *args, **kwargs):
            return func(*args, **kwargs)

        tracked = _telemetry_emitter(FEATURE, func_name, telemetry_params)(call)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if _DISABLED or _EMITTING.get():
                return func(*args, **kwargs)
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                info = describe(bound.arguments)
            except Exception:  # pylint: disable=W0703 -- a bad call raises its own error
                info = None
            if info is None:
                return func(*args, **kwargs)
            with emitting():
                return tracked(info, *args, **kwargs)

        return wrapper

    return decorator


# --- optimize_prompt dimensions ---------------------------------------------- #
# Attributes of :class:`OptimizePromptCall`; the event key is the camelCase name
# (``target_kind`` -> ``x-targetKind``; ATTR_EXISTS: ``max_tokens`` -> ``x-hasMaxTokens``).
OPTIMIZE_PROMPT_TELEMETRY_PARAMS = [
    # target
    ("target_kind", T.ATTR_VALUE),
    ("model_id", T.ATTR_VALUE),
    ("inference_component", T.ATTR_EXISTS),
    ("cleanup_after_run", T.ATTR_VALUE),
    ("deploy_instance_type", T.ATTR_EXISTS),
    ("deploy_fallback_count", T.ATTR_VALUE),
    # grader
    ("grader_kind", T.ATTR_VALUE),
    ("evaluation_criteria", T.ATTR_EXISTS),
    ("eval_judge_model", T.ATTR_EXISTS),
    # how it runs
    ("orchestrator_mode", T.ATTR_VALUE),
    ("optimize_step", T.ATTR_VALUE),
    ("apo_mock", T.ATTR_VALUE),
    ("apo_input_file", T.ATTR_EXISTS),
    ("custom_prompt_variable", T.ATTR_VALUE),
    # run-wide
    ("max_tokens", T.ATTR_EXISTS),
    ("temperature", T.ATTR_EXISTS),
    ("project_id", T.ATTR_EXISTS),
    ("leaderboard_arn", T.ATTR_EXISTS),
    ("mlflow_resource_arn", T.ATTR_EXISTS),
    ("tags", T.ATTR_EXISTS),
]


class OptimizePromptCall:  # pylint: disable=R0902,R0903 -- a bag of event fields
    """The event fields of one ``optimize_prompt`` call: enums, bools and counts.

    Free-text arguments (names, ARNs, prompts, rubrics) only become ``has*`` flags.
    """

    def __init__(self, arguments: dict):
        from .target_deploy import is_model_package_arn, parse_hub_model_arn

        a = arguments
        model = a.get("model")
        if a.get("endpoint"):
            kind = "endpoint"
        elif parse_hub_model_arn(model):
            kind = "hub"
        elif is_model_package_arn(model):
            kind = "package"
        else:
            kind = "bedrock"
        self.target_kind = kind
        self.model_id = public_model_id(kind, model)
        self.inference_component = bool(a.get("inference_component"))
        self.cleanup_after_run = bool(a.get("cleanup_after_run"))
        self.deploy_instance_type = bool(a.get("deploy_instance_type"))
        self.deploy_fallback_count = len(a.get("deploy_fallback_instance_types") or [])
        self.grader_kind = _grader_kind(a)
        self.evaluation_criteria = bool(a.get("evaluation_criteria"))
        self.eval_judge_model = bool(a.get("eval_judge_model"))
        mode = getattr(a.get("orchestrator"), "mode", None)
        self.orchestrator_mode = mode if mode == "pipeline" else "default"
        step = a.get("optimize_step")
        self.optimize_step = step if step in ("container", "mock") else None
        self.apo_mock = bool(a.get("apo_mock"))
        self.apo_input_file = bool(a.get("apo_input_file"))
        self.custom_prompt_variable = a.get("prompt_variable") != "query"
        self.max_tokens = a.get("max_tokens") is not None
        self.temperature = a.get("temperature") is not None
        self.project_id = bool(a.get("project_id"))
        self.leaderboard_arn = bool(a.get("leaderboard_arn"))
        self.mlflow_resource_arn = bool(a.get("mlflow_resource_arn"))
        self.tags = bool(a.get("tags"))
        self.sagemaker_session = a.get("sagemaker_session")


def _grader_kind(a: dict) -> str:
    """``lambda`` / ``judge`` / ... from ``grader_spec``.

    Else ``apo_file`` or ``default`` (APO's own judge).
    """
    spec_kind = getattr(a.get("grader_spec"), "kind", None)
    if spec_kind in ("code", "lambda", "judge", "steering", "default"):
        return spec_kind
    if a.get("apo_input_file"):
        return "apo_file"
    return "default"


def describe_optimize_prompt(arguments: dict) -> Optional[OptimizePromptCall]:
    """The event fields, or None for an ``offline=True`` call (sends nothing)."""
    if arguments.get("offline"):
        return None
    return OptimizePromptCall(arguments)
