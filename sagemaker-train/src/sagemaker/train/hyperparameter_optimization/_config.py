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
# Sweep Config

"""Load and validate a sweep's ``sweep_config.json``.

The sweep's one config file. Every caller (``HyperparameterOptimizer``, the job's
bootstrap and entrypoint, the sweep and ``HyperparameterOptimizationRun``) goes
through this module, so they cannot disagree about what a valid config is.

Stdlib only: the job bootstrap imports this before the SDK is installed, so a bad
config fails before the install bills minutes. The check is structural: one schema
table, walked once, every problem reported. Whether a model, criteria or bucket
really exists is left to the SDK and the service.

Nothing here writes a file or changes its input. Defaults and derived values are
computed in memory by :func:`resolved`; the file on disk stays exactly the bytes the
user approved, which is what the launch approval is bound to.
"""

# Imports

import copy
import hashlib
import json
import os
import re
from typing import Any, Dict, NamedTuple

# Constants

#: Four techniques as five values; RLAIF is split by how its judge prompt is supplied.
TECHNIQUES = ("sft", "dpo", "rlvr", "rlaif_builtin", "rlaif_custom_prompt")

#: The only two objective sources.
OBJECTIVE_SOURCES = ("eval_score", "ft_loss")

#: Optional GenAIEvaluator fields an evaluation may set, passed on under these same
#: names. The sweep sets the candidate, job name, tags, region, endpoint and session
#: itself; each evaluation job gets the config's top-level tags.
EVAL_OPTION_KEYS = (
    "inference_params",
    "rag_configuration",
    "kms_key_arn",
    "mlflow_resource_arn",
    "mlflow_experiment_name",
    "mlflow_run_name_prefix",
)

#: GenAIEvaluator's own cap on sample_record_count; null scores the whole dataset.
MAX_EVAL_SAMPLE_RECORDS = 50

#: Builtin judge prompts for rlaif_builtin, as canonical names. An offline copy of
#: the recipe's judge_prompt_template enum.
RLAIF_PRESETS = ("summarize", "faithfulness", "cot", "evaluate")

#: Optional values used when a field is absent or null.
DEFAULT_N_TRIALS = 15
DEFAULT_MAX_CONCURRENT_TRIALS = 3
DEFAULT_MAX_RETRIES_PER_TRIAL = 2
DEFAULT_INSTANCE_TYPE = "ml.m5.large"
DEFAULT_MAX_RUNTIME_IN_SECONDS = 432_000
#: CreateProcessingJob's own maximum (9 days).
MAX_RUNTIME_API_LIMIT = 777_600
MAX_CONCURRENT_TRIALS_LIMIT = 8

#: Appended to every rendered problem so a refusal never reads as a partial launch.
NOTHING_SUBMITTED = "Nothing has been submitted."

# Errors and Result Types


class ConfigError(RuntimeError):
    """sweep_config.json could not be read as JSON."""


class ConfigInvalid(ValueError, RuntimeError):
    """The config has one or more problems; the message lists all of them.

    A ``ValueError``, like other bad input in the SDK, and also a ``RuntimeError``
    for code that catches that.
    """

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n".join(format_problem(p) for p in self.problems))


class Loaded(NamedTuple):
    """The exact bytes read, their parsed form, their SHA-256 (hex) and the path."""

    raw: bytes
    data: object
    sha256: str
    path: str


class Problem(NamedTuple):
    """One finding. ``path`` is dotted; ``rule`` is "schema" or a cross-field id."""

    path: str
    rule: str
    message: str


def format_problem(problem):
    """One line: ``ERROR [rule] message Nothing has been submitted.``"""
    return f"ERROR [{problem.rule}] {problem.message} {NOTHING_SUBMITTED}"


def raise_for_errors(problems):
    """Raise :class:`ConfigInvalid` listing every problem."""
    if problems:
        raise ConfigInvalid(problems)


# Loading


def _refuse_duplicate_keys(pairs):
    # json keeps the last of two equal keys silently, so the approved bytes could
    # show a value the sweep never reads.
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _refuse_constant(name):
    raise ValueError(f"{name} is not valid JSON")


def parse_bytes(raw, source="sweep_config.json"):
    """Parse config bytes exactly as :func:`load` does; ``source`` names them in errors.

    Raises :class:`ConfigError` on bytes that are not UTF-8 JSON, or that hold a
    duplicate key or NaN/Infinity.
    """
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_refuse_duplicate_keys,
            parse_constant=_refuse_constant,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise ConfigError(f"{source} is not valid JSON: {exc}") from exc


def load(path):
    """Read ``path`` once; return its bytes, parsed data, SHA-256 and path.

    Raises :class:`ConfigError` only when the file is unreadable or is not JSON.
    Never writes: the bytes read are the bytes approved and staged.
    """
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    data = parse_bytes(raw, path)
    return Loaded(raw=raw, data=data, sha256=hashlib.sha256(raw).hexdigest(), path=path)


def canon(value):
    """The canonical builtin preset name: stripped, ``Builtin.`` dropped, lower case.

    The pinned SDK treats a string as a preset only if it starts with "Builtin"
    and matches the rest case-insensitively, so "Builtin." + canon(v) is what the
    trainer receives and canon(v) is what a resume compares.
    """
    text = str(value).strip()
    if text.lower().startswith("builtin."):
        text = text[len("builtin.") :]
    return text.lower()


# Schema

# need: True required (missing or null refused), False optional (absent and null
# mean the default), None forbidden (anything but absent or null refused), or a
# function of the whole config returning one of those.
_STR, _NSTR, _INT, _BOOL, _OBJ, _TAGS = "str", "nstr", "int", "bool", "obj", "tags"
#: A map passed on whole: string to string, or string to anything. Its keys are the
#: receiver's to check, so they are not walked as schema keys.
_SMAP, _MAP = "smap", "map"
#: Tag keys the sweep sets itself; the config's tags may not repeat them.
SWEEP_TAG_KEYS = (
    "hpo:sweep-id",
    "hpo:trial-index",
    "sagemaker:hpo-sweep-label",
    "sagemaker:project-id",
)


def _is_tags(v) -> bool:
    keys = [t.get("Key") for t in v if isinstance(t, dict)] if isinstance(v, list) else None
    return (
        keys is not None
        and len(keys) == len(v)
        and all(set(t) == {"Key", "Value"} and isinstance(t["Value"], str) for t in v)
        and all(isinstance(k, str) and k.strip() and k not in SWEEP_TAG_KEYS for k in keys)
        and len(set(keys)) == len(keys)
    )


_TYPES = {
    _STR: ("a string", lambda v: isinstance(v, str)),
    _NSTR: ("a non-empty string", lambda v: isinstance(v, str) and bool(v.strip())),
    # type(), not isinstance(): a bool is not an integer or count here.
    _INT: ("an integer", lambda v: type(v) is int),  # pylint: disable=unidiomatic-typecheck
    _BOOL: ("a boolean", lambda v: type(v) is bool),  # pylint: disable=unidiomatic-typecheck
    _OBJ: ("an object", lambda v: isinstance(v, dict)),
    _SMAP: (
        "an object of string values",
        lambda v: isinstance(v, dict) and all(isinstance(x, str) for x in v.values()),
    ),
    _MAP: ("an object", lambda v: isinstance(v, dict)),
    _TAGS: (
        'a list of {"Key", "Value"} string objects with unique keys, none of '
        f"{list(SWEEP_TAG_KEYS)}",
        _is_tags,
    ),
}

_S3 = r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9](/.*)?"
_REWARD_ARN = r"arn:aws:sagemaker:[a-z0-9-]+:\d{12}:\S+"
#: A versioned criteria doc in the account's own hub, so a newer import cannot move
#: the bar mid-sweep; group 1 is the account.
_CRITERIA_ARN = r"arn:aws:sagemaker:[a-z0-9-]+:(\d{12}):hub-content/[^/\s]+/JsonDoc/[^/\s]+/[^/\s]+"
_PLACEHOLDER_RE = re.compile(r"\[[A-Z][A-Z0-9_]*\]")


def _f(kind, need: Any = True, **rules) -> Dict[str, Any]:
    return dict(kind=kind, need=need, **rules)


def _at(data, path) -> Any:
    node = data
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _by_technique(**specs):
    """A reward field: required with ``specs[technique]``'s rules, else forbidden."""

    def need(data):
        # An unknown technique is reported once, on finetune.technique; its reward
        # fields are then only type-checked.
        technique = _at(data, "finetune.technique")
        if technique not in TECHNIQUES:
            return False
        return True if technique in specs else None

    return _f(
        _STR, need, by_technique=specs, why=f"unless finetune.technique is one of {sorted(specs)}"
    )


def _eval_need(data):
    source = _at(data, "objective.source")
    # A list or object is unhashable; it is reported once, on objective.source itself.
    if not isinstance(source, str):
        return False
    return {"eval_score": True, "ft_loss": None}.get(source, False)


def _required_for_eval(data):
    # Required on an eval_score sweep. An ft_loss sweep runs no evaluation, so there it
    # stays optional (never forbidden, unlike _eval_need).
    return _at(data, "objective.source") == "eval_score"


_RM_ID = {"pattern": r"\S+"}

#: path -> rules. Every key an object may hold is listed; anything else is refused.
SCHEMA = {
    "": _f(_OBJ),
    # Extra tags for the sweep job, the model package group and every trial's fine-tune
    # and evaluation.
    "tags": _f(_TAGS, False),
    "aws": _f(_OBJ),
    # Any Region: the product is offered only where every service a sweep uses is
    # generally available, so a list here would only go stale.
    "aws.region": _f(_NSTR),
    # Blank clears the service-specific environment URL; other SDK configuration
    # can still affect routing. The key stays required to record that choice.
    "aws.endpoint_url": _f(
        _STR,
        blank_ok=True,
        pattern=(r"https://[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?::\d+)?(?:/\S*[^/\s])?"),
    ),
    "aws.account_id": _f(_STR, pattern=r"\d{12}"),
    "aws.role_arn": _f(_STR, pattern=r"arn:aws:iam::\d{12}:role/.+"),
    "project": _f(_OBJ),
    # One S3 key segment: no "/" and no "..".
    "project.name": _f(_STR, pattern=r"(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._-]*"),
    # The minted sweep id keeps only letters and digits from the label.
    "project.sweep_label": _f(_STR, pattern=r"(?s).*[A-Za-z0-9].*"),
    "project.sagemaker_project_id": _f(_NSTR, False),
    "project.mlflow_experiment_name": _f(_NSTR, False),
    # Every evaluation job must name its MLflow app; the SDK picks none for it.
    "project.mlflow_app_arn": _f(
        _STR,
        _required_for_eval,
        pattern=r"arn:aws[a-z-]*:sagemaker:[a-z0-9-]+:\d{12}:mlflow-app/\S+",
    ),
    "finetune": _f(_OBJ),
    "finetune.technique": _f(_STR, enum=TECHNIQUES),
    "finetune.base_model": _f(_NSTR),
    "finetune.training_dataset": _f(_STR, pattern=rf"{_S3}|arn:aws:sagemaker:[^:]+:\d{{12}}:\S+"),
    "finetune.s3_output_path": _f(_STR, pattern=_S3),
    "finetune.model_package_group_name": _f(_NSTR, False),
    # Only the literal true counts.
    "finetune.accept_eula": _f(_BOOL, False, enum=(True,)),
    "finetune.custom_reward_function": _by_technique(rlvr={"pattern": _REWARD_ARN}),
    "finetune.reward_model_id": _by_technique(rlaif_builtin=_RM_ID, rlaif_custom_prompt=_RM_ID),
    "finetune.reward_prompt": _by_technique(
        rlaif_builtin={"preset": True}, rlaif_custom_prompt={"pattern": _REWARD_ARN}
    ),
    "objective": _f(_OBJ),
    "objective.source": _f(_STR, enum=OBJECTIVE_SOURCES),
    "objective.eval": _f(_OBJ, _eval_need, why="when objective.source is ft_loss"),
    # GenAIEvaluator inputs. The candidate (base model + the trial's model package),
    # role, region, endpoint and tags are set by the sweep, so they have no key here.
    "objective.eval.evaluation_criteria": _f(_STR, pattern=_CRITERIA_ARN),
    "objective.eval.dataset": _f(_STR, pattern=_S3),
    "objective.eval.s3_output_path": _f(_STR, pattern=_S3),
    "objective.eval.sample_record_count": _f(_INT, False, min=1, max=MAX_EVAL_SAMPLE_RECORDS),
    # Only for criteria that use a built-in LLM judge.
    "objective.eval.judge_model": _f(_NSTR, False),
    # The role the evaluation jobs run as; absent means aws.role_arn.
    "objective.eval.role": _f(_STR, False, pattern=r"arn:aws:iam::\d{12}:role/.+"),
    # Passed on to GenAIEvaluator under the same names; it checks their values.
    "objective.eval.inference_params": _f(_SMAP, False),
    "objective.eval.rag_configuration": _f(_MAP, False),
    "objective.eval.kms_key_arn": _f(_NSTR, False),
    # Absent means project.mlflow_app_arn.
    "objective.eval.mlflow_resource_arn": _f(
        _STR, False, pattern=r"arn:aws[a-z-]*:sagemaker:[a-z0-9-]+:\d{12}:mlflow-app/\S+"
    ),
    "objective.eval.mlflow_experiment_name": _f(_NSTR, False),
    "objective.eval.mlflow_run_name_prefix": _f(_NSTR, False),
    # A metric name from the evaluation's _scores.json.
    "objective.eval.objective_metric": _f(_NSTR),
    "objective.eval.maximize": _f(_BOOL),
    "budget": _f(_OBJ),
    "budget.n_trials": _f(_INT, False, min=1, default=DEFAULT_N_TRIALS),
    "budget.max_concurrent_trials": _f(
        _INT, False, min=1, max=MAX_CONCURRENT_TRIALS_LIMIT, default=DEFAULT_MAX_CONCURRENT_TRIALS
    ),
    "budget.max_retries_per_trial": _f(_INT, False, min=0, default=DEFAULT_MAX_RETRIES_PER_TRIAL),
    "budget.max_trials": _f(_INT, False),
    "job": _f(_OBJ, False),
    "job.instance_type": _f(
        _STR, False, pattern=r"ml\.[a-z0-9]+\.[a-z0-9]+", default=DEFAULT_INSTANCE_TYPE
    ),
    "job.max_runtime_in_seconds": _f(
        _INT, False, min=1, max=MAX_RUNTIME_API_LIMIT, default=DEFAULT_MAX_RUNTIME_IN_SECONDS
    ),
}

_MISSING = object()


def _shown(value):
    if value is _MISSING:
        return "missing"
    text = json.dumps(value, default=str)
    return text if len(text) <= 80 else text[:77] + "..."


def _expected(spec, value):
    """What ``value`` should have been, or None when it satisfies ``spec``."""
    name, matches = _TYPES[spec["kind"]]
    if not matches(value):
        return name
    if "enum" in spec and not any(type(value) is type(o) and value == o for o in spec["enum"]):
        return f"one of {json.dumps(list(spec['enum']))}"
    if spec.get("preset") and canon(value) not in RLAIF_PRESETS:
        return f"one of {json.dumps(list(RLAIF_PRESETS))} (optional 'Builtin.' prefix, any case)"
    pattern = spec.get("pattern")
    if (
        pattern
        and not (spec.get("blank_ok") and not value.strip())
        and not re.fullmatch(pattern, value)
    ):
        return f'"" or pattern {pattern}' if spec.get("blank_ok") else f"pattern {pattern}"
    low, high = spec.get("min"), spec.get("max")
    if (low is not None and value < low) or (high is not None and value > high):
        return f"an integer in {low}..{high}" if high is not None else f"an integer >= {low}"
    return None


def _spec(path, data):
    spec = SCHEMA[path]
    technique = _at(data, "finetune.technique")
    # A list or object is unhashable; it is reported once, on finetune.technique itself.
    extra = spec.get("by_technique", {}).get(technique) if isinstance(technique, str) else None
    return {**spec, **extra} if extra else spec


def _walk(data, path, value, add):
    """Check ``value`` at ``path`` against the table, then its children."""
    expected = _expected(_spec(path, data), value)
    if expected:
        add(path, f"expected {expected}, got {_shown(value)}")
        return
    if _spec(path, data)["kind"] != _OBJ:
        return
    prefix = f"{path}." if path else ""
    children = {
        p[len(prefix) :]: p
        for p in SCHEMA
        if p and p.startswith(prefix) and "." not in p[len(prefix) :]
    }
    for key in value:
        if key not in children:
            add(
                prefix + key,
                f"expected one of the known keys {sorted(children)}, got " f"an unknown key",
            )
    for key, child in children.items():
        item = value.get(key)
        need = SCHEMA[child]["need"]
        need = need(data) if callable(need) else need
        if item is None and need is True:
            add(
                child,
                f"expected {_TYPES[SCHEMA[child]['kind']][0]}, got "
                f"{_shown(value.get(key, _MISSING))}",
            )
        elif item is not None and need is None:
            add(child, f"expected absent or null {SCHEMA[child]['why']}, got {_shown(item)}")
        elif item is not None:
            _walk(data, child, item, add)


def _placeholders(value, path, add):
    if isinstance(value, str):
        found = _PLACEHOLDER_RE.search(value)
        if found:
            add(path, f"expected a real value, got the placeholder {found.group(0)}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _placeholders(item, f"{path}.{key}" if path else key, add)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _placeholders(item, f"{path}[{index}]", add)


def validate(data, shell_endpoint=None):
    """Every problem in ``data``, as a sorted list of :class:`Problem`.

    Collects all of them rather than stopping at the first, so one run shows the
    user everything to fix. Never changes ``data`` and never touches the network.
    ``shell_endpoint`` is the calling shell's AWS_ENDPOINT_URL_SAGEMAKER. The check
    and the launcher pass it, so a sweep cannot launch on another endpoint than the
    one the shell uses.
    """
    problems = []

    def add(path, message, rule="schema"):
        problems.append(Problem(path or "(root)", rule, f"{path or '(root)'}: {message}"))

    _walk(data, "", data, add)
    _placeholders(data, "", add)

    # Defaulted so an explicit max_trials below the default n_trials is still caught.
    n_trials, max_trials = _value(data, "budget.n_trials"), _at(data, "budget.max_trials")
    # type(), not isinstance(): a bool is not a count.
    if (  # pylint: disable=unidiomatic-typecheck
        type(n_trials) is int
        and type(max_trials) is int
        and 1 <= n_trials
        and max_trials < n_trials
    ):
        add(
            "budget.max_trials",
            f"budget.max_trials is {max_trials}, below budget.n_trials "
            f"({n_trials}), so the sweep could never run the number of trials it "
            f"was asked for. Raise it, or delete it for the default cap.",
            "max_trials_below_n_trials",
        )

    # An environment can pick the endpoint through this variable without the user
    # noticing, and apply_env replaces it with aws.endpoint_url for every job.
    shell = (shell_endpoint or "").strip().rstrip("/")
    endpoint = _at(data, "aws.endpoint_url")
    if shell and isinstance(endpoint, str) and endpoint.strip().rstrip("/") != shell:
        target = endpoint.strip() or "the production endpoint"
        add(
            "aws.endpoint_url",
            f"this shell sends SageMaker calls to {shell} "
            f"(AWS_ENDPOINT_URL_SAGEMAKER), but aws.endpoint_url would send the sweep and "
            f"every job it starts to {target}. Set aws.endpoint_url to {json.dumps(shell)}; "
            f"if {target} is intended, unset AWS_ENDPOINT_URL_SAGEMAKER first.",
            "endpoint_differs_from_shell",
        )

    if _at(data, "objective.source") == "eval_score":
        # CreateJob would refuse this only after the first trial's fine-tune is billed.
        criteria, account = _at(data, "objective.eval.evaluation_criteria"), _at(
            data, "aws.account_id"
        )
        found = re.fullmatch(_CRITERIA_ARN, criteria) if isinstance(criteria, str) else None
        if found and isinstance(account, str) and found.group(1) != account:
            add(
                "objective.eval.evaluation_criteria",
                f"the criteria is in account "
                f"{found.group(1)}, but the sweep runs in aws.account_id {account}; register "
                f"the criteria in the sweep's account.",
                "criteria_in_other_account",
            )
        if _at(data, "finetune.accept_eula") is not True:
            add(
                "finetune.accept_eula",
                "every evaluation job declares the base model's "
                "EULA accepted, so objective.source eval_score needs finetune.accept_eula "
                "true, set only after the user has accepted that EULA.",
                "eval_needs_accept_eula",
            )
    # The trial runner refuses this inside the job, after the SDK install; checked
    # here too so the launch and the bootstrap refuse it first.
    base_model = _at(data, "finetune.base_model")
    if (
        isinstance(base_model, str)
        and base_model.startswith("meta-")
        and _at(data, "finetune.accept_eula") is not True
    ):
        add(
            "finetune.accept_eula",
            f"{base_model} is a Meta model, so finetune.accept_eula must be true, set "
            "after the user has accepted its EULA.",
            "meta_needs_accept_eula",
        )
    return sorted(problems)


# Derived Values


def _value(data, path) -> Any:
    value = _at(data, path)
    return SCHEMA[path].get("default") if value is None else copy.deepcopy(value)


def resolved(data):
    """Defaults and derived values, in memory, for a config :func:`validate` passed.

    ``max_trials``: absent means ``n_trials * (1 + max_retries_per_trial)``, null
    means no cap. ``reward_prompt`` is what the trainer receives. The search space
    is not here: callers add ``search_space.for_technique(technique)``. Never
    changes ``data``; nested values are copies.
    """
    technique = data["finetune"]["technique"]
    n_trials = _value(data, "budget.n_trials")
    retries = _value(data, "budget.max_retries_per_trial")
    budget = data["budget"]
    max_trials = budget["max_trials"] if "max_trials" in budget else n_trials * (1 + retries)

    prompt = _value(data, "finetune.reward_prompt")
    if technique == "rlaif_builtin" and prompt is not None:
        # The pinned SDK reads a preset only after a case-sensitive "Builtin".
        prompt = "Builtin." + canon(prompt)

    names = {
        "aws": ("region", "endpoint_url", "account_id", "role_arn"),
        "project": (
            "sagemaker_project_id",
            "mlflow_experiment_name",
            "mlflow_app_arn",
            "sweep_label",
        ),
        "finetune": (
            "technique",
            "base_model",
            "training_dataset",
            "s3_output_path",
            "model_package_group_name",
            "accept_eula",
            "custom_reward_function",
            "reward_model_id",
        ),
        "budget": ("n_trials", "max_concurrent_trials"),
        "job": ("instance_type", "max_runtime_in_seconds"),
    }
    out = {key: _value(data, f"{group}.{key}") for group, keys in names.items() for key in keys}
    out.update(
        {
            "project_name": data["project"]["name"],
            "tags": _value(data, "tags") or [],
            "reward_prompt": prompt,
            "objective_source": data["objective"]["source"],
            "max_retries_per_trial": retries,
            "max_trials": max_trials,
            "eval_criteria": None,
            "eval_dataset": None,
            "eval_s3_output_path": None,
            "eval_sample_record_count": None,
            "eval_judge_model": None,
            "eval_role_arn": None,
            "eval_options": None,
            "eval_objective_metric": None,
            "maximize": None,
        }
    )
    ev = data["objective"].get("eval") if out["objective_source"] == "eval_score" else None
    if ev is not None:
        out.update(
            {
                "eval_criteria": ev["evaluation_criteria"],
                "eval_dataset": ev["dataset"],
                "eval_s3_output_path": ev["s3_output_path"],
                "eval_sample_record_count": ev.get("sample_record_count"),
                "eval_judge_model": ev.get("judge_model"),
                "eval_role_arn": ev.get("role") or data["aws"]["role_arn"],
                # None when no option is set.
                "eval_options": {k: ev[k] for k in EVAL_OPTION_KEYS if ev.get(k) is not None}
                or None,
                "eval_objective_metric": ev["objective_metric"],
                # ft_loss's direction comes from the scorer, so it stays None here.
                "maximize": ev["maximize"],
            }
        )
    return out


def model_package_group(data, sweep_id):
    """The model package group every trial registers into.

    Unset ``finetune.model_package_group_name`` means one group per sweep,
    ``hpo-<sweep_id>``. Only known once the sweep id is minted, so it is not in
    :func:`resolved`; the sweep and the frozen config both derive it here.
    """
    return data["finetune"].get("model_package_group_name") or f"hpo-{sweep_id}"


# Environment


def apply_env(data, region=None):
    """Route SageMaker clients to the configured endpoint and region.

    An empty endpoint_url clears AWS_ENDPOINT_URL_SAGEMAKER; inherited global URLs,
    shared configuration and explicit client settings can still affect routing.
    A set endpoint also sets AWS_STS_REGIONAL_ENDPOINTS to regional.
    AWS_DEFAULT_REGION and AWS_REGION are both set to ``region`` (``aws.region``
    when None); inside the job the caller passes the job's own region. Must run
    before the first sagemaker or boto3 import: some SDK modules build a client at
    import time. Named keys only.
    """
    endpoint = data["aws"]["endpoint_url"]
    # Blank counts as empty, as in the schema; a whitespace URL would break every client.
    if endpoint.strip():
        os.environ["AWS_ENDPOINT_URL_SAGEMAKER"] = endpoint
        # With a custom endpoint, signing must resolve against regional STS rather
        # than the global endpoint.
        os.environ["AWS_STS_REGIONAL_ENDPOINTS"] = "regional"
    else:
        # The config alone decides the endpoint; an inherited value would silently
        # send the sweep to another endpoint.
        os.environ.pop("AWS_ENDPOINT_URL_SAGEMAKER", None)
    # Overwritten, not defaulted: an exported region would otherwise win, and boto3
    # reads AWS_REGION before AWS_DEFAULT_REGION, so both are set.
    region = data["aws"]["region"] if region is None else region
    os.environ["AWS_DEFAULT_REGION"] = region
    os.environ["AWS_REGION"] = region
