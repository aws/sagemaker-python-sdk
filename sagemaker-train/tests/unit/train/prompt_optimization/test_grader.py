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
"""The contract ``Grader`` (S3): forms, validation, composite Lambda, GraderSpec bridge."""

import hashlib
import json
import warnings
from types import SimpleNamespace

import pytest

from sagemaker.train.prompt_optimization.grader import (
    DEFAULT_JUDGE_MODEL,
    Grader,
    build_composite_source,
    composite_label,
)
from sagemaker.train.prompt_optimization.grader_bridge import (
    GraderBridge,
    GraderSpec,
    StubLambdaDeployer,
)
from sagemaker.train.prompt_optimization.grading.apo_scan import scan_errors

LAMBDA = "arn:aws:lambda:us-west-2:123456789012:function:my-scorer"
EXACT_SRC = "def score(pred, gold):\n    return 1.0 if pred.strip() == gold.strip() else 0.0\n"
LEN_SRC = (
    "LIMIT = 10\n\n"
    "def _clip(x):\n    return min(x, LIMIT) / LIMIT\n\n"
    "def compute_score(preds, golds):\n"
    "    scores = [1.0 - _clip(abs(len(p) - len(g))) for p, g in zip(preds, golds)]\n"
    '    return {"score": sum(scores) / len(scores), "scores": scores}\n'
)


def _code(name, source=EXACT_SRC):
    return SimpleNamespace(name=name, type="RewardFunction", source=source)


def _judge(name, rubric="Score 1 if correct"):
    return SimpleNamespace(name=name, type="RewardPrompt", reference=rubric)


def _run(source, preds, golds):
    namespace = {}
    exec(compile(source, "<composite>", "exec"), namespace)  # noqa: S102 -- test only
    return namespace["lambda_handler"]({"preds": preds, "golds": golds}, None)


# --- forms ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"lambda_arn": LAMBDA, "rubric": "x"},
        {"evaluator": _code("a"), "evaluators": [_code("b")], "weights": [1.0]},
    ],
)
def test_exactly_one_form(kwargs):
    with pytest.raises(ValueError, match="exactly one of"):
        Grader(**kwargs)


def test_lambda_form_maps_to_a_lambda_spec_and_label_defaults_to_the_function():
    spec = Grader(lambda_arn=LAMBDA).to_grader_spec()
    assert spec == GraderSpec(kind="lambda", name="my-scorer", lambda_arn=LAMBDA)
    assert Grader(lambda_arn=LAMBDA, metric_label="acc").to_grader_spec().name == "acc"


def test_lambda_form_rejects_a_non_lambda_arn_and_judge_or_role_keys():
    with pytest.raises(ValueError, match="Lambda function ARN"):
        Grader(lambda_arn="arn:aws:s3:::bucket")
    with pytest.raises(ValueError, match="judge_model does not apply"):
        Grader(lambda_arn=LAMBDA, judge_model=DEFAULT_JUDGE_MODEL)
    with pytest.raises(ValueError, match="lambda_role does not apply"):
        Grader(lambda_arn=LAMBDA, lambda_role="arn:aws:iam::1:role/r")


def test_rubric_form_defaults_the_judge_model_to_sonnet_4_6():
    spec = Grader(rubric="Score 1 if ...").to_grader_spec()
    assert spec.kind == "judge"
    assert spec.rubric == "Score 1 if ..."
    assert spec.judge_model == DEFAULT_JUDGE_MODEL == "us.anthropic.claude-sonnet-4-6"


def test_judge_model_is_checked_against_apo_allowlist():
    Grader(rubric="r", judge_model="eu.anthropic.claude-opus-4-7")
    with pytest.raises(ValueError, match="not a judge model APO accepts"):
        Grader(rubric="r", judge_model="amazon.nova-pro-v1:0")


def test_empty_rubric_and_empty_label_rejected():
    with pytest.raises(ValueError, match="rubric must not be empty"):
        Grader(rubric="  ")
    with pytest.raises(ValueError, match="metric_label must not be empty"):
        Grader(rubric="r", metric_label=" ")


def test_judge_evaluator_becomes_a_judge_spec_named_after_it():
    spec = Grader(evaluator=_judge("helpfulness")).to_grader_spec()
    assert (spec.kind, spec.name, spec.rubric) == ("judge", "helpfulness", "Score 1 if correct")
    assert spec.judge_model == DEFAULT_JUDGE_MODEL


def test_builtin_judge_without_rubric_raises_naming_it():
    with pytest.raises(ValueError, match="'Builtin.Correctness' is a built-in judge"):
        Grader(evaluator=_judge("Builtin.Correctness", rubric=""))


def test_code_evaluator_needs_inline_source():
    with pytest.raises(ValueError, match="'exact' is a code scorer without inline source"):
        Grader(evaluator=SimpleNamespace(name="exact", type="RewardFunction", source=None))


def test_code_evaluator_is_wrapped_and_named_per_hash_with_lambda_role_default():
    grader = Grader(evaluator=_code("exact"))
    spec = grader.to_grader_spec(
        role="arn:aws:iam::1:role/pipe",
        project_id="proj",
        tags=[{"Key": "team", "Value": "support"}],
    )
    assert spec.kind == "code" and spec.prebuilt
    digest = hashlib.sha256(spec.source.encode()).hexdigest()[:16]
    # The managed policy grants on function:SageMakerPromptOptimization* only, and
    # admits only its own tag keys on the function: the caller's "team" stays off it.
    assert spec.function_name == "SageMakerPromptOptimization-" + digest
    assert len(spec.function_name) <= 64
    assert spec.lambda_role == "arn:aws:iam::1:role/pipe"
    assert spec.lambda_tags == {
        "sagemaker:prompt-optimization-grader-hash": digest,
        "sagemaker:project-id": "proj",
    }
    assert not scan_errors(spec.source)
    assert _run(spec.source, ["a", "b"], ["a", "c"])["score"] == 0.5
    own_role = Grader(evaluator=_code("exact"), lambda_role="arn:aws:iam::1:role/l")
    assert own_role.to_grader_spec(role="arn:aws:iam::1:role/pipe").lambda_role.endswith("/l")


def test_evaluator_arn_is_resolved_lazily():
    arn = "arn:aws:sagemaker:us-west-2:123:hub-content/hub/JsonDoc/exact/1.0.0"
    grader = Grader(evaluator=arn)
    assert grader.metric_label == "exact"
    seen = []

    def resolver(value):
        seen.append(value)
        return _code("exact-registered")

    spec = grader.to_grader_spec(evaluator_resolver=resolver)
    assert seen == [arn]
    assert spec.kind == "code" and spec.name == "exact-registered"


def test_unknown_evaluator_type_rejected():
    with pytest.raises(ValueError, match="expected RewardFunction or RewardPrompt"):
        Grader(evaluator=SimpleNamespace(name="x", type="Other"))


# --- composite ---------------------------------------------------------------


def test_composite_weights_rules():
    a, b = _code("a"), _code("b", LEN_SRC)
    with pytest.raises(ValueError, match="one weight per evaluator"):
        Grader(evaluators=[a, b], weights=[1.0])
    with pytest.raises(ValueError, match=">= 0"):
        Grader(evaluators=[a, b], weights=[1.5, -0.5])
    with pytest.raises(ValueError, match="sum to 1"):
        Grader(evaluators=[a, b], weights=[0.5, 0.4])
    Grader(evaluators=[a, b], weights=[0.7, 0.3])
    with pytest.raises(ValueError, match="weights go with evaluators"):
        Grader(rubric="r", weights=[1.0])


def test_composite_accepts_code_scorers_only_and_unique_names():
    with pytest.raises(ValueError, match="must be code scorers"):
        Grader(evaluators=[_code("a"), _judge("j")], weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="unique"):
        Grader(evaluators=[_code("a"), _code("a")], weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="reserved"):
        Grader(evaluators=[_code("score")], weights=[1.0])
    with pytest.raises(ValueError, match="judge_model does not apply"):
        Grader(evaluators=[_code("a")], weights=[1.0], judge_model=DEFAULT_JUDGE_MODEL)


def test_composite_default_label_is_the_documented_hash():
    entries = [{"metric": "a", "weight": 0.7}, {"metric": "b", "weight": 0.3}]
    blob = json.dumps(entries, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    expected = "weighted-composite-" + hashlib.sha256(blob.encode()).hexdigest()[:8]
    grader = Grader(evaluators=[_code("b", LEN_SRC), _code("a")], weights=[0.3, 0.7])
    assert grader.metric_label == expected == composite_label(["a", "b"], [0.7, 0.3])
    assert Grader(evaluators=[_code("a")], weights=[1.0], metric_label="m").metric_label == "m"


def test_composite_source_is_one_clean_file_that_weights_components():
    spec = Grader(
        evaluators=[_code("exact"), _code("length", LEN_SRC)], weights=[0.5, 0.5]
    ).to_grader_spec(role="arn:aws:iam::1:role/r")
    assert spec.kind == "code" and spec.function_name.startswith("SageMakerPromptOptimization-")
    assert not scan_errors(spec.source)
    assert "import os" not in spec.source and "subprocess" not in spec.source
    out = _run(spec.source, ["ab", "xyz"], ["ab", "abc"])
    assert out["exact"] == 0.5
    assert out["length"] == 1.0
    assert out["scores"] == [1.0, 0.5]
    assert out["score"] == pytest.approx(0.75)


def test_composite_name_changes_with_the_weights():
    def name(weights):
        grader = Grader(evaluators=[_code("a"), _code("b", LEN_SRC)], weights=weights)
        return grader.to_grader_spec().function_name

    assert name([0.5, 0.5]) == name([0.5, 0.5])
    assert name([0.5, 0.5]) != name([0.6, 0.4])


@pytest.mark.parametrize("bad", ["2.0", "float('nan')", "-0.1"])
def test_composite_lambda_raises_on_an_out_of_range_component(bad):
    src = "def score(pred, gold):\n    return %s\n" % bad
    source = build_composite_source([{"name": "bad", "weight": 1.0, "source": src}])
    with pytest.raises(ValueError, match="finite, in \\[0, 1\\]"):
        _run(source, ["a"], ["a"])


def test_composite_compute_score_without_scores_list_raises():
    src = "def compute_score(preds, golds):\n    return {'score': 1.0}\n"
    source = build_composite_source([{"name": "agg", "weight": 1.0, "source": src}])
    with pytest.raises(ValueError, match="'scores' list"):
        _run(source, ["a"], ["a"])


def test_composite_rejects_a_scorer_that_fails_apo_scan():
    src = "import os\n\ndef score(pred, gold):\n    return 1.0\n"
    with pytest.raises(ValueError, match="scan"):
        Grader(evaluators=[_code("a", src)], weights=[1.0]).to_grader_spec()


# --- bridge ---------------------------------------------------------------------


class _Recorder(StubLambdaDeployer):
    owned = True

    def __init__(self):
        self.calls = []

    def deploy_wrapper(self, function_name, source, region=None, tags=None):
        self.calls.append((function_name, tags))
        return super().deploy_wrapper(function_name, source, region)


def test_bridge_deploys_the_per_hash_lambda_and_never_owns_it():
    spec = Grader(evaluators=[_code("a")], weights=[1.0]).to_grader_spec(project_id="p")
    deployer = _Recorder()
    config = GraderBridge(deployer).build(spec, region="us-west-2", run_id="po-1")
    assert deployer.calls == [(spec.function_name, spec.lambda_tags)]
    assert config.lambda_owned is False
    assert config.fields["customEvaluationMetricLabel"] == spec.name
    assert config.fields["evaluationMetricLambdaArn"].endswith(":" + spec.function_name)


def test_bridge_keeps_the_old_per_run_code_path():
    deployer = _Recorder()
    config = GraderBridge(deployer).build(
        GraderSpec(kind="code", name="m", source=EXACT_SRC), run_id="po-1"
    )
    # A per-run grader carries the run id (the deployer adds the pinned marker).
    assert deployer.calls == [
        ("SageMakerPromptOptimization-po-1", {"sagemaker:prompt-optimization-run-id": "po-1"})
    ]
    assert config.lambda_owned is True


def test_grader_spec_round_trips_through_run_config():
    from dataclasses import asdict

    spec = Grader(evaluator=_code("exact"), lambda_role="arn:aws:iam::1:role/l").to_grader_spec()
    assert GraderSpec(**json.loads(json.dumps(asdict(spec)))) == spec


# --- per-hash Lambda reuse (review S5) ------------------------------------------ #

# The managed policy's shape for the grader Lambda: name prefix, pinned marker tag,
# allowlisted keys, and an execution role MCCA can pass (SageMakerForLambda*).
FN = "SageMakerPromptOptimization-abc"
MANAGED = "sagemaker:prompt-optimization-managed"
ROLE_FIRST = "arn:aws:iam::1:role/SageMakerForLambda-first"
ROLE_SECOND = "arn:aws:iam::1:role/service-role/SageMakerForLambda-second"
HASH_TAGS = {"sagemaker:prompt-optimization-grader-hash": "abc", "sagemaker:project-id": "p"}


class _Conflict(Exception):
    pass


class _FakeLambda:
    """create_function conflicts (the function exists); records the rest."""

    class exceptions:
        ResourceConflictException = _Conflict

    def __init__(self, role=ROLE_FIRST, tags=None):
        self.role = role
        self.tags = {MANAGED: "true"} if tags is None else tags
        self.calls = []

    def create_function(self, **kw):
        self.calls.append("create_function")
        raise _Conflict("Function already exist")

    def list_tags(self, Resource):
        return {"Tags": self.tags}

    def get_function(self, FunctionName):
        return {
            "Configuration": {
                "FunctionArn": "arn:aws:lambda:us-west-2:1:function:" + FunctionName,
                "Role": self.role,
                "State": "Active",
                "LastUpdateStatus": "Successful",
            }
        }

    def update_function_code(self, **kw):
        self.calls.append("update_function_code")

    def add_permission(self, **kw):
        self.calls.append("add_permission")
        raise _Conflict("statement exists")


def _deploy(lam, role, tags):
    from unittest import mock

    from sagemaker.train.prompt_optimization.grader_bridge import BedrockLambdaDeployer

    sts = mock.Mock()
    sts.get_caller_identity.return_value = {"Account": "1"}
    clients = {"lambda": lam, "sts": sts}
    with mock.patch("boto3.client", side_effect=lambda name, **kw: clients[name]):
        return BedrockLambdaDeployer(role).deploy_wrapper(
            FN, "def lambda_handler(e, c):\n    return 1\n", "us-west-2", tags=tags
        )


def test_an_existing_per_hash_lambda_is_reused_without_a_code_upload():
    lam = _FakeLambda(role=ROLE_FIRST)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # same role: no warning
        arn = _deploy(lam, ROLE_FIRST, HASH_TAGS)
    assert arn.endswith(":function:" + FN)
    assert "update_function_code" not in lam.calls


class _CreatingLambda(_FakeLambda):
    """create_function succeeds and records its arguments."""

    def create_function(self, **kw):
        self.calls.append("create_function")
        self.created = kw
        return {"FunctionArn": "arn:aws:lambda:us-west-2:1:function:" + kw["FunctionName"]}


def test_a_new_grader_is_created_with_the_pinned_marker_and_only_policy_keys():
    """The managed policy's tag-on-create grant: the marker is on the request so the
    function is writable later, and no key outside the policy's allowlist is sent."""
    lam = _CreatingLambda()
    _deploy(lam, ROLE_FIRST, HASH_TAGS)
    assert lam.created["Tags"] == {
        MANAGED: "true",
        "sagemaker:prompt-optimization-grader-hash": "abc",
        "sagemaker:project-id": "p",
    }
    assert lam.created["FunctionName"] == FN and lam.created["Role"] == ROLE_FIRST


def test_the_deployer_sets_no_resource_policy_on_the_grader():
    """APO invokes the grader with the caller's permissions (lambda:InvokeFunction /
    GetFunction from MCCA), not as the bedrock.amazonaws.com service principal, and the
    managed policy grants no lambda:AddPermission: a deploy must not call it, on a new
    function or on a reused one."""
    created = _CreatingLambda()
    _deploy(created, ROLE_FIRST, HASH_TAGS)
    assert "add_permission" not in created.calls
    reused = _FakeLambda(role=ROLE_FIRST)
    _deploy(reused, ROLE_FIRST, HASH_TAGS)
    assert "add_permission" not in reused.calls


def test_a_lambda_role_outside_the_policys_pass_role_scope_warns_at_construction():
    from sagemaker.train.prompt_optimization.grader_bridge import (
        BedrockLambdaDeployer,
        lambda_role_matches_policy,
    )

    assert lambda_role_matches_policy(ROLE_FIRST) and lambda_role_matches_policy(ROLE_SECOND)
    assert not lambda_role_matches_policy("arn:aws:iam::1:role/pipeline")
    with pytest.warns(UserWarning, match="not named SageMakerForLambda"):
        BedrockLambdaDeployer("arn:aws:iam::1:role/pipeline")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BedrockLambdaDeployer(ROLE_SECOND)


def test_a_concurrent_create_race_reuses_the_function():
    # The other run's create is still Pending: wait for Active, no update.
    lam = _FakeLambda()
    states = iter(["Pending", "Active", "Active"])
    get = lam.get_function

    def get_function(FunctionName):
        out = get(FunctionName)
        out["Configuration"]["State"] = next(states, "Active")
        return out

    lam.get_function = get_function
    from unittest import mock

    with mock.patch("time.sleep"):
        _deploy(lam, ROLE_FIRST, HASH_TAGS)
    assert "update_function_code" not in lam.calls


def test_a_role_mismatch_on_the_shared_lambda_warns():
    lam = _FakeLambda(role=ROLE_FIRST)
    with pytest.warns(UserWarning, match="runs as %s, not the requested" % ROLE_FIRST):
        _deploy(lam, ROLE_SECOND, HASH_TAGS)
    assert "update_function_code" not in lam.calls


def test_a_per_run_lambda_is_still_updated_on_conflict():
    lam = _FakeLambda()
    _deploy(lam, ROLE_FIRST, {"sagemaker:prompt-optimization-run-id": "po-1"})
    assert "update_function_code" in lam.calls


@pytest.mark.parametrize("tags", [{}, {"apo-skeleton-owned": "true"}, {"team": "x"}])
def test_an_existing_lambda_without_the_marker_is_refused(tags):
    """No marker means not ours: the policy would deny the update anyway, and a
    pre-policy function (old apo-skeleton-owned tag) is left alone, never adopted."""
    with pytest.raises(RuntimeError, match="un-owned"):
        _deploy(_FakeLambda(tags=tags), ROLE_FIRST, HASH_TAGS)


class _FailedLambda(_FakeLambda):
    """create_function succeeds, then the new function reports State=Failed."""

    def create_function(self, **kw):
        self.calls.append("create_function")
        return {"FunctionArn": "arn:aws:lambda:us-west-2:1:function:" + kw["FunctionName"]}

    def get_function(self, FunctionName):
        out = super().get_function(FunctionName)
        out["Configuration"]["State"] = "Failed"
        return out


def test_a_lambda_that_ends_failed_after_create_raises():
    lam = _FailedLambda()
    with pytest.raises(RuntimeError, match="Lambda %s is Failed" % FN):
        _deploy(lam, ROLE_FIRST, HASH_TAGS)
    assert "add_permission" not in lam.calls


def test_lambda_role_does_not_apply_to_the_rubric_form():
    with pytest.raises(ValueError, match="lambda_role does not apply to the rubric form"):
        Grader(rubric="r", lambda_role="arn:aws:iam::1:role/g")


def test_composite_needs_at_least_one_scorer():
    with pytest.raises(ValueError, match="at least one scorer"):
        Grader(evaluators=[], weights=[])


def test_an_evaluator_arn_that_resolves_to_a_rubric_less_judge_is_refused():
    arn = "arn:aws:sagemaker:us-west-2:123:hub-content/hub/JsonDoc/judge/1.0.0"
    grader = Grader(evaluator=arn)  # an ARN is not resolved at construction
    with pytest.raises(ValueError, match="built-in judge with no rubric text"):
        grader.to_grader_spec(evaluator_resolver=lambda value: _judge("judge", rubric=""))


# --- a Hub RewardPrompt keeps its rubric in an S3 file (its reference) -------------- #
_HUB_JUDGE = "arn:aws:sagemaker:us-west-2:111122223333:hub-content/h/JsonDoc/bar/1.0.0"
_RUBRIC_URI = "s3://bucket/evaluators/bar/prompt.txt"


def test_a_hub_judges_rubric_is_read_from_its_s3_file():
    seen = []

    def read(uri):
        seen.append(uri)
        return "Score 1 if the answer is right."

    spec = Grader(evaluator=_HUB_JUDGE).to_grader_spec(
        evaluator_resolver=lambda arn: _judge("bar", rubric=_RUBRIC_URI), text_reader=read
    )
    assert spec.kind == "judge"
    assert spec.rubric == "Score 1 if the answer is right."
    assert seen == [_RUBRIC_URI]


def test_a_hub_judge_rubric_file_that_cannot_be_read_or_is_empty_is_refused():
    grader = Grader(evaluator=_HUB_JUDGE)

    def resolve(arn):
        return _judge("bar", rubric=_RUBRIC_URI)

    with pytest.raises(ValueError, match="cannot be read here"):
        grader.to_grader_spec(evaluator_resolver=resolve)
    with pytest.raises(ValueError, match="empty rubric file"):
        grader.to_grader_spec(evaluator_resolver=resolve, text_reader=lambda uri: "  ")
