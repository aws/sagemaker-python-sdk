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
"""PromptOptimizer.optimize() (S8): rules -> RunContext -> pipeline orchestrator."""

import json
import re
import warnings
from types import SimpleNamespace
from unittest import mock

import pytest

from sagemaker.core.experimental import SageMakerExperimentalWarning
from sagemaker.train.prompt_optimization import (
    Grader,
    PromptOptimizationCandidate,
    PromptOptimizationEvalConfig,
    PromptOptimizationRun,
    PromptOptimizationTask,
    PromptOptimizer,
    PromptTemplate,
)
from sagemaker.train.prompt_optimization.dataset_source import PreSplitDatasetSource
from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator

from .test_grader import _code

CRITERIA = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/hub/JsonDoc/criteria/1.0.0"
BOARD = "arn:aws:sagemaker:us-west-2:123456789012:leaderboard/support"
ROLE = "arn:aws:iam::123456789012:role/pipe"
HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/meta-llama-3/1.0.0"
OPT = [{"ticket": "refund %d" % i, "response": "billing"} for i in range(4)]
EVAL = [{"ticket": "late box %d" % i, "response": "shipping"} for i in range(2)]


def _task(**kw):
    args = dict(
        prompt="Classify the ticket. One word.\n\nTicket: {{ticket}}",
        dataset=OPT,
        grader=Grader(rubric="Score 1 if the label matches"),
    )
    args.update(kw)
    return PromptOptimizationTask(**args)


_OMIT = object()  # leave leaderboard_arn out of the call


def _eval(**kw):
    args = dict(dataset=EVAL, criteria=CRITERIA, leaderboard_arn=BOARD)
    args.update(kw)
    if args["leaderboard_arn"] is _OMIT:
        del args["leaderboard_arn"]
    return PromptOptimizationEvalConfig(**args)


def _optimizer(**kw):
    args = dict(
        candidate=PromptOptimizationCandidate.from_bedrock_model("us.amazon.nova-lite-v1:0"),
        task=_task(),
        evaluation=_eval(),
        project_id="support-triage",
        role=ROLE,
        _offline=True,
    )
    args.update(kw)
    return PromptOptimizer(**args)


@pytest.fixture
def started():
    """Capture the RunContext and orchestrator _start_pipeline gets; no AWS."""
    seen = {}

    def fake_start(orch, ctx):
        seen["ctx"], seen["orch"] = ctx, orch
        orch._execution_arn = "arn:aws:sagemaker:us-west-2:123:pipeline/p/execution/e"

    with mock.patch.object(PipelineOrchestrator, "_start_pipeline", autospec=True) as start:
        start.side_effect = fake_start
        yield seen


def test_offline_optimize_builds_the_run_context_and_starts_the_pipeline(started):
    run = _optimizer().optimize()
    assert isinstance(run, PromptOptimizationRun)
    assert run.execution_arn.endswith("/execution/e")
    ctx, orch = started["ctx"], started["orch"]
    assert orch.mode == "pipeline" and orch.optimize_step == "mock"
    assert (ctx.project_name, ctx.project_id) == ("support-triage", "support-triage")
    assert ctx.model == "us.amazon.nova-lite-v1:0" and ctx.endpoint_name is None
    assert ctx.prompt.template == "Classify the ticket. One word.\n\nTicket: {{ticket}}"
    assert (ctx.prompt_variable, ctx.reference_field) == ("ticket", "response")
    assert ctx.grader_spec.kind == "judge"
    assert ctx.grader_spec.judge_model == "us.anthropic.claude-sonnet-4-6"
    assert isinstance(ctx.dataset_source, PreSplitDatasetSource)
    assert (ctx.dataset_source.train, ctx.dataset_source.heldout) == (OPT, EVAL)
    assert (ctx.evaluation_criteria, ctx.leaderboard_arn) == (CRITERIA, BOARD)
    assert ctx.eval_role_arn == ROLE and ctx.role == ROLE
    assert ctx.offline is True
    assert (ctx.region, ctx.s3_base) == ("us-west-2", "s3://offline-bucket")
    from sagemaker.train.prompt_optimization.pipeline_layout import RUN_ID_PATTERN

    assert RUN_ID_PATTERN.match(ctx.run_id)
    assert (run.arn, run.run_id) == (run.execution_arn, ctx.run_id)
    assert run.run_prefix == "s3://offline-bucket/prompt-optimization/%s/" % ctx.run_id


def test_unset_decoding_keeps_todays_behavior(started):
    from sagemaker.train.prompt_optimization.apo_backend import apo_inference_config
    from sagemaker.train.prompt_optimization.context import (
        apo_temperature,
        eval_inference_params,
        preflight_max_tokens,
    )

    _optimizer().optimize()
    ctx = started["ctx"]
    assert (ctx.max_tokens, ctx.temperature) == (None, None)
    assert not hasattr(ctx, "apo_send_max_tokens")
    assert apo_inference_config(ctx) == {"temperature": 0.0}
    assert (preflight_max_tokens(ctx), apo_temperature(ctx)) == (16, 0.0)
    assert eval_inference_params(ctx) == {}


def test_user_set_decoding_reaches_apo_preflight_and_evals(started):
    from sagemaker.train.prompt_optimization.apo_backend import apo_inference_config
    from sagemaker.train.prompt_optimization.context import (
        apo_temperature,
        eval_inference_params,
        preflight_max_tokens,
    )

    with pytest.warns(UserWarning, match="max_tokens=1024"):
        _optimizer(max_tokens=1024, temperature=0.3).optimize()
    ctx = started["ctx"]
    assert (ctx.max_tokens, ctx.temperature) == (1024, 0.3)
    assert apo_inference_config(ctx) == {"temperature": 0.3, "maxTokens": 1024}
    assert (preflight_max_tokens(ctx), apo_temperature(ctx)) == (1024, 0.3)
    assert eval_inference_params(ctx) == {"max_tokens": "1024", "temperature": "0.3"}


def test_a_large_max_tokens_does_not_warn(started):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The API's own experimental marker is expected; any other warning fails.
        warnings.simplefilter("ignore", SageMakerExperimentalWarning)
        _optimizer(max_tokens=4000).optimize()
    assert started["ctx"].max_tokens == 4000


def test_the_run_context_survives_the_step_config(started):
    from sagemaker.train.prompt_optimization.job_mode import RunConfig

    _optimizer().optimize()
    config = RunConfig.from_json(RunConfig.from_ctx(started["ctx"]).to_json())
    assert config.prompt_variable == "ticket"
    assert config.dataset["kind"] == "presplit" and config.dataset["train"] == OPT
    assert config.grader["kind"] == "judge"


def test_hub_candidate_maps_to_the_deploy_fields(started):
    cand = PromptOptimizationCandidate.from_hub_model(HUB, accept_eula=True)
    _optimizer(candidate=cand).optimize()
    ctx = started["ctx"]
    assert ctx.model == HUB and ctx.deploy_accept_eula is True and ctx.deploy_role == ROLE


def test_hosting_config_name_reaches_the_run_context(started):
    cand = PromptOptimizationCandidate.from_hub_model(
        HUB, hosting_config_name="lmi", instance_type="ml.g5.2xlarge"
    )
    _optimizer(candidate=cand).optimize()
    ctx = started["ctx"]
    assert ctx.deploy_config_name == "lmi" and ctx.deploy_instance_type == "ml.g5.2xlarge"


def test_no_hosting_config_name_keeps_the_top_ranked_config(started):
    _optimizer(candidate=PromptOptimizationCandidate.from_hub_model(HUB)).optimize()
    assert started["ctx"].deploy_config_name is None


def test_an_unknown_hosting_config_name_is_refused_before_anything_is_created(started):
    from types import SimpleNamespace

    specs = SimpleNamespace(
        inference_configs=SimpleNamespace(configs={"lmi": SimpleNamespace(resolved_config={})})
    )
    cand = PromptOptimizationCandidate.from_hub_model(HUB, hosting_config_name="nope")
    opt = _optimizer(candidate=cand)
    opt._offline = False
    with (
        mock.patch(
            "sagemaker.train.prompt_optimization.target_deploy.hosting_specs", return_value=specs
        ),
        mock.patch.object(opt, "_deploy_shared_grader") as grader,
    ):
        read = opt._hosting_specs_reader()
        assert read(HUB) is specs
        from sagemaker.train.prompt_optimization.contract_rules import check_hosting_config

        with pytest.raises(ValueError, match="no hosting config 'nope'.*lmi"):
            check_hosting_config(cand, read)
    grader.assert_not_called()
    assert "ctx" not in started


def test_an_invalid_hosting_config_name_never_reaches_the_grader_lambda(started):
    cand = PromptOptimizationCandidate.from_hub_model(HUB, hosting_config_name="nope")
    opt = _optimizer(candidate=cand)
    opt._offline = False
    boom = mock.Mock(side_effect=RuntimeError("AccessDenied"))
    with (
        mock.patch.object(opt, "_hosting_specs_reader", return_value=boom),
        mock.patch.object(opt, "_deploy_shared_grader") as grader,
        mock.patch.object(opt, "_session", return_value=mock.MagicMock()),
    ):
        with pytest.raises(ValueError, match="could not read the hosting configs"):
            opt.build_run()
    grader.assert_not_called()


def test_hosting_specs_reader_is_none_offline_unnamed_or_for_other_candidates():
    named = PromptOptimizationCandidate.from_hub_model(HUB, hosting_config_name="lmi")
    assert _optimizer(candidate=named)._hosting_specs_reader() is None  # offline
    online = _optimizer(candidate=PromptOptimizationCandidate.from_hub_model(HUB))
    online._offline = False
    assert online._hosting_specs_reader() is None  # no name
    bedrock = _optimizer()
    bedrock._offline = False
    assert bedrock._hosting_specs_reader() is None  # not a hub model


def test_system_part_is_folded_into_the_template(started):
    prompt = PromptTemplate(parts={"system": "Be terse.", "user": "Ticket: {{ticket}}"})
    _optimizer(task=_task(prompt=prompt)).optimize()
    assert started["ctx"].prompt.template == "Be terse.\n\nTicket: {{ticket}}"


def test_local_jsonl_datasets_travel_inline(started, tmp_path):
    path = tmp_path / "opt.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in OPT))
    _optimizer(task=_task(dataset=str(path))).optimize()
    assert started["ctx"].dataset_source.train == OPT


def test_no_project_id_warns_and_uses_a_default_pipeline_project(started):
    with pytest.warns(UserWarning, match="belong to no project"):
        _optimizer(project_id=None).optimize()
    assert started["ctx"].project_name == "prompt-optimization"
    assert started["ctx"].project_id is None


def test_session_supplies_bucket_prefix_region_account_and_role(started):
    s3 = mock.Mock()
    s3.get_object.return_value = {
        "Body": mock.Mock(read=lambda: "\n".join(json.dumps(r) for r in OPT).encode())
    }
    session = SimpleNamespace(
        boto_region_name="eu-west-1",
        default_bucket=lambda: "my-bucket",
        default_bucket_prefix="team/",
        account_id=lambda: "123456789012",
        get_caller_identity_arn=lambda: ROLE,
        boto_session=SimpleNamespace(client=lambda name, region_name=None: s3),
        sagemaker_client=mock.Mock(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _optimizer(
            task=_task(dataset="s3://my-bucket/opt.jsonl"),
            role=None,
            sagemaker_session=session,
            _offline=False,
        ).optimize()
    ctx, orch = started["ctx"], started["orch"]
    assert (ctx.region, ctx.s3_base, ctx.account) == (
        "eu-west-1",
        "s3://my-bucket/team",
        "123456789012",
    )
    assert ctx.role == ROLE and ctx.offline is False
    assert orch.optimize_step == "container"
    s3.get_object.assert_called_once_with(Bucket="my-bucket", Key="opt.jsonl")
    assert ctx.dataset_source.train == "s3://my-bucket/opt.jsonl"


def test_s3_rows_are_checked_against_the_eval_rows_when_readable(started):
    s3 = mock.Mock()
    s3.get_object.return_value = {"Body": mock.Mock(read=lambda: json.dumps(EVAL[0]).encode())}
    session = SimpleNamespace(
        boto_region_name="us-west-2",
        default_bucket=lambda: "b",
        account_id=lambda: "123456789012",
        boto_session=SimpleNamespace(client=lambda name, region_name=None: s3),
    )
    with pytest.raises(ValueError, match="appear in both"):
        _optimizer(
            task=_task(dataset="s3://b/opt.jsonl"), sagemaker_session=session, _offline=False
        ).optimize()
    assert "ctx" not in started


def test_endpoint_components_are_listed_and_the_rule_applies(started):
    client = mock.Mock()
    client.list_inference_components.side_effect = [
        {"InferenceComponents": [{"InferenceComponentName": "a"}], "NextToken": "t"},
        {"InferenceComponents": [{"InferenceComponentName": "b"}]},
    ]
    session = SimpleNamespace(
        boto_region_name="us-west-2",
        default_bucket=lambda: "b",
        account_id=lambda: "123456789012",
        boto_session=SimpleNamespace(client=lambda *a, **k: mock.Mock()),
        sagemaker_client=client,
    )
    cand = PromptOptimizationCandidate.from_endpoint("support-llama-prod")
    with pytest.raises(ValueError, match="hosts 2 inference components"):
        _optimizer(candidate=cand, sagemaker_session=session, _offline=False).optimize()
    assert client.list_inference_components.call_args_list[1].kwargs == {
        "EndpointNameEquals": "support-llama-prod",
        "NextToken": "t",
    }
    assert "ctx" not in started


def _ic_session(names):
    client = mock.Mock()
    client.list_inference_components.return_value = {
        "InferenceComponents": [{"InferenceComponentName": n} for n in names]
    }
    return SimpleNamespace(
        boto_region_name="us-west-2",
        default_bucket=lambda: "b",
        account_id=lambda: "123456789012",
        boto_session=SimpleNamespace(client=lambda *a, **k: mock.Mock()),
        sagemaker_client=client,
    )


@pytest.mark.parametrize(
    "names, chosen, expected",
    [(["only"], None, "only"), (["a", "b"], "b", "b"), ([], None, None)],
)
def test_the_endpoint_component_reaches_the_run_context(started, names, chosen, expected):
    cand = PromptOptimizationCandidate.from_endpoint("ep", inference_component=chosen)
    with mock.patch("sagemaker.train.prompt_optimization.optimizer.run_plane"):
        _optimizer(candidate=cand, sagemaker_session=_ic_session(names), _offline=False).optimize()
    assert started["ctx"].inference_component == expected


def test_tags_reach_the_run_context_but_not_the_grader_lambda(started):
    """The caller's tags go on the run's SageMaker resources (through ctx.tags). The
    grader Lambda carries only the managed policy's keys: its allowlist would deny
    a CreateFunction that also sent "team"."""
    tags = [{"Key": "team", "Value": "support"}]

    _optimizer(tags=tags, task=_task(grader=Grader(evaluator=_code("exact")))).optimize()
    ctx = started["ctx"]
    assert ctx.tags == tags
    assert "team" not in ctx.grader_spec.lambda_tags
    assert ctx.grader_spec.lambda_tags["sagemaker:project-id"] == "support-triage"
    assert set(ctx.grader_spec.lambda_tags) == {
        "sagemaker:prompt-optimization-grader-hash",
        "sagemaker:project-id",
    }


APO_FILE = "s3://b/apo-input.jsonl"
APO_DOC = {
    "version": "bedrock-2026-05-14",
    "templateId": "support-apo",
    "promptTemplate": "Classify the ticket.\n\nTicket: {{ticket}}",
    "evaluationSamples": [
        {"inputVariables": [{"ticket": "refund %d" % i}], "referenceResponse": "billing"}
        for i in range(4)
    ],
    "evaluationMetricLambdaArn": "arn:aws:lambda:us-west-2:123456789012:function:g",
}


def _file_session(objects):
    """A session whose S3 client serves ``objects`` ({uri: text}); others raise."""
    s3 = mock.Mock()

    def get_object(Bucket, Key):
        uri = "s3://%s/%s" % (Bucket, Key)
        if uri not in objects:
            raise RuntimeError("AccessDenied")
        return {"Body": mock.Mock(read=lambda: objects[uri].encode())}

    s3.get_object.side_effect = get_object
    return SimpleNamespace(
        boto_region_name="us-west-2",
        default_bucket=lambda: "b",
        account_id=lambda: "123456789012",
        boto_session=SimpleNamespace(client=lambda name, region_name=None: s3),
        sagemaker_client=mock.Mock(),
    )


def test_string_task_must_be_an_s3_uri():
    with pytest.raises(ValueError, match="s3:// URI of an APO input file"):
        _optimizer(task="/local/apo-input.jsonl")
    with pytest.raises(ValueError, match="s3:// URI"):
        _optimizer(task="s3://")


def test_offline_file_task_defers_the_checks_to_prepare(started):
    _optimizer(task=APO_FILE).optimize()
    ctx = started["ctx"]
    assert ctx.apo_input_file == APO_FILE and ctx.grader_spec is None
    assert ctx.prompt is None and ctx.dataset_source.train == []
    assert ctx.dataset_source.heldout == EVAL and ctx.reference_field == "response"


def test_readable_file_task_is_checked_and_names_the_prompt(started):
    rows = "\n".join(json.dumps(r) for r in EVAL)
    session = _file_session({APO_FILE: json.dumps(APO_DOC), "s3://b/eval.jsonl": rows})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _optimizer(
            task=APO_FILE,
            evaluation=_eval(dataset="s3://b/eval.jsonl"),
            sagemaker_session=session,
            _offline=False,
        ).optimize()
    ctx = started["ctx"]
    assert ctx.prompt.template == APO_DOC["promptTemplate"]
    assert ctx.prompt_variable == "ticket" and ctx.apo_input_file == APO_FILE


@pytest.mark.parametrize(
    "doc, evaluation, match",
    [
        (dict(APO_DOC, steeringCriteria=["x"]), None, "steeringCriteria"),
        (dict(APO_DOC, evaluationMetricLambdaArn=""), None, "exactly one grader kind"),
        (APO_DOC, [{"ticket": "late"}], "lacks response"),
        (APO_DOC, [{"ticket": "refund 0", "response": "billing"}], "appear in both"),
    ],
)
def test_readable_file_task_rule_violations_fail_before_starting(started, doc, evaluation, match):
    session = _file_session({APO_FILE: json.dumps(doc)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt = _optimizer(
            task=APO_FILE,
            evaluation=_eval(dataset=evaluation) if evaluation else None,
            sagemaker_session=session,
            _offline=False,
        )
        with pytest.raises(ValueError, match=match):
            opt.optimize()
    assert "ctx" not in started


def test_unreadable_file_task_is_left_to_prepare(started):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _optimizer(task=APO_FILE, sagemaker_session=_file_session({}), _offline=False).optimize()
    assert started["ctx"].prompt is None and started["ctx"].apo_input_file == APO_FILE


def test_file_task_survives_the_step_config(started):
    from sagemaker.train.prompt_optimization.job_mode import RunConfig

    _optimizer(task=APO_FILE).optimize()
    config = RunConfig.from_json(RunConfig.from_ctx(started["ctx"]).to_json())
    assert config.apo_input_file == APO_FILE and config.grader is None


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"temperature": 1.5}, ValueError, "temperature"),
        ({"max_tokens": 0}, ValueError, "max_tokens"),
        ({"task": _task(dataset=[{"ticket": str(i)} for i in range(101)])}, ValueError, "101"),
        ({"evaluation": _eval(dataset=OPT[:1])}, ValueError, "appear in both"),
        ({"evaluation": _eval(dataset=[{"other": 1}])}, ValueError, "lacks ticket"),
        (
            {"evaluation": _eval(leaderboard_arn=_OMIT), "project_id": None},
            ValueError,
            "may be omitted only when project_id",
        ),
        ({"task": _task(grader=None)}, NotImplementedError, "evaluation.criteria"),
    ],
)
def test_rule_violations_fail_before_any_create_call(started, kwargs, error, match):
    with pytest.raises(error, match=match):
        _optimizer(**kwargs).optimize()
    assert "ctx" not in started


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"candidate": "us.amazon.nova-lite-v1:0"}, "PromptOptimizationCandidate"),
        ({"task": object()}, "PromptOptimizationTask"),
        ({"evaluation": {"dataset": EVAL}}, "PromptOptimizationEvalConfig"),
        ({"tags": [{"Key": "a"}]}, "tags must be"),
        ({"project_id": " "}, "project_id must not be empty"),
    ],
)
def test_constructor_checks(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _optimizer(**kwargs)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown key 'apo_mock'; allowed keys: candidate"):
        _optimizer(apo_mock=True)


def test_optimize_prompt_is_not_exported():
    import sagemaker.train.prompt_optimization as po

    assert not hasattr(po, "optimize_prompt")


def test_no_evaluation_builds_no_eval_steps_and_no_heldout(started):
    _optimizer(evaluation=None).optimize()
    ctx = started["ctx"]
    assert ctx.eval_keys == [] and ctx.evaluation_criteria is None
    assert ctx.dataset_source.heldout == [] and ctx.dataset_source.require_heldout is False
    assert ctx.dataset_source.prepare().heldout_rows == []


def test_compare_false_evaluates_only_the_optimized_prompt(started):
    _optimizer(evaluation=_eval(compare_with_initial_prompt=False)).optimize()
    assert started["ctx"].eval_keys == ["optimized"]


def test_cleanup_after_run_false_reaches_the_run_context(started):
    cand = PromptOptimizationCandidate.from_hub_model(HUB, cleanup_after_run=False)
    _optimizer(candidate=cand).optimize()
    assert started["ctx"].cleanup_after_run is False


def test_model_package_candidate_maps_to_the_deploy_fields(started):
    pkg = "arn:aws:sagemaker:us-west-2:123456789012:model-package/g/1"
    cand = PromptOptimizationCandidate.from_model_package(pkg, instance_type="ml.g5.2xlarge")
    _optimizer(candidate=cand).optimize()
    ctx = started["ctx"]
    assert ctx.model == pkg and ctx.endpoint_name is None
    assert (ctx.deploy_instance_type, ctx.deploy_role) == ("ml.g5.2xlarge", ROLE)


# --- leaderboard_arn default / None (contract gap 3) ------------------------ #

PROJECT = {
    "ProjectArn": "arn:aws:sagemaker:us-west-2:123456789012:project/support-triage",
    "ProjectName": "support-triage",
    "ProjectId": "p-abc123",
}


def test_omitted_leaderboard_derives_the_name_when_the_field_is_absent(started):
    opt = _optimizer(evaluation=_eval(leaderboard_arn=_OMIT))
    seen = []
    opt._project_describer = lambda pid: seen.append(pid) or PROJECT
    with pytest.warns(UserWarning, match="no ProjectConfigDetails.LeaderboardArn"):
        opt.optimize()
    assert seen == ["support-triage"]
    assert started["ctx"].leaderboard_arn == (
        "arn:aws:sagemaker:us-west-2:123456789012:leaderboard/support-triage-p-abc123"
    )


NAMED_BOARD = "arn:aws:sagemaker:us-west-2:123456789012:leaderboard/user-named"


def test_omitted_leaderboard_reads_the_project_field_first(started):
    opt = _optimizer(evaluation=_eval(leaderboard_arn=_OMIT))
    project = dict(PROJECT, ProjectConfigDetails={"LeaderboardArn": NAMED_BOARD})
    opt._project_describer = lambda name: project
    opt.optimize()
    assert started["ctx"].leaderboard_arn == NAMED_BOARD


def test_a_project_id_is_resolved_to_its_name_before_describe(started):
    opt = _optimizer(evaluation=_eval(leaderboard_arn=_OMIT), project_id="p-abc123def4")
    opt._project_lister = lambda: [
        {"ProjectName": "other", "ProjectId": "p-zzzzzzzzzz"},
        {"ProjectName": "support-triage", "ProjectId": "p-abc123def4"},
    ]
    seen = []
    project = dict(PROJECT, ProjectConfigDetails={"LeaderboardArn": NAMED_BOARD})
    opt._project_describer = lambda name: seen.append(name) or project
    opt.optimize()
    assert seen == ["support-triage"]
    assert started["ctx"].leaderboard_arn == NAMED_BOARD


def test_an_unknown_project_id_names_the_fix(started):
    opt = _optimizer(evaluation=_eval(leaderboard_arn=_OMIT), project_id="p-abc123def4")
    opt._project_lister = lambda: [{"ProjectName": "other", "ProjectId": "p-zzzzzzzzzz"}]
    opt._project_describer = lambda name: pytest.fail("must not describe")
    with pytest.raises(ValueError, match="no project with ProjectId 'p-abc123def4'"):
        opt.optimize()
    assert "ctx" not in started


def test_omitted_leaderboard_names_the_fix_when_the_project_is_unreadable(started):
    opt = _optimizer(evaluation=_eval(leaderboard_arn=_OMIT))

    def boom(pid):
        raise RuntimeError("ResourceNotFound")

    opt._project_describer = boom
    with pytest.raises(ValueError, match="could not read project 'support-triage'"):
        opt.optimize()
    assert "ctx" not in started


def test_explicit_none_runs_the_evals_without_the_leaderboard_tag(started):
    from sagemaker.train.prompt_optimization.pipeline_graph import eval_tags

    with pytest.warns(UserWarning, match="no Leaderboard rows"):
        _optimizer(evaluation=_eval(leaderboard_arn=None)).optimize()
    ctx = started["ctx"]
    assert ctx.leaderboard_arn is None
    keys = [t["Key"] for t in eval_tags(ctx, "arn:prompt")]
    assert "sagemaker:leaderboard-arn" not in keys and "sagemaker:project-id" in keys


# --- refusals before the grader Lambda (BUG-1, P31) --------------------------- #

DEPLOYER = "sagemaker.train.prompt_optimization.grader_bridge.BedrockLambdaDeployer"
GRADER_FN = "arn:aws:lambda:us-west-2:123456789012:function:apo-grader-x"


def _live_session():
    """A non-offline session (so the grader Lambda deploy runs); every client a mock."""
    return SimpleNamespace(
        boto_region_name="us-west-2",
        default_bucket=lambda: "b",
        account_id=lambda: "123456789012",
        get_caller_identity_arn=lambda: ROLE,
        boto_session=SimpleNamespace(client=lambda *a, **k: mock.Mock()),
        sagemaker_client=mock.Mock(),
    )


def _code_grader_optimizer(**kw):
    args = dict(
        task=_task(grader=Grader(evaluator=_code("exact"))),
        sagemaker_session=_live_session(),
        _offline=False,
    )
    args.update(kw)
    return _optimizer(**args)


def _unknown_project_id(tmp_path):
    opt = _code_grader_optimizer(evaluation=_eval(leaderboard_arn=_OMIT), project_id="p-unknown01")
    opt._project_lister = lambda: []
    return opt, "could not read project 'p-unknown01'"


def _missing_local_dataset(tmp_path):
    path = str(tmp_path / "nope.jsonl")
    opt = _code_grader_optimizer(task=_task(dataset=path, grader=Grader(evaluator=_code("exact"))))
    return opt, "cannot read the dataset at %r" % path


def _project_without_a_board(tmp_path):
    opt = _code_grader_optimizer(evaluation=_eval(leaderboard_arn=_OMIT))
    opt._project_describer = lambda name: {"ProjectName": name}
    return opt, "returned no LeaderboardArn"


@pytest.mark.parametrize(
    "build", [_unknown_project_id, _missing_local_dataset, _project_without_a_board]
)
def test_refusals_after_grader_spec_create_nothing(started, tmp_path, build):
    opt, match = build(tmp_path)
    with mock.patch(DEPLOYER) as deployer:
        with pytest.raises(ValueError, match=re.escape(match)):
            opt.optimize()
    deployer.assert_not_called()
    assert opt.run_id is None and "ctx" not in started


def test_an_accepted_code_grader_request_deploys_its_lambda(started):
    # The control for the refusals above: the same request, accepted, deploys.
    with (
        mock.patch(DEPLOYER) as deployer,
        mock.patch("sagemaker.train.prompt_optimization.optimizer.run_plane"),
    ):
        deployer.return_value.deploy_wrapper.return_value = GRADER_FN
        _code_grader_optimizer().optimize()
    deployer.assert_any_call(ROLE, region="us-west-2")
    assert started["ctx"].grader_spec.lambda_arn == GRADER_FN


def test_missing_local_dataset_is_refused(started, tmp_path):
    path = str(tmp_path / "nope.jsonl")
    with pytest.raises(ValueError, match="cannot read the dataset"):
        _optimizer(task=_task(dataset=path)).optimize()
    assert "ctx" not in started


def test_a_code_grader_without_any_role_is_refused():
    opt = _optimizer(
        role=None,
        sagemaker_session=SimpleNamespace(boto_region_name="us-west-2"),
        _offline=False,
    )
    spec = SimpleNamespace(
        kind="code", function_name="apo-grader-x", lambda_arn=None, lambda_role=None
    )
    with mock.patch(DEPLOYER) as deployer:
        with pytest.raises(ValueError, match="needs a Lambda execution role"):
            opt._deploy_shared_grader(spec, "us-west-2")
    deployer.assert_not_called()


def test_a_missing_endpoint_is_refused_at_optimize(started):
    # C18: ListInferenceComponents returns [] for a missing endpoint, so optimize()
    # reads it with DescribeEndpoint and refuses before the run starts.
    from botocore.exceptions import ClientError

    cand = PromptOptimizationCandidate.from_endpoint("po-no-such-endpoint")
    session = _ic_session([])
    session.sagemaker_client.describe_endpoint.side_effect = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Could not find endpoint x."}},
        "DescribeEndpoint",
    )
    with pytest.raises(ValueError, match="endpoint 'po-no-such-endpoint' does not exist"):
        _optimizer(candidate=cand, sagemaker_session=session, _offline=False).optimize()
    assert "ctx" not in started


@pytest.mark.parametrize(
    "status, refused",
    [("Creating", True), ("Failed", True), ("InService", False), ("Updating", False)],
)
def test_an_endpoint_that_cannot_serve_is_refused_at_optimize(status, refused):
    opt = _optimizer(
        candidate=PromptOptimizationCandidate.from_endpoint("ep"),
        sagemaker_session=SimpleNamespace(boto_region_name="us-west-2"),
        _offline=False,
    )
    opt._endpoint_describer = lambda name: {"EndpointStatus": status}
    if refused:
        with pytest.raises(ValueError, match="endpoint 'ep' is %s" % status):
            opt._check_endpoint_exists()
    else:
        opt._check_endpoint_exists()


def test_the_endpoint_check_skips_on_other_errors(caplog):
    from botocore.exceptions import ClientError

    opt = _optimizer(
        candidate=PromptOptimizationCandidate.from_endpoint("ep"),
        sagemaker_session=SimpleNamespace(boto_region_name="us-west-2"),
        _offline=False,
    )

    def denied(name):
        raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "D")

    opt._endpoint_describer = denied
    opt._check_endpoint_exists()  # logged, not refused
    assert "not checked" in caplog.text


# --- with an evaluation, the project must exist (its id tags the eval jobs) ------ #
def _live(**kw):
    return _optimizer(
        sagemaker_session=SimpleNamespace(boto_region_name="us-west-2"), _offline=False, **kw
    )


def _describe_error(code, message):
    from botocore.exceptions import ClientError

    def describe(_name):
        raise ClientError({"Error": {"Code": code, "Message": message}}, "DescribeProject")

    return describe


def test_an_unknown_project_is_refused_when_evaluation_is_set():
    opt = _live()
    opt._project_describer = _describe_error(
        "ValidationException", "Project arn:...:project/support-triage does not exist."
    )
    with pytest.raises(ValueError, match="project 'support-triage' does not exist"):
        opt._check_project_exists()


def test_an_unknown_project_id_is_refused_when_evaluation_is_set():
    opt = _live(project_id="p-abcdef123456")
    opt._project_lister = lambda: []
    with pytest.raises(ValueError, match="no project with ProjectId 'p-abcdef123456'"):
        opt._check_project_exists()


def test_the_project_check_skips_on_other_errors_and_when_not_needed(caplog):
    opt = _live()
    opt._project_describer = _describe_error("AccessDeniedException", "not authorized")
    opt._check_project_exists()  # logged, not refused
    assert "not checked" in caplog.text
    seen = []
    skips = (_live(evaluation=None), _optimizer(), _live(evaluation=_eval(leaderboard_arn=_OMIT)))
    for skip in skips:
        skip._project_describer = seen.append
        skip._check_project_exists()
    assert seen == []  # no evaluation, offline, or the Leaderboard lookup reads it
    ok = _live()
    ok._project_describer = lambda name: {"ProjectName": name}
    ok._check_project_exists()
