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
"""Cross-field rules (S7)."""

import warnings
from types import SimpleNamespace
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import contract_rules
from sagemaker.train.prompt_optimization.candidate import PromptOptimizationCandidate as C
from sagemaker.train.prompt_optimization.contract_rules import (
    check_decoding,
    check_grader,
    check_inference_component,
    check_request,
    check_rows,
)
from sagemaker.train.prompt_optimization.grader import Grader
from sagemaker.train.prompt_optimization.task import PromptOptimizationTask

from .not_found import not_found_error

GRADER = Grader(rubric="Score 1 if correct")
ROWS = [{"ticket": "t%d" % i, "response": "billing"} for i in range(5)]


def _task(rows=ROWS, grader=GRADER):
    return PromptOptimizationTask("Classify: {{ticket}}", rows, grader=grader)


# --- decoding ----------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "512"])
def test_max_tokens_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="max_tokens must be an integer >= 1"):
        check_decoding(bad, None)


def test_low_max_tokens_warns_and_high_does_not():
    with pytest.warns(UserWarning, match="max_tokens=512"):
        check_decoding(512, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_decoding(4000, None)
        check_decoding(None, None)


@pytest.mark.parametrize("bad", [-0.1, 1.01, float("nan"), True, "0"])
def test_temperature_must_be_in_0_1(bad):
    with pytest.raises(ValueError, match="temperature must be a number in \\[0, 1\\]"):
        check_decoding(None, bad)


def test_temperature_bounds_are_inclusive():
    check_decoding(None, 0)
    check_decoding(None, 1.0)


# --- grader ------------------------------------------------------------------


def test_grader_required_and_must_be_a_grader():
    with pytest.raises(ValueError, match="task.grader is required"):
        check_grader(_task(grader=None), None)
    with pytest.raises(NotImplementedError, match="evaluation.criteria"):
        check_grader(_task(grader=None), object())
    task = _task()
    task.grader = "exact"
    with pytest.raises(ValueError, match="must be a Grader"):
        check_grader(task, None)
    assert check_grader(_task(), None) is GRADER


# --- rows --------------------------------------------------------------------


def test_more_than_100_rows_is_rejected_not_truncated():
    rows = [{"ticket": str(i)} for i in range(101)]
    with pytest.raises(ValueError, match="101 rows; APO takes at most 100"):
        check_rows(rows, None, ["ticket"])
    check_rows(rows[:100], None, ["ticket"])


def test_every_placeholder_in_every_row_of_both_datasets():
    with pytest.raises(ValueError, match="task.dataset row: row 1 lacks b"):
        check_rows([{"a": 1, "b": 2}, {"a": 1}], None, ["a", "b"])
    with pytest.raises(ValueError, match="evaluation.dataset row: row 0 lacks a"):
        check_rows([{"a": 1}], [{"b": 2}], ["a"])


def test_overlap_between_task_and_eval_rows_is_rejected():
    with pytest.raises(ValueError, match="1 row\\(s\\) appear in both"):
        check_rows(ROWS, [{"ticket": "t3", "response": "other"}], ["ticket"])
    check_rows(ROWS, [{"ticket": "new", "response": "billing"}], ["ticket"])


def test_overlap_ignores_case_and_spacing_and_names_examples():
    task = [{"ticket": "Refund my  order"}, {"ticket": "Where is it?"}]
    held_out = [{"ticket": "  refund my order\n"}, {"ticket": "something else"}]
    with pytest.raises(
        ValueError, match='1 row\\(s\\).*e\\.g\\. task row 0 \\["Refund my  order"\\]'
    ):
        check_rows(task, held_out, ["ticket"])
    check_rows(task, [{"ticket": "refund my orders"}], ["ticket"])


def test_unreadable_rows_skip_and_empty_rows_fail():
    check_rows(None, None, ["ticket"])
    with pytest.raises(ValueError, match="task.dataset has no rows"):
        check_rows([], None, ["ticket"])


# --- references (#14b) -------------------------------------------------------

CODE_GRADER = Grader(lambda_arn="arn:aws:lambda:us-west-2:123456789012:function:score")


def test_task_row_without_a_reference_is_refused():
    rows = [{"ticket": "t0", "response": "a"}, {"ticket": "t1"}, {"ticket": "t2"}]
    with pytest.raises(ValueError, match="gold answer .*'response'.*: row 1, row 2\\. Fill"):
        check_rows(rows, None, ["ticket"], reference_field="response")


@pytest.mark.parametrize("blank", ["", "   ", None])
def test_task_row_with_an_empty_reference_is_refused(blank):
    rows = [{"ticket": "t0", "label": blank}]
    with pytest.raises(ValueError, match="column 'label'.*: row 0\\."):
        check_rows(rows, None, ["ticket"], reference_field="label")


def test_messages_rows_take_the_reference_from_the_assistant_turn_or_reference_answer():
    turns = [{"role": "user", "content": "Capital of France?"}]
    with_assistant = {"messages": turns + [{"role": "assistant", "content": "Paris"}]}
    nova = {"messages": turns, "reference_answer": "Paris"}
    check_rows([with_assistant, nova], None, ["question"], reference_field="response")
    with pytest.raises(ValueError, match="row 0\\."):
        check_rows([{"messages": turns}], None, ["question"], reference_field="response")


def test_messages_rows_overlap_on_their_user_turn():
    row = {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a"}]}
    other = {"messages": [{"role": "user", "content": "q2"}]}
    check_rows([row], [other], ["question"])
    with pytest.raises(ValueError, match="1 row\\(s\\) appear in both"):
        check_rows([row], [dict(row)], ["question"])


def test_check_request_needs_references_only_for_a_grader_that_reads_them():
    rows = [{"ticket": "t0"}]
    with pytest.raises(ValueError, match="gold answer"):
        check_request(
            C.from_bedrock_model("m"), _task(rows, CODE_GRADER), None, None, None, task_rows=rows
        )
    # a judge rubric may grade the response alone
    check_request(C.from_bedrock_model("m"), _task(rows), None, None, None, task_rows=rows)


def test_grader_needs_reference_by_form():
    assert contract_rules.grader_needs_reference(CODE_GRADER)
    assert not contract_rules.grader_needs_reference(GRADER)
    hub = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/h/JsonDoc/e/1"
    assert not contract_rules.grader_needs_reference(Grader(evaluator=hub))


# --- inference components ---------------------------------------------------------


def test_several_components_need_one_named():
    lister = lambda name: ["a", "b"]  # noqa: E731
    with pytest.raises(ValueError, match="hosts 2 inference components \\(a, b\\)"):
        check_inference_component(C.from_endpoint("ep"), lister)
    check_inference_component(C.from_endpoint("ep", inference_component="a"), lister)
    with pytest.raises(ValueError, match="no inference component 'c'"):
        check_inference_component(C.from_endpoint("ep", inference_component="c"), lister)


@pytest.mark.parametrize("names, word", [(["only"], "one"), ([], "no")])
def test_one_or_no_component_refuses_a_named_one(names, word):
    with pytest.raises(ValueError, match="hosts %s inference component" % word):
        check_inference_component(
            C.from_endpoint("ep", inference_component="only"), lambda name: names
        )
    check_inference_component(C.from_endpoint("ep"), lambda name: names)


def test_component_rule_skips_without_a_lister_or_for_other_kinds():
    check_inference_component(C.from_endpoint("ep", inference_component="x"), None)
    check_inference_component(C.from_bedrock_model("m"), lambda name: 1 / 0)


# --- all together ---------------------------------------------------------------


def test_check_request_runs_every_rule():
    cand = C.from_bedrock_model("us.amazon.nova-lite-v1:0")
    check_request(cand, _task(), None, None, 0.0, task_rows=ROWS)
    with pytest.raises(ValueError, match="PromptOptimizationCandidate"):
        check_request("us.amazon.nova-lite-v1:0", _task(), None, None, None)
    with pytest.raises(ValueError, match="temperature"):
        check_request(cand, _task(), None, None, 2)
    with pytest.raises(ValueError, match="appear in both"):
        check_request(cand, _task(), None, None, None, task_rows=ROWS, eval_rows=ROWS[:1])


# --- task as an APO input file (S15) ----------------------------------------------

import json  # noqa: E402

from sagemaker.train.prompt_optimization.contract_rules import (  # noqa: E402
    apo_file_rows,
    check_apo_file,
    check_file_eval_rows,
    sample_inputs,
)

LAMBDA = "arn:aws:lambda:us-west-2:123456789012:function:grader"


def apo_doc(**kw):
    doc = {
        "version": "bedrock-2026-05-14",
        "templateId": "support-apo",
        "promptTemplate": "Classify: {{ticket}} for {{team}}",
        "evaluationSamples": [
            {"inputVariables": [{"ticket": "t%d" % i}, {"team": "x"}], "referenceResponse": "b"}
            for i in range(3)
        ],
        "evaluationMetricLambdaArn": LAMBDA,
    }
    doc.update(kw)
    return {k: v for k, v in doc.items() if v is not None}


def apo_text(**kw):
    return json.dumps(apo_doc(**kw)) + "\n"


def test_a_valid_apo_file_returns_its_document():
    doc = check_apo_file(apo_text())
    assert doc["templateId"] == "support-apo"
    assert apo_file_rows(doc)[0] == {"ticket": "t0", "team": "x"}
    assert sample_inputs({"inputVariables": {"a": 1}}) == {"a": 1}


@pytest.mark.parametrize(
    "text, match",
    [
        (apo_text() + apo_text(), "exactly one line .* it has 2"),
        ("", "it has 0"),
        ("{not json", "not JSON"),
        ("[1]", "one JSON object"),
        (apo_text(templateId=""), "no templateId"),
        (apo_text(promptTemplate=" "), "no promptTemplate"),
        (apo_text(evaluationSamples=[]), "no evaluationSamples"),
        (
            apo_text(evaluationSamples=[{"inputVariables": [{"ticket": "t", "team": "x"}]}] * 101),
            "101 evaluationSamples; APO takes at most 100",
        ),
        (
            apo_text(evaluationSamples=[{"inputVariables": [{"ticket": "t"}]}]),
            "sample 0 lacks team",
        ),
        (apo_text(evaluationMetricLambdaArn=None), "exactly one grader kind .* none"),
        (
            apo_text(customLLMJConfig={"judge": "x"}),
            "evaluationMetricLambdaArn and customLLMJConfig",
        ),
        (apo_text(steeringCriteria=["be terse"]), "steeringCriteria beside its grader"),
    ],
)
def test_apo_file_rules(text, match):
    with pytest.raises(ValueError, match=match):
        check_apo_file(text, "s3://b/in.jsonl")


def test_judge_config_alone_is_one_grader_kind():
    check_apo_file(apo_text(evaluationMetricLambdaArn=None, customLLMJConfig={"j": 1}))


def test_eval_rows_need_the_file_placeholders_and_the_reference():
    check_file_eval_rows(None, ["ticket"], "response")
    check_file_eval_rows([{"ticket": "a", "response": "b"}], ["ticket"], "response")
    with pytest.raises(ValueError, match="row 0 lacks response"):
        check_file_eval_rows([{"ticket": "a"}], ["ticket"], "response")
    with pytest.raises(ValueError, match="no rows"):
        check_file_eval_rows([], ["ticket"], "response")


def test_check_request_on_a_file_task_checks_eval_rows_and_overlap():
    cand = C.from_bedrock_model("us.amazon.nova-lite-v1:0")
    doc = apo_doc()
    good = [{"ticket": "new", "team": "x", "response": "b"}]
    check_request(cand, "s3://b/in.jsonl", None, None, None, eval_rows=good, apo_doc=doc)
    check_request(cand, "s3://b/in.jsonl", None, None, None, eval_rows=[{}], apo_doc=None)
    bad = [{"ticket": "a"}]
    with pytest.raises(ValueError, match="lacks team, response"):
        check_request(cand, "s3://b/in.jsonl", None, None, None, eval_rows=bad, apo_doc=doc)
    leak = [{"ticket": "t0", "team": "x", "response": "b"}]
    with pytest.raises(ValueError, match="appear in both"):
        check_request(cand, "s3://b/in.jsonl", None, None, None, eval_rows=leak, apo_doc=doc)


# --- gated hub model EULA (contract gap 1) --------------------------------- #

GATED_HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/meta-llama/2.0.0"


def _eula_doc(top=None, config=None):
    doc = {"HostingEulaUri": top}
    if config:
        doc["InferenceConfigComponents"] = {"tgi": {"HostingEulaUri": config}}
    return doc


@pytest.mark.parametrize(
    "doc", [_eula_doc("s3://jumpstart/eula.txt"), _eula_doc(None, "s3://jumpstart/eula.txt")]
)
def test_a_gated_hub_model_without_accept_eula_is_refused(doc):
    from sagemaker.train.prompt_optimization.contract_rules import check_eula

    with pytest.raises(ValueError, match="meta-llama.*accept_eula=True"):
        check_eula(C.from_hub_model(GATED_HUB), lambda arn: doc)


def test_eula_check_passes_accepted_ungated_offline_and_non_hub():
    from sagemaker.train.prompt_optimization.contract_rules import check_eula

    gated = lambda arn: _eula_doc("s3://jumpstart/eula.txt")  # noqa: E731
    check_eula(C.from_hub_model(GATED_HUB, accept_eula=True), gated)
    check_eula(C.from_hub_model(GATED_HUB), lambda arn: _eula_doc())
    check_eula(C.from_hub_model(GATED_HUB), None)  # offline: skipped
    check_eula(C.from_bedrock_model("us.amazon.nova-lite-v1:0"), gated)


def test_eula_check_skips_an_unreadable_hub_document(caplog):
    from sagemaker.train.prompt_optimization.contract_rules import check_eula

    def boom(arn):
        raise RuntimeError("AccessDenied")

    check_eula(C.from_hub_model(GATED_HUB), boom)
    assert "EULA not checked" in caplog.text


def test_optimize_reads_the_gate_from_describe_hub_content():
    import json
    from unittest import mock

    from sagemaker.train.prompt_optimization import PromptOptimizer

    session = mock.MagicMock()
    session.sagemaker_client.describe_hub_content.return_value = {
        "HubContentDocument": json.dumps(_eula_doc("s3://jumpstart/eula.txt"))
    }
    opt = PromptOptimizer(
        candidate=C.from_hub_model(GATED_HUB),
        task=PromptOptimizationTask(prompt="T: {{ticket}}", dataset=ROWS, grader=GRADER),
        project_id="p",
        sagemaker_session=session,
    )
    read = opt._hub_document_reader()
    assert read(GATED_HUB)["HostingEulaUri"] == "s3://jumpstart/eula.txt"
    session.sagemaker_client.describe_hub_content.assert_called_once_with(
        HubName="SageMakerPublicHub",
        HubContentType="Model",
        HubContentName="meta-llama",
        HubContentVersion="2.0.0",
    )
    opt._offline = True
    assert opt._hub_document_reader() is None


# --- held-out criteria must exist (refused at optimize(), not at the eval steps) --- #
_CRITERIA = "arn:aws:sagemaker:us-west-2:111122223333:hub-content/my-hub/JsonDoc/bar/1.0.0"


def _eval_with(criteria=_CRITERIA):
    from sagemaker.train.prompt_optimization import PromptOptimizationEvalConfig

    return PromptOptimizationEvalConfig(
        dataset=[{"q": "x", "response": "y"}], criteria=criteria, leaderboard_arn=None
    )


def test_parse_hub_content_arn():
    assert contract_rules.parse_hub_content_arn(_CRITERIA) == {
        "hub": "my-hub",
        "type": "JsonDoc",
        "name": "bar",
        "version": "1.0.0",
    }
    assert contract_rules.parse_hub_content_arn("arn:aws:sagemaker:us-west-2:1:endpoint/e") is None


def test_check_criteria_describes_the_named_content():
    seen = {}
    contract_rules.check_criteria(_eval_with(), lambda **kw: seen.update(kw) or {})
    assert seen == {
        "HubName": "my-hub",
        "HubContentType": "JsonDoc",
        "HubContentName": "bar",
        "HubContentVersion": "1.0.0",
    }


@pytest.mark.parametrize(
    "error",
    [
        not_found_error("hub content bar", code="ResourceNotFound"),
        not_found_error("hub content bar"),  # ValidationException "Could not find ..."
    ],
)
def test_check_criteria_refuses_missing_content(error):
    def describe(**_kw):
        raise error

    with pytest.raises(ValueError, match="evaluation criteria .* does not exist"):
        contract_rules.check_criteria(_eval_with(), describe)


def test_check_criteria_does_not_refuse_an_unrelated_validation_error(caplog):
    from botocore.exceptions import ClientError

    def describe(**_kw):
        raise ClientError(
            {"Error": {"Code": "ValidationException", "Message": "bad version"}}, "Describe"
        )

    contract_rules.check_criteria(_eval_with(), describe)  # logged, not refused
    assert "not checked" in caplog.text


def test_optimize_checks_the_criteria_with_describe_hub_content():
    from unittest import mock

    from sagemaker.train.prompt_optimization import PromptOptimizer

    session = mock.MagicMock()
    opt = PromptOptimizer(
        candidate=C.from_bedrock_model("us.amazon.nova-micro-v1:0"),
        task=PromptOptimizationTask(prompt="T: {{ticket}}", dataset=ROWS, grader=GRADER),
        evaluation=_eval_with(),
        project_id="p",
        sagemaker_session=session,
    )
    describe = opt._criteria_describer()
    describe(HubName="my-hub")
    session.sagemaker_client.describe_hub_content.assert_called_once_with(HubName="my-hub")
    assert (
        opt.__class__(
            candidate=opt.candidate, task=opt.task, project_id="p", sagemaker_session=session
        )._criteria_describer()
        is None
    )  # no evaluation, nothing to check


def test_check_criteria_skips_on_other_errors_and_offline(caplog):
    class Denied(Exception):
        response = {"Error": {"Code": "AccessDeniedException", "Message": "no"}}

    def describe(**_kw):
        raise Denied("not authorized")

    contract_rules.check_criteria(_eval_with(), describe)  # logged, not refused
    assert "not checked" in caplog.text
    contract_rules.check_criteria(_eval_with(), None)  # offline
    contract_rules.check_criteria(None, describe)  # no evaluation


def test_check_criteria_refuses_a_hub_content_arn_without_all_four_parts():
    short = "arn:aws:sagemaker:us-west-2:111122223333:hub-content/my-hub/JsonDoc/bar"
    called = []
    with pytest.raises(ValueError, match="not a full hub-content ARN"):
        contract_rules.check_criteria(_eval_with(short), lambda **kw: called.append(kw))
    assert called == []  # refused before any read


# --- hosting_config_name ----------------------------------------------------- #


def _hosting_specs(configs=None):
    """JumpStart-spec stand-in: ``configs`` maps a name to its supported instances."""
    configs = {"lmi": ["ml.g5.2xlarge", "ml.g6.2xlarge"]} if configs is None else configs
    return SimpleNamespace(
        inference_configs=SimpleNamespace(
            configs={
                name: SimpleNamespace(
                    resolved_config={"supported_inference_instance_types": list(types)}
                )
                for name, types in configs.items()
            }
        )
    )


def test_an_unknown_hosting_config_name_is_refused_with_the_valid_names():
    from sagemaker.train.prompt_optimization.contract_rules import check_hosting_config

    candidate = C.from_hub_model(GATED_HUB, hosting_config_name="nope")
    specs = _hosting_specs({"lmi": ["ml.g5.2xlarge"], "tgi": ["ml.g5.2xlarge"]})
    with pytest.raises(ValueError, match=r"no hosting config 'nope'.*lmi, tgi"):
        check_hosting_config(candidate, lambda arn: specs)


def test_a_model_without_hosting_configs_refuses_any_name():
    from sagemaker.train.prompt_optimization.contract_rules import check_hosting_config

    candidate = C.from_hub_model(GATED_HUB, hosting_config_name="lmi")
    with pytest.raises(ValueError, match=r"no hosting config 'lmi'.*no named hosting configs"):
        check_hosting_config(candidate, lambda arn: _hosting_specs({}))


def test_an_instance_type_the_named_config_lacks_is_refused_with_its_supported_types():
    from sagemaker.train.prompt_optimization.contract_rules import check_hosting_config

    candidate = C.from_hub_model(
        GATED_HUB, hosting_config_name="lmi", instance_type="ml.p4d.24xlarge"
    )
    with pytest.raises(ValueError, match=r"does not support.*ml.p4d.24xlarge.*ml.g5.2xlarge"):
        check_hosting_config(candidate, lambda arn: _hosting_specs())


def test_hosting_config_passes_for_a_valid_name_default_instance_none_offline_and_non_hub():
    from sagemaker.train.prompt_optimization.contract_rules import check_hosting_config

    specs = lambda arn: _hosting_specs()  # noqa: E731
    check_hosting_config(C.from_hub_model(GATED_HUB, hosting_config_name="lmi"), specs)
    check_hosting_config(
        C.from_hub_model(GATED_HUB, hosting_config_name="lmi", instance_type="ml.g6.2xlarge"),
        specs,
    )
    # No name: nothing is read, even with a reader that would raise.
    check_hosting_config(C.from_hub_model(GATED_HUB), mock.Mock(side_effect=AssertionError))
    # Offline: no reader, skipped.
    check_hosting_config(C.from_hub_model(GATED_HUB, hosting_config_name="nope"), None)
    check_hosting_config(C.from_bedrock_model("us.amazon.nova-lite-v1:0"), specs)


def test_hosting_config_check_refuses_when_specs_are_unreadable():
    from sagemaker.train.prompt_optimization.contract_rules import check_hosting_config

    def boom(arn):
        raise RuntimeError("AccessDenied")

    with pytest.raises(ValueError, match="could not read the hosting configs.*AccessDenied") as e:
        check_hosting_config(C.from_hub_model(GATED_HUB, hosting_config_name="lmi"), boom)
    assert e.value.telemetry_rule == "hosting_config.unreadable"
    # No name: the unreadable reader is never called.
    check_hosting_config(C.from_hub_model(GATED_HUB), boom)
