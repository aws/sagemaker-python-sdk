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
"""Prompt-optimization telemetry: optimize() dimensions and failure rule ids."""

from unittest import mock

import pytest

from sagemaker.core.telemetry.telemetry_logging import (
    FEATURE_TO_CODE,
    _extract_telemetry_params,
)
from sagemaker.train.prompt_optimization import (
    Grader,
    PromptOptimizationCandidate,
    PromptOptimizationEvalConfig,
    PromptOptimizationTask,
    PromptOptimizer,
)
from sagemaker.train.prompt_optimization import telemetry
from sagemaker.train.prompt_optimization.contract_keys import reject_unknown
from sagemaker.train.prompt_optimization.contract_rules import check_decoding, check_rows

CRITERIA = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/hub/JsonDoc/criteria/1.0.0"
ROLE = "arn:aws:iam::123456789012:role/pipe"
OPT = [{"ticket": "refund %d" % i, "response": "billing"} for i in range(4)]
EVAL = [{"ticket": "late box %d" % i, "response": "shipping"} for i in range(2)]
PROMPT = "Classify the ticket.\n\nTicket: {{ticket}}"


def _optimizer(**kw):
    args = dict(
        candidate=PromptOptimizationCandidate.from_bedrock_model("us.amazon.nova-lite-v1:0"),
        task=PromptOptimizationTask(prompt=PROMPT, dataset=OPT, grader=Grader(rubric="Score 1")),
        evaluation=PromptOptimizationEvalConfig(dataset=EVAL, criteria=CRITERIA),
        project_id="support-triage",
        role=ROLE,
        _offline=True,
    )
    args.update(kw)
    return PromptOptimizer(**args)


def _rule(excinfo):
    return getattr(excinfo.value, "telemetry_rule", None)


# --- rule ids ------------------------------------------------------------------ #
def test_fail_keeps_the_message_and_type_and_adds_the_rule():
    exc = telemetry.fail("rows.overlap", "[PySDK Error] boom")
    assert isinstance(exc, ValueError)
    assert str(exc) == "[PySDK Error] boom"
    assert exc.telemetry_rule == "rows.overlap"


@pytest.mark.parametrize(
    "task_rows, eval_rows, reference, rule",
    [
        ([], None, None, "rows.empty"),
        ([{"other": 1}], None, None, "rows.missing_placeholder"),
        ([{"ticket": str(i)} for i in range(101)], None, None, "rows.too_many"),
        ([{"ticket": "a", "response": ""}], None, "response", "rows.missing_reference"),
        ([{"ticket": "Same"}], [{"ticket": "same "}], None, "rows.overlap"),
    ],
)
def test_check_rows_refusals_carry_a_specific_rule(task_rows, eval_rows, reference, rule):
    with pytest.raises(ValueError) as excinfo:
        check_rows(task_rows, eval_rows, ["ticket"], reference)
    assert _rule(excinfo) == rule


def test_a_check_without_a_specific_rule_is_tagged_with_its_function():
    with pytest.raises(ValueError) as excinfo:
        check_decoding(0, None)
    assert _rule(excinfo) == "decoding"


def test_unknown_keys_are_tagged():
    with pytest.raises(ValueError) as excinfo:
        reject_unknown("Owner", {"bogus": 1}, lambda a: None)
    assert _rule(excinfo) == "unknown_key"


# --- constructor failure events ------------------------------------------------ #
def test_a_refused_constructor_sends_one_failure_event():
    with pytest.raises(ValueError) as excinfo:
        Grader()
    telemetry.send_failure.assert_called_once()
    func_name, exc, _ = telemetry.send_failure.call_args.args
    assert func_name == "Grader.__init__"
    assert exc is excinfo.value
    assert _rule(excinfo) == "grader.init"


def test_a_nested_constructor_failure_is_counted_once_by_the_outer_call():
    with pytest.raises(ValueError) as excinfo:
        PromptOptimizationCandidate.from_hub_model("not-an-arn")
    telemetry.send_failure.assert_called_once()
    assert telemetry.send_failure.call_args.args[0] == (
        "PromptOptimizationCandidate.from_hub_model"
    )
    assert _rule(excinfo)


def test_a_specific_rule_is_not_overwritten_by_the_constructor_rule():
    with pytest.raises(ValueError) as excinfo:
        PromptOptimizationTask(prompt=PROMPT, dataset=OPT, bogus=1)
    assert _rule(excinfo) == "unknown_key"


def test_a_valid_constructor_sends_nothing():
    _optimizer()
    telemetry.send_failure.assert_not_called()


def test_an_offline_optimizer_sends_nothing_when_refused():
    with pytest.raises(ValueError):
        _optimizer(project_id="  ")
    telemetry.send_failure.assert_not_called()


def test_an_online_optimizer_refusal_passes_the_callers_session():
    session = mock.Mock()
    with pytest.raises(ValueError):
        _optimizer(project_id="  ", _offline=False, sagemaker_session=session)
    func_name, _, sent_session = telemetry.send_failure.call_args.args
    assert func_name == "PromptOptimizer.__init__"
    assert sent_session is session


# --- optimize() dimensions ----------------------------------------------------- #
def test_optimize_dimensions():
    extra = _extract_telemetry_params(_optimizer(), {}, telemetry.APO_TELEMETRY_PARAMS)
    for part in (
        "&x-candidateKind=bedrock",
        "&x-candidateModelId=us.amazon.nova-lite-v1%3A0",
        "&x-candidateHasIc=False",
        "&x-taskType=task",
        "&x-datasetSource=inline",
        "&x-rowBucket=le10",
        "&x-placeholderCount=1",
        "&x-graderForm=rubric",
        "&x-graderCount=1",
        "&x-graderHasJudge=False",
        "&x-evalMode=both",
        "&x-evalHasMlflow=False",
        "&x-hasMaxTokens=false",
        "&x-hasProjectId=true",
        "&x-hasRole=true",
    ):
        assert part in extra
    assert "refund" not in extra and "Classify" not in extra


def test_endpoint_names_are_not_sent():
    candidate = PromptOptimizationCandidate.from_endpoint("my-private-endpoint")
    extra = _extract_telemetry_params(
        _optimizer(candidate=candidate), {}, telemetry.APO_TELEMETRY_PARAMS
    )
    assert "x-candidateKind=endpoint" in extra
    assert "my-private-endpoint" not in extra


@pytest.mark.parametrize(
    "factory, identifier, expected",
    [
        (
            "from_hub_model",
            "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/qwen3-06b/1.0.0",
            "qwen3-06b",
        ),
        (
            "from_hub_model",
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/my-hub/Model/secret-model/1.0.0",
            None,
        ),
        ("from_bedrock_model", "us.amazon.nova-micro-v1:0", "us.amazon.nova-micro-v1%3A0"),
        (
            "from_bedrock_model",
            "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-lite-v1:0",
            "amazon.nova-lite-v1%3A0",
        ),
        (
            "from_bedrock_model",
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc",
            None,
        ),
    ],
)
def test_only_public_model_ids_are_sent(factory, identifier, expected):
    candidate = getattr(PromptOptimizationCandidate, factory)(identifier)
    assert _optimizer(candidate=candidate)._candidate_model_id() == expected


@pytest.mark.parametrize(
    "dataset, expected",
    [
        ([{}], "inline"),
        ("s3://b/k.jsonl", "s3"),
        ("arn:aws:sagemaker:us-west-2:1:hub-content/h/DataSet/d/1", "dataset_arn"),
        ("rows.jsonl", "local"),
        (mock.Mock(spec=["arn"], arn="arn:x"), "dataset_arn"),
    ],
)
def test_dataset_source(dataset, expected):
    assert telemetry.dataset_source(dataset) == expected


@pytest.mark.parametrize(
    "count, expected",
    [(None, "unknown"), (10, "le10"), (11, "le50"), (100, "le100"), (101, "gt100")],
)
def test_row_bucket(count, expected):
    assert telemetry.row_bucket(count) == expected


# --- optimize() events ---------------------------------------------------------- #
class PromptOptimizationRun:  # the name get_resource_arn maps to execution_arn
    execution_arn = "arn:aws:sagemaker:us-west-2:123456789012:pipeline/p/execution/x"


@pytest.fixture
def online():
    optimizer = _optimizer()
    optimizer._offline = False
    optimizer.sagemaker_session = mock.Mock()
    with (
        mock.patch(
            "sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config",
            return_value=False,
        ),
        mock.patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send,
    ):
        yield optimizer, send


def test_optimize_success_event_carries_the_execution_arn(online):
    optimizer, send = online
    with mock.patch.object(PromptOptimizer, "_optimize", return_value=PromptOptimizationRun()):
        optimizer.optimize()
    status, features, _, reason, _, extra = send.call_args.args
    assert status == 1
    assert features[0] == FEATURE_TO_CODE["PROMPT_OPTIMIZATION"] == 24
    assert reason is None
    assert extra.startswith("PromptOptimizer.optimize&")
    assert "&x-resourceArn=" + PromptOptimizationRun.execution_arn in extra
    assert "&x-graderForm=rubric" in extra


def test_optimize_failure_sends_the_rule_id_not_the_message(online):
    optimizer, send = online
    refusal = telemetry.fail("rows.overlap", "[PySDK Error] task row 0 ['refund 0'] is held out")
    with mock.patch.object(PromptOptimizer, "_optimize", side_effect=refusal):
        with pytest.raises(ValueError, match="held out"):
            optimizer.optimize()
    send.assert_called_once()
    status, _, _, reason, failure_type, extra = send.call_args.args
    assert status == 0
    assert reason == "rows.overlap"
    assert failure_type == "ValueError"
    assert "refund" not in extra and "x-errorCategory=validation_error" in extra
    telemetry.send_failure.assert_not_called()


def test_a_constructor_failure_inside_optimize_is_not_sent_twice(online):
    optimizer, send = online
    with mock.patch.object(PromptOptimizer, "_optimize", side_effect=lambda: Grader()):
        with pytest.raises(ValueError):
            optimizer.optimize()
    send.assert_called_once()
    assert send.call_args.args[3] == "grader.init"
    telemetry.send_failure.assert_not_called()


def test_offline_optimize_sends_nothing():
    optimizer = _optimizer()
    with (
        mock.patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send,
        mock.patch.object(PromptOptimizer, "_optimize", return_value=None),
    ):
        optimizer.optimize()
    send.assert_not_called()


# --- PromptOptimizationRun methods ------------------------------------------------ #
from types import SimpleNamespace  # noqa: E402

from sagemaker.train.prompt_optimization import job_runner  # noqa: E402
from sagemaker.train.prompt_optimization.run import (  # noqa: E402
    PromptOptimizationFailed,
    PromptOptimizationRun as _Run,
)

EXEC = "arn:aws:sagemaker:us-west-2:123456789012:pipeline/p/execution/x"


@pytest.mark.parametrize(
    "step, rule",
    [
        ("EvaluateOptimized", "run.failed.EvaluateOptimized"),
        ("Prepare", "run.failed.Prepare"),
        (None, "run.failed.execution"),
        ("bad step/<x>", "run.failed.badstepx"),
    ],
)
def test_a_failed_run_carries_the_step_as_its_rule(step, rule):
    assert PromptOptimizationFailed(step, "secret reason", EXEC).telemetry_rule == rule


@pytest.fixture
def sends():
    with (
        mock.patch(
            "sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config",
            return_value=False,
        ),
        mock.patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send,
    ):
        yield send


def _run(offline=False):
    ctx = SimpleNamespace(offline=offline, sagemaker_session=mock.Mock())
    return _Run(ctx, mock.Mock(status=None), orchestrator=mock.Mock(execution_arn=EXEC))


def _events(send):
    return [call.args for call in send.call_args_list]


def test_a_run_method_sends_one_event_on_the_callers_session(sends):
    run = _run()
    run.start()
    (event,) = _events(sends)
    status, features, session, _, _, extra = event
    assert status == 1 and features[0] == 24
    assert session is run.sagemaker_session
    assert extra.startswith("PromptOptimizationRun.start&")
    assert "&x-pipelineMode=False" in extra
    assert "&x-executionArn=" + EXEC in extra


def test_wait_that_starts_the_run_sends_only_the_wait_event(sends):
    run = _run()
    run.wait(timeout=5)
    (event,) = _events(sends)
    assert event[5].startswith("PromptOptimizationRun.wait&")
    assert "&x-hasTimeout=true" in event[5]
    assert "&x-hasReleaseOnFailure=false" in event[5]


def test_a_failed_run_sends_the_step_not_the_reason(sends):
    run = _run()
    run._orchestrator.execute.side_effect = PromptOptimizationFailed(
        "Prepare", "row 'secret' was bad", EXEC
    )
    with pytest.raises(PromptOptimizationFailed):
        run.resume()  # calls retry(): one event, from resume
    (event,) = _events(sends)
    assert event[0] == 0
    assert event[3] == "run.failed.Prepare"
    assert event[5].startswith("PromptOptimizationRun.resume&")
    assert "secret" not in event[5]


def test_attach_reports_the_execution_arn(sends):
    run = _Run.attach(
        EXEC, orchestrator=mock.Mock(execution_arn=EXEC), sagemaker_session=mock.Mock()
    )
    assert isinstance(run, _Run)
    (event,) = _events(sends)
    assert event[5].startswith("PromptOptimizationRun.attach&")
    assert "&x-resourceArn=" + EXEC in event[5]


def test_an_offline_run_sends_nothing(sends):
    _run(offline=True).start()
    sends.assert_not_called()


def test_a_step_container_sends_nothing(sends):
    with mock.patch.object(job_runner, "parse_cli", side_effect=SystemExit(2)):
        with pytest.raises(SystemExit):
            job_runner.cli(["--bogus"])
    _run().start()
    sends.assert_not_called()
    with pytest.raises(ValueError):
        Grader()
    telemetry.send_failure.assert_not_called()


def test_optimize_starting_the_run_sends_only_the_optimize_event(online):
    optimizer, send = online
    with mock.patch.object(PromptOptimizer, "build_run", return_value=_run()):
        optimizer.optimize()
    (event,) = _events(send)
    assert event[5].startswith("PromptOptimizer.optimize&")


# --- optimize_prompt ------------------------------------------------------------- #
from sagemaker.train.prompt_optimization import api  # noqa: E402

PUBLIC_HUB = (
    "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"
    "huggingface-reasoning-qwen3-06b/1.0.0"
)


@pytest.fixture
def no_aws():
    """optimize_prompt with its account lookup and real backends stubbed out."""
    with (
        mock.patch.object(api, "_resolve_region_account", return_value=("us-west-2", "0")),
        mock.patch.object(api, "_build_real_backends", return_value={}),
        mock.patch.object(api, "PromptOptimizationRun", return_value=mock.Mock()),
    ):
        yield


def _optimize_prompt_events(sends, **kw):
    api.optimize_prompt(**kw)
    return _events(sends)


def test_a_direct_optimize_prompt_call_sends_one_event(sends, no_aws):
    session = mock.Mock()
    (event,) = _optimize_prompt_events(
        sends,
        project_name="p",
        model=PUBLIC_HUB,
        prompt="Answer {{query}}",
        max_tokens=4096,
        apo_mock=True,
        role="arn:aws:iam::123456789012:role/r",
        sagemaker_session=session,
    )
    status, features, sent_session, _, _, extra = event
    assert status == 1 and features[0] == 24
    assert sent_session is session
    assert extra.startswith("optimize_prompt&")
    for field in (
        "&x-targetKind=hub",
        "&x-modelId=huggingface-reasoning-qwen3-06b",
        "&x-hasInferenceComponent=false",
        "&x-graderKind=default",
        "&x-orchestratorMode=default",
        "&x-apoMock=True",
        "&x-customPromptVariable=False",
        "&x-hasMaxTokens=true",
        "&x-hasTemperature=false",
    ):
        assert field in extra
    assert "Answer" not in extra and "123456789012" not in extra


def test_optimize_prompt_sends_no_endpoint_or_private_names(sends, no_aws):
    (event,) = _optimize_prompt_events(
        sends,
        project_name="secret-project",
        model="arn:aws:sagemaker:us-west-2:123456789012:hub-content/MyHub/Model/my-model/1.0.0",
        endpoint="my-private-endpoint",
        inference_component="my-ic",
        sagemaker_session=mock.Mock(),
    )
    extra = event[5]
    assert "&x-targetKind=endpoint" in extra
    assert "&x-hasInferenceComponent=true" in extra
    assert "x-modelId" not in extra
    for private in ("secret-project", "my-private-endpoint", "my-ic", "MyHub", "my-model"):
        assert private not in extra


def test_an_optimize_prompt_refusal_sends_only_the_error_type(sends):
    with pytest.raises(ValueError, match="optimize_step"):
        api.optimize_prompt(
            project_name="p", model="m", optimize_step="bogus", sagemaker_session=mock.Mock()
        )
    (event,) = _events(sends)
    assert event[0] == 0
    assert event[3] == "ValueError"  # no rule on this refusal: only its type is sent
    assert "bogus" not in event[5]


def test_an_offline_optimize_prompt_sends_nothing(sends):
    api.optimize_prompt(project_name="p", model="m", offline=True)
    sends.assert_not_called()


def test_optimize_prompt_inside_an_emitting_call_sends_nothing(sends, no_aws):
    with telemetry.emitting():  # what build_run wraps its call in
        api.optimize_prompt(project_name="p", model="m", sagemaker_session=mock.Mock())
    sends.assert_not_called()
