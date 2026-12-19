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
"""The resolver -> guard seam for `CreateJob`: a real producer composed into a `JobStep`.

Neither side's own tests reach this seam. `test_retrieve_caller_name.py` exercises
`retrieve_caller_name` in isolation, and `test_job_step.py` exercises the guard by
handing it a `_StepArguments` whose `caller_name` is already "create_job" -- which is
why that file passes against a `sagemaker-core` in which no resolver path can produce
that name. Until a producer declared `_pipeline_caller_name` there was nothing to
join the two halves to, so this file could not have been written earlier.

`GenAIEvaluator` is that first producer, so the test drives the whole path: build the
evaluator under a `PipelineSession`, let the resolver name it, let the guard accept it,
and read the resulting pipeline definition.

PLACEMENT. This spans three packages, so where it lives is a real question. It is here,
in the mlops tests, because:

* The layering rule that `pipeline_context.py` records is that **Core** must not depend
  on Train. Putting it in `sagemaker-core/tests` would either break that or force the
  producer to be faked, which would test nothing -- a fake is exactly what
  `test_job_step.py` already does.
* mlops tests already depend on train (`tests/unit/workflow/test_utils.py` patches
  `sagemaker.train.ModelTrainer`), so this adds no new dependency direction. The train
  test tree has no mlops import, so putting it there would create one.
* `JobStep` is the consumer whose guard is under test, and it lives here.
"""

from __future__ import absolute_import

import json
import pytest
from unittest.mock import Mock, patch

from sagemaker.core.workflow.execution_variables import ExecutionVariables
from sagemaker.core.workflow.functions import Join
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.pipeline_context import (
    PipelineSession,
    _JobStepArguments,
    _StepArguments,
    retrieve_caller_name,
)
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import JobStep, StepTypeEnum
from sagemaker.train.evaluate.genai_evaluator import GenAIEvaluator

MODEL = "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
CRITERIA_ARN = (
    "arn:aws:sagemaker:us-west-2:123456789012:hub-content/MyHub/JsonDoc/accuracy-bar/1.0.0"
)
DATASET = "s3://test-bucket/benchmarks/"
OUTPUT = "s3://test-bucket/eval-output/"
ROLE = "arn:aws:iam::123456789012:role/test-role"
JOB_NAME_BASE = "seam-eval"


@pytest.fixture
def pipeline_session():
    """A real PipelineSession, so the capture path is genuinely exercised."""
    session = PipelineSession(boto_session=Mock(region_name="us-west-2"))
    session.sagemaker_client = Mock()
    session.sagemaker_config = {}
    return session


@pytest.fixture
def definition_session():
    """The session `Pipeline` itself needs; distinct from the producer's."""
    session = Mock()
    session.boto_session.client.return_value = Mock()
    session.boto_region_name = "us-west-2"
    session.sagemaker_client = Mock()
    session.local_mode = False
    session.sagemaker_config = {}
    return session


def _evaluator(session, **overrides):
    kwargs = dict(
        model=MODEL,
        evaluation_criteria=CRITERIA_ARN,
        dataset=DATASET,
        s3_output_path=OUTPUT,
        accept_eula=True,
        job_name=JOB_NAME_BASE,
        role=ROLE,
        region="us-west-2",
        sagemaker_session=session,
    )
    kwargs.update(overrides)
    return GenAIEvaluator(**kwargs)


def _capture(evaluator):
    """Run the producer under its PipelineSession and return the captured args.

    The `UserWarning` comes from `runnable_by_pipeline`'s wrapper and so fires here,
    once. `execute_job_functions` later re-invokes the *undecorated* function that
    `_StepArguments` holds, which does not warn again -- which is why the call sites
    below that trigger execution do not expect a warning.
    """
    with patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()):
        with pytest.warns(UserWarning, match="No Wait"):
            return evaluator.evaluate()


def _job_step_definition(
    pipeline_session, definition_session, evaluator=None, parameters=None, **step_kwargs
):
    """Compose a one-step pipeline over the evaluator and return its step definition."""
    evaluator = evaluator or _evaluator(pipeline_session)
    step_args = _capture(evaluator)
    step = JobStep(name="my-eval", step_args=step_args, **step_kwargs)
    pipeline = Pipeline(
        name="SeamPipeline",
        steps=[step],
        parameters=parameters,
        sagemaker_session=definition_session,
    )
    with patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()):
        definition = json.loads(pipeline.definition())
    return definition["Steps"][0]


# --- the seam holds ----------------------------------------------------------


def test_resolver_names_the_producer_and_the_guard_accepts_it(pipeline_session):
    """One assertion per half, then the composition, so a failure localises."""
    evaluator = _evaluator(pipeline_session)
    assert retrieve_caller_name(evaluator) == "create_job"

    step_args = _capture(evaluator)
    assert isinstance(step_args, _StepArguments)
    assert step_args.caller_name == "create_job"

    step = JobStep(name="my-eval", step_args=step_args)
    assert step.step_type == StepTypeEnum.JOB


def test_composing_the_step_submits_nothing(pipeline_session):
    """The whole point of capture: building a graph must not create a job."""
    evaluator = _evaluator(pipeline_session)
    client = Mock()

    with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
        with pytest.warns(UserWarning):
            step_args = evaluator.evaluate()
        step = JobStep(name="my-eval", step_args=step_args)
        step.arguments

    client.create_job.assert_not_called()
    pipeline_session.sagemaker_client.create_job.assert_not_called()


def test_step_arguments_come_from_the_producers_captured_request(pipeline_session):
    """`JobStep.arguments` runs the producer, then reads `session.context.args`."""
    evaluator = _evaluator(pipeline_session)
    step = JobStep(name="my-eval", step_args=_capture(evaluator))

    with patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()):
        arguments = step.arguments

    assert isinstance(pipeline_session.context, _JobStepArguments)
    assert pipeline_session.context.caller_name == "create_job"
    assert arguments["JobCategory"] == "GenAIEvaluation"
    assert arguments["RoleArn"] == ROLE


def test_job_name_is_trimmed_by_the_step_not_the_producer(pipeline_session):
    """The producer leaves `JobName` in; `trim_request_dict` drops it by default.

    The presence check has to happen before `.arguments`, because
    `trim_request_dict` pops from the dict it is given -- which is
    `context.args` itself, not a copy -- so afterwards the key is gone from both.
    """
    evaluator = _evaluator(pipeline_session)
    step = JobStep(name="my-eval", step_args=_capture(evaluator))

    with patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()):
        # Populate the context without trimming, to see what the producer captured.
        from sagemaker.core.workflow.utilities import execute_job_functions

        execute_job_functions(step.step_args)
        assert "JobName" in pipeline_session.context.args

        arguments = step.arguments

    assert "JobName" not in arguments


# --- the pipeline variable reaches the definition ----------------------------


def _contains(node, needle):
    """Whether `needle` appears anywhere in a nested definition fragment."""
    if node == needle:
        return True
    if isinstance(node, dict):
        return any(_contains(value, needle) for value in node.values())
    if isinstance(node, list):
        return any(_contains(item, needle) for item in node)
    return False


def test_pipeline_variable_inside_the_job_config_reaches_the_definition(
    pipeline_session, definition_session
):
    """The differentiator. `CreateJob` flattens its whole config into one JSON string,
    so without the encoder a variable in there is a build-time TypeError. Here it must
    arrive as a resolvable expression instead.

    The `Get` is nested two joins deep -- the document join wraps the output-path
    join -- so the search is recursive rather than a membership test on one level.
    """
    step = _job_step_definition(pipeline_session, definition_session)
    document = step["Arguments"]["JobConfigDocument"]

    assert "Std:Join" in document, "JobConfigDocument is a plain string, not an expression"
    assert _contains(document, {"Get": "Execution.PipelineExecutionId"})


def test_the_definition_document_is_json_once_resolved(pipeline_session, definition_session):
    """A malformed document would fail at execution time, not here, so check it now."""
    step = _job_step_definition(pipeline_session, definition_session)
    document = step["Arguments"]["JobConfigDocument"]

    def resolve(node):
        if isinstance(node, str):
            return node
        if isinstance(node, dict) and "Std:Join" in node:
            join = node["Std:Join"]
            return join["On"].join(resolve(value) for value in join["Values"])
        if isinstance(node, dict) and "Get" in node:
            return "EXEC-ID"
        raise AssertionError("unexpected node %r" % (node,))

    resolved = json.loads(resolve(document))
    assert resolved["OutputDataConfig"]["S3OutputPath"] == "s3://test-bucket/eval-output/EXEC-ID/"
    assert resolved["EvaluationMethod"]["EvaluationCriteria"] == CRITERIA_ARN


def _resolve_document(document, gets):
    """Render a definition fragment to text, substituting each ``Get`` from ``gets``."""
    if isinstance(document, str):
        return document
    if isinstance(document, dict) and "Std:Join" in document:
        join = document["Std:Join"]
        return join["On"].join(_resolve_document(value, gets) for value in join["Values"])
    if isinstance(document, dict) and "Get" in document:
        return gets[document["Get"]]
    raise AssertionError("unexpected node %r" % (document,))


_EXECUTION = {"Execution.PipelineExecutionId": "EXEC-ID"}


@pytest.mark.parametrize(
    "output_path, gets, expected",
    [
        pytest.param(
            ParameterString("OutputPrefix"),
            {"Parameters.OutputPrefix": "s3://test-bucket/monthly"},
            "s3://test-bucket/monthly/EXEC-ID/",
            id="parameter",
        ),
        pytest.param(
            Join(on="/", values=["s3://test-bucket", ParameterString("Run"), ""]),
            {"Parameters.Run": "2026-10"},
            "s3://test-bucket/2026-10/EXEC-ID/",
            id="join-with-trailing-slash",
        ),
        pytest.param(
            Join(on="", values=[ParameterString("Bucket"), "/eval-output/"]),
            {"Parameters.Bucket": "s3://test-bucket"},
            "s3://test-bucket/eval-output/EXEC-ID/",
            id="join-ending-in-a-literal",
        ),
        pytest.param(
            Join(
                on="/",
                values=["s3://test-bucket/out", ExecutionVariables.PIPELINE_EXECUTION_ID, ""],
            ),
            {},
            "s3://test-bucket/out/EXEC-ID/",
            id="already-scoped",
        ),
    ],
)
def test_a_variable_output_path_is_scoped_per_execution(
    pipeline_session, definition_session, output_path, gets, expected
):
    """Without scoping, every execution writes to and reads from one prefix."""
    evaluator = _evaluator(pipeline_session, s3_output_path=output_path)
    parameters = [
        ParameterString(key.split(".", 1)[1]) for key in gets if key.startswith("Parameters.")
    ]
    step = _job_step_definition(
        pipeline_session, definition_session, evaluator=evaluator, parameters=parameters
    )

    resolved = json.loads(
        _resolve_document(step["Arguments"]["JobConfigDocument"], {**_EXECUTION, **gets})
    )
    assert resolved["OutputDataConfig"]["S3OutputPath"] == expected


def test_a_variable_resolving_with_a_trailing_slash_leaves_an_empty_segment(
    pipeline_session, definition_session
):
    """A trailing slash inside a variable's value survives, and must stay documented.

    The scoping strips a trailing slash only from a literal, or from a ``Join``'s
    literal tail. A variable has no value until execution, so its own trailing
    slash becomes an empty key segment and the results land one prefix away from
    where the caller expects. GenAI evaluation does not normalise the double
    slash, so nothing downstream repairs it. Pinned here because the only other
    statement of it is a docstring, which cannot fail.
    """
    evaluator = _evaluator(pipeline_session, s3_output_path=ParameterString("OutputPrefix"))
    step = _job_step_definition(
        pipeline_session,
        definition_session,
        evaluator=evaluator,
        parameters=[ParameterString("OutputPrefix")],
    )

    resolved = json.loads(
        _resolve_document(
            step["Arguments"]["JobConfigDocument"],
            {**_EXECUTION, "Parameters.OutputPrefix": "s3://test-bucket/out/"},
        )
    )
    assert resolved["OutputDataConfig"]["S3OutputPath"] == "s3://test-bucket/out//EXEC-ID/"


def test_definition_step_is_typed_job(pipeline_session, definition_session):
    step = _job_step_definition(pipeline_session, definition_session)
    assert step["Type"] == "Job"
    assert step["Name"] == "my-eval"


def test_no_sentinel_token_reaches_the_definition(pipeline_session, definition_session):
    """A leaked encoder sentinel would ship an internal token to the service."""
    step = _job_step_definition(pipeline_session, definition_session)
    assert "sagemaker_pipeline_variable" not in json.dumps(step)


# --- the seam fails if either producer half is reverted ----------------------


def test_seam_breaks_without_the_declared_caller_name(pipeline_session):
    """Reverts item 1b. Without the declaration the resolver returns None and the
    guard rejects the producer -- which is the seam's whole load-bearing claim.
    """
    evaluator = _evaluator(pipeline_session)

    with patch.object(GenAIEvaluator, "_pipeline_caller_name", "not-declarable"):
        assert retrieve_caller_name(evaluator) is None
        step_args = _capture(evaluator)
        assert step_args.caller_name is None
        with pytest.raises(ValueError, match="must be obtained from a producer"):
            JobStep(name="my-eval", step_args=step_args)


def test_seam_breaks_without_the_pipeline_decorator(pipeline_session):
    """Reverts item 1a, leaving 1c in place.

    Note what this does *not* fail on: the in-body capture branch is a separate item,
    so an undecorated `evaluate()` still intercepts and still submits nothing. What
    breaks is the hand-off -- nothing returns a `_StepArguments` to the step, because
    that is the decorator's job (`pipeline_context.py`'s wrapper is what constructs
    it). The step is then handed `None`.

    The resulting error also shows that `JobStep.__init__` skips its guard entirely
    when `step_args` is falsy, so this surfaces at `.arguments` rather than at
    construction. That is `JobStep`'s existing behaviour, not something the producer
    can influence.
    """
    evaluator = _evaluator(pipeline_session)
    undecorated = GenAIEvaluator.evaluate.__wrapped__.__wrapped__
    client = Mock()

    with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
        result = undecorated(evaluator)

    assert result is None
    assert not isinstance(result, _StepArguments)
    client.create_job.assert_not_called()

    step = JobStep(name="my-eval", step_args=result)
    with pytest.raises(ValueError, match="step_args input is required"):
        step.arguments


def test_guard_still_rejects_a_wrong_producer_caller_name(pipeline_session):
    """The guard must not have been loosened to make the seam work.

    "train", "transform", "run" and "tune" each build a different create request, so
    accepting one would compose a `JobStep` over the wrong API.
    """
    for caller_name in ("train", "transform", "run", "tune", None):
        with pytest.raises(ValueError, match="must be obtained from a producer"):
            JobStep(
                name="my-eval",
                step_args=_StepArguments(caller_name, Mock()),
            )


# --- the non-pipeline route is untouched by any of this ----------------------


def test_a_plain_session_still_submits_and_never_reaches_a_step():
    """Not a step concern, asserted here because the seam is what could break it.

    `sagemaker_session` is left unset so the model's own validator builds the default
    session, which is what the producer's own test suite does. A bare `Mock()` fails
    `sagemaker_config` schema validation downstream.
    """
    client = Mock()
    client.create_job.return_value = {"JobArn": "arn:aws:sagemaker:us-west-2:1:job/G/j"}
    evaluator = _evaluator(None)

    with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
        execution = evaluator.evaluate()

    client.create_job.assert_called_once()
    document = client.create_job.call_args.kwargs["JobConfigDocument"]
    assert isinstance(document, str)
    assert execution.job_name in json.loads(document)["OutputDataConfig"]["S3OutputPath"]


def test_job_config_document_is_only_an_expression_under_a_pipeline_session(
    pipeline_session,
):
    """Same evaluator config, two sessions, two document forms."""
    client = Mock()
    client.create_job.return_value = {"JobArn": "arn:aws:sagemaker:us-west-2:1:job/G/j"}

    with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
        _evaluator(None).evaluate()
    assert isinstance(client.create_job.call_args.kwargs["JobConfigDocument"], str)

    evaluator = _evaluator(pipeline_session)
    step = JobStep(name="my-eval", step_args=_capture(evaluator))
    with patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()):
        arguments = step.arguments
    assert isinstance(arguments["JobConfigDocument"], Join)


# --- JobName suffix strip under use_custom_job_prefix ------------------------


def _prefixed_job_name(pipeline_session, definition_session, evaluator, enabled=True):
    from sagemaker.core.workflow.pipeline_definition_config import PipelineDefinitionConfig

    step = JobStep(name="my-eval", step_args=_capture(evaluator))
    pipeline = Pipeline(
        name="SeamPipeline",
        steps=[step],
        pipeline_definition_config=PipelineDefinitionConfig(use_custom_job_prefix=enabled),
        sagemaker_session=definition_session,
    )
    with patch.object(GenAIEvaluator, "_resolve_client", return_value=Mock()):
        definition = json.loads(pipeline.definition())
    return definition["Steps"][0]["Arguments"].get("JobName")


def test_minted_job_name_suffix_is_stripped_under_custom_prefix(
    pipeline_session, definition_session
):
    evaluator = _evaluator(pipeline_session)
    assert _prefixed_job_name(pipeline_session, definition_session, evaluator) == JOB_NAME_BASE


def test_name_without_minted_suffix_is_untouched(pipeline_session, definition_session):
    evaluator = _evaluator(pipeline_session)
    with patch.object(GenAIEvaluator, "_mint_job_name", return_value="plain-name"):
        name = _prefixed_job_name(pipeline_session, definition_session, evaluator)
    assert name == "plain-name"


def test_default_config_leaves_job_name_out_of_definition(pipeline_session, definition_session):
    evaluator = _evaluator(pipeline_session)
    assert (
        _prefixed_job_name(pipeline_session, definition_session, evaluator, enabled=False) is None
    )


def test_user_name_that_looks_minted_is_kept(pipeline_session, definition_session):
    """Only names GenAIEvaluator minted are stripped, not any name with the pattern."""
    evaluator = _evaluator(pipeline_session)
    with patch.object(GenAIEvaluator, "_mint_job_name", return_value="run-1700000000-abcdef"):
        name = _prefixed_job_name(pipeline_session, definition_session, evaluator)
    assert name == "run-1700000000-abcdef"


def test_strip_is_skipped_when_result_would_be_empty(pipeline_session, definition_session):
    evaluator = _evaluator(pipeline_session)

    def mint(self):
        self._minted_job_name_base = ""
        return "-1700000000-abcdef"

    with patch.object(GenAIEvaluator, "_mint_job_name", mint):
        name = _prefixed_job_name(pipeline_session, definition_session, evaluator)
    assert name == "-1700000000-abcdef"
