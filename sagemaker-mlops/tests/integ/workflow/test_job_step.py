"""Integration tests for `JobStep`.

`CreateJob` is allow-listed per account and a GenAI evaluation needs real
evaluation assets, so these tests take their inputs from environment variables
and skip when they are absent:

    SAGEMAKER_INTEG_EVAL_CRITERIA   evaluation criteria ARN
    SAGEMAKER_INTEG_EVAL_DATASET    evaluation dataset (S3 URI or dataset ARN)
    SAGEMAKER_INTEG_EVAL_MODEL      Bedrock-served model id to evaluate

Each ``inference_provider="SAGEMAKER"`` identity form has its own inputs and
skips on its own when they are absent:

    SAGEMAKER_INTEG_EVAL_ENDPOINT_ARN        deployed endpoint
    SAGEMAKER_INTEG_EVAL_BASE_MODEL          fine-tuned: base model id ...
    SAGEMAKER_INTEG_EVAL_MODEL_PACKAGE_ARN   ... and its model package ARN
    SAGEMAKER_INTEG_EVAL_HUB_MODEL_ARN       JumpStart base: hub-content Model ARN

Two service-side behaviours are proven here and nowhere else, because unit
tests stop at the pipeline definition:

1. The pipeline service accepts a step of ``Type: Job``.
2. The service resolves the ``Std:Join`` the step emits at the
   ``JobConfigDocument`` member, so the created job's document carries the
   resolved execution id rather than the expression.
"""

from __future__ import absolute_import

import json
import os
import time
import uuid

import pytest

from sagemaker.core.helper.session_helper import Session, get_execution_role
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import JobStep
from sagemaker.train.evaluate.genai_evaluator import GenAIEvaluator

_REQUIRED_ENV = (
    "SAGEMAKER_INTEG_EVAL_CRITERIA",
    "SAGEMAKER_INTEG_EVAL_DATASET",
)

pytestmark = pytest.mark.skipif(
    any(not os.environ.get(name) for name in _REQUIRED_ENV),
    reason="requires a CreateJob allow-listed account and %s" % ", ".join(_REQUIRED_ENV),
)


def _requires_env(*names):
    return pytest.mark.skipif(
        any(not os.environ.get(name) for name in names),
        reason="requires %s" % ", ".join(names),
    )


requires_bedrock_model = _requires_env("SAGEMAKER_INTEG_EVAL_MODEL")


@pytest.fixture
def sagemaker_session():
    return Session()


@pytest.fixture
def pipeline_session():
    return PipelineSession()


@pytest.fixture
def role():
    return get_execution_role()


def _wait_for_execution(execution, timeout_seconds=1800):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        status = execution.describe()["PipelineExecutionStatus"]
        if status not in ("Executing", "Stopping"):
            return status
        time.sleep(30)
    raise TimeoutError("pipeline execution did not reach a terminal status")


@requires_bedrock_model
def test_job_step_executes_and_the_service_resolves_the_document(
    sagemaker_session, pipeline_session, role
):
    region = sagemaker_session.boto_region_name
    bucket = sagemaker_session.default_bucket()
    pipeline_name = "integ-job-step-%s" % uuid.uuid4().hex[:8]

    evaluator = GenAIEvaluator(
        model=os.environ["SAGEMAKER_INTEG_EVAL_MODEL"],
        evaluation_criteria=os.environ["SAGEMAKER_INTEG_EVAL_CRITERIA"],
        dataset=os.environ["SAGEMAKER_INTEG_EVAL_DATASET"],
        s3_output_path="s3://%s/%s/eval-output" % (bucket, pipeline_name),
        accept_eula=True,
        job_name="integ-job-step",
        role=role,
        region=region,
        sagemaker_session=pipeline_session,
    )

    step = JobStep(name="eval", step_args=evaluator.evaluate())
    pipeline = Pipeline(
        name=pipeline_name,
        steps=[step],
        sagemaker_session=pipeline_session,
    )

    # The definition must carry the document as a Join holding the execution id
    # expression; the run below proves the service resolves it.
    definition = json.loads(pipeline.definition())
    document = definition["Steps"][0]["Arguments"]["JobConfigDocument"]
    assert "Std:Join" in document
    assert {"Get": "Execution.PipelineExecutionId"} in document["Std:Join"]["Values"]

    try:
        pipeline.upsert(role_arn=role)
        execution = pipeline.start()
        execution_id = execution.arn.rsplit("/", 1)[-1]

        status = _wait_for_execution(execution)

        # The created job's document is readable whatever the job's own outcome.
        steps = execution.list_steps()
        assert steps, "execution reported no steps"
        job_arn = (
            steps[0]["Metadata"]["Job"]["Arn"] if "Job" in steps[0].get("Metadata", {}) else None
        )
        assert job_arn, "the Job step reported no created job: %s" % steps[0]

        client = sagemaker_session.sagemaker_client
        described = client.describe_job(JobName=job_arn.rsplit("/", 1)[-1])
        resolved = json.loads(described["JobConfigDocument"])
        output_path = resolved["OutputDataConfig"]["S3OutputPath"]

        # Service-side resolution proof: the execution id, not the expression.
        assert execution_id in output_path
        assert "Std:Join" not in described["JobConfigDocument"]
        assert output_path.endswith("/")

        assert status == "Succeeded", "execution ended %s" % status
    finally:
        try:
            pipeline.delete()
        except Exception:  # noqa: BLE001 -- best-effort cleanup
            pass


@requires_bedrock_model
def test_probe_object_document_in_the_definition(sagemaker_session, pipeline_session, role):
    """PROBE, not a regression test: does the pipeline service accept
    ``JobConfigDocument`` as a JSON object and serialise it before calling
    ``CreateJob``? If yes, producers and JobStep can drop the string encoding
    entirely and variables inside the document become ordinary interpolated
    leaves. Either outcome is a result; record it in the step catalog.
    """
    import boto3

    region = sagemaker_session.boto_region_name
    bucket = sagemaker_session.default_bucket()
    pipeline_name = "integ-job-step-objdoc-%s" % uuid.uuid4().hex[:8]

    evaluator = GenAIEvaluator(
        model=os.environ["SAGEMAKER_INTEG_EVAL_MODEL"],
        evaluation_criteria=os.environ["SAGEMAKER_INTEG_EVAL_CRITERIA"],
        dataset=os.environ["SAGEMAKER_INTEG_EVAL_DATASET"],
        s3_output_path="s3://%s/%s/eval-output" % (bucket, pipeline_name),
        accept_eula=True,
        job_name="integ-objdoc",
        role=role,
        region=region,
        sagemaker_session=pipeline_session,
    )
    step = JobStep(name="eval", step_args=evaluator.evaluate())
    pipeline = Pipeline(name=pipeline_name, steps=[step], sagemaker_session=pipeline_session)

    # Swap the encoded string member for its parsed object form. The composed
    # definition here carries no pipeline variable, so the member is a plain
    # JSON string and parses cleanly.
    definition = json.loads(pipeline.definition())
    arguments = definition["Steps"][0]["Arguments"]
    arguments["JobConfigDocument"] = json.loads(arguments["JobConfigDocument"])

    client = boto3.client("sagemaker", region_name=region)
    try:
        client.create_pipeline(
            PipelineName=pipeline_name,
            PipelineDefinition=json.dumps(definition),
            RoleArn=role,
        )
    except client.exceptions.ClientError as error:
        pytest.skip(
            "service rejected an object JobConfigDocument at upsert: %s -- the "
            "string encoding in JobStep.arguments is load-bearing" % error
        )
    try:
        execution = client.start_pipeline_execution(PipelineName=pipeline_name)
        # Reaching here means upsert accepted the object form; whether CreateJob
        # receives a serialised string is decided by the execution outcome.
        assert execution["PipelineExecutionArn"]
    finally:
        try:
            client.delete_pipeline(PipelineName=pipeline_name)
        except Exception:  # noqa: BLE001 -- best-effort cleanup
            pass


def _run_job_step_and_describe_job(evaluator_kwargs, sagemaker_session, pipeline_session, role):
    """Run one GenAIEvaluator through a JobStep; return (status, resolved document)."""
    region = sagemaker_session.boto_region_name
    bucket = sagemaker_session.default_bucket()
    pipeline_name = "integ-job-step-sm-%s" % uuid.uuid4().hex[:8]

    evaluator = GenAIEvaluator(
        evaluation_criteria=os.environ["SAGEMAKER_INTEG_EVAL_CRITERIA"],
        dataset=os.environ["SAGEMAKER_INTEG_EVAL_DATASET"],
        s3_output_path="s3://%s/%s/eval-output" % (bucket, pipeline_name),
        accept_eula=True,
        job_name="integ-job-step-sm",
        role=role,
        region=region,
        sagemaker_session=pipeline_session,
        **evaluator_kwargs,
    )
    step = JobStep(name="eval", step_args=evaluator.evaluate())
    pipeline = Pipeline(name=pipeline_name, steps=[step], sagemaker_session=pipeline_session)

    try:
        pipeline.upsert(role_arn=role)
        execution = pipeline.start()
        # SAGEMAKER candidates may provision inference first, so allow longer.
        status = _wait_for_execution(execution, timeout_seconds=3600)

        steps = execution.list_steps()
        assert steps, "execution reported no steps"
        job_arn = steps[0].get("Metadata", {}).get("Job", {}).get("Arn")
        assert job_arn, "the Job step reported no created job: %s" % steps[0]

        described = sagemaker_session.sagemaker_client.describe_job(
            JobName=job_arn.rsplit("/", 1)[-1]
        )
        return status, json.loads(described["JobConfigDocument"])
    finally:
        try:
            pipeline.delete()
        except Exception:  # noqa: BLE001 -- best-effort cleanup
            pass


def _sagemaker_cases():
    endpoint_arn = os.environ.get("SAGEMAKER_INTEG_EVAL_ENDPOINT_ARN")
    base_model = os.environ.get("SAGEMAKER_INTEG_EVAL_BASE_MODEL")
    package_arn = os.environ.get("SAGEMAKER_INTEG_EVAL_MODEL_PACKAGE_ARN")
    hub_model_arn = os.environ.get("SAGEMAKER_INTEG_EVAL_HUB_MODEL_ARN")
    return [
        pytest.param(
            {"endpoint_arn": endpoint_arn},
            {"EndpointArn": endpoint_arn},
            id="endpoint",
            marks=_requires_env("SAGEMAKER_INTEG_EVAL_ENDPOINT_ARN"),
        ),
        pytest.param(
            {"model": base_model, "input_model_package_arn": package_arn},
            {"ModelId": base_model, "InputModelPackageArn": package_arn},
            id="fine-tuned",
            marks=_requires_env(
                "SAGEMAKER_INTEG_EVAL_BASE_MODEL", "SAGEMAKER_INTEG_EVAL_MODEL_PACKAGE_ARN"
            ),
        ),
        pytest.param(
            {"model": hub_model_arn},
            {"ModelId": hub_model_arn},
            id="jumpstart-base",
            marks=_requires_env("SAGEMAKER_INTEG_EVAL_HUB_MODEL_ARN"),
        ),
    ]


@pytest.mark.parametrize("evaluator_kwargs, expected_identity", _sagemaker_cases())
def test_job_step_runs_a_sagemaker_candidate(
    evaluator_kwargs, expected_identity, sagemaker_session, pipeline_session, role
):
    """Each SAGEMAKER identity form reaches CreateJob as its ModelIdentity and runs."""
    status, document = _run_job_step_and_describe_job(
        dict(evaluator_kwargs, inference_provider="SAGEMAKER"),
        sagemaker_session,
        pipeline_session,
        role,
    )

    assert document["EvaluationCandidate"]["Models"] == [
        {"InferenceProvider": "SAGEMAKER", "ModelIdentity": expected_identity}
    ]
    assert status == "Succeeded", "execution ended %s" % status
