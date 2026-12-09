"""Integration test for a `TrainingStep` captured from a finetune trainer.

Serverless fine-tuning needs real assets, so inputs come from environment
variables and the test skips when they are absent:

    SAGEMAKER_INTEG_FINETUNE_MODEL        JumpStart model id to fine-tune
    SAGEMAKER_INTEG_FINETUNE_DATASET      training dataset S3 URI
    SAGEMAKER_INTEG_MODEL_PACKAGE_GROUP   model package group for registration

Proves the seam the unit tests stop short of: the pipeline service accepts a
`TrainingStep` whose arguments were captured from `SFTTrainer.train()` and
creates the serverless training job from them. The execution is stopped once
the job exists; training convergence is not this test's concern.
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
from sagemaker.mlops.workflow.steps import TrainingStep
from sagemaker.train.sft_trainer import SFTTrainer

_REQUIRED_ENV = (
    "SAGEMAKER_INTEG_FINETUNE_MODEL",
    "SAGEMAKER_INTEG_FINETUNE_DATASET",
    "SAGEMAKER_INTEG_MODEL_PACKAGE_GROUP",
)

pytestmark = pytest.mark.skipif(
    any(not os.environ.get(name) for name in _REQUIRED_ENV),
    reason="requires finetune assets: %s" % ", ".join(_REQUIRED_ENV),
)


@pytest.fixture
def sagemaker_session():
    return Session()


@pytest.fixture
def pipeline_session():
    return PipelineSession()


@pytest.fixture
def role():
    return get_execution_role()


def _wait_for_created_job(execution, timeout_seconds=900):
    """Wait until the step reports its created training job, or terminal failure."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        steps = execution.list_steps()
        if steps:
            metadata = steps[0].get("Metadata", {})
            if "TrainingJob" in metadata:
                return steps[0]
            if steps[0].get("StepStatus") in ("Failed", "Stopped"):
                raise AssertionError("step ended %s: %s" % (steps[0]["StepStatus"], steps[0]))
        time.sleep(30)
    raise TimeoutError("step did not create a training job in time")


def test_training_step_from_finetune_capture(sagemaker_session, pipeline_session, role):
    bucket = sagemaker_session.default_bucket()
    pipeline_name = "integ-finetune-step-%s" % uuid.uuid4().hex[:8]

    trainer = SFTTrainer(
        model=os.environ["SAGEMAKER_INTEG_FINETUNE_MODEL"],
        model_package_group=os.environ["SAGEMAKER_INTEG_MODEL_PACKAGE_GROUP"],
        training_dataset=os.environ["SAGEMAKER_INTEG_FINETUNE_DATASET"],
        s3_output_path="s3://%s/%s/output" % (bucket, pipeline_name),
        accept_eula=True,
        sagemaker_session=pipeline_session,
    )

    step = TrainingStep(name="finetune", step_args=trainer.train(wait=False))
    pipeline = Pipeline(name=pipeline_name, steps=[step], sagemaker_session=pipeline_session)

    definition = json.loads(pipeline.definition())
    assert definition["Steps"][0]["Type"] == "Training"
    # The client-minted name must not be baked into the definition.
    assert "TrainingJobName" not in definition["Steps"][0]["Arguments"]

    try:
        pipeline.upsert(role_arn=role)
        execution = pipeline.start()
        step_state = _wait_for_created_job(execution)
        assert step_state["Metadata"]["TrainingJob"]["Arn"]
    finally:
        try:
            execution.stop()
        except Exception:  # noqa: BLE001 -- may already be terminal
            pass
        try:
            pipeline.delete()
        except Exception:  # noqa: BLE001 -- best-effort cleanup
            pass
