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
"""S18: Finalize's lineage. Requests are checked against the service model (Stubber)."""

from __future__ import absolute_import

import hashlib
import json
from unittest import mock

import boto3
import pytest
from botocore.stub import ANY, Stubber

from sagemaker.train.prompt_optimization import job_runner, lineage
from sagemaker.train.prompt_optimization.context import RunContext

REGION = "us-west-2"
ACCOUNT = "123456789012"
JOB_ID = "abc123xyz"
JOB_ARN = "arn:aws:bedrock:%s:%s:advanced-prompt-optimization-job/%s" % (REGION, ACCOUNT, JOB_ID)
SM = "arn:aws:sagemaker:%s:%s:" % (REGION, ACCOUNT)
ACTION_ARN = SM + "action/po-" + JOB_ID
INPUT_ARN = SM + "artifact/input"
INITIAL_ARN = SM + "artifact/initial"
OPTIMIZED_ARN = SM + "artifact/optimized"
CONTEXT_ARN = SM + "context/p-123-aws-project"
INPUT_S3 = "s3://b/proj/prompt-optimization/r1/apo/input.jsonl"
INITIAL_PV = "arn:aws:bedrock:%s:%s:prompt/PI:1" % (REGION, ACCOUNT)
OPTIMIZED_PV = "arn:aws:bedrock:%s:%s:prompt/PO:1" % (REGION, ACCOUNT)


def _client():
    return boto3.client(
        "sagemaker", region_name=REGION, aws_access_key_id="x", aws_secret_access_key="x"
    )


def _ctx(project_id="p-123", **kw):
    base = dict(
        project_name="proj",
        model="us.amazon.nova-lite-v1:0",
        run_id="r1",
        region=REGION,
        account=ACCOUNT,
        apo_job_arn=JOB_ARN,
        project_id=project_id,
        tags=[{"Key": "team", "Value": "support"}],
        apo_scores={"initial": {"quality": 0.5}, "optimized": {"quality": 0.8}},
    )
    base.update(kw)
    return RunContext(**base)


def _expect_artifact(stub, label, artifact_type, uri, arn, text=None):
    stub.add_response("list_artifacts", {"ArtifactSummaries": []}, {"SourceUri": uri})
    params = {
        "ArtifactName": "po-r1-%s" % label,
        "ArtifactType": artifact_type,
        "Source": {"SourceUri": uri},
        "Properties": ANY,
        "MetadataProperties": {"ProjectId": "p-123"},
        "Tags": [
            {"Key": "sagemaker:project-id", "Value": "p-123"},
            {"Key": "team", "Value": "support"},
        ],
    }
    stub.add_response("create_artifact", {"ArtifactArn": arn}, params)


def _expect_edge(stub, source, destination, edge):
    stub.add_response(
        "add_association",
        {"SourceArn": source, "DestinationArn": destination},
        {"SourceArn": source, "DestinationArn": destination, "AssociationType": edge},
    )


def test_record_lineage_writes_the_action_artifacts_and_edges():
    sm = _client()
    with Stubber(sm) as stub:
        stub.add_response(
            "create_action",
            {"ActionArn": ACTION_ARN},
            {
                "ActionName": "po-" + JOB_ID,
                "ActionType": "PromptOptimization",
                "Status": "Completed",
                "Source": {
                    "SourceUri": JOB_ARN,
                    "SourceType": "BedrockAdvancedPromptOptimizationJob",
                    "SourceId": JOB_ID,
                },
                "Properties": ANY,
                "Description": ANY,
                "MetadataProperties": {"ProjectId": "p-123"},
                "Tags": ANY,
            },
        )
        _expect_artifact(stub, "input", "PromptOptimizationInput", INPUT_S3, INPUT_ARN)
        _expect_edge(stub, INPUT_ARN, ACTION_ARN, "ContributedTo")
        _expect_artifact(stub, "initial", "Prompt", INITIAL_PV, INITIAL_ARN)
        _expect_edge(stub, INITIAL_ARN, ACTION_ARN, "ContributedTo")
        _expect_artifact(stub, "optimized", "Prompt", OPTIMIZED_PV, OPTIMIZED_ARN)
        _expect_edge(stub, ACTION_ARN, OPTIMIZED_ARN, "Produced")
        stub.add_response(
            "describe_context",
            {"ContextArn": CONTEXT_ARN, "ContextName": "p-123-aws-project"},
            {"ContextName": "p-123-aws-project"},
        )
        for source in (ACTION_ARN, INITIAL_ARN, OPTIMIZED_ARN):
            _expect_edge(stub, source, CONTEXT_ARN, "AssociatedWith")
        made = lineage.record_lineage(
            sm, _ctx(), INPUT_S3, INITIAL_PV, OPTIMIZED_PV, "Q {{x}}", "Better {{x}}"
        )
        stub.assert_no_pending_responses()
    assert made == {
        "action": ACTION_ARN,
        "input": INPUT_ARN,
        "initial": INITIAL_ARN,
        "optimized": OPTIMIZED_ARN,
        "context": CONTEXT_ARN,
    }


def test_a_retried_finalize_reuses_what_it_made():
    sm = mock.MagicMock()
    sm.create_action.side_effect = _exists()
    sm.describe_action.return_value = {"ActionArn": ACTION_ARN}
    sm.list_artifacts.return_value = {
        "ArtifactSummaries": [{"ArtifactType": "Prompt", "ArtifactArn": INITIAL_ARN}]
    }
    sm.add_association.side_effect = _exists()
    made = lineage.record_lineage(sm, _ctx(project_id=None), None, INITIAL_PV, None)
    assert made == {"action": ACTION_ARN, "initial": INITIAL_ARN}
    sm.create_artifact.assert_not_called()


def _exists():
    from botocore.exceptions import ClientError

    return ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Action already exists"}}, "Create"
    )


def test_lineage_never_raises():
    sm = mock.MagicMock()
    sm.create_action.side_effect = RuntimeError("AccessDenied")
    assert lineage.record_lineage(sm, _ctx(), INPUT_S3, INITIAL_PV, OPTIMIZED_PV) == {}
    assert lineage.record_lineage(sm, _ctx(apo_job_arn=None), INPUT_S3, None, None) == {}


def test_the_project_context_falls_back_to_a_project_listing():
    sm = mock.MagicMock()
    sm.describe_context.side_effect = RuntimeError("not found")
    sm.list_contexts.return_value = {
        "ContextSummaries": [
            {"ContextArn": "other", "Source": {"SourceUri": SM + "project/q-9"}},
            {"ContextArn": CONTEXT_ARN, "Source": {"SourceUri": SM + "project/p-123"}},
        ]
    }
    assert lineage.project_context_arn(sm, "p-123") == CONTEXT_ARN
    sm.list_contexts.assert_called_once_with(ContextType="Project", MaxResults=100)
    sm.list_contexts.return_value = {"ContextSummaries": []}
    assert lineage.project_context_arn(sm, "p-123") is None
    assert lineage.project_context_arn(sm, None) is None


@pytest.mark.parametrize(
    "parts, name",
    [(("po", "r1", "initial"), "po-r1-initial"), (("-x_y",), "x-y"), (("", "a" * 200), "a" * 120)],
)
def test_lineage_names_fit_the_pattern(parts, name):
    assert lineage.lineage_name(*parts) == name


def test_properties_are_flat_one_line_strings():
    props = lineage._props({"a": "x\ny", "b": None, "c": {"d": 1}, "e": 0.5})
    assert props == {"a": "x y", "e": "0.5"}


# --- Finalize -------------------------------------------------------------------- #


def test_finalize_records_lineage_after_results_json():
    from .test_pipeline_groups import _ctx as _step_ctx
    from .test_pipeline_groups import FakeS3, _through_optimize

    s3 = FakeS3()
    with mock.patch("boto3.client", return_value=s3):
        prep, opt = _through_optimize()
        sm = mock.MagicMock()
        with mock.patch.object(lineage, "record_lineage", return_value={}) as record:
            job_runner.group_finalize(
                _step_ctx(),
                {
                    "apo_job_arn": opt["apo_job_arn"],
                    "apo_output_s3": opt["apo_output_s3"],
                    "initial_prompt_version_arn": prep["initial_prompt_version_arn"],
                    "pipeline_execution_arn": "arn:exec",
                },
                sagemaker_client=sm,
            )
    assert ("bucket", "proj/prompt-optimization/r1/results.json") in s3.objects
    args, kwargs = record.call_args
    assert args[0] is sm and args[1].execution_arn == "arn:exec"
    assert kwargs["input_uri"] == "s3://bucket/proj/prompt-optimization/r1/apo/input.jsonl"
    assert kwargs["initial_prompt_arn"] == prep["initial_prompt_version_arn"]
    assert kwargs["optimized_prompt_arn"].endswith("prompt/proj-optimized-r1:1")
    assert kwargs["initial_text"] == "Answer: {{query}}"
    text = kwargs["optimized_text"]
    assert hashlib.sha256(text.encode()).hexdigest()  # the published text
    json.dumps(kwargs)


def test_finalize_offline_without_a_client_records_no_lineage():
    from .test_pipeline_groups import FakeS3, _through_optimize
    from .test_pipeline_groups import _ctx as _step_ctx

    with mock.patch("boto3.client", return_value=FakeS3()):
        prep, opt = _through_optimize()
        with mock.patch.object(lineage, "record_lineage") as record:
            job_runner.group_finalize(
                _step_ctx(),
                {"apo_job_arn": opt["apo_job_arn"], "apo_output_s3": opt["apo_output_s3"]},
            )
    record.assert_not_called()


# --- Edges to the nodes the Lineage service made ---------------------------------- #

DATASET_PV = SM + "hub-content/H1/DataSet/apo-rows/1.0.0"
DATASET_NODE = SM + "artifact/dataset"
EXECUTION_ARN = SM + "pipeline/apo-p-123/execution/ex1"
STEP_JOB_ARN = SM + "processing-job/apo-optimize-ex1-AbC"
STEP_NODE = SM + "experiment-trial-component/apo-optimize-ex1-AbC-aws-processing-job"
EXECUTION_NODE = SM + "artifact/execution"


def _steps(*steps):
    return {"PipelineExecutionSteps": list(steps)}


def test_record_lineage_links_the_dataset_and_the_optimize_step():
    sm = _client()
    with Stubber(sm) as stub:
        stub.add_response("create_action", {"ActionArn": ACTION_ARN}, None)
        stub.add_response(
            "list_artifacts",
            {"ArtifactSummaries": [{"ArtifactArn": DATASET_NODE, "ArtifactType": "Dataset"}]},
            {"SourceUri": DATASET_PV},
        )
        _expect_edge(stub, DATASET_NODE, ACTION_ARN, "ContributedTo")
        stub.add_response(
            "list_pipeline_execution_steps",
            _steps(
                {"StepName": "Prepare", "Metadata": {}},
                {
                    "StepName": "PromptOptimization",
                    "Metadata": {"ProcessingJob": {"Arn": STEP_JOB_ARN}},
                },
            ),
            {"PipelineExecutionArn": EXECUTION_ARN},
        )
        _expect_edge(stub, STEP_NODE, ACTION_ARN, "ContributedTo")
        made = lineage.record_lineage(
            sm,
            _ctx(project_id=None, dataset_version=DATASET_PV, execution_arn=EXECUTION_ARN),
            None,
            None,
            None,
        )
        stub.assert_no_pending_responses()
    assert made == {"action": ACTION_ARN, "dataset": DATASET_NODE, "optimize_step": STEP_NODE}


@pytest.mark.parametrize("handle", [None, "s3://b/k.jsonl", "inline:presplit:train"])
def test_a_dataset_that_is_not_registered_gets_no_edge(handle):
    sm = mock.MagicMock()
    assert lineage.dataset_node_arn(sm, handle) is None
    sm.list_artifacts.assert_not_called()


def test_a_dataset_with_no_node_gets_no_edge():
    sm = mock.MagicMock()
    sm.list_artifacts.return_value = {"ArtifactSummaries": []}
    assert lineage.dataset_node_arn(sm, DATASET_PV) is None
    sm.create_artifact.assert_not_called()


def test_no_optimize_step_node_outside_a_pipeline_or_before_the_step_ran():
    sm = mock.MagicMock()
    assert lineage.optimize_step_node_arn(sm, None) is None
    sm.get_paginator.return_value.paginate.return_value = [
        _steps({"StepName": "PromptOptimization", "Metadata": {}})
    ]
    assert lineage.optimize_step_node_arn(sm, EXECUTION_ARN) is None


def test_a_failed_optional_edge_keeps_the_rest():
    sm = mock.MagicMock()
    sm.create_action.return_value = {"ActionArn": ACTION_ARN}
    sm.list_artifacts.side_effect = RuntimeError("AccessDenied")
    sm.get_paginator.return_value.paginate.return_value = [
        _steps(
            {"StepName": "PromptOptimization", "Metadata": {"ProcessingJob": {"Arn": STEP_JOB_ARN}}}
        )
    ]
    made = lineage.record_lineage(
        sm,
        _ctx(project_id=None, dataset_version=DATASET_PV, execution_arn=EXECUTION_ARN),
        None,
        None,
        None,
    )
    assert made == {"action": ACTION_ARN, "optimize_step": STEP_NODE}


# --- The pipeline run's own node --------------------------------------------------- #


def test_record_execution_wraps_the_run_and_links_it_to_the_project():
    sm = _client()
    with Stubber(sm) as stub:
        stub.add_response(
            "describe_context",
            {"ContextArn": CONTEXT_ARN, "ContextName": "p-123-aws-project"},
            {"ContextName": "p-123-aws-project"},
        )
        stub.add_response("list_artifacts", {"ArtifactSummaries": []}, {"SourceUri": EXECUTION_ARN})
        stub.add_response(
            "create_artifact",
            {"ArtifactArn": EXECUTION_NODE},
            {
                "ArtifactType": "PipelineExecution",
                "Source": {"SourceUri": EXECUTION_ARN},
                "Properties": {"runId": "r1"},
                "MetadataProperties": {"ProjectId": "p-123"},
                "Tags": ANY,
            },
        )
        _expect_edge(stub, EXECUTION_NODE, CONTEXT_ARN, "ContributedTo")
        assert lineage.record_execution(sm, _ctx(), EXECUTION_ARN) == EXECUTION_NODE
        stub.assert_no_pending_responses()


def test_record_execution_reuses_the_runs_artifact():
    sm = mock.MagicMock()
    sm.describe_context.return_value = {"ContextArn": CONTEXT_ARN}
    sm.list_artifacts.return_value = {
        "ArtifactSummaries": [{"ArtifactType": "PipelineExecution", "ArtifactArn": EXECUTION_NODE}]
    }
    assert lineage.record_execution(sm, _ctx(), EXECUTION_ARN) == EXECUTION_NODE
    sm.create_artifact.assert_not_called()
    sm.add_association.assert_called_once_with(
        SourceArn=EXECUTION_NODE, DestinationArn=CONTEXT_ARN, AssociationType="ContributedTo"
    )


def test_record_execution_skips_without_a_project_and_never_raises(caplog):
    sm = mock.MagicMock()
    assert lineage.record_execution(sm, _ctx(project_id=None), EXECUTION_ARN) is None
    sm.describe_context.assert_not_called()
    sm.describe_context.side_effect = RuntimeError("not found")
    sm.list_contexts.return_value = {"ContextSummaries": []}
    with caplog.at_level("WARNING"):
        assert lineage.record_execution(sm, _ctx(), EXECUTION_ARN) is None
    assert "is not in project p-123" in caplog.text
    sm.list_contexts.side_effect = RuntimeError("AccessDenied")
    assert lineage.record_execution(sm, _ctx(), EXECUTION_ARN) is None


# --- The task's lineage handle ----------------------------------------------------- #


def test_task_dataset_arn_must_be_a_dataset_arn():
    from sagemaker.train.prompt_optimization.task import PromptOptimizationTask

    task = PromptOptimizationTask("Q {{query}}", [{"query": "a"}], dataset_arn=DATASET_PV)
    assert task.dataset_arn == DATASET_PV
    assert PromptOptimizationTask("Q {{query}}", [{"query": "a"}]).dataset_arn is None
    with pytest.raises(ValueError, match="dataset_arn"):
        PromptOptimizationTask("Q {{query}}", [{"query": "a"}], dataset_arn="s3://b/k")


def test_finalize_in_a_step_reads_the_dataset_from_the_step_config():
    """A step rebuilds ctx from RunConfig: the DataSet is only on the dataset source."""
    from sagemaker.train.prompt_optimization.dataset_source import PreSplitDatasetSource
    from sagemaker.train.prompt_optimization.job_mode import RunConfig

    built = _ctx(
        dataset_source=PreSplitDatasetSource(
            train=[{"query": "q", "response": "r"}],
            heldout=[],
            train_version=DATASET_PV,
            require_heldout=False,
        )
    )
    # What a step sees: the dataset source rebuilt from the config, no dataset_version.
    step_ctx = _ctx(dataset_source=RunConfig.from_ctx(built).dataset_source())
    assert step_ctx.dataset_version is None
    seen = {}

    def fake_record(sm, ctx, **kwargs):
        seen["dataset_version"] = ctx.dataset_version
        return {}

    layout = mock.MagicMock()
    layout.apo_paths.return_value = (INPUT_S3, "s3://b/out")
    with mock.patch.object(lineage, "record_lineage", fake_record):
        job_runner._record_lineage(step_ctx, layout, "text", sagemaker_client=mock.MagicMock())
    assert seen["dataset_version"] == DATASET_PV
