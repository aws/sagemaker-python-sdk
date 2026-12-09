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
"""Unit tests for the generated Leaderboard and Candidate resources (the leaderboard API)."""

from __future__ import absolute_import

import datetime
import json
import logging
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import boto3.session
import botocore.exceptions
import pytest
from botocore.model import ServiceModel
from botocore.validate import validate_parameters

from sagemaker.core.resources import Base, Candidate, Leaderboard
from sagemaker.core.utils.utils import Unassigned
from sagemaker.core.shapes.shapes import (
    LeaderboardCandidateConfig,
    LeaderboardCandidateDimension,
    LeaderboardCandidateFilters,
    LeaderboardCandidateSummary,
    LeaderboardCustomerModelConfig,
    LeaderboardEvaluationResult,
    LeaderboardRequiredMetric,
    LeaderboardSortMetric,
    LeaderboardSummary,
    Tag,
)

NAME = "support-bot-models"
ARN = f"arn:aws:sagemaker:us-west-2:123456789012:leaderboard/{NAME}"
CANDIDATE_ID = "c-3rhl9ds4abc"
MODEL_REF = "arn:aws:sagemaker:us-west-2:123456789012:model-package/support-bot/3"
HUB_CONTENT = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/support-hub"
DATASET_ARN = f"{HUB_CONTENT}/DataSet/support-golden-v4/1.0.0"
CRITERIA_ARN = f"{HUB_CONTENT}/JsonDoc/support-bar/1.0.0"
RECORDED_AT = datetime.datetime(2026, 10, 22, 18, 0, tzinfo=datetime.timezone.utc)
KB_ARN = "arn:aws:bedrock:us-west-2:123456789012:knowledge-base/KB12345678"
SERVICE_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "sample" / "sagemaker" / "2017-07-24" / "service-2.json"
)


def leaderboard_response(**overrides):
    """A GetLeaderboard response as the service returns it."""
    response = {
        "Arn": ARN,
        "Name": NAME,
        "Type": "CUSTOMER_MODEL",
        "Description": "Candidate models for the support assistant",
        "RequiredMetrics": [{"CriterionName": "quality", "MetricNames": ["accuracy", "f1/score"]}],
        "Tags": [{"Key": "team", "Value": "support"}],
        "CreationTime": RECORDED_AT,
    }
    response.update(overrides)
    return response


def evaluation_result_response():
    """One EvaluationResults entry as GetCandidate returns it."""
    return {
        "CriterionName": "quality",
        "Metrics": {"accuracy": 0.91, "f1/score": 0.0},
        "Producer": "EXTERNAL",
        "SourceId": "nightly-eval-2026-10-22",
        "RecordedAt": RECORDED_AT,
        "IngestedAt": RECORDED_AT,
    }


def candidate_response(candidate_id=CANDIDATE_ID, **overrides):
    """A GetCandidate response as the service returns it."""
    response = {
        "CandidateId": candidate_id,
        "LeaderboardArn": ARN,
        "DisplayName": "llama-ft-v3",
        "Labels": {"stage": "experiment"},
        "CandidateConfig": {
            "CustomerModelConfig": {
                "ModelRef": MODEL_REF,
                "DatasetArn": DATASET_ARN,
                "EvalCriteriaArn": CRITERIA_ARN,
            }
        },
        "EvaluationResults": [evaluation_result_response()],
        "CreationTime": RECORDED_AT,
        "LastModifiedTime": RECORDED_AT,
    }
    response.update(overrides)
    return response


def candidate_summary(candidate_id):
    """One ListCandidates item. Summaries carry no LeaderboardArn."""
    return {
        "CandidateId": candidate_id,
        "DisplayName": f"cand-{candidate_id}",
        "Labels": {"stage": "experiment"},
        "EvaluationResults": [
            {"CriterionName": "quality", "Metrics": {"accuracy": 0.9}, "RecordedAt": RECORDED_AT}
        ],
    }


def candidate_config():
    """The CandidateConfig shape of the create examples."""
    return LeaderboardCandidateConfig(
        customer_model_config=LeaderboardCustomerModelConfig(
            model_ref=MODEL_REF, dataset_arn=DATASET_ARN, eval_criteria_arn=CRITERIA_ARN
        )
    )


@pytest.fixture
def client():
    """A mocked SageMaker client returned by every client lookup of the resources."""
    mock_client = MagicMock()
    mock_client.get_leaderboard.return_value = leaderboard_response()
    mock_client.get_candidate.side_effect = lambda **kwargs: candidate_response(
        candidate_id=kwargs["CandidateId"]
    )
    with patch.object(Base, "get_sagemaker_client", return_value=mock_client):
        yield mock_client


class TestLeaderboardCreate:
    """Leaderboard.create()."""

    def test_create_sends_the_request_and_returns_the_read_resource(self, client):
        """create() serializes nested shapes, then reads the leaderboard back by ARN."""
        client.create_leaderboard.return_value = {"Arn": ARN}

        created = Leaderboard.create(
            name=NAME,
            type="CUSTOMER_MODEL",
            description="Candidate models for the support assistant",
            required_metrics=[
                LeaderboardRequiredMetric(
                    criterion_name="quality", metric_names=["accuracy", "f1/score"]
                )
            ],
            tags=[Tag(key="team", value="support")],
            client_token="token-1",
        )

        client.create_leaderboard.assert_called_once_with(
            Name=NAME,
            Type="CUSTOMER_MODEL",
            Description="Candidate models for the support assistant",
            RequiredMetrics=[{"CriterionName": "quality", "MetricNames": ["accuracy", "f1/score"]}],
            ClientToken="token-1",
            Tags=[{"Key": "team", "Value": "support"}],
        )
        client.get_leaderboard.assert_called_once_with(Arn=ARN)
        assert isinstance(created, Leaderboard)
        assert created.arn == ARN
        assert created.name == NAME
        assert created.type == "CUSTOMER_MODEL"
        assert created.required_metrics[0].metric_names == ["accuracy", "f1/score"]
        assert created.tags[0].key == "team"
        assert created.creation_time == RECORDED_AT

    def test_omitted_optionals_are_left_out_of_the_request(self, client):
        """Unset members, including the client token, are not sent."""
        client.create_leaderboard.return_value = {"Arn": ARN}

        Leaderboard.create(name=NAME, type="CUSTOMER_MODEL")

        assert client.create_leaderboard.call_args.kwargs == {
            "Name": NAME,
            "Type": "CUSTOMER_MODEL",
        }

    def test_session_and_region_bind_to_the_object(self):
        """The session and region of create() reach the client lookup and stay on the object."""
        session = boto3.session.Session(region_name="us-east-1")
        mock_client = MagicMock()
        mock_client.create_leaderboard.return_value = {"Arn": ARN}
        mock_client.get_leaderboard.return_value = leaderboard_response()

        with patch.object(Base, "get_sagemaker_client", return_value=mock_client) as get_client:
            leaderboard = Leaderboard.create(
                name=NAME, type="CUSTOMER_MODEL", session=session, region="us-east-1"
            )

        get_client.assert_called_with(
            session=session, region_name="us-east-1", service_name="sagemaker"
        )
        assert leaderboard._session is session
        assert leaderboard._region == "us-east-1"


class TestLeaderboardGetRefreshDelete:
    """Leaderboard.get(), refresh() and delete()."""

    def test_get_name_is_the_leaderboard_name(self, client):
        """get_name() returns the leaderboard name."""
        assert Leaderboard.get(arn=ARN).get_name() == NAME

    def test_get_reads_by_arn(self, client):
        """get() passes the ARN as Arn and decodes the response."""
        leaderboard = Leaderboard.get(arn=ARN)

        client.get_leaderboard.assert_called_once_with(Arn=ARN)
        assert leaderboard.name == NAME
        assert leaderboard.description == "Candidate models for the support assistant"

    def test_refresh_updates_the_object_in_place(self, client):
        """refresh() re-reads by the object's ARN and applies the new values."""
        leaderboard = Leaderboard.get(arn=ARN)
        client.get_leaderboard.return_value = leaderboard_response(Description="updated")

        assert leaderboard.refresh() is leaderboard
        assert leaderboard.description == "updated"
        assert client.get_leaderboard.call_args.kwargs == {"Arn": ARN}

    def test_delete_sends_the_arn(self, client):
        """delete() calls DeleteLeaderboard with the object's ARN."""
        leaderboard = Leaderboard.get(arn=ARN)

        assert leaderboard.delete() is None
        client.delete_leaderboard.assert_called_once_with(Arn=ARN)

    def test_service_errors_surface_as_client_errors(self, client):
        """A ResourceNotFound from the service propagates unchanged."""
        client.get_leaderboard.side_effect = botocore.exceptions.ClientError(
            {"Error": {"Code": "ResourceNotFound", "Message": "not found"}},
            "GetLeaderboard",
        )

        with pytest.raises(botocore.exceptions.ClientError) as error:
            Leaderboard.get(arn=ARN)
        assert error.value.response["Error"]["Code"] == "ResourceNotFound"

    def test_delete_with_candidates_raises_conflict(self, client):
        """DeleteLeaderboard refuses a leaderboard that still has candidates."""
        client.delete_leaderboard.side_effect = botocore.exceptions.ClientError(
            {"Error": {"Code": "ConflictException", "Message": "has candidates"}},
            "DeleteLeaderboard",
        )
        leaderboard = Leaderboard.get(arn=ARN)

        with pytest.raises(botocore.exceptions.ClientError) as error:
            leaderboard.delete()
        assert error.value.response["Error"]["Code"] == "ConflictException"


def leaderboard_summary(name):
    """One ListLeaderboards item."""
    return {
        "Arn": f"arn:aws:sagemaker:us-west-2:123456789012:leaderboard/{name}",
        "Name": name,
        "CreationTime": RECORDED_AT,
        "LastModifiedTime": RECORDED_AT,
    }


class TestLeaderboardGetAll:
    """Leaderboard.get_all(), backed by ListLeaderboards."""

    @pytest.fixture
    def by_arn(self, client):
        """GetLeaderboard answers with the leaderboard the request names."""
        client.get_leaderboard.side_effect = lambda **kwargs: leaderboard_response(
            Arn=kwargs["Arn"], Name=kwargs["Arn"].rsplit("/", 1)[-1]
        )
        return client

    def test_pages_and_reads_each_leaderboard_by_arn(self, by_arn):
        """Every page is read, and each listed leaderboard is read back by its ARN."""
        by_arn.list_leaderboards.side_effect = [
            {"Items": [leaderboard_summary("lb-1")], "NextToken": "t1"},
            {"Items": [leaderboard_summary("lb-2")]},
        ]

        leaderboards = list(Leaderboard.get_all())

        assert [lb.name for lb in leaderboards] == ["lb-1", "lb-2"]
        first_call, second_call = by_arn.list_leaderboards.call_args_list
        assert first_call.kwargs == {}
        assert second_call.kwargs == {"NextToken": "t1"}
        assert [c.kwargs for c in by_arn.get_leaderboard.call_args_list] == [
            {"Arn": leaderboard_summary("lb-1")["Arn"]},
            {"Arn": leaderboard_summary("lb-2")["Arn"]},
        ]

    def test_listed_leaderboards_have_the_full_attributes(self, by_arn):
        """A listed leaderboard carries what GetLeaderboard returns, not only the summary."""
        by_arn.list_leaderboards.return_value = {"Items": [leaderboard_summary("lb-1")]}

        leaderboard = next(iter(Leaderboard.get_all()))

        assert leaderboard.type == "CUSTOMER_MODEL"
        assert leaderboard.required_metrics[0].criterion_name == "quality"
        assert leaderboard.creation_time == RECORDED_AT

    def test_listed_leaderboards_can_be_deleted(self, by_arn):
        """A listed leaderboard is addressable, so delete() sends its ARN."""
        by_arn.list_leaderboards.return_value = {"Items": [leaderboard_summary("lb-1")]}

        next(iter(Leaderboard.get_all())).delete()

        by_arn.delete_leaderboard.assert_called_once_with(Arn=leaderboard_summary("lb-1")["Arn"])

    def test_no_leaderboards(self, client):
        """An account without leaderboards lists nothing and reads nothing."""
        client.list_leaderboards.return_value = {"Items": []}

        assert list(Leaderboard.get_all()) == []
        client.get_leaderboard.assert_not_called()

    def test_summary_shape(self):
        """LeaderboardSummary holds the four ListLeaderboards fields, all optional."""
        summary = LeaderboardSummary(arn=ARN, name=NAME)

        assert (summary.arn, summary.name) == (ARN, NAME)
        assert isinstance(summary.creation_time, Unassigned)
        assert isinstance(summary.last_modified_time, Unassigned)


class TestCandidateCreate:
    """Candidate.create(), backed by AddCandidate."""

    def test_create_calls_add_candidate_and_returns_the_read_resource(self, client):
        """create() sends AddCandidate, then reads the candidate back by both identifiers."""
        client.add_candidate.return_value = {"CandidateId": CANDIDATE_ID}

        created = Candidate.create(
            leaderboard_arn=ARN,
            candidate_config=candidate_config(),
            evaluation_results=[
                LeaderboardEvaluationResult(
                    criterion_name="quality",
                    metrics={"accuracy": 0.91, "f1/score": 0.0},
                    recorded_at=RECORDED_AT,
                    producer="EXTERNAL",
                    source_id="nightly-eval-2026-10-22",
                )
            ],
            display_name="llama-ft-v3",
            labels={"stage": "experiment"},
            client_token="token-1",
        )

        client.add_candidate.assert_called_once_with(
            LeaderboardArn=ARN,
            DisplayName="llama-ft-v3",
            Labels={"stage": "experiment"},
            CandidateConfig={
                "CustomerModelConfig": {
                    "ModelRef": MODEL_REF,
                    "DatasetArn": DATASET_ARN,
                    "EvalCriteriaArn": CRITERIA_ARN,
                }
            },
            EvaluationResults=[
                {
                    "CriterionName": "quality",
                    "Metrics": {"accuracy": 0.91, "f1/score": 0.0},
                    "Producer": "EXTERNAL",
                    "SourceId": "nightly-eval-2026-10-22",
                    "RecordedAt": RECORDED_AT,
                }
            ],
            ClientToken="token-1",
        )
        client.get_candidate.assert_called_once_with(LeaderboardArn=ARN, CandidateId=CANDIDATE_ID)
        assert isinstance(created, Candidate)
        assert created.candidate_id == CANDIDATE_ID
        assert created.leaderboard_arn == ARN
        assert created.candidate_config.customer_model_config.model_ref == MODEL_REF
        assert created.evaluation_results[0].metrics == {"accuracy": 0.91, "f1/score": 0.0}
        assert created.evaluation_results[0].ingested_at == RECORDED_AT

    def test_there_is_no_add_method(self):
        """AddCandidate is exposed only as create(), not as a second add() method."""
        assert not hasattr(Candidate, "add")


class TestCandidateDimensions:
    """CustomerModelConfig.Dimensions, and DatasetArn being optional."""

    @staticmethod
    def rag_config(**overrides):
        """A RAG candidate: no dataset, with a knowledge base and number of results."""
        return LeaderboardCandidateConfig(
            customer_model_config=LeaderboardCustomerModelConfig(
                model_ref=MODEL_REF,
                eval_criteria_arn=CRITERIA_ARN,
                dimensions=[
                    LeaderboardCandidateDimension(key="RAG_KNOWLEDGE_BASE_ARN", value=KB_ARN),
                    LeaderboardCandidateDimension(key="RAG_NUMBER_OF_RESULTS", value="5"),
                ],
                **overrides,
            )
        )

    def test_create_sends_dimensions_and_omits_the_unset_dataset_arn(self, client):
        """Dimensions go out in order, and an unset DatasetArn is not sent at all."""
        client.add_candidate.return_value = {"CandidateId": CANDIDATE_ID}

        Candidate.create(
            leaderboard_arn=ARN,
            candidate_config=self.rag_config(),
            evaluation_results=[
                LeaderboardEvaluationResult(
                    criterion_name="quality", metrics={"accuracy": 0.9}, recorded_at=RECORDED_AT
                )
            ],
        )

        sent = client.add_candidate.call_args.kwargs["CandidateConfig"]
        assert sent == {
            "CustomerModelConfig": {
                "ModelRef": MODEL_REF,
                "EvalCriteriaArn": CRITERIA_ARN,
                "Dimensions": [
                    {"Key": "RAG_KNOWLEDGE_BASE_ARN", "Value": KB_ARN},
                    {"Key": "RAG_NUMBER_OF_RESULTS", "Value": "5"},
                ],
            }
        }

    def test_get_returns_dimensions_as_shapes(self, client):
        """GetCandidate dimensions come back as LeaderboardCandidateDimension objects."""
        client.get_candidate.side_effect = None
        client.get_candidate.return_value = candidate_response(
            CandidateConfig={
                "CustomerModelConfig": {
                    "ModelRef": MODEL_REF,
                    "EvalCriteriaArn": CRITERIA_ARN,
                    "Dimensions": [
                        {"Key": "RAG_KNOWLEDGE_BASE_ARN", "Value": KB_ARN},
                        {"Key": "RAG_NUMBER_OF_RESULTS", "Value": "5"},
                    ],
                }
            }
        )

        config = Candidate.get(
            leaderboard_arn=ARN, candidate_id=CANDIDATE_ID
        ).candidate_config.customer_model_config

        assert [(d.key, d.value) for d in config.dimensions] == [
            ("RAG_KNOWLEDGE_BASE_ARN", KB_ARN),
            ("RAG_NUMBER_OF_RESULTS", "5"),
        ]
        assert all(isinstance(d, LeaderboardCandidateDimension) for d in config.dimensions)
        assert isinstance(config.dataset_arn, Unassigned)

    def test_get_without_dimensions_leaves_them_unassigned(self, client):
        """A candidate that has no dimensions reports none, and keeps its DatasetArn."""
        config = Candidate.get(
            leaderboard_arn=ARN, candidate_id=CANDIDATE_ID
        ).candidate_config.customer_model_config

        assert isinstance(config.dimensions, Unassigned)
        assert config.dataset_arn == DATASET_ARN

    def test_get_all_candidates_carry_dimensions(self, client):
        """Listed candidates are read back in full, so they report their dimensions."""
        client.list_candidates.return_value = {
            "Items": [candidate_summary("c-1")],
        }
        client.get_candidate.side_effect = None
        client.get_candidate.return_value = candidate_response(
            candidate_id="c-1",
            CandidateConfig={
                "CustomerModelConfig": {
                    "ModelRef": MODEL_REF,
                    "EvalCriteriaArn": CRITERIA_ARN,
                    "Dimensions": [{"Key": "RAG_NUMBER_OF_RESULTS", "Value": "10"}],
                }
            },
        )

        candidates = list(Candidate.get_all(leaderboard_arn=ARN))

        dimensions = candidates[0].candidate_config.customer_model_config.dimensions
        assert [(d.key, d.value) for d in dimensions] == [("RAG_NUMBER_OF_RESULTS", "10")]

    def test_summary_shape_accepts_dimensions(self):
        """A ListCandidates summary can carry a candidate config with dimensions."""
        summary = LeaderboardCandidateSummary(
            candidate_id="c-1",
            candidate_config=self.rag_config(),
        )

        dimensions = summary.candidate_config.customer_model_config.dimensions
        assert [d.key for d in dimensions] == ["RAG_KNOWLEDGE_BASE_ARN", "RAG_NUMBER_OF_RESULTS"]


class TestCandidateConfigAgainstServiceModel:
    """The sample service model declares the dimension contract.

    botocore checks required members and minimum lengths on the client. Patterns, the list
    maximum and the supported keys are enforced by the service, so for those the model is
    asserted to declare them.
    """

    @pytest.fixture(scope="class")
    def model(self):
        """The sample service model as botocore loads it."""
        return ServiceModel(json.loads(SERVICE_MODEL_PATH.read_text()), "sagemaker")

    @pytest.fixture(scope="class")
    def add_candidate_input(self, model):
        """The AddCandidate input shape."""
        return model.operation_model("AddCandidate").input_shape

    @staticmethod
    def request(dimensions, **config):
        """An AddCandidate request around the given dimensions and config members."""
        return {
            "LeaderboardArn": ARN,
            "CandidateConfig": {
                "CustomerModelConfig": {
                    "ModelRef": MODEL_REF,
                    "EvalCriteriaArn": CRITERIA_ARN,
                    **config,
                    "Dimensions": dimensions,
                }
            },
            "EvaluationResults": [
                {
                    "CriterionName": "quality",
                    "Metrics": {"accuracy": 0.9},
                    "RecordedAt": RECORDED_AT,
                }
            ],
        }

    def test_dimensions_without_a_dataset_arn_are_valid(self, add_candidate_input):
        """DatasetArn is optional, and Dimensions accept the documented keys."""
        dimensions = [
            {"Key": "RAG_KNOWLEDGE_BASE_ARN", "Value": KB_ARN},
            {"Key": "RAG_NUMBER_OF_RESULTS", "Value": "5"},
            {"Key": "PROMPT_TEMPLATE_ARN", "Value": "arn:aws:bedrock:us-west-2:1:prompt/P:1"},
        ]

        validate_parameters(self.request(dimensions), add_candidate_input)

    def test_the_dataset_arn_is_still_accepted(self, add_candidate_input):
        """Callers that send a DatasetArn are unaffected."""
        validate_parameters(
            self.request([{"Key": "RAG_NUMBER_OF_RESULTS", "Value": "5"}], DatasetArn=DATASET_ARN),
            add_candidate_input,
        )

    @pytest.mark.parametrize(
        "dimension",
        [
            {"Key": "RAG_NUMBER_OF_RESULTS"},  # Value is required
            {"Value": "5"},  # Key is required
            {"Key": "", "Value": "5"},  # Key has a minimum length of 1
            {"Key": "RAG_NUMBER_OF_RESULTS", "Value": ""},  # Value has a minimum length of 1
        ],
    )
    def test_incomplete_dimensions_are_rejected_client_side(self, add_candidate_input, dimension):
        """A dimension needs a non-empty Key and Value, which botocore checks before sending."""
        with pytest.raises(botocore.exceptions.ParamValidationError):
            validate_parameters(self.request([dimension]), add_candidate_input)

    def test_the_model_declares_the_service_enforced_constraints(self, model):
        """Key and value patterns and the list size are declared, and the key is not an enum."""
        key = model.shape_for("LeaderboardCandidateDimensionKey")
        value = model.shape_for("LeaderboardCandidateDimensionValue")
        dimensions = model.shape_for("LeaderboardCandidateDimensionList")
        config = model.shape_for("LeaderboardCustomerModelConfig")

        assert key.type_name == "string" and not key.enum
        assert (key.metadata["min"], key.metadata["max"]) == (1, 64)
        assert key.metadata["pattern"] == "[A-Z][A-Z0-9_]*"
        assert (value.metadata["min"], value.metadata["max"]) == (1, 2048)
        assert value.metadata["pattern"] == "[^|\\s]+"
        assert dimensions.metadata["max"] == 50
        assert config.required_members == ["ModelRef", "EvalCriteriaArn"]


class TestLeaderboardErrorsInServiceModel:
    """The leaderboard operations declare the errors the service returns."""

    NOT_FOUND_OPERATIONS = [
        "AddCandidate",
        "DeleteCandidate",
        "DeleteLeaderboard",
        "GetCandidate",
        "GetLeaderboard",
        "ListCandidates",
    ]
    ALL_OPERATIONS = NOT_FOUND_OPERATIONS + ["CreateLeaderboard", "ListLeaderboards"]

    @pytest.fixture(scope="class")
    def model(self):
        """The sample service model as botocore loads it."""
        return ServiceModel(json.loads(SERVICE_MODEL_PATH.read_text()), "sagemaker")

    @staticmethod
    def errors(model, operation):
        """The names of the error shapes an operation declares."""
        return {shape.name for shape in model.operation_model(operation).error_shapes}

    @pytest.mark.parametrize("operation", NOT_FOUND_OPERATIONS)
    def test_missing_resource_is_the_shared_resource_not_found(self, model, operation):
        """A missing leaderboard or candidate is SageMaker's shared ResourceNotFound."""
        assert "ResourceNotFound" in self.errors(model, operation)

    @pytest.mark.parametrize("operation", ALL_OPERATIONS)
    def test_no_operation_declares_a_leaderboard_specific_not_found(self, model, operation):
        """No leaderboard operation declares a separate ResourceNotFoundException."""
        assert "ResourceNotFoundException" not in self.errors(model, operation)

    def test_there_is_no_resource_not_found_exception_shape(self, model):
        """The model has no ResourceNotFoundException to collide with ResourceNotFound."""
        assert "ResourceNotFoundException" not in model.shape_names

    def test_add_candidate_declares_the_candidate_limit(self, model):
        """AddCandidate fails with ResourceLimitExceeded past the per-leaderboard limit."""
        assert "ResourceLimitExceeded" in self.errors(model, "AddCandidate")

    def test_delete_leaderboard_declares_conflict(self, model):
        """DeleteLeaderboard refuses a leaderboard that still has candidates."""
        assert "ConflictException" in self.errors(model, "DeleteLeaderboard")

    @pytest.mark.parametrize("operation", ["ListCandidates", "ListLeaderboards"])
    def test_list_responses_hold_only_items_and_next_token(self, model, operation):
        """A paginated response has no field besides the result list and the token."""
        output = model.operation_model(operation).output_shape

        assert set(output.members) == {"Items", "NextToken"}


class TestLeaderboardInputPatternsInServiceModel:
    """The model declares the input patterns the service validates.

    botocore does not check patterns on the client, so these assert the declared pattern and that
    the test fixtures in this module match it.
    """

    @pytest.fixture(scope="class")
    def model(self):
        """The sample service model as botocore loads it."""
        return ServiceModel(json.loads(SERVICE_MODEL_PATH.read_text()), "sagemaker")

    @staticmethod
    def declared(model, shape_name):
        """The shape's declared pattern."""
        return model.shape_for(shape_name).metadata["pattern"]

    @classmethod
    def matches(cls, model, shape_name, value):
        """Match a pattern with no Unicode classes, anchored as the service applies it.

        Python's re has no \\p{...} classes, so patterns that use them are compared as strings.
        """
        pattern = cls.declared(model, shape_name)
        assert "\\p{" not in pattern, shape_name
        return bool(re.fullmatch(pattern, value))

    @pytest.mark.parametrize(
        "member, shape_name",
        [
            ("DatasetArn", "LeaderboardDatasetArn"),
            ("EvalCriteriaArn", "LeaderboardEvalCriteriaArn"),
            ("PromptTemplateArn", "LeaderboardPromptTemplateArn"),
        ],
    )
    def test_customer_model_config_members_use_dedicated_shapes(self, model, member, shape_name):
        """Each ARN member has its own shape rather than a shared generic ARN."""
        config = model.shape_for("LeaderboardCustomerModelConfig")

        assert config.members[member].name == shape_name
        assert "LeaderboardCustomerArn" not in model.shape_names

    def test_dataset_is_a_hub_dataset_or_an_s3_uri(self, model):
        """DatasetArn is a hub-content DataSet ARN or an s3:// URI."""
        pattern = self.declared(model, "LeaderboardDatasetArn")
        hub_dataset, s3_uri = pattern[1:-1].split("|s3://", 1)

        assert re.fullmatch(hub_dataset, DATASET_ARN)
        assert not re.fullmatch(hub_dataset, "arn:aws:s3:::my-eval-dataset/data")
        assert s3_uri.startswith("[a-z0-9]")

    @pytest.mark.parametrize(
        "value, valid",
        [
            (CRITERIA_ARN, True),
            ("arn:aws:sagemaker:us-west-2:123456789012:eval-criteria/legacy-form", False),
        ],
    )
    def test_eval_criteria_is_a_hub_json_doc(self, model, value, valid):
        """EvalCriteriaArn is a hub-content JsonDoc ARN."""
        assert self.matches(model, "LeaderboardEvalCriteriaArn", value) is valid

    def test_prompt_template_is_a_hub_content_or_bedrock_prompt(self, model):
        """PromptTemplateArn is a hub-content ARN or a Bedrock prompt ARN."""
        pattern = self.declared(model, "LeaderboardPromptTemplateArn")

        assert ":hub-content/" in pattern
        assert ":bedrock:" in pattern and ":prompt/" in pattern

    @pytest.mark.parametrize(
        "shape_name, value, valid",
        [
            ("LeaderboardSourceId", "nightly-eval-2026-10-22", True),
            ("LeaderboardSourceId", "has space", False),
            ("LeaderboardSourceUrl", "https://example.com/run/1", True),
            ("LeaderboardSourceUrl", "http://example.com/run/1", False),
        ],
    )
    def test_source_id_and_https_source_url(self, model, shape_name, value, valid):
        """SourceId is an MLflow-style run id and SourceUrl must be https."""
        assert self.matches(model, shape_name, value) is valid

    @pytest.mark.parametrize(
        "shape_name, pattern",
        [
            ("LeaderboardCandidateDisplayName", "[\\p{L}\\p{M}\\p{Z}\\p{S}\\p{N}\\p{P}]*"),
            ("LeaderboardReferenceValue", "[\\p{L}\\p{M}\\p{Z}\\p{S}\\p{N}\\p{P}]*"),
            ("LeaderboardLabelKey", "([\\p{L}\\p{Z}\\p{N}_.:/=+\\-@]*)"),
            ("LeaderboardLabelValue", "([\\p{L}\\p{Z}\\p{N}_.:/=+\\-@]*)"),
            ("LeaderboardReferenceKey", "([\\p{L}\\p{Z}\\p{N}_.:/=+\\-@]*)"),
        ],
    )
    def test_text_fields_use_sagemaker_patterns(self, model, shape_name, pattern):
        """Display names, labels and references reuse SageMaker's description and tag patterns."""
        assert self.declared(model, shape_name) == pattern


class TestCandidateGetRefreshDelete:
    """Candidate.get(), refresh() and delete()."""

    def test_get_reads_by_both_identifiers(self, client):
        """get() sends LeaderboardArn and CandidateId."""
        candidate = Candidate.get(leaderboard_arn=ARN, candidate_id=CANDIDATE_ID)

        client.get_candidate.assert_called_once_with(LeaderboardArn=ARN, CandidateId=CANDIDATE_ID)
        assert candidate.display_name == "llama-ft-v3"
        assert candidate.last_modified_time == RECORDED_AT

    def test_get_name_is_the_candidate_id(self, client, caplog):
        """get_name() returns the candidate id, and delete() logs it without an error."""
        candidate = Candidate.get(leaderboard_arn=ARN, candidate_id=CANDIDATE_ID)

        with caplog.at_level(logging.INFO):
            assert candidate.get_name() == CANDIDATE_ID
            candidate.delete()

        assert not [record for record in caplog.records if record.levelno >= logging.ERROR]

    def test_refresh_and_delete_use_both_identifiers(self, client):
        """Object methods address the candidate by its leaderboard ARN and id."""
        candidate = Candidate.get(leaderboard_arn=ARN, candidate_id=CANDIDATE_ID)

        candidate.refresh()
        candidate.delete()

        assert client.get_candidate.call_args.kwargs == {
            "LeaderboardArn": ARN,
            "CandidateId": CANDIDATE_ID,
        }
        client.delete_candidate.assert_called_once_with(
            LeaderboardArn=ARN, CandidateId=CANDIDATE_ID
        )


class TestCandidateGetAll:
    """Candidate.get_all(), backed by ListCandidates."""

    def test_pages_and_builds_addressable_candidates(self, client):
        """Every page is read, and each listed candidate carries the request's leaderboard ARN."""
        client.list_candidates.side_effect = [
            {"Items": [candidate_summary("c-1")], "NextToken": "t1"},
            {"Items": [candidate_summary("c-2")]},
        ]

        candidates = list(
            Candidate.get_all(
                leaderboard_arn=ARN,
                filters=LeaderboardCandidateFilters(dataset_arn=DATASET_ARN),
                sort_by="METRIC",
                sort_metric=LeaderboardSortMetric(criterion_name="quality", metric_name="accuracy"),
                sort_order="DESCENDING",
            )
        )

        assert [c.candidate_id for c in candidates] == ["c-1", "c-2"]
        assert all(c.leaderboard_arn == ARN for c in candidates)
        first_call, second_call = client.list_candidates.call_args_list
        assert first_call.kwargs == {
            "LeaderboardArn": ARN,
            "Filters": {"DatasetArn": DATASET_ARN},
            "SortBy": "METRIC",
            "SortMetric": {"CriterionName": "quality", "MetricName": "accuracy"},
            "SortOrder": "DESCENDING",
        }
        assert second_call.kwargs["NextToken"] == "t1"

    def test_listed_candidates_are_read_back_in_full(self, client):
        """Each listed candidate is refreshed, so it has the full GetCandidate attributes."""
        client.list_candidates.return_value = {
            "Items": [candidate_summary("c-1")],
        }

        candidate = next(iter(Candidate.get_all(leaderboard_arn=ARN)))

        client.get_candidate.assert_called_once_with(LeaderboardArn=ARN, CandidateId="c-1")
        assert candidate.creation_time == RECORDED_AT
        assert candidate.evaluation_results[0].producer == "EXTERNAL"

    def test_empty_list(self, client):
        """A leaderboard with no candidates yields nothing."""
        client.list_candidates.return_value = {"Items": []}

        assert list(Candidate.get_all(leaderboard_arn=ARN)) == []
