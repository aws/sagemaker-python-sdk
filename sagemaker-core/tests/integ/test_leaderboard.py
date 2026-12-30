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
"""Integration tests for the Leaderboard and Candidate resources.

The leaderboard operations are not in public botocore until launch. Until then these tests run
only where the internal SageMaker model is loaded into botocore, for example with::

    aws configure add-model --service-model file://sagemaker-2017-07-24.normal.json \\
        --service-name sagemaker
    export AWS_ENDPOINT_URL_SAGEMAKER=https://<beta-endpoint>   # an allow-listed stage

Everywhere else the module is skipped, so the shared integ job is unaffected.

The candidate config ARNs default to synthetic values. Set LEADERBOARD_INTEG_DATASET_ARN and
LEADERBOARD_INTEG_EVAL_CRITERIA_ARN when the stage requires existing resources.
"""

from __future__ import absolute_import

import datetime
import os
import time

import boto3
import botocore.exceptions
import pytest

from sagemaker.core.common_utils import unique_name_from_base
from sagemaker.core.resources import Candidate, Leaderboard
from sagemaker.core.shapes.shapes import (
    LeaderboardCandidateConfig,
    LeaderboardCustomerModelConfig,
    LeaderboardEvaluationResult,
    LeaderboardRequiredMetric,
    LeaderboardSortMetric,
)

REGION = os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-west-2"))


def _leaderboard_operations_available() -> bool:
    """Return True when the loaded botocore SageMaker model has the leaderboard operations."""
    try:
        client = boto3.session.Session(region_name=REGION).client("sagemaker")
    except Exception:  # pylint: disable=broad-except
        return False
    return hasattr(client, "create_leaderboard") and hasattr(client, "list_candidates")


pytestmark = pytest.mark.skipif(
    not _leaderboard_operations_available(),
    reason="leaderboard operations are not in the loaded botocore SageMaker model",
)


def _account_id() -> str:
    return boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]


def _candidate_config(model_ref: str) -> LeaderboardCandidateConfig:
    account = _account_id()
    hub_content = f"arn:aws:sagemaker:{REGION}:{account}:hub-content/sdk-integ-hub"
    dataset_arn = os.environ.get(
        "LEADERBOARD_INTEG_DATASET_ARN",
        f"{hub_content}/DataSet/leaderboard-integ-dataset/1.0.0",
    )
    eval_criteria_arn = os.environ.get(
        "LEADERBOARD_INTEG_EVAL_CRITERIA_ARN",
        f"{hub_content}/JsonDoc/leaderboard-integ-criteria/1.0.0",
    )
    return LeaderboardCandidateConfig(
        customer_model_config=LeaderboardCustomerModelConfig(
            model_ref=model_ref, dataset_arn=dataset_arn, eval_criteria_arn=eval_criteria_arn
        )
    )


def _evaluation_results(accuracy: float):
    return [
        LeaderboardEvaluationResult(
            criterion_name="quality",
            metrics={"accuracy": accuracy, "f1/score": accuracy - 0.01},
            recorded_at=datetime.datetime.now(datetime.timezone.utc),
            producer="EXTERNAL",
            source_id="sagemaker-python-sdk-integ",
        )
    ]


# list_candidates trails Candidate.create by a few seconds (about 4s for the first candidate and
# 7s for three, measured), so listing straight after a create can return nothing.
LIST_CONSISTENCY_TIMEOUT_SECONDS = 60
LIST_CONSISTENCY_POLL_SECONDS = 2


def _list_candidates(leaderboard, **kwargs):
    return list(Candidate.get_all(leaderboard_arn=leaderboard.arn, region=REGION, **kwargs))


def _wait_for_candidates(leaderboard, count, **kwargs):
    """List the candidates, retrying until ``count`` are visible or the timeout expires.

    The list also lags behind a delete: it can still return a deleted candidate, and reading
    that entry then raises ResourceNotFound. That is treated as "not settled yet" and retried.
    """
    deadline = time.monotonic() + LIST_CONSISTENCY_TIMEOUT_SECONDS
    while True:
        try:
            listed = _list_candidates(leaderboard, **kwargs)
        except botocore.exceptions.ClientError as error:
            if error.response["Error"]["Code"] != "ResourceNotFound":
                raise
            listed = None
        if listed is not None and len(listed) == count:
            return listed
        if time.monotonic() >= deadline:
            seen = "a stale entry" if listed is None else f"{len(listed)}"
            raise AssertionError(
                f"expected {count} candidates on {leaderboard.name} within "
                f"{LIST_CONSISTENCY_TIMEOUT_SECONDS}s, last listing returned {seen}"
            )
        time.sleep(LIST_CONSISTENCY_POLL_SECONDS)


def _create_candidate(created_candidates, **kwargs):
    """Create a candidate and record it, so cleanup does not depend on listing."""
    candidate = Candidate.create(region=REGION, **kwargs)
    created_candidates.append(candidate)
    return candidate


def _delete_quietly(resource):
    """Delete a resource, ignoring a missing one so cleanup never masks a test failure."""
    try:
        resource.delete()
    except botocore.exceptions.ClientError as error:
        if error.response["Error"]["Code"] != "ResourceNotFound":
            raise


@pytest.fixture
def created_candidates():
    """Candidates a test created, so the leaderboard can be cleaned up without listing."""
    return []


@pytest.fixture
def leaderboard(created_candidates):
    """A fresh leaderboard, deleted with the candidates the test created."""
    created = Leaderboard.create(
        name=unique_name_from_base("sdk-integ-lb"),
        type="CUSTOMER_MODEL",
        description="sagemaker-python-sdk integration test",
        required_metrics=[
            LeaderboardRequiredMetric(criterion_name="quality", metric_names=["accuracy"])
        ],
        region=REGION,
    )
    yield created
    try:
        # Delete by the recorded ids: listing can lag behind create and would miss them,
        # which leaves the leaderboard undeletable ("Leaderboard has candidates").
        for candidate in created_candidates:
            _delete_quietly(candidate)
    finally:
        _delete_quietly(created)


def test_leaderboard_create_get_refresh(leaderboard):
    """create() returns the read-back leaderboard, and get()/refresh() read the same one."""
    assert leaderboard.arn.endswith(f":leaderboard/{leaderboard.name}")
    assert leaderboard.type == "CUSTOMER_MODEL"
    assert leaderboard.required_metrics[0].metric_names == ["accuracy"]
    assert leaderboard.creation_time is not None

    fetched = Leaderboard.get(arn=leaderboard.arn, region=REGION)
    assert fetched.name == leaderboard.name
    assert fetched.description == "sagemaker-python-sdk integration test"
    assert leaderboard.refresh() is leaderboard


def test_candidate_lifecycle(leaderboard, created_candidates):
    """Candidates are created, read, listed in metric order, refreshed and deleted."""
    accuracies = {"cand-low": 0.71, "cand-mid": 0.82, "cand-high": 0.93}
    created = {
        name: _create_candidate(
            created_candidates,
            leaderboard_arn=leaderboard.arn,
            candidate_config=_candidate_config(f"sdk-integ-model-{name}"),
            evaluation_results=_evaluation_results(accuracy),
            display_name=name,
            labels={"suite": "sdk-integ"},
        )
        for name, accuracy in accuracies.items()
    }

    high = created["cand-high"]
    assert high.leaderboard_arn == leaderboard.arn
    assert high.display_name == "cand-high"
    assert high.evaluation_results[0].metrics["accuracy"] == pytest.approx(0.93)

    fetched = Candidate.get(
        leaderboard_arn=leaderboard.arn, candidate_id=high.candidate_id, region=REGION
    )
    assert fetched.candidate_id == high.candidate_id
    assert fetched.candidate_config.customer_model_config.model_ref == "sdk-integ-model-cand-high"

    listed = _wait_for_candidates(
        leaderboard,
        3,
        sort_by="METRIC",
        sort_metric=LeaderboardSortMetric(criterion_name="quality", metric_name="accuracy"),
        sort_order="DESCENDING",
    )
    assert [c.display_name for c in listed] == ["cand-high", "cand-mid", "cand-low"]
    assert all(c.leaderboard_arn == leaderboard.arn for c in listed)
    assert listed[0].refresh().last_modified_time is not None

    created["cand-low"].delete()
    remaining = [c.candidate_id for c in _wait_for_candidates(leaderboard, 2)]
    assert created["cand-low"].candidate_id not in remaining


def test_candidate_create_is_idempotent_with_a_client_token(leaderboard, created_candidates):
    """A repeated create() with the same client token returns the same candidate."""
    token = unique_name_from_base("tok", max_length=64)
    kwargs = dict(
        leaderboard_arn=leaderboard.arn,
        candidate_config=_candidate_config("sdk-integ-model-idempotent"),
        evaluation_results=_evaluation_results(0.8),
        client_token=token,
    )

    first = _create_candidate(created_candidates, **kwargs)
    second = _create_candidate(created_candidates, **kwargs)

    assert first.candidate_id == second.candidate_id


def test_duplicate_leaderboard_name_is_rejected(leaderboard):
    """Creating a second leaderboard with the same name fails with ResourceAlreadyExists."""
    with pytest.raises(botocore.exceptions.ClientError) as error:
        Leaderboard.create(name=leaderboard.name, type="CUSTOMER_MODEL", region=REGION)
    assert error.value.response["Error"]["Code"] == "ResourceAlreadyExists"


def test_missing_resources_raise_resource_not_found(leaderboard):
    """A deleted or unknown leaderboard or candidate fails with ResourceNotFound."""
    with pytest.raises(botocore.exceptions.ClientError) as error:
        Candidate.get(
            leaderboard_arn=leaderboard.arn, candidate_id="c-does-not-exist", region=REGION
        )
    assert error.value.response["Error"]["Code"] == "ResourceNotFound"

    missing_arn = leaderboard.arn.rsplit("/", 1)[0] + "/" + unique_name_from_base("sdk-integ-gone")
    with pytest.raises(botocore.exceptions.ClientError) as error:
        Leaderboard.get(arn=missing_arn, region=REGION)
    assert error.value.response["Error"]["Code"] == "ResourceNotFound"
