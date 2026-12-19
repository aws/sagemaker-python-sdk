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
"""wait_for_delete() raises on a DeleteFailed status instead of polling until the timeout."""

from __future__ import absolute_import

from unittest.mock import MagicMock, patch

import botocore.exceptions
import pytest

from sagemaker.core.resources import Base, FeatureGroup, Hub, MlflowApp
from sagemaker.core.utils.exceptions import DeleteFailedStatusError


@pytest.fixture
def client():
    """A mocked SageMaker client returned by every client lookup of the resources."""
    mock_client = MagicMock()
    with patch.object(Base, "get_sagemaker_client", return_value=mock_client):
        yield mock_client


def test_feature_group_delete_failed_raises_with_failure_reason(client):
    """FeatureGroupStatus 'DeleteFailed' ends the wait with the service's FailureReason."""
    client.describe_feature_group.return_value = {
        "FeatureGroupName": "fg",
        "FeatureGroupStatus": "DeleteFailed",
        "FailureReason": "offline store still has objects",
    }
    feature_group = FeatureGroup.model_construct(feature_group_name="fg")

    with pytest.raises(DeleteFailedStatusError, match="offline store still has objects"):
        feature_group.wait_for_delete(poll=0)

    client.describe_feature_group.assert_called_once_with(FeatureGroupName="fg")


def test_hub_delete_failed_raises_with_failure_reason(client):
    """Hub's waiter reports DescribeHub's FailureReason."""
    client.describe_hub.return_value = {
        "HubName": "hub",
        "HubStatus": "DeleteFailed",
        "FailureReason": "hub content still present",
    }
    hub = Hub.model_construct(hub_name="hub")

    with pytest.raises(DeleteFailedStatusError, match="hub content still present"):
        hub.wait_for_delete(poll=0)


def test_mlflow_app_delete_failed_raises_with_the_placeholder_reason(client):
    """A resource whose response has no failure-reason member still raises."""
    client.describe_mlflow_app.return_value = {"Name": "app", "Status": "DeleteFailed"}
    app = MlflowApp.model_construct(arn="arn:aws:sagemaker:us-west-2:123456789012:mlflow-app/app")

    with pytest.raises(DeleteFailedStatusError, match=r"\(Unknown\)"):
        app.wait_for_delete(poll=0)


def test_feature_group_deleting_then_gone_returns(client):
    """The normal path is unchanged: Deleting, then ResourceNotFound ends the wait."""
    client.describe_feature_group.side_effect = [
        {"FeatureGroupName": "fg", "FeatureGroupStatus": "Deleting"},
        botocore.exceptions.ClientError(
            {"Error": {"Code": "ResourceNotFound", "Message": "gone"}}, "DescribeFeatureGroup"
        ),
    ]
    feature_group = FeatureGroup.model_construct(feature_group_name="fg")

    feature_group.wait_for_delete(poll=0)

    assert client.describe_feature_group.call_count == 2
