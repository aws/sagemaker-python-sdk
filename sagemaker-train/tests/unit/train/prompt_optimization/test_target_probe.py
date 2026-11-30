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
"""The SageMaker target probe finds a standard-plane endpoint from a run on another plane."""

from __future__ import absolute_import

import io
import json

import pytest
from botocore.exceptions import ClientError

from sagemaker.train.prompt_optimization import aws_clients, target_deploy, target_probe
from sagemaker.train.prompt_optimization.target_probe import PreflightReason, SageMakerTargetProbe

ENDPOINT = "my-endpoint"
STANDARD = "https://api.sagemaker.us-west-2.amazonaws.com"


def _not_found():
    return ClientError(
        {
            "Error": {
                "Code": "ValidationException",
                "Message": 'Could not find endpoint "%s".' % ENDPOINT,
            }
        },
        "DescribeEndpoint",
    )


class _Plane:
    def __init__(self, has_endpoint):
        self.has_endpoint = has_endpoint

    def describe_endpoint(self, EndpointName):
        if not self.has_endpoint:
            raise _not_found()
        return {
            "EndpointStatus": "InService",
            "EndpointArn": "arn:aws:sagemaker:us-west-2:111122223333:endpoint/%s" % EndpointName,
        }

    def get_paginator(self, name):
        class _Pages:
            def paginate(self, **kwargs):
                return [{"InferenceComponents": []}]

        return _Pages()


class _Runtime:
    def invoke_endpoint(self, **kwargs):
        body = {"choices": [{"message": {"content": "pong"}}]}
        return {"Body": io.BytesIO(json.dumps(body).encode())}


@pytest.fixture
def planes(monkeypatch):
    """The run's plane has no endpoint; the standard plane has it."""
    made = []

    def fake_client(source, service, region=None, **kwargs):
        made.append((service, kwargs.get("endpoint_url")))
        if service == "sagemaker-runtime":
            return _Runtime()
        return _Plane(has_endpoint=kwargs.get("endpoint_url") == STANDARD)

    monkeypatch.setattr(aws_clients, "client", fake_client)
    monkeypatch.setattr(
        target_deploy, "plane_sagemaker_client", lambda region, url, source: _Plane(False)
    )
    return made


def test_standard_plane_endpoint_is_found_from_a_beta_run(planes, monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", "https://sagemaker.beta.example")
    result = SageMakerTargetProbe(region="us-west-2").probe(ENDPOINT, None, "us-west-2", "1")
    assert result.ok, result.detail
    assert result.identifier.endswith(":endpoint/%s" % ENDPOINT)
    assert ("sagemaker", STANDARD) in planes


def test_standard_plane_run_does_not_fall_back(planes, monkeypatch):
    monkeypatch.delenv("AWS_ENDPOINT_URL_SAGEMAKER", raising=False)
    result = SageMakerTargetProbe(region="us-west-2").probe(ENDPOINT, None, "us-west-2", "1")
    assert (result.ok, result.reason) == (False, PreflightReason.ENDPOINT_NOT_FOUND)
    assert ("sagemaker", STANDARD) not in planes


def test_other_errors_do_not_fall_back(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", "https://sagemaker.beta.example")
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "x")
    assert SageMakerTargetProbe()._standard_plane_client("us-west-2", denied) is None
    assert target_probe  # module import used by the fixture's patch targets
