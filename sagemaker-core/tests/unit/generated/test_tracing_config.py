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
"""Endpoint tracing through the generated SDK and its bundled botocore model."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from botocore import xform_name
from botocore.exceptions import ParamValidationError
from botocore.model import ServiceModel
from botocore.parsers import create_parser
from botocore.serialize import create_serializer
from pydantic import ValidationError

from sagemaker.core.resources import Base, Endpoint, EndpointConfig
from sagemaker.core.shapes.shapes import ProductionVariant, TracingConfig
from sagemaker.core.utils.utils import serialize

ARCHIVE = "s3://bucket/traces"
KEY = "alias/trace-archive"


@pytest.fixture(scope="module")
def model():
    path = Path(__file__).resolve().parents[3] / "sample/sagemaker/2017-07-24/service-2.json"
    return ServiceModel(json.loads(path.read_text()), "sagemaker")


@pytest.fixture
def client():
    with patch.object(Base, "get_sagemaker_client") as get_client:
        yield get_client.return_value


def create_tracing(model, client, tracing):
    with patch.object(EndpointConfig, "get"):
        EndpointConfig.create(
            endpoint_config_name="traced",
            production_variants=[ProductionVariant(variant_name="AllTraffic")],
            tracing_config=tracing,
        )
    args = client.create_endpoint_config.call_args.kwargs
    request = create_serializer("json").serialize_to_request(
        args, model.operation_model("CreateEndpointConfig")
    )
    return json.loads(request["body"])["TracingConfig"]


def describe_tracing(model, client, resource, tracing, unmodeled=None):
    """Describe via the sample model; ``unmodeled`` members reach the SDK unparsed."""
    operation = f"Describe{resource.__name__}"
    fields = {
        EndpointConfig: {
            "EndpointConfigName": "traced",
            "EndpointConfigArn": "arn",
            "ProductionVariants": [],
        },
        Endpoint: {
            "EndpointName": "traced",
            "EndpointArn": "arn",
            "EndpointStatus": "InService",
            "LastModifiedTime": 0,
        },
    }
    response = {
        "status_code": 200,
        "headers": {},
        "body": json.dumps(
            {**fields[resource], "CreationTime": 0, "TracingConfig": tracing}
        ).encode(),
    }
    parsed = create_parser("json").parse(response, model.operation_model(operation).output_shape)
    parsed["TracingConfig"].update(unmodeled or {})
    getattr(client, xform_name(operation)).return_value = parsed
    return resource.get("traced").tracing_config


def reported(enabled, percentage):
    return {
        "EnableTracing": enabled,
        "InitialSamplingPercentage": percentage,
        "LargePayloadDeliveryS3Uri": ARCHIVE,
        "KmsKeyId": KEY,
    }


@pytest.mark.parametrize(
    "enabled,percentage,options,wire_options",
    [
        (False, 0, {}, {}),
        (True, 37, {}, {}),
        (
            True,
            37,
            {"large_payload_delivery_s3_uri": ARCHIVE},
            {"LargePayloadDeliveryS3Uri": ARCHIVE},
        ),
        (
            True,
            100,
            {"large_payload_delivery_s3_uri": ARCHIVE, "kms_key_id": KEY},
            {"LargePayloadDeliveryS3Uri": ARCHIVE, "KmsKeyId": KEY},
        ),
    ],
)
def test_create_serializes_tracing(model, client, enabled, percentage, options, wire_options):
    tracing = TracingConfig(
        enable_tracing=enabled, initial_sampling_percentage=percentage, **options
    )
    assert create_tracing(model, client, tracing) == {
        "EnableTracing": enabled,
        "InitialSamplingPercentage": percentage,
        **wire_options,
    }


@pytest.mark.parametrize(
    "sdk_config,wire_config,member",
    [
        ({"enable_tracing": False}, {"EnableTracing": False}, "InitialSamplingPercentage"),
        ({"initial_sampling_percentage": 0}, {"InitialSamplingPercentage": 0}, "EnableTracing"),
        (
            {"enable_tracing": True, "initial_sampling_percentage": 10, "sampling_percentage": 10},
            {"EnableTracing": True, "InitialSamplingPercentage": 10, "SamplingPercentage": 10},
            "SamplingPercentage",
        ),
        (
            {"enable_tracing": True, "initial_sampling_percentage": 10, "tracing_options": {}},
            {"EnableTracing": True, "InitialSamplingPercentage": 10, "TracingOptions": {}},
            "TracingOptions",
        ),
    ],
)
def test_create_rejects_missing_required_or_removed_fields(model, sdk_config, wire_config, member):
    with pytest.raises(ValidationError):
        TracingConfig(**sdk_config)
    with pytest.raises(ParamValidationError, match=f'TracingConfig: "{member}"'):
        create_serializer("json").serialize_to_request(
            {
                "EndpointConfigName": "traced",
                "ProductionVariants": [{"VariantName": "AllTraffic"}],
                "TracingConfig": wire_config,
            },
            model.operation_model("CreateEndpointConfig"),
        )


@pytest.mark.parametrize("resource", [Endpoint, EndpointConfig])
@pytest.mark.parametrize("enabled,percentage", [(False, 0), (True, 37)])
def test_describe_returns_reported_tracing(model, client, resource, enabled, percentage):
    tracing = describe_tracing(model, client, resource, reported(enabled, percentage))
    assert isinstance(tracing, TracingConfig)
    assert serialize(tracing) == reported(enabled, percentage)


@pytest.mark.parametrize("resource", [Endpoint, EndpointConfig])
@pytest.mark.parametrize("botocore_has_them", [False, True])
def test_describe_ignores_removed_tracing_members(model, client, resource, botocore_has_them):
    removed = {
        "SamplingPercentage": 25,
        "TracingOptions": {
            "CaptureInput": True,
            "CaptureOutput": True,
            "DestinationS3Uri": "s3://bucket/old-traces",
        },
    }
    if botocore_has_them:
        tracing = describe_tracing(model, client, resource, reported(True, 37), unmodeled=removed)
    else:
        tracing = describe_tracing(model, client, resource, {**reported(True, 37), **removed})
    assert isinstance(tracing, TracingConfig)
    assert serialize(tracing) == reported(True, 37)


@pytest.mark.parametrize(
    "described",
    [reported(True, 37), {"EnableTracing": False, "InitialSamplingPercentage": 0}],
    ids=["enabled", "disabled"],
)
def test_create_sends_described_tracing(model, client, described):
    tracing = describe_tracing(model, client, EndpointConfig, described)
    assert create_tracing(model, client, tracing) == described
