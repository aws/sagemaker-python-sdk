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
"""Unit tests for BedrockAdvancedPromptOptimizationStep."""

from __future__ import absolute_import

from unittest.mock import patch

import pytest

from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.properties import Properties
from sagemaker.mlops.workflow.bedrock_apo_step import BedrockAdvancedPromptOptimizationStep
from sagemaker.mlops.workflow.retry import StepExceptionTypeEnum, StepRetryPolicy
from sagemaker.mlops.workflow.steps import CacheConfig, StepTypeEnum

MODEL_CONFIGS = [{"modelId": "example-model-id"}]


def _step(**kwargs):
    base = dict(
        name="Optimize",
        job_name="example-job",
        input_s3_uri="s3://example-bucket/in.jsonl",
        output_s3_uri="s3://example-bucket/out/",
        model_configurations=MODEL_CONFIGS,
    )
    base.update(kwargs)
    return BedrockAdvancedPromptOptimizationStep(**base)


def test_step_type_enum():
    assert (
        StepTypeEnum.BEDROCK_ADVANCED_PROMPT_OPTIMIZATION.value
        == "BedrockAdvancedPromptOptimization"
    )


def test_arguments_required_only():
    assert _step().arguments == {
        "JobName": "example-job",
        "InputConfig": {"S3Uri": "s3://example-bucket/in.jsonl"},
        "OutputConfig": {"S3Uri": "s3://example-bucket/out/"},
        "ModelConfigurations": [{"ModelId": "example-model-id"}],
    }


def test_arguments_optional():
    tags = [{"key": "k", "value": "v"}]
    args = _step(
        client_token="token-1",
        tags=tags,
        encryption_key_arn="arn:aws:kms:us-west-2:000000000000:key/x",
    ).arguments
    assert args["ClientToken"] == "token-1"
    assert args["Tags"] == [{"Key": tg["key"], "Value": tg["value"]} for tg in tags]
    assert args["EncryptionKeyArn"].startswith("arn:aws:kms")


def test_arguments_accept_pipeline_variables():
    param = ParameterString(name="JobName")
    assert _step(job_name=param).arguments["JobName"] is param


def test_to_request():
    request = _step(display_name="Opt", description="d").to_request()
    assert request["Name"] == "Optimize"
    assert request["Type"] == "BedrockAdvancedPromptOptimization"
    assert request["DisplayName"] == "Opt"
    assert request["Description"] == "d"
    assert request["Arguments"]["JobName"] == "example-job"
    assert "CacheConfig" not in request
    assert "RetryPolicies" not in request


def test_cache_config():
    request = _step(cache_config=CacheConfig(enable_caching=True, expire_after="PT1H")).to_request()
    assert request["CacheConfig"] == {"Enabled": True, "ExpireAfter": "PT1H"}


def test_retry_policies():
    policy = StepRetryPolicy(exception_types=[StepExceptionTypeEnum.SERVICE_FAULT], max_attempts=2)
    assert len(_step(retry_policies=[policy]).to_request()["RetryPolicies"]) == 1


def test_depends_on():
    assert _step(depends_on=["Prep"]).to_request()["DependsOn"] == ["Prep"]


def test_property_paths():
    props = _step().properties
    assert props.jobArn.expr == {"Get": "Steps.Optimize.jobArn"}
    assert props.outputConfig.s3Uri.expr == {"Get": "Steps.Optimize.outputConfig.s3Uri"}


def test_properties_resolve_bedrock_shape():
    props = Properties(
        step_name="x",
        shape_name="GetAdvancedPromptOptimizationJobResponse",
        service_name="bedrock",
    )
    assert props.jobArn.expr == {"Get": "Steps.x.jobArn"}
    assert props.outputConfig.s3Uri.expr == {"Get": "Steps.x.outputConfig.s3Uri"}


def test_missing_shape_raises_naming_min_version():
    with patch.dict(Properties._shapes_map, {"bedrock": {}}):
        with pytest.raises(ImportError, match=r"Upgrade botocore to \d+\.\d+\.\d+"):
            _step()


def test_nested_keys_become_pascal_case_and_pipeline_values_pass_through():
    from sagemaker.core.workflow.parameters import ParameterString

    model = ParameterString(name="TargetModel")
    step = _step(
        model_configurations=[
            {
                "modelId": model,
                "inferenceConfig": {"temperature": 0.0, "maxTokens": 10},
            }
        ],
        tags=[{"key": "k", "value": "v"}],
    )
    args = step.arguments
    config = args["ModelConfigurations"][0]
    assert config["ModelId"] is model
    assert config["InferenceConfig"] == {"Temperature": 0.0, "MaxTokens": 10}
    assert args["Tags"] == [{"Key": "k", "Value": "v"}]
    assert set(args) >= {"JobName", "InputConfig", "OutputConfig", "ModelConfigurations"}


def test_additional_model_request_fields_are_rejected():
    with pytest.raises(ValueError, match="additionalModelRequestFields"):
        _step(model_configurations=[{"modelId": "m", "additionalModelRequestFields": {"a": 1}}])


def test_additional_model_request_fields_allowed_in_tags():
    step = _step(tags=[{"key": "additionalModelRequestFields", "value": "v"}])
    assert step.arguments["Tags"] == [{"Key": "additionalModelRequestFields", "Value": "v"}]


def test_unknown_bedrock_service_raises_clear_import_error():
    from botocore.exceptions import UnknownServiceError
    import botocore.loaders

    real = botocore.loaders.Loader.load_service_model

    def fake(self, name, *args, **kwargs):
        if name == "bedrock":
            raise UnknownServiceError(service_name="bedrock", known_service_names=[])
        return real(self, name, *args, **kwargs)

    cold = {k: v for k, v in Properties._shapes_map.items() if k != "bedrock"}
    with patch.dict(Properties._shapes_map, cold, clear=True):
        with patch.object(botocore.loaders.Loader, "load_service_model", fake):
            with pytest.raises(ImportError, match=r"Upgrade botocore to \d+\.\d+\.\d+"):
                _step()
            assert Properties._shapes_map["bedrock"] == {}
            assert "sagemaker" in Properties._shapes_map
