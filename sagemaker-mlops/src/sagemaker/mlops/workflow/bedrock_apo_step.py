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
"""Step definition for the Bedrock Advanced Prompt Optimization step type.

``BedrockAdvancedPromptOptimizationStep`` runs one Bedrock Advanced Prompt
Optimization (APO) job as part of a SageMaker Pipelines execution. The step's
``Arguments`` use PascalCase keys (``JobName``, ``InputConfig.S3Uri``,
``OutputConfig.S3Uri`` and so on), the casing the Pipelines service uses to build
Bedrock requests, as for the other Bedrock step types. ``model_configurations``
and ``tags`` may be given in either Bedrock (camelCase) or PascalCase form; their
keys are converted. Pass them as lists of dicts: a single pipeline variable for the
whole list is sent as is, with no key conversion. The step's ``properties`` mirror
``GetAdvancedPromptOptimizationJobResponse``::

    step = BedrockAdvancedPromptOptimizationStep(
        name="Optimize",
        job_name="my-apo-job",
        input_s3_uri="s3://example-bucket/apo/input.jsonl",
        output_s3_uri="s3://example-bucket/apo/output/",
        model_configurations=[{"modelId": "example-model-id"}],
    )
    job_arn = step.properties.jobArn
    output_s3 = step.properties.outputConfig.s3Uri
"""

from __future__ import absolute_import

from typing import Any, Dict, List, Optional, Union

from sagemaker.core.helper.pipeline_variable import RequestType
from sagemaker.core.workflow.properties import Properties, PropertiesMeta
from sagemaker.mlops.workflow.retry import RetryPolicy
from sagemaker.mlops.workflow.steps import (
    CacheConfig,
    ConfigurableRetryStep,
    Step,
    StepTypeEnum,
)

_SHAPE_NAME = "GetAdvancedPromptOptimizationJobResponse"
# The Pipelines service cannot build this map member (a Bedrock ``Document``), so
# the step type rejects it; fail here instead of at CreatePipeline.
_REJECTED_MODEL_KEYS = frozenset({"AdditionalModelRequestFields"})
_SERVICE_NAME = "bedrock"
# Version of botocore in which the shape was verified to be present.
_MIN_BOTOCORE_VERSION = "1.43.65"


def _require_bedrock_apo_shape() -> None:
    """Raise if the installed botocore has no Bedrock APO service-model shape."""
    shapes = PropertiesMeta._load_bedrock_shapes()
    if _SHAPE_NAME not in shapes:
        import botocore

        raise ImportError(
            "BedrockAdvancedPromptOptimizationStep needs the '%s' shape from the botocore "
            "'%s' service model, which is missing from the installed botocore %s. "
            "Upgrade botocore to %s or later."
            % (_SHAPE_NAME, _SERVICE_NAME, botocore.__version__, _MIN_BOTOCORE_VERSION)
        )


def _pascal_key(key: str) -> str:
    return key[:1].upper() + key[1:] if isinstance(key, str) else key


def _pascal_keys(value: Any, reject_keys: frozenset = frozenset()) -> Any:
    """Convert dict keys to PascalCase, recursively.

    Pipeline variables and other non-container values pass through unchanged. A converted key
    in ``reject_keys`` raises ``ValueError``.
    """
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            new_key = _pascal_key(key)
            if new_key in reject_keys:
                raise ValueError(
                    "[PySDK Error] BedrockAdvancedPromptOptimizationStep does not support "
                    "'%s': the Pipelines step type cannot pass it to Bedrock." % key
                )
            out[new_key] = _pascal_keys(item, reject_keys)
        return out
    if isinstance(value, list):
        return [_pascal_keys(item, reject_keys) for item in value]
    return value


class BedrockAdvancedPromptOptimizationStep(ConfigurableRetryStep):
    """Runs one Bedrock Advanced Prompt Optimization job as a pipeline step."""

    def __init__(
        self,
        name: str,
        job_name: Any,
        input_s3_uri: Any,
        output_s3_uri: Any,
        model_configurations: Any,
        client_token: Optional[Any] = None,
        tags: Optional[List[Dict[str, Any]]] = None,
        encryption_key_arn: Optional[Any] = None,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
        depends_on: Optional[List[Union[str, Step]]] = None,
        cache_config: Optional[CacheConfig] = None,
        retry_policies: Optional[List[RetryPolicy]] = None,
    ):
        """Construct a ``BedrockAdvancedPromptOptimizationStep``.

        Args:
            name (str): The name of the step.
            job_name (str or PipelineVariable): ``JobName``.
            input_s3_uri (str or PipelineVariable): ``InputConfig.S3Uri``.
            output_s3_uri (str or PipelineVariable): ``OutputConfig.S3Uri``.
            model_configurations (list or PipelineVariable): ``ModelConfigurations``
                (keys converted to PascalCase).
            client_token (str or PipelineVariable): ``ClientToken``.
            tags (List[Dict]): ``Tags`` (keys converted to PascalCase).
            encryption_key_arn (str or PipelineVariable): ``EncryptionKeyArn``.
            display_name (str): The display name of the step.
            description (str): The description of the step.
            depends_on (List[Union[str, Step]]): Steps this step depends on.
            cache_config (CacheConfig): A ``CacheConfig`` instance.
            retry_policies (List[RetryPolicy]): A list of retry policies.

        Raises:
            ImportError: If the installed botocore lacks the Bedrock APO shapes.
        """
        _require_bedrock_apo_shape()
        super(BedrockAdvancedPromptOptimizationStep, self).__init__(
            name,
            StepTypeEnum.BEDROCK_ADVANCED_PROMPT_OPTIMIZATION,
            display_name,
            description,
            depends_on,
            retry_policies,
        )
        self.args: Dict[str, Any] = {
            "JobName": job_name,
            "InputConfig": {"S3Uri": input_s3_uri},
            "OutputConfig": {"S3Uri": output_s3_uri},
            "ModelConfigurations": _pascal_keys(model_configurations, _REJECTED_MODEL_KEYS),
        }
        if client_token is not None:
            self.args["ClientToken"] = client_token
        if tags:
            self.args["Tags"] = _pascal_keys(tags)
        if encryption_key_arn is not None:
            self.args["EncryptionKeyArn"] = encryption_key_arn
        self.cache_config = cache_config
        self._properties = Properties(
            step_name=name,
            step=self,
            shape_name=_SHAPE_NAME,
            service_name=_SERVICE_NAME,
        )

    @property
    def arguments(self) -> RequestType:
        """The arguments dictionary for ``CreateAdvancedPromptOptimizationJob``."""
        return self.args

    @property
    def properties(self):
        """A ``Properties`` object representing ``GetAdvancedPromptOptimizationJobResponse``."""
        return self._properties

    def to_request(self) -> RequestType:
        """Updates the request dictionary with cache configuration."""
        request_dict = super().to_request()
        if self.cache_config:
            request_dict.update(self.cache_config.config)
        return request_dict
