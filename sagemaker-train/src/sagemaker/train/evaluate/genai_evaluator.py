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
"""GenAIEvaluator - single-turn evaluation through the unified evaluation job API.

Submits one ``CreateJob`` call with ``JobCategory="GenAIEvaluation"`` and a
``GenAIEvaluation/1.0.0`` ``JobConfigDocument``, then polls ``DescribeJob`` to a
terminal status and reads the scores the job wrote to S3.

Mirrors the class shape of :class:`sagemaker.train.evaluate.MultiTurnRLEvaluator`
- declared pydantic fields, ``[PySDK Error]`` validators, ``evaluate()``
returning an execution handle whose ``wait()`` / ``show_results()`` finish the
flow. It does not subclass
:class:`sagemaker.train.evaluate.BaseEvaluator`, and does not reuse
:class:`sagemaker.train.evaluate.EvaluationPipelineExecution`, because this
category has no pipeline, and its candidate is named by the job's own
``ModelIdentity`` - a Bedrock model id, or a SageMaker fine-tuned package,
endpoint, or hub-content Model ARN - which the base class's ``model``
validator would try and fail to resolve against the JumpStart hub.
"""

from __future__ import absolute_import

import copy
import json
import logging
import re
import time
import uuid
from typing import Any, ClassVar, Dict, List, Optional

from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel, Field, PrivateAttr, root_validator, validator

from .constants import (
    GENAI_EVALUATION_JOB_CATEGORY,
    GENAI_EVALUATION_SCHEMA_VERSION,
    JOB_SUCCESS_STATUS,
    JOB_TERMINAL_STATUSES,
    _REGION_TO_BEDROCK_PREFIX,
)
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.helper.pipeline_variable import PipelineVariable, StrPipeVar
from sagemaker.core.utils.utils import SageMakerClient
from sagemaker.core.workflow.pipeline_capture import capture_create_job_request
from sagemaker.core.workflow.pipeline_context import PipelineSession, runnable_by_pipeline
from sagemaker.train.common_utils.preview import _warn_preview

_logger = logging.getLogger(__name__)

# Smithy JobName constraint.
_JOB_NAME_RE = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9])*$")
_MAX_JOB_NAME_LENGTH = 63
_DEFAULT_JOB_NAME_BASE = "genai-eval"
# Every submission appends "-<epoch>-<6 hex>" to the base name, so the base has
# to leave room for it inside the 63-character JobName limit.
_JOB_NAME_SUFFIX_LENGTH = len("-0000000000-abcdef")
_MAX_JOB_NAME_BASE_LENGTH = _MAX_JOB_NAME_LENGTH - _JOB_NAME_SUFFIX_LENGTH

# A cross-region inference profile id carries one of these prefixes. The only
# regional on-demand Anthropic model is legacy, so a bare regional id is the
# denial-prone choice rather than an invalid one.
_INFERENCE_PROFILE_PREFIXES = ("us.", "global.", "eu.", "apac.")

# InferenceProvider values the service serves for this category. The schema
# enum also defines BEDROCK_MANTLE, which is not served, so a candidate naming
# it is rejected here rather than failing the job later.
_INFERENCE_PROVIDER_BEDROCK = "BEDROCK"
_INFERENCE_PROVIDER_SAGEMAKER = "SAGEMAKER"
_SUPPORTED_INFERENCE_PROVIDERS = (_INFERENCE_PROVIDER_BEDROCK, _INFERENCE_PROVIDER_SAGEMAKER)

# A JumpStart base model under SAGEMAKER is named by its hub-content Model ARN,
# never by a bare JumpStart id - the service rejects a non-ARN ModelId there.
_HUB_CONTENT_MODEL_ARN_RE = re.compile(
    r"^arn:[a-z0-9-]+:sagemaker:[a-z0-9-]+:(?:[0-9]{12}|aws):"
    r"hub-content/[^/]+/Model/[^/]+(?:/[0-9.]+)?$"
)

# An MLflow tracking resource is named by its mlflow-app ARN. SOURCE: the
# GenAIEvaluation JobConfigSchema version 1.0.0 OutputDataConfig.MlflowConfig
# .MlflowResourceArn pattern - the service rejects any other ARN type there.
_MLFLOW_APP_ARN_RE = re.compile(r"^arn:aws[a-z-]*:sagemaker:[a-z0-9-]+:[0-9]{12}:mlflow-app/.+$")
# MlflowExperimentName and MlflowRunNamePrefix share this grammar in the schema.
_MLFLOW_NAME_RE = re.compile(r"^[-A-Za-z0-9_]+$")
_MLFLOW_NAME_MAX_LENGTH = 256

# Models[].InferenceParams is a flat string->string map (temperature, top_p,
# max_tokens, ...). SOURCE: the GenAIEvaluation JobConfigSchema version 1.0.0
# Models[].InferenceParams: keys match this grammar, values are strings, and at
# most this many entries are allowed. The service interprets the names/values
# per InferenceProvider during semantic validation; the client only enforces
# the shape the schema expresses structurally.
_INFERENCE_PARAM_NAME_RE = re.compile(r"^[-a-zA-Z0-9_]+$")
_INFERENCE_PARAM_VALUE_MAX_LENGTH = 256
_INFERENCE_PARAMS_MAX_PROPERTIES = 50

# EvaluationCandidate.RagConfiguration. SOURCE: the GenAIEvaluation
# JobConfigSchema version 1.0.0 RagConfiguration definition. Every level sets
# additionalProperties to false, so the allowed keys are listed per level. The
# account and Region match, the Knowledge Base state, and the prompt template's
# content are checked by the service at CreateJob with the caller's credentials.
# Unlike the criteria ARN check, these patterns pin the schema's grammar
# (partitions, 10-character IDs) so a malformed value fails here instead of at
# CreateJob; keep them in sync with the GenAIEvaluation 1.0.0 RagConfiguration
# schema. The anchored patterns accept at most 82 characters, so the schema's
# maxLength limits (128 and 2048) need no separate check.
_RAG_TYPES = ("BEDROCK",)
_RAG_CONFIGURATION_KEYS = frozenset(
    {"Type", "KnowledgeBaseId", "RetrievalConfiguration", "PromptTemplateArn"}
)
_RAG_RETRIEVAL_CONFIGURATION_KEYS = frozenset({"VectorSearchConfiguration"})
_RAG_VECTOR_SEARCH_CONFIGURATION_KEYS = frozenset({"NumberOfResults"})
_RAG_KNOWLEDGE_BASE_ID_RE = re.compile(
    r"^([0-9a-zA-Z]{10}"
    r"|arn:aws(-cn|-us-gov)?:bedrock:[a-z0-9-]{1,20}:[0-9]{12}:knowledge-base/[0-9a-zA-Z]{10})$"
)
_RAG_PROMPT_TEMPLATE_ARN_RE = re.compile(
    r"^arn:aws(-cn|-us-gov)?:bedrock:[a-z0-9-]{1,20}:[0-9]{12}:prompt/[0-9a-zA-Z]{10}:[0-9]{1,5}$"
)
_RAG_NUMBER_OF_RESULTS_MIN = 1
_RAG_NUMBER_OF_RESULTS_MAX = 100

# SamplingConfig. SOURCE: the GenAIEvaluation JobConfigSchema version 1.0.0
# SamplingConfig definition: these keys only, and at least one of Percentage or
# MaxRecords.
_SAMPLING_CONFIG_KEYS = frozenset({"Percentage", "MaxRecords", "Strategy"})
_SAMPLING_STRATEGIES = ("Deterministic",)
_SAMPLING_MAX_RECORDS_MAX = 5000
# Percentage is a percent: above this minimum (exclusive) and at most the maximum.
_SAMPLING_PERCENTAGE_MIN = 0.01
_SAMPLING_PERCENTAGE_MAX = 100

# A job writes its metrics to "<output prefix>/run-<id>/eval_results/_scores.json".
# Anchored on purpose: matching a bare "eval_results/_scores.json" suffix
# anywhere under the prefix would silently return another job's scores when two
# jobs share an output prefix.
_SCORES_RELATIVE_KEY_RE = re.compile(r"^run-[^/]*/eval_results/_scores\.json$")
_SCORES_KEY_SUFFIX = "eval_results/_scores.json"
# A job whose criteria is an EvaluationCriteria v0.1.0 document writes its verdict as
# the run summary record beside the scores, in place of _criteria.json. Anchored for
# the same reason as the scores key.
_RUN_SUMMARY_RELATIVE_KEY_RE = re.compile(r"^run-[^/]*/eval_results/_run_summary_record\.json$")
# Every run summary attribute is under this namespace, e.g. "<prefix>verdict".
RUN_SUMMARY_ATTRIBUTE_PREFIX = "aws.sagemaker.evaluation."

_DEFAULT_POLL_SECONDS = 30
_DEFAULT_TIMEOUT_SECONDS = 3600

# Transient DescribeJob failures that wait() rides out instead of aborting the
# evaluation, and how many may land back-to-back before it gives up. Mirrors
# sagemaker.ai_registry.data_preparer._job_resource, this branch's own
# CreateJob/DescribeJob resource, which skips the same codes for three strikes.
_TRANSIENT_CLIENT_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "Throttling",
        "ThrottledException",
        "TooManyRequestsException",
        "RequestLimitExceeded",
        "ServiceUnavailable",
        "ServiceUnavailableException",
        "InternalServerError",
        "InternalFailure",
    }
)
_MAX_CONSECUTIVE_DESCRIBE_FAILURES = 3


def _is_transient_client_error(error: ClientError) -> bool:
    """Return True iff ``error`` is worth retrying on the next poll.

    Transient means a throttle or a server-side 5xx. Anything else is a real
    failure and is propagated immediately. Callers narrow to ``ClientError``
    before asking.
    """
    response = getattr(error, "response", None) or {}
    if response.get("Error", {}).get("Code", "") in _TRANSIENT_CLIENT_ERROR_CODES:
        return True
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
    try:
        return int(status) >= 500
    except (TypeError, ValueError):
        # A status that will not parse tells us nothing, so treat it as fatal
        # rather than letting the coercion mask the error being classified.
        return False


def _boto_session_of(sagemaker_session: Any):
    """Return the boto3 session behind a SageMaker session, or None."""
    return getattr(sagemaker_session, "boto_session", None)


def _client(
    service: str,
    region: Optional[str],
    endpoint_url: Optional[str] = None,
    boto_session: Any = None,
):
    """Build a boto3 client, preferring the caller's own boto3 session.

    Deriving from the caller's session keeps its credentials - an assumed role,
    for instance - and its botocore configuration. A process-global
    ``boto3.client`` would silently discard both and sign with whatever the
    ambient default resolves to, which is the wrong account often enough to
    matter on an allow-listed beta call.

    With ``endpoint_url`` unset the endpoint resolves the way every other boto3
    client does, which includes the ``AWS_ENDPOINT_URL_SAGEMAKER`` environment
    variable.
    """
    kwargs: Dict[str, Any] = {}
    if region:
        kwargs["region_name"] = region
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    if service == "sagemaker":
        return SageMakerClient(session=boto_session, **kwargs).sagemaker_client
    if boto_session is not None:
        return boto_session.client(service, **kwargs)
    import boto3

    return boto3.client(service, **kwargs)


def _warn_on_regional_model_id(model: str) -> None:
    """Warn when a Bedrock model id is not a cross-region inference profile.

    A plain regional id is valid but denial-prone: the job's role is granted
    ``bedrock:InvokeModel`` on the region-less profile form, and the only
    regional on-demand Anthropic model is legacy.
    """
    if not model.startswith(_INFERENCE_PROFILE_PREFIXES):
        _logger.warning(
            "Model id '%s' is not a cross-region inference profile (expected a "
            "%s prefix). A plain regional model id is accepted but more likely "
            "to be denied at invoke time.",
            model,
            "/".join(_INFERENCE_PROFILE_PREFIXES),
        )


# GetInferenceProfile codes that mean "no such profile": the judge is then
# invoked by its bare id, which is correct for a model with no profile.
_NO_PROFILE_ERROR_CODES = frozenset({"ResourceNotFoundException", "ValidationException"})


def _resolve_judge_model_id(
    judge_model: str, region: Optional[str], boto_session: Any = None
) -> str:
    """Return the id the LLM-as-judge is invoked with.

    Bedrock rejects a bare id such as ``amazon.nova-2-lite-v1:0`` when the model
    has no on-demand throughput in the region; it has to be called through its
    cross-region inference profile (``us.amazon.nova-2-lite-v1:0``). Some judges
    have no profile and work only by their bare id, so the profile is used only
    when Bedrock reports that it exists.

    Returned unchanged: an id that already carries a profile prefix, an ARN, an
    id in a region with no known profile prefix, and any id whose lookup fails
    for another reason (logged as a warning).
    """
    if judge_model.startswith(_INFERENCE_PROFILE_PREFIXES) or judge_model.startswith("arn:"):
        return judge_model
    prefix = _REGION_TO_BEDROCK_PREFIX.get(region or "")
    if not prefix:
        return judge_model
    candidate = "%s.%s" % (prefix, judge_model)
    try:
        # The Bedrock control plane, never the SageMaker endpoint override.
        _client("bedrock", region, boto_session=boto_session).get_inference_profile(
            inferenceProfileIdentifier=candidate
        )
    except ClientError as error:
        code = (getattr(error, "response", None) or {}).get("Error", {}).get("Code", "")
        if code not in _NO_PROFILE_ERROR_CODES:
            _logger.warning(
                "Could not check for an inference profile for judge model '%s' (%s); "
                "sending it unchanged.",
                judge_model,
                code or error,
            )
        return judge_model
    except BotoCoreError as error:
        # No credentials, endpoint unreachable, and similar client-side failures.
        _logger.warning(
            "Could not check for an inference profile for judge model '%s' (%s); "
            "sending it unchanged.",
            judge_model,
            error,
        )
        return judge_model
    _logger.info("Judge model '%s' resolved to inference profile '%s'.", judge_model, candidate)
    return candidate


def _require_arn_shape(name: str, value: Optional[Any]) -> Optional[Any]:
    """Catch a bare name passed where an identity ARN belongs.

    Structural only, for the same reason as the criteria ARN: the service
    validates the full grammar on ``CreateJob``.

    A ``PipelineVariable`` has no value at authoring time, so there is nothing
    to inspect; the pipeline service resolves it at execution and ``CreateJob``
    validates it then.
    """
    if isinstance(value, PipelineVariable):
        return value
    if value is not None and not value.startswith("arn:"):
        raise ValueError("[PySDK Error] '%s' must be an ARN (arn:...), got: %r" % (name, value))
    return value


def _require_known_keys(path: str, block: Any, allowed: frozenset) -> None:
    """Require ``block`` to be a dict holding only the schema's ``allowed`` keys."""
    if not isinstance(block, dict):
        raise ValueError(
            "[PySDK Error] '%s' must be a dict; got %s." % (path, type(block).__name__)
        )
    unknown = sorted(set(block) - allowed)
    if unknown:
        raise ValueError(
            "[PySDK Error] '%s' has unknown keys %s; allowed keys are %s."
            % (path, ", ".join(map(repr, unknown)), ", ".join(sorted(allowed)))
        )


def _check_rag_configuration(value: Dict[str, Any]) -> Dict[str, Any]:
    """Check a ``RagConfiguration`` block against the GenAIEvaluation 1.0.0 schema.

    Covers keys, types, ranges and the ID/ARN grammar. ``Type`` and
    ``NumberOfResults`` are left unset when omitted, so the service applies its
    own defaults (BEDROCK and 5).
    """
    _require_known_keys("rag_configuration", value, _RAG_CONFIGURATION_KEYS)

    if "Type" in value and value["Type"] not in _RAG_TYPES:
        raise ValueError(
            "[PySDK Error] 'rag_configuration.Type' must be one of %s; got %r."
            % ("/".join(_RAG_TYPES), value["Type"])
        )

    if "KnowledgeBaseId" not in value:
        raise ValueError(
            "[PySDK Error] 'rag_configuration.KnowledgeBaseId' is required: the ID or "
            "ARN of the Amazon Bedrock Knowledge Base to retrieve from."
        )
    knowledge_base_id = value["KnowledgeBaseId"]
    if not isinstance(knowledge_base_id, str) or not _RAG_KNOWLEDGE_BASE_ID_RE.fullmatch(
        knowledge_base_id
    ):
        raise ValueError(
            "[PySDK Error] 'rag_configuration.KnowledgeBaseId' must be a 10-character "
            "Knowledge Base ID or a Knowledge Base ARN "
            "(arn:aws:bedrock:<region>:<account>:knowledge-base/<id>); got %r."
            % (knowledge_base_id,)
        )

    if "RetrievalConfiguration" in value:
        retrieval = value["RetrievalConfiguration"]
        _require_known_keys(
            "rag_configuration.RetrievalConfiguration",
            retrieval,
            _RAG_RETRIEVAL_CONFIGURATION_KEYS,
        )
        if "VectorSearchConfiguration" in retrieval:
            vector_search = retrieval["VectorSearchConfiguration"]
            path = "rag_configuration.RetrievalConfiguration.VectorSearchConfiguration"
            _require_known_keys(path, vector_search, _RAG_VECTOR_SEARCH_CONFIGURATION_KEYS)
            if "NumberOfResults" in vector_search:
                number_of_results = vector_search["NumberOfResults"]
                # bool is an int subclass, but the schema's integer type rejects it.
                if (
                    isinstance(number_of_results, bool)
                    or not isinstance(number_of_results, int)
                    or not _RAG_NUMBER_OF_RESULTS_MIN
                    <= number_of_results
                    <= _RAG_NUMBER_OF_RESULTS_MAX
                ):
                    raise ValueError(
                        "[PySDK Error] '%s.NumberOfResults' must be an integer from %d "
                        "to %d; got %r."
                        % (
                            path,
                            _RAG_NUMBER_OF_RESULTS_MIN,
                            _RAG_NUMBER_OF_RESULTS_MAX,
                            number_of_results,
                        )
                    )

    if "PromptTemplateArn" in value:
        prompt_template_arn = value["PromptTemplateArn"]
        if not isinstance(prompt_template_arn, str) or not _RAG_PROMPT_TEMPLATE_ARN_RE.fullmatch(
            prompt_template_arn
        ):
            raise ValueError(
                "[PySDK Error] 'rag_configuration.PromptTemplateArn' must be the ARN "
                "of a numbered version of an Amazon Bedrock Prompt Management prompt "
                "(arn:aws:bedrock:<region>:<account>:prompt/<id>:<version>); got %r. "
                "Omit it to use the service's default template." % (prompt_template_arn,)
            )

    return value


def _check_sampling_config(value: Dict[str, Any]) -> Dict[str, Any]:
    """Check a ``SamplingConfig`` block against the GenAIEvaluation 1.0.0 schema."""
    _require_known_keys("sampling_config", value, _SAMPLING_CONFIG_KEYS)
    if "Percentage" not in value and "MaxRecords" not in value:
        raise ValueError(
            "[PySDK Error] 'sampling_config' needs 'Percentage', 'MaxRecords' or both."
        )
    if "Percentage" in value:
        percentage = value["Percentage"]
        if (
            isinstance(percentage, bool)
            or not isinstance(percentage, (int, float))
            or not _SAMPLING_PERCENTAGE_MIN < percentage <= _SAMPLING_PERCENTAGE_MAX
        ):
            raise ValueError(
                "[PySDK Error] 'sampling_config.Percentage' must be a percent greater "
                "than %s and at most %s; got %r."
                % (_SAMPLING_PERCENTAGE_MIN, _SAMPLING_PERCENTAGE_MAX, percentage)
            )
    if "MaxRecords" in value:
        max_records = value["MaxRecords"]
        if (
            isinstance(max_records, bool)
            or not isinstance(max_records, int)
            or not 1 <= max_records <= _SAMPLING_MAX_RECORDS_MAX
        ):
            raise ValueError(
                "[PySDK Error] 'sampling_config.MaxRecords' must be an integer 1-%d; got %r."
                % (_SAMPLING_MAX_RECORDS_MAX, max_records)
            )
    if "Strategy" in value and value["Strategy"] not in _SAMPLING_STRATEGIES:
        raise ValueError(
            "[PySDK Error] 'sampling_config.Strategy' must be one of %s; got %r."
            % ("/".join(_SAMPLING_STRATEGIES), value["Strategy"])
        )
    return value


def _flatten_scores(scores: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten ``{"mmlu": {"accuracy": 0.9}}`` to bare and task-prefixed names.

    Bare metric names are what authored CEL expressions reference; the
    task-prefixed copies disambiguate when a job reports several tasks.
    """
    flat: Dict[str, Any] = {}
    for task, metrics in scores.items():
        if not isinstance(metrics, dict):
            flat[task] = metrics
            continue
        for name, value in metrics.items():
            flat.setdefault(name, value)
            flat["%s_%s" % (task, name)] = value
    return flat


def strip_run_summary_prefix(attributes: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the ``aws.sagemaker.evaluation.`` namespace from run summary attribute keys.

    Keys outside the namespace (OTel resource or scope attributes) are kept as they are.
    The one reader of the record's attribute names: ``run_summary`` and prompt
    optimization's ``normalize_scores`` both go through it.
    """
    stripped: Dict[str, Any] = {}
    for key, value in attributes.items():
        if key.startswith(RUN_SUMMARY_ATTRIBUTE_PREFIX):
            key = key[len(RUN_SUMMARY_ATTRIBUTE_PREFIX) :]
        stripped[key] = value
    return stripped


class GenAIEvaluationExecution(BaseModel):
    """Handle on a submitted GenAIEvaluation job.

    Returned by :meth:`GenAIEvaluator.evaluate`. Poll it with :meth:`wait`, then
    read the metrics with :meth:`scores` or :meth:`show_results`, and the criteria
    verdict of an EvaluationCriteria v0.1.0 run with :meth:`run_summary`.

    Attributes:
        job_name (str): Name the job was submitted under.
        job_arn (Optional[str]): ARN returned by ``CreateJob``.
        job_status (Optional[str]): Latest ``JobStatus`` seen from ``DescribeJob``.
        secondary_status (Optional[str]): Latest ``SecondaryStatus``.
        failure_reason (Optional[str]): Reason reported for a non-``Completed``
            terminal status.
        s3_output_path (Optional[str]): Output prefix the scores are read from.
        region (Optional[str]): Region the job runs in.
        endpoint_url (Optional[str]): Endpoint override used for describe/stop.
    """

    job_name: str = Field(..., description="Name the job was submitted under.")
    job_arn: Optional[str] = Field(default=None, description="ARN returned by CreateJob.")
    job_category: str = Field(default=GENAI_EVALUATION_JOB_CATEGORY, description="Job category.")
    job_status: Optional[str] = Field(default=None, description="Latest JobStatus.")
    secondary_status: Optional[str] = Field(default=None, description="Latest SecondaryStatus.")
    failure_reason: Optional[str] = Field(default=None, description="Terminal failure reason.")
    s3_output_path: Optional[str] = Field(default=None, description="Output prefix.")
    region: Optional[str] = Field(default=None, description="Region the job runs in.")
    endpoint_url: Optional[str] = Field(default=None, description="Endpoint override.")

    class Config:
        """Pydantic model configuration."""

        arbitrary_types_allowed = True

    def __init__(self, **data: Any) -> None:
        client = data.pop("client", None)
        boto_session = data.pop("boto_session", None)
        super().__init__(**data)
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_boto_session", boto_session)

    @property
    def _sm_client(self):
        """Return the cached SageMaker client, building one on first use."""
        client = getattr(self, "_client", None)
        if client is None:
            client = _client(
                "sagemaker",
                self.region,
                self.endpoint_url,
                boto_session=getattr(self, "_boto_session", None),
            )
            object.__setattr__(self, "_client", client)
        return client

    def refresh(self) -> "GenAIEvaluationExecution":
        """Read the current job state via ``DescribeJob``."""
        response = self._sm_client.describe_job(
            JobName=self.job_name, JobCategory=self.job_category
        )
        self.job_arn = response.get("JobArn", self.job_arn)
        self.job_status = response.get("JobStatus")
        self.secondary_status = response.get("SecondaryStatus")
        self.failure_reason = response.get("FailureReason") or response.get("InternalFailureReason")
        return self

    @property
    def is_terminal(self) -> bool:
        """Whether the last observed status is terminal for this API."""
        return self.job_status in JOB_TERMINAL_STATUSES

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="GenAIEvaluationExecution.wait",
    )
    def wait(
        self,
        poll_seconds: int = _DEFAULT_POLL_SECONDS,
        timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
    ) -> "GenAIEvaluationExecution":
        """Poll ``DescribeJob`` until the job reaches a terminal status.

        A throttle or a 5xx on one describe is ridden out rather than aborting
        the evaluation; three back-to-back transient failures give up.

        Args:
            poll_seconds: Delay between describes.
            timeout_seconds: Give up after this long.

        Returns:
            GenAIEvaluationExecution: self, on ``Completed``.

        Raises:
            RuntimeError: The job reached a terminal status other than
                ``Completed``.
            TimeoutError: ``timeout_seconds`` elapsed while still in progress.
            botocore.exceptions.ClientError: A non-transient describe failure,
                or a third consecutive transient one.
        """
        deadline = time.time() + timeout_seconds
        consecutive_describe_failures = 0
        while True:
            try:
                self.refresh()
            except ClientError as error:
                if not _is_transient_client_error(error):
                    raise
                consecutive_describe_failures += 1
                if consecutive_describe_failures >= _MAX_CONSECUTIVE_DESCRIBE_FAILURES:
                    raise
                _logger.info(
                    "Job %s: transient DescribeJob failure %d/%d, retrying: %s",
                    self.job_name,
                    consecutive_describe_failures,
                    _MAX_CONSECUTIVE_DESCRIBE_FAILURES,
                    error,
                )
            else:
                consecutive_describe_failures = 0
                _logger.info(
                    "Job %s: %s / %s",
                    self.job_name,
                    self.job_status,
                    self.secondary_status or "-",
                )
                if self.is_terminal:
                    if self.job_status != JOB_SUCCESS_STATUS:
                        raise RuntimeError(
                            "[PySDK Error] Job '%s' ended %s: %s"
                            % (
                                self.job_name,
                                self.job_status,
                                self.failure_reason or "no reason given",
                            )
                        )
                    return self
            if time.time() > deadline:
                raise TimeoutError(
                    "[PySDK Error] Job '%s' still %s after %ss."
                    % (
                        self.job_name,
                        self.job_status or "unobserved",
                        timeout_seconds,
                    )
                )
            time.sleep(poll_seconds)

    def stop(self) -> None:
        """Stop the job."""
        self._sm_client.stop_job(JobName=self.job_name, JobCategory=self.job_category)

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="GenAIEvaluationExecution.scores",
    )
    def scores(self) -> Dict[str, Any]:
        """Return the job's metrics, flattened to bare and task-prefixed names.

        Reads the newest ``run-*/eval_results/_scores.json`` sitting directly
        under this execution's job-scoped ``s3_output_path``. The job-name
        segment isolates these runs from every other evaluation submitted with
        the same caller-supplied base prefix.

        Raises:
            ValueError: ``s3_output_path`` is unset, or the job has not reached
                ``Completed`` yet.
            FileNotFoundError: The job completed but wrote no scores file.
        """
        if not self.s3_output_path:
            raise ValueError(
                "[PySDK Error] Cannot read scores: 's3_output_path' is not set on "
                "this execution."
            )
        if self.job_status != JOB_SUCCESS_STATUS:
            raise ValueError(
                "[PySDK Error] Cannot read scores: job '%s' is '%s', not '%s'. The "
                "job writes its scores only once it completes, so reading them now "
                "would return nothing or another run's metrics - call wait() first."
                % (self.job_name, self.job_status or "unobserved", JOB_SUCCESS_STATUS)
            )
        return _flatten_scores(self._fetch_scores())

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="GenAIEvaluationExecution.run_summary",
    )
    def run_summary(self) -> Optional[Dict[str, Any]]:
        """Return the run's attributes from its run summary record, or None.

        A job whose criteria is an EvaluationCriteria v0.1.0 document writes one run
        summary record per run, ``run-*/eval_results/_run_summary_record.json``, beside
        ``_scores.json``. Its ``attributes`` map is returned with the
        ``aws.sagemaker.evaluation.`` prefix removed, so ``verdict`` (``PASS``, ``FAIL``,
        ``NOT_EVALUABLE`` or ``NONE``), ``explanation``, ``samples.total``,
        ``samples.passed``, ``samples.failed``, ``samples.not_evaluable``,
        ``metric.<name>.mean``, ``aggregation.<name>`` and
        ``benchmark_pass_condition.<name>`` are top-level keys. The record carries counts,
        not a pass rate. A failing verdict does not fail the job. EvaluationCriteria
        v0.1.0 and its run summary record are in public preview and may change before
        general availability: reading a record emits a ``SageMakerPreviewWarning``.

        Returns None when the run wrote no record, as a job whose criteria is an
        EvaluationCriteria v2.0.0 document does.

        Raises:
            ValueError: ``s3_output_path`` is unset, or the job has not reached
                ``Completed`` yet.
        """
        if not self.s3_output_path:
            raise ValueError(
                "[PySDK Error] Cannot read the run summary: 's3_output_path' is not set "
                "on this execution."
            )
        if self.job_status != JOB_SUCCESS_STATUS:
            raise ValueError(
                "[PySDK Error] Cannot read the run summary: job '%s' is '%s', not '%s'. "
                "Call wait() first."
                % (self.job_name, self.job_status or "unobserved", JOB_SUCCESS_STATUS)
            )
        record = self._fetch_newest(_RUN_SUMMARY_RELATIVE_KEY_RE)
        if record is None:
            return None
        _warn_preview("The EvaluationCriteria v0.1.0 run summary (run_summary)")
        return strip_run_summary_prefix(record.get("attributes") or {})

    def _fetch_scores(self) -> Dict[str, Any]:
        """Download and parse the newest scores object under the output prefix."""
        scores = self._fetch_newest(_SCORES_RELATIVE_KEY_RE)
        if scores is None:
            raise FileNotFoundError(
                "[PySDK Error] No run-*/%s directly under %s, though job '%s' "
                "reached %s."
                % (
                    _SCORES_KEY_SUFFIX,
                    self.s3_output_path,
                    self.job_name,
                    JOB_SUCCESS_STATUS,
                )
            )
        return scores

    def _fetch_newest(self, relative_key_re: "re.Pattern[str]") -> Optional[Dict[str, Any]]:
        """Download and parse the newest object whose key matches ``relative_key_re``.

        The key is taken relative to the output prefix. Returns None when there is none.
        """
        s3 = _client("s3", self.region, boto_session=getattr(self, "_boto_session", None))
        bucket, _, prefix = self.s3_output_path[len("s3://") :].partition("/")
        # Delimiter-safe: an output prefix of "eval-output" must not pick up keys
        # under the sibling prefix "eval-output-other/", so both the list call
        # and the relative-key match are anchored on a trailing slash.
        prefix = prefix.strip("/")
        prefix = prefix + "/" if prefix else ""
        paginator = s3.get_paginator("list_objects_v2")
        candidates = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if relative_key_re.match(obj["Key"][len(prefix) :]):
                    candidates.append(obj)
        if not candidates:
            return None
        newest = max(candidates, key=lambda o: o["LastModified"])
        body = s3.get_object(Bucket=bucket, Key=newest["Key"])["Body"].read()
        return json.loads(body)

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="GenAIEvaluationExecution.show_results",
    )
    def show_results(self) -> Dict[str, Any]:
        """Print the job's metrics and return them.

        Raises:
            ValueError: The job has not reached ``Completed``.
        """
        if self.job_status != JOB_SUCCESS_STATUS:
            self.refresh()
        scores = self.scores()
        print("\n%s" % ("-" * 60))
        print("  GenAI Evaluation Results - %s" % self.job_name)
        print("%s" % ("-" * 60))
        for name in sorted(scores):
            print("  %-40s %s" % (name, scores[name]))
        print("%s\n" % ("-" * 60))
        return scores


class GenAIEvaluator(BaseModel):
    """Evaluate one model through the unified evaluation job API.

    Submits a ``GenAIEvaluation/1.0.0`` job. The ``EvaluationCriteria`` names
    what scores the model - a platform benchmark, a built-in LLM-as-judge
    evaluation, or a custom scorer Lambda - and the job writes ``_scores.json``
    to S3, plus a per-row verdict against the criteria's expression.

    The ``EvaluationCriteria`` also names the dataset the job runs on: an
    EvaluationCriteria v0.1.0 document's ``PublicBenchmark.Dataset`` or
    ``CustomBenchmark.Dataset``, as an ``S3Uri`` or a Hub ``DatasetArn``.
    ``dataset``, when set, overrides it.

    The candidate is named one of four ways:

    * ``inference_provider="BEDROCK"`` (the default) with ``model`` - a
      Bedrock-served model id or inference profile.
    * ``inference_provider="SAGEMAKER"`` with ``model`` and
      ``input_model_package_arn`` - fine-tuned weights, where ``model`` is the
      base model the package was trained from.
    * ``inference_provider="SAGEMAKER"`` with ``endpoint_arn`` alone - an
      already-deployed SageMaker endpoint.
    * ``inference_provider="SAGEMAKER"`` with ``model`` alone, as a
      hub-content Model ARN - a JumpStart base model.

    One operational constraint is load-bearing and is the caller's
    responsibility: ``s3_output_path`` must be on an **SSE-S3** bucket, not a
    CMK-encrypted one, or the job fails to read back what it wrote.

    The service resolves ``evaluation_criteria`` at ``CreateJob``. The job
    writes the criteria verdict beside the scores: ``_criteria.json`` for an
    EvaluationCriteria v2.0.0 document, and the run summary record
    (:meth:`GenAIEvaluationExecution.run_summary`) for a v0.1.0 document. A
    failing verdict does not fail the job, so read it rather than relying on
    the job status.

    Attributes:
        model (Optional[str]): Under ``BEDROCK``, the Bedrock model id - prefer
            a cross-region inference profile (``us.`` / ``global.`` prefix), e.g.
            ``"us.anthropic.claude-3-5-sonnet-20241022-v2:0"``. Under
            ``SAGEMAKER``, the base model id that ``input_model_package_arn``
            was fine-tuned from, or alone a JumpStart base model's hub-content
            Model ARN. Omitted with ``endpoint_arn``.
        inference_provider (str): ``"BEDROCK"`` (default) or ``"SAGEMAKER"``.
        input_model_package_arn (Optional[StrPipeVar]):
            ``SAGEMAKER`` only. ARN of the fine-tuned model package to evaluate;
            requires ``model``. Under a ``PipelineSession`` this may be a
            pipeline variable - an upstream fine-tune step's
            ``properties.OutputModelPackageArn``, say - so a fine-tune and its
            evaluation compose into one pipeline. The compiler derives the
            ordering edge from the reference, which sits inside the encoded job
            document; passing ``depends_on=[finetune_step]`` to the ``JobStep``
            states it at the call site instead of leaving it implicit in an
            encoded string.
        endpoint_arn (Optional[StrPipeVar]): ``SAGEMAKER``
            only. ARN of a deployed endpoint to evaluate; names the candidate on
            its own. May also be a pipeline variable.
        inference_component_name (Optional[StrPipeVar]): With ``endpoint_arn``
            only: the inference component of that endpoint to evaluate (sent as
            ``ModelIdentity.InferenceComponentName``; not live-tested). May be a
            pipeline variable.
        evaluation_criteria (str): Hub-content ARN of the authored
            ``EvaluationCriteria``. Its ``PublicBenchmark.Dataset`` or
            ``CustomBenchmark.Dataset`` names the dataset the job evaluates on
            when ``dataset`` is unset.
        judge_model (Optional[str]): Bedrock model id the LLM-as-judge grades
            with, e.g. ``"us.meta.llama3-3-70b-instruct-v1:0"``. Sent as
            ``EvaluationMethod.JudgeModelConfig``, which is where the evaluation
            job takes its judge from. Set it for a ``BuiltInEvaluator`` criterion
            such as ``Builtin.Correctness`` and for a criteria whose scorer is a
            ``RewardPrompt`` evaluator; leave it unset for a benchmark, which has
            no judge. Evaluation jobs do not read an AWS/Evaluator v2.1.0
            evaluator's ``JudgeModels`` yet, so set this to the same model to keep
            evaluation scores consistent with training.
        inference_params (Optional[Dict[str, str]]): Inference parameters for the
            model under evaluation, e.g. ``{"temperature": "0.2", "max_tokens":
            "512"}``. A string-to-string map of at most 50 entries; the accepted
            names and value ranges depend on the provider and model, so the
            service interprets them. Sent as ``Models[].InferenceParams``; when
            unset, no inference parameters are sent.
        rag_configuration (Optional[Dict[str, Any]]): Retrieval from an Amazon
            Bedrock Knowledge Base for the model under evaluation, in the API's
            ``RagConfiguration`` shape. For each dataset row the service
            retrieves passages with the row's input as the query, fills the
            prompt template with the passages and the input, and sends the
            filled template to the model. Keys:

            * ``KnowledgeBaseId`` (required) - Knowledge Base ID or ARN, in the
              job's account and Region.
            * ``Type`` - ``"BEDROCK"``, the default.
            * ``RetrievalConfiguration`` - ``{"VectorSearchConfiguration":
              {"NumberOfResults": N}}``, passages per row, 1-100. The service
              default is 5.
            * ``PromptTemplateArn`` - ARN of a numbered version of a Bedrock
              Prompt Management prompt whose template holds
              ``{{search_results}}`` and ``{{prompt}}``. When omitted, the
              service's default template is used.

            Sent as ``EvaluationCandidate.RagConfiguration``; when unset, the
            model is evaluated without retrieval. Built-in benchmark criteria
            don't support retrieval; the SDK doesn't check this, and the service
            rejects the job at ``CreateJob``. The caller needs
            ``bedrock:GetKnowledgeBase``, ``bedrock:ListDataSources`` and
            ``bedrock:ListIngestionJobs`` on the Knowledge Base (the service checks
            its last sync and rejects a Knowledge Base that is syncing); with a
            prompt ARN, also ``bedrock:GetPrompt``, plus ``kms:Decrypt`` for a
            prompt encrypted with a customer managed key. The job's role needs
            ``bedrock:Retrieve`` on the Knowledge Base.
        sampling_config (Optional[Dict[str, Any]]): How many records the job
            scores, in the API's ``SamplingConfig`` shape: ``Percentage`` (the
            percent of records, greater than 0.01 and at most 100), ``MaxRecords``
            (1-5000, applied after ``Percentage``), or both, and optionally
            ``Strategy`` (``"Deterministic"``). Sent as ``SamplingConfig``; when
            unset, none is sent.
        mlflow_resource_arn (Optional[str]): ``mlflow-app`` ARN of a SageMaker
            managed MLflow resource. When set, results are recorded to that
            MLflow resource in addition to ``s3_output_path``; when unset, the
            job records no MLflow experiment or run. Sent as
            ``OutputDataConfig.MlflowConfig.MlflowResourceArn``.
        mlflow_experiment_name (Optional[str]): MLflow experiment name. Requires
            ``mlflow_resource_arn``. Letters, digits, ``-`` and ``_`` only.
        mlflow_run_name_prefix (Optional[str]): Prefix for each MLflow run this
            job creates - a job can evaluate several candidates, each getting
            its own run. Requires ``mlflow_resource_arn``. Same grammar as
            ``mlflow_experiment_name``.
        dataset (Optional[StrPipeVar]): ``s3://`` URI of the evaluation dataset -
            an object or a prefix - in the format the criteria's scorers read.
            When set, the job evaluates on it instead of the dataset the criteria
            names. Sent as ``EvaluationDataset``. May be a pipeline variable.
        s3_output_path (StrPipeVar): ``s3://`` prefix for
            job output, on an SSE-S3 bucket. Under a ``PipelineSession`` this may
            be a pipeline variable, a ``ParameterString`` say. ``JobStep``
            appends the pipeline execution id either way, unless the path already
            references it. A trailing slash in a variable's resolved value is
            kept, so pass a prefix without one.
        accept_eula (bool): EULA acceptance for the candidate model. Required -
            there is no default, because acceptance belongs to the caller.
        job_name (Optional[str]): Base name for the job, matching
            ``^[a-zA-Z0-9](-*[a-zA-Z0-9])*$``. Every :meth:`evaluate` call
            appends its own unique suffix, so a retry cannot collide with the
            job the previous call submitted. Defaults to ``"genai-eval"``.
        role (Optional[str]): Execution role ARN the job assumes. Derived from
            the session when omitted.
        region (Optional[str]): Region the job runs in.
        endpoint_url (Optional[str]): Endpoint override. During private beta,
            pass ``GENAI_EVALUATION_BETA_ENDPOINT_URL`` (us-west-2) - the public
            endpoint does not carry this job category yet. The client is still
            built from ``sagemaker_session``, so an override does not cost the
            session's credentials. Leaving it unset keeps boto3's own
            resolution, including ``AWS_ENDPOINT_URL_SAGEMAKER``.
        sagemaker_session (Optional[Any]): Session the role and every client are
            derived from.
        tags (Optional[List[Dict[str, StrPipeVar]]]): Tags forwarded to ``CreateJob``.

    Example:

        .. code:: python

            from sagemaker.train.evaluate import GenAIEvaluator
            from sagemaker.train.evaluate.constants import (
                GENAI_EVALUATION_BETA_ENDPOINT_URL,
            )

            # The criteria names the dataset (CustomBenchmark.Dataset.S3Uri, say).
            evaluator = GenAIEvaluator(
                model="us.anthropic.claude-3-5-sonnet-20241022-v2:0",
                evaluation_criteria=(
                    "arn:aws:sagemaker:us-west-2:123456789012:hub-content/"
                    "MyHub/JsonDoc/accuracy-bar/1.0.0"
                ),
                s3_output_path="s3://my-bucket/eval-output/",
                accept_eula=True,
                region="us-west-2",
                endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL,
            )

            execution = evaluator.evaluate()
            execution.wait()
            execution.show_results()
    """

    model: Optional[str] = Field(
        default=None,
        description="BEDROCK: model id or inference profile. SAGEMAKER: base model id.",
    )
    inference_provider: str = Field(
        default=_INFERENCE_PROVIDER_BEDROCK, description="BEDROCK or SAGEMAKER."
    )
    input_model_package_arn: Optional[StrPipeVar] = Field(
        default=None,
        description="SAGEMAKER fine-tuned model package ARN, or a pipeline variable.",
    )
    endpoint_arn: Optional[StrPipeVar] = Field(
        default=None,
        description="SAGEMAKER deployed endpoint ARN, or a pipeline variable.",
    )
    inference_component_name: Optional[StrPipeVar] = Field(
        default=None,
        description="The endpoint's inference component to evaluate (with endpoint_arn).",
    )
    evaluation_criteria: str = Field(..., description="Hub-content ARN of the EvaluationCriteria.")
    judge_model: Optional[str] = Field(
        default=None, description="Bedrock model id the LLM-as-judge grades with."
    )
    inference_params: Optional[Dict[str, str]] = Field(
        default=None,
        description=(
            "Inference parameters for the model under evaluation (e.g. temperature, "
            "top_p, max_tokens). String-valued map, at most 50 entries; sent as "
            "Models[].InferenceParams."
        ),
    )
    rag_configuration: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Retrieval from an Amazon Bedrock Knowledge Base, in the API's "
            "RagConfiguration shape; sent as EvaluationCandidate.RagConfiguration."
        ),
    )
    sampling_config: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "How many records the job scores, in the API's SamplingConfig shape "
            "(Percentage, MaxRecords, Strategy); sent as SamplingConfig."
        ),
    )
    mlflow_resource_arn: Optional[str] = Field(
        default=None,
        description=(
            "mlflow-app ARN of a SageMaker managed MLflow resource. When set, the "
            "job records its results to that MLflow resource in addition to S3."
        ),
    )
    mlflow_experiment_name: Optional[str] = Field(
        default=None,
        description="MLflow experiment name; requires mlflow_resource_arn.",
    )
    mlflow_run_name_prefix: Optional[str] = Field(
        default=None,
        description="Prefix for each MLflow run this job creates; requires mlflow_resource_arn.",
    )
    dataset: Optional[StrPipeVar] = Field(
        default=None,
        description=(
            "s3:// URI of the evaluation dataset, overriding the criteria's, or a "
            "pipeline variable."
        ),
    )
    s3_output_path: StrPipeVar = Field(
        ...,
        description="s3:// output prefix on an SSE-S3 bucket, or a pipeline variable.",
    )
    accept_eula: bool = Field(..., description="EULA acceptance; required, no default.")
    job_name: Optional[str] = Field(
        default=None, description="Base job name; evaluate() appends a unique suffix."
    )
    role: Optional[str] = Field(default=None, description="Execution role ARN.")
    region: Optional[str] = Field(default=None, description="Region the job runs in.")
    endpoint_url: Optional[str] = Field(default=None, description="Endpoint override.")
    sagemaker_session: Optional[Any] = Field(default=None, description="SageMaker session.")
    tags: Optional[List[Dict[str, StrPipeVar]]] = Field(
        default=None, description="Tags for CreateJob; values may be pipeline variables."
    )

    _pipeline_caller_name: ClassVar[str] = "create_job"
    # The base name of the last JobName this evaluator minted; JobStep reads it to
    # strip only the suffix this class appended, never a user-chosen name.
    _minted_job_name_base: Optional[str] = PrivateAttr(default=None)

    class Config:
        """Pydantic model configuration."""

        arbitrary_types_allowed = True

    @validator("sagemaker_session", always=True, pre=True)
    def _create_default_session(cls, v: Optional[Any], values: dict) -> Any:
        """Create a default SageMaker session if none was provided."""
        if v is None:
            import os
            import boto3
            from sagemaker.core.helper.session_helper import Session

            region = (
                values.get("region")
                or os.environ.get("SAGEMAKER_REGION")
                or os.environ.get("AWS_REGION", "us-west-2")
            )
            boto_session = boto3.Session(region_name=region)
            sm_client = SageMakerClient(session=boto_session).sagemaker_client
            return Session(boto_session=boto_session, sagemaker_client=sm_client)
        return v

    @validator("accept_eula", pre=True)
    def _require_bool_eula(cls, v):
        """Reject a non-bool ``accept_eula`` instead of coercing it.

        A quoted ``"True"`` reaches the service as a string and fails
        validation there, so it is caught here with a plain message.
        """
        if not isinstance(v, bool):
            raise ValueError(
                "[PySDK Error] 'accept_eula' must be a bool literal (True or False), "
                "not %r. Pass True only after the model's EULA has been accepted; "
                "there is no default." % (v,)
            )
        return v

    @validator("inference_provider")
    def _validate_inference_provider(cls, v):
        if v not in _SUPPORTED_INFERENCE_PROVIDERS:
            raise ValueError(
                "[PySDK Error] 'inference_provider' must be one of %s; got %r. "
                "BEDROCK_MANTLE is defined by the schema but not served for this "
                "job category." % ("/".join(_SUPPORTED_INFERENCE_PROVIDERS), v)
            )
        return v

    @validator("input_model_package_arn")
    def _validate_input_model_package_arn(cls, v):
        return _require_arn_shape("input_model_package_arn", v)

    @validator("endpoint_arn")
    def _validate_endpoint_arn(cls, v):
        return _require_arn_shape("endpoint_arn", v)

    @validator("mlflow_resource_arn")
    def _validate_mlflow_resource_arn(cls, v):
        if v is None:
            return v
        _require_arn_shape("mlflow_resource_arn", v)
        if not _MLFLOW_APP_ARN_RE.match(v):
            raise ValueError(
                "[PySDK Error] 'mlflow_resource_arn' must be an mlflow-app ARN, "
                "e.g. arn:aws:sagemaker:<region>:<account>:mlflow-app/<name>; got %r." % v
            )
        return v

    @validator("mlflow_experiment_name", "mlflow_run_name_prefix")
    def _validate_mlflow_name(cls, v):
        if v is None:
            return v
        if len(v) > _MLFLOW_NAME_MAX_LENGTH or not _MLFLOW_NAME_RE.match(v):
            raise ValueError(
                "[PySDK Error] MLflow experiment name and run-name prefix allow "
                "only letters, digits, '-' and '_', up to %d characters; got %r."
                % (_MLFLOW_NAME_MAX_LENGTH, v)
            )
        return v

    @validator("inference_params")
    def _validate_inference_params(cls, v):
        if v is None:
            return v
        if len(v) > _INFERENCE_PARAMS_MAX_PROPERTIES:
            raise ValueError(
                "[PySDK Error] 'inference_params' allows at most %d entries; got %d."
                % (_INFERENCE_PARAMS_MAX_PROPERTIES, len(v))
            )
        for name, value in v.items():
            if not _INFERENCE_PARAM_NAME_RE.match(name):
                raise ValueError(
                    "[PySDK Error] 'inference_params' names allow only letters, "
                    "digits, '-' and '_'; got %r." % name
                )
            if not isinstance(value, str):
                raise ValueError(
                    "[PySDK Error] 'inference_params' values must be strings "
                    "(the service parses them per model); got %r for %r."
                    % (type(value).__name__, name)
                )
            if not 1 <= len(value) <= _INFERENCE_PARAM_VALUE_MAX_LENGTH:
                raise ValueError(
                    "[PySDK Error] 'inference_params' values must be 1 to %d "
                    "characters; got %d for %r."
                    % (_INFERENCE_PARAM_VALUE_MAX_LENGTH, len(value), name)
                )
        return v

    @validator("rag_configuration")
    def _validate_rag_configuration(cls, v):
        if v is None:
            return v
        # Snapshot the nested dicts too, so a later change to the caller's own
        # objects cannot reach build_config() without being validated.
        return _check_rag_configuration(copy.deepcopy(v))

    @validator("sampling_config")
    def _validate_sampling_config(cls, v):
        if v is None:
            return v
        return _check_sampling_config(dict(v))

    @root_validator(skip_on_failure=True)
    def _validate_model_identity(cls, values):
        """Require exactly one candidate identity form for the provider.

        Mirrors the service's GenAIEvaluation validator, so a contradictory or
        incomplete identity fails here with the same rule the server applies.
        """
        provider = values.get("inference_provider")
        model = values.get("model")
        package_arn = values.get("input_model_package_arn")
        endpoint_arn = values.get("endpoint_arn")

        if provider == _INFERENCE_PROVIDER_BEDROCK:
            if package_arn or endpoint_arn:
                raise ValueError(
                    "[PySDK Error] 'input_model_package_arn' and 'endpoint_arn' apply "
                    "only to inference_provider='SAGEMAKER'; a BEDROCK candidate is "
                    "named by 'model' alone."
                )
            if not model:
                raise ValueError("[PySDK Error] 'model' is required.")
            _warn_on_regional_model_id(model)
            return values

        if values.get("inference_component_name") and not endpoint_arn:
            raise ValueError(
                "[PySDK Error] 'inference_component_name' needs 'endpoint_arn' (the "
                "endpoint that hosts the component)."
            )
        if endpoint_arn:
            if model or package_arn:
                raise ValueError(
                    "[PySDK Error] 'endpoint_arn' names a SAGEMAKER candidate on its "
                    "own; do not also pass 'model' or 'input_model_package_arn'."
                )
            return values
        if package_arn:
            if not model:
                raise ValueError(
                    "[PySDK Error] 'input_model_package_arn' requires 'model', the "
                    "base model id the package was fine-tuned from."
                )
            return values
        if model:
            if not _HUB_CONTENT_MODEL_ARN_RE.match(model):
                # Same rule and wording as the service's rejection.
                raise ValueError(
                    "[PySDK Error] InferenceProvider SAGEMAKER is supported for "
                    "evaluating a fine-tuned model ('input_model_package_arn'), an "
                    "already-deployed endpoint ('endpoint_arn'), or a JumpStart base "
                    "model named by a hub-content Model ARN ('model', e.g. "
                    "arn:aws:sagemaker:<region>:aws:hub-content/<hub>/Model/<name>"
                    "[/<version>]). A base model named any other way via SAGEMAKER is "
                    "not supported; got %r." % model
                )
            return values
        raise ValueError(
            "[PySDK Error] A SAGEMAKER candidate needs 'input_model_package_arn' "
            "(with 'model', for fine-tuned weights), 'endpoint_arn' (for a "
            "deployed endpoint), or 'model' as a hub-content Model ARN (for a "
            "JumpStart base model)."
        )

    @root_validator(skip_on_failure=True)
    def _validate_mlflow_config(cls, values):
        """Require the MLflow resource ARN whenever an MLflow name is set.

        The schema makes MlflowResourceArn the only required member of
        MlflowConfig, so an experiment name or run-name prefix without it would
        never reach the server as valid config - fail it here with that rule.
        """
        if values.get("mlflow_resource_arn"):
            return values
        if values.get("mlflow_experiment_name") or values.get("mlflow_run_name_prefix"):
            raise ValueError(
                "[PySDK Error] 'mlflow_experiment_name' and 'mlflow_run_name_prefix' "
                "require 'mlflow_resource_arn'; MLflow tracking is off without it."
            )
        return values

    @validator("evaluation_criteria")
    def _validate_criteria_arn(cls, v):
        """Check the shape of the criteria ARN, not the service's grammar.

        Structural only on purpose. Pinning the hub-content type, the version
        format, or the region token here would turn a server-side relaxation - an
        alias version, a new criteria document type - into a client-side hard
        reject that needs an SDK release to undo. The service validates the full
        grammar on ``CreateJob``.
        """
        if not v.startswith("arn:") or "hub-content/" not in v:
            raise ValueError(
                "[PySDK Error] 'evaluation_criteria' must be a hub-content ARN "
                "(arn:...:hub-content/...), got: %r" % v
            )
        return v

    @validator("dataset")
    def _validate_dataset(cls, v):
        # A pipeline variable has no value until execution; CreateJob validates it then.
        if v is None or isinstance(v, PipelineVariable):
            return v
        if not v.startswith("s3://"):
            raise ValueError("[PySDK Error] 'dataset' must be an s3:// URI, got: %r" % v)
        return v

    @validator("s3_output_path")
    def _validate_s3_output_path(cls, v):
        # CreateJob validates the resolved value at execution.
        if isinstance(v, PipelineVariable):
            return v
        if not v.startswith("s3://"):
            raise ValueError("[PySDK Error] 's3_output_path' must be an s3:// URI, got: %r" % v)
        return v

    @validator("job_name")
    def _validate_job_name_base(cls, v):
        """Validate the base name, leaving room for the per-call suffix."""
        if v is None:
            return None
        if len(v) > _MAX_JOB_NAME_BASE_LENGTH or not _JOB_NAME_RE.match(v):
            raise ValueError(
                "[PySDK Error] 'job_name' is a base name and must be 1-%d characters "
                "matching ^[a-zA-Z0-9](-*[a-zA-Z0-9])*$; got %r. Each evaluate() call "
                "appends a %d-character unique suffix, which is why the base is "
                "shorter than the %d-character JobName limit."
                % (
                    _MAX_JOB_NAME_BASE_LENGTH,
                    v,
                    _JOB_NAME_SUFFIX_LENGTH,
                    _MAX_JOB_NAME_LENGTH,
                )
            )
        return v

    def _mint_job_name(self) -> str:
        """Mint a unique JobName for one submission.

        A JobName is unique per account and region, so minting it once at
        construction would make a second ``evaluate()`` - a retry after a failed
        submit - collide server-side. MTRL suffixes its execution display name
        per call for the same reason; the random tail additionally separates two
        calls landing in the same second.
        """
        base = self.job_name or _DEFAULT_JOB_NAME_BASE
        self._minted_job_name_base = base
        return "%s-%d-%s" % (base, int(time.time()), uuid.uuid4().hex[:6])

    def _model_identity(self) -> Dict[str, Any]:
        """Return the ``ModelIdentity`` for the validated identity form."""
        if self.endpoint_arn:
            identity = {"EndpointArn": self.endpoint_arn}
            if self.inference_component_name:
                identity["InferenceComponentName"] = self.inference_component_name
            return identity
        identity: Dict[str, Any] = {"ModelId": self.model}
        if self.input_model_package_arn:
            identity["InputModelPackageArn"] = self.input_model_package_arn
        return identity

    def _judge_model_id(self) -> str:
        """Resolve ``judge_model`` once, so repeated build_config() calls agree."""
        resolved = self.__dict__.get("_resolved_judge_model")
        if resolved is None or resolved[0] != self.judge_model:
            judge_id = _resolve_judge_model_id(
                self.judge_model,
                self._resolve_region(),
                _boto_session_of(self.sagemaker_session),
            )
            resolved = (self.judge_model, judge_id)
            object.__setattr__(self, "_resolved_judge_model", resolved)
        return resolved[1]

    def _pipeline_variable_fields(self) -> List[str]:
        """Names of fields holding a pipeline variable."""
        fields = [
            name
            for name in (
                "input_model_package_arn",
                "endpoint_arn",
                "inference_component_name",
                "s3_output_path",
                "dataset",
            )
            if isinstance(getattr(self, name), PipelineVariable)
        ]
        if any(
            isinstance(value, PipelineVariable)
            for tag in (self.tags or [])
            for value in tag.values()
        ):
            fields.append("tags")
        return fields

    def build_config(self) -> Dict[str, Any]:
        """Assemble the ``GenAIEvaluation/1.0.0`` JobConfigDocument as a dict.

        The service re-validates the document against the full schema on
        ``CreateJob``; the field validators above cover the constraints that are
        cheap to check locally.
        """
        evaluation_method: Dict[str, Any] = {"EvaluationCriteria": self.evaluation_criteria}
        # An empty judge is treated as unset, so a caller templating the value
        # in does not send a blank ModelId the service would reject.
        if self.judge_model:
            evaluation_method["JudgeModelConfig"] = {
                "ModelIdentity": {"ModelId": self._judge_model_id()}
            }

        model_entry: Dict[str, Any] = {
            # Always explicit, so the document names the provider the
            # validators checked rather than relying on the schema default.
            "InferenceProvider": self.inference_provider,
            "ModelIdentity": self._model_identity(),
        }
        # Omitted entirely when unset, so the document matches the schema's
        # "no InferenceParams" default rather than sending an empty object.
        if self.inference_params:
            model_entry["InferenceParams"] = dict(self.inference_params)

        candidate: Dict[str, Any] = {
            "AcceptEula": self.accept_eula,
            "Models": [model_entry],
        }
        # Omitted when unset, so a candidate without retrieval sends the same
        # document as before. Deep-copied so mutating the returned document
        # cannot change the evaluator's field; the validator snapshots the input.
        if self.rag_configuration is not None:
            candidate["RagConfiguration"] = copy.deepcopy(self.rag_configuration)

        config: Dict[str, Any] = {
            "EvaluationCandidate": candidate,
            "EvaluationMethod": evaluation_method,
        }
        # Omitted when unset, so the job evaluates on the dataset the criteria names.
        if self.dataset is not None:
            config["EvaluationDataset"] = {
                "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": self.dataset}}
            }
        config["OutputDataConfig"] = self._output_data_config()
        if self.sampling_config is not None:
            config["SamplingConfig"] = dict(self.sampling_config)
        return config

    def _output_data_config(self) -> Dict[str, Any]:
        """Build OutputDataConfig, adding MlflowConfig only when configured.

        MlflowConfig is omitted entirely when no mlflow_resource_arn is set, so
        the document matches the schema's "when omitted, no MLflow run" default
        rather than sending an empty object the server would reject.
        """
        output: Dict[str, Any] = {"S3OutputPath": self.s3_output_path}
        if self.mlflow_resource_arn:
            mlflow: Dict[str, Any] = {"MlflowResourceArn": self.mlflow_resource_arn}
            if self.mlflow_experiment_name:
                mlflow["MlflowExperimentName"] = self.mlflow_experiment_name
            if self.mlflow_run_name_prefix:
                mlflow["MlflowRunNamePrefix"] = self.mlflow_run_name_prefix
            output["MlflowConfig"] = mlflow
        return output

    def _resolve_region(self) -> Optional[str]:
        """Resolve the region from the field, else from the session."""
        if self.region:
            return self.region
        session = self.sagemaker_session
        return getattr(session, "boto_region_name", None) if session else None

    def _resolve_role_arn(self) -> str:
        """Resolve the execution role ARN from the field, else from the session."""
        if self.role:
            return self.role
        session = self.sagemaker_session
        if session is not None and hasattr(session, "get_caller_identity_arn"):
            try:
                role_arn = session.get_caller_identity_arn()
            except Exception as error:
                raise ValueError(
                    "[PySDK Error] Could not derive 'role' from sagemaker_session: %s" % error
                ) from error
            if role_arn:
                return role_arn
        raise ValueError(
            "[PySDK Error] 'role' could not be derived from sagemaker_session. "
            "Pass the execution role ARN the job should assume."
        )

    def _resolve_client(self, region: Optional[str]):
        """Pick the SageMaker client to submit with.

        Always derived from ``sagemaker_session`` when there is one. An explicit
        ``endpoint_url`` redirects the endpoint but is applied to a client built
        from the caller's own boto3 session, so the session's credentials - an
        assumed role, say - and its botocore config survive the override. With no
        session at all, and no override, boto3's default resolution applies.
        """
        boto_session = _boto_session_of(self.sagemaker_session)
        if self.endpoint_url:
            return _client("sagemaker", region, self.endpoint_url, boto_session=boto_session)
        session_client = getattr(self.sagemaker_session, "sagemaker_client", None)
        if session_client is not None:
            return session_client
        return _client("sagemaker", region, boto_session=boto_session)

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="GenAIEvaluator.evaluate",
    )
    @runnable_by_pipeline
    def evaluate(self) -> Optional[GenAIEvaluationExecution]:
        """Submit the evaluation job and return a handle on it.

        Under a ``PipelineSession`` nothing is submitted: the assembled ``CreateJob``
        request is handed to the session for capture and ``None`` is returned, so
        ``JobStep`` can compose the request into a pipeline definition and the job
        runs at execution time. That is why the return type is optional.

        Returns:
            Optional[GenAIEvaluationExecution]: The submitted job. Call ``.wait()``
            to block until it is terminal, then ``.show_results()``. ``None`` under a
            ``PipelineSession``.
        """
        deferred = self._pipeline_variable_fields()
        if deferred and not isinstance(self.sagemaker_session, PipelineSession):
            # A pipeline variable has no value until a pipeline execution resolves
            # it, and the direct path cannot serialize it (json.dumps raises), so
            # refuse before building a client or minting a job name.
            raise ValueError(
                "[PySDK Error] %s holds a pipeline variable, which only resolves "
                "during a pipeline execution. Pass sagemaker_session=PipelineSession() "
                "and compose this evaluation as a JobStep, or pass a literal value to "
                "submit the job directly." % ", ".join("'%s'" % name for name in deferred)
            )

        region = self._resolve_region()
        role_arn = self._resolve_role_arn()
        client = self._resolve_client(region)
        job_name = self._mint_job_name()
        job_config = self.build_config()

        if isinstance(self.sagemaker_session, PipelineSession):
            return capture_create_job_request(
                self.sagemaker_session,
                job_name=job_name,
                role_arn=role_arn,
                job_category=GENAI_EVALUATION_JOB_CATEGORY,
                schema_version=GENAI_EVALUATION_SCHEMA_VERSION,
                job_config=job_config,
                tags=list(self.tags) if self.tags else None,
            )

        # Nothing appends server-side for a GenAI evaluation job, so the client
        # scopes the output per job. Under a PipelineSession, JobStep scopes the
        # path per execution instead.
        resolved_output_path = "%s/%s/" % (self.s3_output_path.rstrip("/"), job_name)
        job_config["OutputDataConfig"]["S3OutputPath"] = resolved_output_path

        request: Dict[str, Any] = {
            "JobName": job_name,
            "RoleArn": role_arn,
            "JobCategory": GENAI_EVALUATION_JOB_CATEGORY,
            "JobConfigSchemaVersion": GENAI_EVALUATION_SCHEMA_VERSION,
            "JobConfigDocument": json.dumps(job_config),
        }
        if self.tags:
            request["Tags"] = list(self.tags)

        _logger.info("Creating %s job: %s", GENAI_EVALUATION_JOB_CATEGORY, job_name)
        response = client.create_job(**request)

        execution = GenAIEvaluationExecution(
            job_name=job_name,
            job_arn=response.get("JobArn"),
            s3_output_path=resolved_output_path,
            region=region,
            endpoint_url=self.endpoint_url,
            client=client,
            boto_session=_boto_session_of(self.sagemaker_session),
        )

        print("\n%s" % ("-" * 60))
        print("  GenAI Evaluation Job")
        print("%s" % ("-" * 60))
        print("  Job name       : %s" % job_name)
        print("  Provider       : %s" % self.inference_provider)
        for key, value in self._model_identity().items():
            print("  %-15s: %s" % (key, value))
        print("  Criteria       : %s" % self.evaluation_criteria)
        if self.judge_model:
            print("  Judge model    : %s" % self.judge_model)
        if self.rag_configuration is not None:
            rag = self.rag_configuration
            retrieval = rag.get("RetrievalConfiguration") or {}
            vector_search = retrieval.get("VectorSearchConfiguration") or {}
            print("  Knowledge base : %s" % rag.get("KnowledgeBaseId", "-"))
            print("  Results/row    : %s" % vector_search.get("NumberOfResults", "service default"))
            print("  RAG template   : %s" % rag.get("PromptTemplateArn", "service default"))
        print("  Dataset        : %s" % (self.dataset or "the criteria's"))
        print("  Output         : %s" % resolved_output_path)
        print("  Region         : %s" % (region or "-"))
        print("  Endpoint       : %s" % (self.endpoint_url or "default"))
        print("%s" % ("-" * 60))
        print("  Job submitted: %s\n" % execution.job_arn)

        return execution
