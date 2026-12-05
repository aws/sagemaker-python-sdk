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
"""Evaluator entity for AI Registry Hub."""

from __future__ import annotations

import io
import json
import logging
import os
import uuid
import zipfile
from collections.abc import Sequence
from datetime import datetime
from enum import Enum
from itertools import islice
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

from sagemaker.ai_registry.air_hub import AIRHub
from sagemaker.ai_registry.air_utils import _determine_new_version
from sagemaker.ai_registry.air_constants import (
    EVALUATOR_HUB_CONTENT_TYPE,
    EVALUATOR_HUB_CONTENT_SUBTYPE,
    HubContentStatus,
    EVALUATOR_DEFAULT_S3_PREFIX,
    EVALUATOR_DEFAULT_RUNTIME,
    EVALUATOR_DEFAULT_TIMEOUT_SECONDS,
    EVALUATOR_DOCUMENT_SCHEMA_VERSION,
    EVALUATOR_SCHEMA_VERSION_V2_1,
    EVALUATOR_DEFAULT_METHOD,
    EVALUATOR_BYOCODE,
    EVALUATOR_BYOLAMBDA,
    LAMBDA_ARN_PREFIX,
    TAG_KEY_METHOD,
    TAG_KEY_DOMAIN_ID,
    RESPONSE_KEY_HUB_CONTENT_VERSION,
    RESPONSE_KEY_HUB_CONTENT_ARN,
    RESPONSE_KEY_CREATION_TIME,
    RESPONSE_KEY_LAST_MODIFIED_TIME,
    RESPONSE_KEY_FUNCTION_ARN,
    RESPONSE_KEY_HUB_CONTENT_NAME,
    RESPONSE_KEY_HUB_CONTENT_STATUS,
    RESPONSE_KEY_HUB_CONTENT_DOCUMENT,
    RESPONSE_KEY_HUB_CONTENT_SEARCH_KEYWORDS,
    DOC_KEY_JSON_CONTENT,
    DOC_KEY_REFERENCE,
    DOC_KEY_SUB_TYPE,
    DOC_KEY_SCHEMA_VERSION,
    DOC_KEY_JUDGE_MODELS,
    DOC_KEY_OUTPUT_METRICS,
    DOC_KEY_TIMEOUT_SECONDS,
    DOC_KEY_BATCH_SIZE,
    DOC_KEY_REQUIRES_GROUND_TRUTH,
    REWARD_FUNCTION,
    REWARD_PROMPT,
)
from sagemaker.ai_registry.air_hub_entity import AIRHubEntity
from sagemaker.ai_registry.air_utils import _get_default_bucket
from sagemaker.core.utils.utils import ResourceIterator
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.helper.session_helper import Session
from sagemaker.train.common_utils.finetune_utils import _get_current_domain_id
from sagemaker.train.common_utils.preview import _warn_preview
from sagemaker.train.defaults import TrainDefaults

logger = logging.getLogger(__name__)


def _unique_s3_prefix(name: str, local_file_path: str) -> str:
    """An S3 key for one upload of an evaluator's local file.

    Unique per upload, so a new version never overwrites the object an earlier version's
    ``Reference`` points to, and a failed create can delete exactly what it uploaded.
    """
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    return "%s/%s/%s-%s/%s" % (
        EVALUATOR_DEFAULT_S3_PREFIX,
        name,
        stamp,
        uuid.uuid4().hex[:8],
        os.path.basename(local_file_path),
    )


# The AWS/Evaluator v2.1.0 fields, as (Evaluator attribute, JsonContent key). Setting any
# of them makes the evaluator a v2.1.0 document; with none set it stays v2.0.0, which
# every caller, including training, already accepts.
_V2_1_FIELDS = (
    ("judge_models", DOC_KEY_JUDGE_MODELS),
    ("output_metrics", DOC_KEY_OUTPUT_METRICS),
    ("timeout_seconds", DOC_KEY_TIMEOUT_SECONDS),
    ("batch_size", DOC_KEY_BATCH_SIZE),
    ("requires_ground_truth", DOC_KEY_REQUIRES_GROUND_TRUTH),
)


def _build_json_content(evaluator_type: str, reference: str, **fields: Any) -> Dict[str, Any]:
    """Build the AWS/Evaluator JsonContent.

    The v2.1.0 fields are passed through as given, in the Hub schema's PascalCase shape,
    and Hub validates them on import. ``SchemaVersion`` is set only when one of them is.
    """
    content: Dict[str, Any] = {DOC_KEY_REFERENCE: reference, DOC_KEY_SUB_TYPE: evaluator_type}
    extra = {key: fields[attr] for attr, key in _V2_1_FIELDS if fields.get(attr) is not None}
    if extra:
        content = {DOC_KEY_SCHEMA_VERSION: EVALUATOR_SCHEMA_VERSION_V2_1, **content, **extra}
    return content


def _validate_v2_1_fields(evaluator_type: str, **fields: Any) -> None:
    """Reject v2.1.0 fields that the evaluator type can never accept.

    Checks only the type rules that are part of what each field means, so they hold in
    every later schema version: ``JudgeModels`` belongs to a RewardPrompt, ``BatchSize``
    to a RewardFunction, and a v2.1.0 RewardPrompt names its judge and the metrics the
    judge returns. Value ranges stay with Hub, which validates them on import. Runs
    before anything is created, so a document Hub would reject never leaves a Lambda
    behind.

    Raises:
        ValueError: A field the evaluator type cannot accept, or a v2.1.0 RewardPrompt
            missing ``judge_models`` or ``output_metrics``.
    """
    if fields.get("judge_models") is not None and evaluator_type != REWARD_PROMPT:
        raise ValueError(
            f"[PySDK Error] judge_models applies only to a {REWARD_PROMPT} evaluator, "
            f"not {evaluator_type}."
        )
    if fields.get("batch_size") is not None and evaluator_type != REWARD_FUNCTION:
        raise ValueError(
            f"[PySDK Error] batch_size applies only to a {REWARD_FUNCTION} evaluator, "
            f"not {evaluator_type}."
        )
    is_v2_1 = any(fields.get(attr) is not None for attr, _ in _V2_1_FIELDS)
    if evaluator_type == REWARD_PROMPT and is_v2_1:
        missing = [attr for attr in ("judge_models", "output_metrics") if fields.get(attr) is None]
        if missing:
            raise ValueError(
                f"[PySDK Error] A {REWARD_PROMPT} evaluator that sets any of judge_models, "
                "output_metrics, timeout_seconds or requires_ground_truth is an AWS/Evaluator "
                f"v2.1.0 document, which needs both judge_models and output_metrics. "
                f"Missing: {', '.join(missing)}."
            )


def _schema_fields(json_content: Dict[str, Any]) -> Dict[str, Any]:
    """Read the schema version and the v2.1.0 fields from an AWS/Evaluator JsonContent."""
    fields = {attr: json_content.get(key) for attr, key in _V2_1_FIELDS}
    fields["schema_version"] = json_content.get(DOC_KEY_SCHEMA_VERSION)
    return fields


class EvaluatorMethod(Enum):
    """Enum for Evaluator method types."""

    BYOC = "byoc"
    LAMBDA = "lambda"


class EvaluatorList(Sequence):
    """List-like wrapper for evaluators with pagination support."""

    def __init__(self, evaluators: List["Evaluator"], next_token: Optional[str]):
        self._evaluators = evaluators
        self.next_token = next_token

    def __getitem__(self, index):
        """Return the evaluator at the given index."""
        return self._evaluators[index]

    def __len__(self):
        """Return the number of evaluators."""
        return len(self._evaluators)

    def __repr__(self):
        """Return the repr of the underlying evaluators list."""
        return repr(self._evaluators)

    def __str__(self):
        """Return the string form of the underlying evaluators list."""
        return str(self._evaluators)


class Evaluator(AIRHubEntity):
    """Evaluator entity for AI Registry."""

    name: str
    version: str
    arn: str
    type: Optional[str]
    method: Optional[EvaluatorMethod]
    reference: Optional[str]
    status: Optional[HubContentStatus]
    created_time: Optional[datetime]
    updated_time: Optional[datetime]
    sagemaker_session: Optional[Session] = None
    schema_version: Optional[str] = None
    judge_models: Optional[List[Dict[str, Any]]] = None
    output_metrics: Optional[List[Dict[str, Any]]] = None
    timeout_seconds: Optional[int] = None
    batch_size: Optional[int] = None
    requires_ground_truth: Optional[bool] = None

    def __init__(
        self,
        name: Optional[str] = None,
        version: Optional[str] = None,
        arn: Optional[str] = None,
        type: Optional[str] = None,
        method: Optional[EvaluatorMethod] = None,
        reference: Optional[str] = None,
        status: Optional[HubContentStatus] = None,
        created_time: Optional[datetime] = None,
        updated_time: Optional[datetime] = None,
        sagemaker_session: Optional[Session] = None,
        schema_version: Optional[str] = None,
        judge_models: Optional[List[Dict[str, Any]]] = None,
        output_metrics: Optional[List[Dict[str, Any]]] = None,
        timeout_seconds: Optional[int] = None,
        batch_size: Optional[int] = None,
        requires_ground_truth: Optional[bool] = None,
    ) -> None:
        """Initialize Evaluator entity.

        Args:
            name: Name of the evaluator
            version: Version of the evaluator
            arn: ARN of the evaluator
            type: Type of evaluator (e.g., RewardFunction, RewardPrompt)
            method: Method used by the evaluator (BYOC, Lambda, etc.)
            reference: Reference to the evaluator implementation (ARN, S3 URI, etc.)
            status: Current status of the evaluator
            created_time: Creation timestamp
            updated_time: Last update timestamp
            sagemaker_session: Optional SageMaker session.
            schema_version: The document's ``SchemaVersion`` (``"2.1.0"``), or None for a
                v2.0.0 document, which has none.
            judge_models: The document's ``JudgeModels`` (v2.1.0 RewardPrompt).
            output_metrics: The document's ``OutputMetrics`` (v2.1.0), the metric names
                evaluation criteria reference.
            timeout_seconds: The document's ``TimeoutSeconds`` (v2.1.0).
            batch_size: The document's ``BatchSize`` (v2.1.0 RewardFunction).
            requires_ground_truth: The document's ``RequiresGroundTruth`` (v2.1.0).
        """
        super().__init__(
            name,
            version,
            arn,
            status,
            created_time,
            updated_time,
            sagemaker_session=sagemaker_session,
        )
        self.method = method
        self.type = type
        self.reference = reference
        self.schema_version = schema_version
        self.judge_models = judge_models
        self.output_metrics = output_metrics
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size
        self.requires_ground_truth = requires_ground_truth

    def __repr__(self):
        """Return a detailed representation of the evaluator."""
        return (
            f"Evaluator(\n"
            f"  name={self.name!r},\n"
            f"  version={self.version!r},\n"
            f"  status={self.status!r},\n"
            f"  type={self.type!r},\n"
            f"  method={self.method.value if self.method else None!r},\n"
            f"  arn={self.arn!r},\n"
            f"  reference={self.reference!r},\n"
            f"  schema_version={self.schema_version!r},\n"
            f"  output_metrics={self.output_metrics!r},\n"
            f"  created_time={self.created!r}\n"
            f")"
        )

    def __str__(self):
        """Return the string representation of the evaluator."""
        return self.__repr__()

    def refresh(self):
        """Load full evaluator details from API."""
        if not self.name:
            return self

        response = AIRHub.describe_hub_content(
            EVALUATOR_HUB_CONTENT_TYPE, self.name, session=self.sagemaker_session
        )
        doc = json.loads(response[RESPONSE_KEY_HUB_CONTENT_DOCUMENT])
        try:
            keywords = {
                kw.split(":")[0]: kw.split(":")[1]
                for kw in response.get(RESPONSE_KEY_HUB_CONTENT_SEARCH_KEYWORDS, [])
                if ":" in kw
            }
        except (IndexError, AttributeError):
            keywords = {}
        json_content = json.loads(doc.get(DOC_KEY_JSON_CONTENT, "{}"))

        self.name = response[RESPONSE_KEY_HUB_CONTENT_NAME]
        self.arn = response[RESPONSE_KEY_HUB_CONTENT_ARN]
        self.version = response[RESPONSE_KEY_HUB_CONTENT_VERSION]
        self.reference = json_content.get(DOC_KEY_REFERENCE, "")
        self.type = json_content.get(DOC_KEY_SUB_TYPE, "")
        for attr, value in _schema_fields(json_content).items():
            setattr(self, attr, value)
        self.status = response[RESPONSE_KEY_HUB_CONTENT_STATUS]
        method_str = keywords.get(TAG_KEY_METHOD)
        self.method = EvaluatorMethod(method_str) if method_str else None
        self.created = response.get(RESPONSE_KEY_CREATION_TIME)
        self.updated = response.get(RESPONSE_KEY_LAST_MODIFIED_TIME)

        return self

    @property
    def hub_content_type(self) -> str:
        """Return the hub content type for evaluators."""
        return EVALUATOR_HUB_CONTENT_TYPE

    @classmethod
    def _get_hub_content_type_for_list(cls) -> str:
        return EVALUATOR_HUB_CONTENT_TYPE

    @classmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="Evaluator.get")
    def get(cls, name: str, sagemaker_session=None) -> "Evaluator":
        """Get evaluator by name."""
        sagemaker_session = TrainDefaults.get_sagemaker_session(sagemaker_session=sagemaker_session)
        response = AIRHub.describe_hub_content(
            EVALUATOR_HUB_CONTENT_TYPE, name, session=sagemaker_session
        )
        doc = json.loads(response[RESPONSE_KEY_HUB_CONTENT_DOCUMENT])
        try:
            keywords = {
                kw.split(":")[0]: kw.split(":")[1]
                for kw in response.get(RESPONSE_KEY_HUB_CONTENT_SEARCH_KEYWORDS, [])
                if ":" in kw
            }
        except (IndexError, AttributeError):
            keywords = {}
        json_content = json.loads(doc.get(DOC_KEY_JSON_CONTENT, "{}"))
        reference = json_content.get(DOC_KEY_REFERENCE, "")
        type = json_content.get(DOC_KEY_SUB_TYPE, "")
        method_str = keywords.get(TAG_KEY_METHOD)
        return cls(
            name=response[RESPONSE_KEY_HUB_CONTENT_NAME],
            arn=response[RESPONSE_KEY_HUB_CONTENT_ARN],
            version=response[RESPONSE_KEY_HUB_CONTENT_VERSION],
            type=type,
            method=EvaluatorMethod(method_str) if method_str else None,
            reference=reference,
            status=response[RESPONSE_KEY_HUB_CONTENT_STATUS],
            created_time=response.get(RESPONSE_KEY_CREATION_TIME),
            updated_time=response.get(RESPONSE_KEY_LAST_MODIFIED_TIME),
            **_schema_fields(json_content),
        )

    @classmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="Evaluator.create")
    def create(
        cls,
        name: str,
        type: str,
        source: Optional[str] = None,
        wait: bool = True,
        role: Optional[str] = None,
        domain_id: Optional[str] = None,
        sagemaker_session: Optional[Session] = None,
        runtime: Optional[str] = None,
        judge_models: Optional[List[Dict[str, Any]]] = None,
        output_metrics: Optional[List[Dict[str, Any]]] = None,
        timeout_seconds: Optional[int] = None,
        batch_size: Optional[int] = None,
        requires_ground_truth: Optional[bool] = None,
    ) -> "Evaluator":
        """Create a new Evaluator entity in the AI Registry.

        With none of ``judge_models``, ``output_metrics``, ``timeout_seconds``,
        ``batch_size`` or ``requires_ground_truth`` set, the evaluator is an AWS/Evaluator
        v2.0.0 document (``EvaluatorType`` and ``Reference`` only). Setting any of them
        makes it a v2.1.0 document (``SchemaVersion`` ``2.1.0``). An EvaluationCriteria
        v0.1.0 scorer must be a v2.1.0 evaluator that declares ``output_metrics``: its
        conditions and aggregations reference the metrics by name. Each value is passed
        through as given, in the Hub schema's shape, and Hub validates it on import. A
        v2.1.0 RewardPrompt needs both ``judge_models`` and ``output_metrics``, so setting
        only ``timeout_seconds`` or ``requires_ground_truth`` on a RewardPrompt is
        rejected at import. AWS/Evaluator v2.1.0 and these arguments are in public
        preview and may change before general availability: setting any of them emits a
        ``SageMakerPreviewWarning`` (``sagemaker.train.common_utils.preview``), once per
        call site. Evaluation criteria resolve their scorers in their own hub,
        so import the criteria into the same hub as the evaluators they reference (this
        SDK's hub, ``AIRHub.get_hub_name()``: ``AiRegistry-<region>-<account>``).

        Example::

            Evaluator.create(
                name="accuracy-judge",
                type="RewardPrompt",
                source="s3://<bucket>/judges/accuracy-judge.txt",
                judge_models=[{"InferenceProvider": "Bedrock", "ModelId": "<model-id>"}],
                output_metrics=[
                    {"Name": "accuracy", "Type": "number", "Direction": "higher_is_better"}
                ],
            )

        Args:
            name: Name of the evaluator
            type: Type of evaluator (RewardFunction or RewardPrompt)
            source: Lambda ARN, S3 URI, or local file path depending on evaluator type
            wait: Whether to wait for the evaluator to be available
            role: Optional IAM role ARN. If not provided, uses default execution role.
            domain_id: Optional SageMaker Studio domain ID used to tag the evaluator so it
                is visible in Studio. If not provided, it is auto-detected from the Studio
                environment; supply it explicitly when creating evaluators outside Studio
                (e.g. from a laptop or CI) so they still appear in the target domain.
            runtime: Lambda runtime of the function created from a local file. Defaults to
                ``EVALUATOR_DEFAULT_RUNTIME`` (``python3.12``). Ignored for a Lambda ARN.
            judge_models: ``JudgeModels``, RewardPrompt only and required for a v2.1.0
                RewardPrompt: one judge model, ``{"InferenceProvider": "Bedrock",
                "ModelId": ..., "InputModelPackageArn": ..., "InferenceConfig":
                {"MaxOutputTokens": ..., "Temperature": ...}}``.
            output_metrics: ``OutputMetrics``, required for a v2.1.0 RewardPrompt: up to
                10 metrics, each ``{"Name": ..., "Type": "number" | "categorical",
                "Direction": "higher_is_better" | "lower_is_better", "Description": ...,
                "RequiresGroundTruth": ...}``. ``Direction`` is for number metrics only.
            timeout_seconds: ``TimeoutSeconds``, 1-300: the longest one judge call or one
                Lambda invocation may take. A Lambda this call creates from a local file
                gets the same timeout (``EVALUATOR_DEFAULT_TIMEOUT_SECONDS`` when unset);
                an existing Lambda ARN keeps its own, which must be at least this long:
                it is read with ``lambda:GetFunctionConfiguration`` and a shorter one is
                rejected (a warning is logged when it cannot be read). When unset on a
                RewardFunction, the evaluation job invokes the Lambda with its own default
                of 60 seconds; the schema's default of 300 applies to a RewardPrompt.
            batch_size: ``BatchSize``, RewardFunction only, 1-10: the most samples sent in
                one Lambda invocation. Only evaluation jobs apply it.
            requires_ground_truth: ``RequiresGroundTruth``: whether the evaluator needs a
                reference answer. Hub treats an unset value as true; online evaluation runs
                only evaluators and metrics that set it to false.

        Returns:
            Evaluator: Newly created Evaluator instance

        Raises:
            ValueError: If source is required but not provided, if type is unsupported,
                if a v2.1.0 field does not apply to the evaluator type (or a v2.1.0
                RewardPrompt lacks ``judge_models`` or ``output_metrics``), or if an
                existing Lambda's timeout is shorter than ``timeout_seconds``.

        If creation fails, the Lambda functions and S3 files this call created are
        deleted; a Lambda ARN passed as ``source`` is never deleted.
        """
        # Reject type-invalid v2.1.0 fields before anything is created or uploaded.
        _validate_v2_1_fields(
            type,
            judge_models=judge_models,
            output_metrics=output_metrics,
            timeout_seconds=timeout_seconds,
            batch_size=batch_size,
            requires_ground_truth=requires_ground_truth,
        )
        v2_1_args = [
            attr
            for attr, value in (
                ("judge_models", judge_models),
                ("output_metrics", output_metrics),
                ("timeout_seconds", timeout_seconds),
                ("batch_size", batch_size),
                ("requires_ground_truth", requires_ground_truth),
            )
            if value is not None
        ]
        if v2_1_args:
            _warn_preview(
                "AWS/Evaluator v2.1.0 and the Evaluator arguments that write it "
                f"({', '.join(v2_1_args)})"
            )

        # Get or create session for domain ID extraction
        if sagemaker_session is None:
            sagemaker_session = Session()

        # Use the caller-provided domain ID when given; otherwise auto-detect it (only
        # works in Studio environments). This keeps evaluators discoverable in Studio even
        # when created from environments where the domain cannot be inferred.
        if domain_id is None:
            domain_id = _get_current_domain_id(sagemaker_session)
        sagemaker_session = TrainDefaults.get_sagemaker_session(sagemaker_session=sagemaker_session)
        role = TrainDefaults.get_role(role=role, sagemaker_session=sagemaker_session)

        method = None
        reference = None
        # What this call creates, so a failure anywhere below removes it: ARNs of Lambda
        # functions create_function made, and S3 URIs of the files it uploaded. A Lambda ARN
        # the caller passed in is never recorded, so it is never deleted.
        created_lambdas: List[str] = []
        created_s3_uris: List[str] = []

        try:
            if type == REWARD_PROMPT:
                reference = cls._handle_reward_prompt(name, source, created_s3=created_s3_uris)
            elif type == REWARD_FUNCTION:
                method, reference = cls._handle_reward_function(
                    name,
                    source,
                    role,
                    runtime,
                    timeout_seconds=timeout_seconds,
                    created=created_lambdas,
                    created_s3=created_s3_uris,
                )
            else:
                raise ValueError(f"Unsupported evaluator type: {type}")

            # Create hub content document
            json_content = _build_json_content(
                type,
                reference,
                judge_models=judge_models,
                output_metrics=output_metrics,
                timeout_seconds=timeout_seconds,
                batch_size=batch_size,
                requires_ground_truth=requires_ground_truth,
            )
            hub_content_document = json.dumps(
                {"SubType": EVALUATOR_HUB_CONTENT_SUBTYPE, "JsonContent": json.dumps(json_content)}
            )

            content_type = EVALUATOR_BYOCODE  # Default content type
            if source and source.startswith(LAMBDA_ARN_PREFIX):
                content_type = EVALUATOR_BYOLAMBDA

            # Prepare tags for SearchKeywords.
            # The identity keywords (@subtype/@evaluatortype/@contenttype) describe what the
            # asset IS and must ALWAYS be applied so the evaluator is discoverable and visible
            # in Studio, regardless of evaluator type or whether a method was resolved. Only
            # `method` is conditional (reward prompts do not have a method).
            tags = [
                ("@" + "subtype", EVALUATOR_HUB_CONTENT_SUBTYPE.lower()),
                ("@" + DOC_KEY_SUB_TYPE.lower(), type.lower()),
                ("@" + "contenttype", content_type.lower()),
            ]
            if method is not None:
                tags.insert(0, (TAG_KEY_METHOD, method.value))

            # Add domain-id to SearchKeywords if available
            if domain_id:
                tags.append((TAG_KEY_DOMAIN_ID, domain_id))

            new_version = _determine_new_version(
                EVALUATOR_HUB_CONTENT_TYPE, name, sagemaker_session
            )
            AIRHub.import_hub_content(
                hub_content_type=EVALUATOR_HUB_CONTENT_TYPE,
                hub_content_name=name,
                hub_content_version=new_version,
                document_schema_version=EVALUATOR_DOCUMENT_SCHEMA_VERSION,
                hub_content_document=hub_content_document,
                tags=tags,
                session=sagemaker_session,
            )
        except Exception:
            for function_arn in created_lambdas:
                cls._delete_created_lambda(function_arn)
            for s3_uri in created_s3_uris:
                cls._delete_created_s3_object(s3_uri)
            raise

        # Get the created evaluator details
        describe_response = AIRHub.describe_hub_content(
            EVALUATOR_HUB_CONTENT_TYPE, name, session=sagemaker_session
        )

        evaluator = cls(
            name=name,
            version=describe_response[RESPONSE_KEY_HUB_CONTENT_VERSION],
            arn=describe_response[RESPONSE_KEY_HUB_CONTENT_ARN],
            type=type,
            method=method,
            status=HubContentStatus.IMPORTING,
            created_time=describe_response[RESPONSE_KEY_CREATION_TIME],
            updated_time=describe_response[RESPONSE_KEY_LAST_MODIFIED_TIME],
            reference=reference,
            sagemaker_session=sagemaker_session,
            **_schema_fields(json_content),
        )

        if wait:
            evaluator.wait()

        return evaluator

    @classmethod
    def _handle_reward_prompt(
        cls, name: str, source: Optional[str], created_s3: Optional[List[str]] = None
    ) -> str:
        """Handle creation of reward prompt evaluator.

        Args:
            name: Name of the evaluator
            source: S3 URI or local file path
            created_s3: When given, receives the S3 URI of a file this call uploaded,
                so the caller can delete it if the evaluator fails to import.

        Returns:
            Reference to the prompt source
        """
        if source is None:
            raise ValueError("source must be provided for RewardPrompt")

        if source.startswith("s3://"):
            return source
        else:
            # Upload local file to S3, under a key no other version uses.
            try:
                uri = AIRHub.upload_to_s3(
                    _get_default_bucket(), _unique_s3_prefix(name, source), source
                )
            except Exception as e:
                raise ValueError(
                    f"[PySDK Error] Failed to upload prompt source to S3: {str(e)}"
                ) from e
            if created_s3 is not None:
                created_s3.append(uri)
            return uri

    @classmethod
    def _handle_reward_function(
        cls,
        name: str,
        source: Optional[str],
        role: Optional[str],
        runtime: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        created: Optional[List[str]] = None,
        created_s3: Optional[List[str]] = None,
    ) -> tuple[EvaluatorMethod, str]:
        """Handle creation of reward function evaluator.

        Args:
            name: Name of the evaluator
            source: Lambda ARN or local file path
            role: IAM role ARN of the Lambda function created from a local file
            runtime: Lambda runtime of the function created from a local file
            timeout_seconds: The evaluator's ``TimeoutSeconds``. A function created from
                a local file gets it as its Lambda timeout; an existing Lambda ARN is
                checked against it.
            created: When given, receives the ARN of a Lambda function this call
                created, so the caller can delete it if the evaluator fails to import.
            created_s3: When given, receives the S3 URI of a file this call uploaded.

        Returns:
            Tuple of (method, reference)

        Raises:
            ValueError: An existing Lambda's own timeout is shorter than
                ``timeout_seconds``.
        """
        if source is None:
            raise ValueError("source must be provided for RewardFunction")

        if source.startswith(LAMBDA_ARN_PREFIX):
            # Use existing Lambda function
            if timeout_seconds is not None:
                cls._check_lambda_timeout(source, timeout_seconds)
            return EvaluatorMethod.LAMBDA, source
        else:
            # BYOC - create Lambda function from local file
            return cls._create_lambda_function(
                name,
                source,
                role,
                runtime,
                timeout_seconds=timeout_seconds,
                created=created,
                created_s3=created_s3,
            )

    @classmethod
    def _check_lambda_timeout(cls, function_arn: str, timeout_seconds: int) -> None:
        """Reject an existing Lambda whose own timeout is shorter than ``timeout_seconds``.

        Lambda stops an invocation at the function's timeout, so a shorter one would cut
        off calls the evaluator allows. Best effort: when the caller cannot read the
        function's configuration (no ``lambda:GetFunctionConfiguration``), a warning is
        logged and the evaluator is created unchecked.
        """
        try:
            config = boto3.client("lambda").get_function_configuration(FunctionName=function_arn)
        except ClientError as e:
            logger.warning(
                "[PySDK] Could not read the timeout of Lambda function %s, so it is not "
                "checked against timeout_seconds=%s: %s",
                function_arn,
                timeout_seconds,
                e,
            )
            return
        function_timeout = config.get("Timeout")
        if function_timeout is not None and function_timeout < timeout_seconds:
            raise ValueError(
                f"[PySDK Error] Lambda function {function_arn} times out after "
                f"{function_timeout}s, shorter than timeout_seconds={timeout_seconds}. "
                "Raise the function's timeout or lower timeout_seconds."
            )

    @classmethod
    def _delete_created_lambda(cls, function_arn: str) -> None:
        """Delete a Lambda function this module created, after its evaluator failed to
        import.

        Best effort: a failed delete is logged with the function's ARN, so the caller
        still sees the import's own error rather than the cleanup's.
        """
        try:
            boto3.client("lambda").delete_function(FunctionName=function_arn)
        except Exception as e:  # noqa: BLE001 - the import error is the one to raise
            logger.warning(
                "[PySDK] Could not delete Lambda function %s after the evaluator import "
                "failed; delete it manually: %s",
                function_arn,
                e,
            )

    @classmethod
    def _delete_created_s3_object(cls, s3_uri: str) -> None:
        """Delete a file this module uploaded, after its evaluator failed to import.

        Each upload has its own key (``_unique_s3_prefix``), so no other evaluator
        version references it. Best effort, like ``_delete_created_lambda``.
        """
        try:
            parsed = urlparse(s3_uri)
            bucket, key = parsed.netloc, parsed.path.lstrip("/")
            extra_args = AIRHub._default_bucket_expected_owner_args(bucket)
            AIRHub._s3_client.delete_object(Bucket=bucket, Key=key, **extra_args)
        except Exception as e:  # noqa: BLE001 - the import error is the one to raise
            logger.warning(
                "[PySDK] Could not delete %s after the evaluator import failed; delete it "
                "manually: %s",
                s3_uri,
                e,
            )

    @classmethod
    def _create_lambda_function(
        cls,
        name: str,
        source_file: str,
        role: Optional[str],
        runtime: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        created: Optional[List[str]] = None,
        created_s3: Optional[List[str]] = None,
    ) -> tuple[EvaluatorMethod, str]:
        """Create Lambda function from local Python file.

        Args:
            name: Name of the evaluator
            source_file: Path to local Python file
            role: IAM role ARN of the Lambda function
            runtime: Lambda runtime. Defaults to ``EVALUATOR_DEFAULT_RUNTIME``.
            timeout_seconds: Lambda timeout. Defaults to
                ``EVALUATOR_DEFAULT_TIMEOUT_SECONDS``. Set to the evaluator's
                ``TimeoutSeconds`` so Lambda does not stop an invocation the evaluator
                allows to run longer.
            created: When given, receives the ARN of the function ``create_function``
                made, so cleanup can delete it.
            created_s3: When given, receives the S3 URI of the uploaded backup file.

        Returns:
            Tuple of (EvaluatorMethod.BYOC, lambda_arn)
        """
        # Upload function file to S3 for backup, under a key no other version uses.
        backup_uri = AIRHub.upload_to_s3(
            _get_default_bucket(), _unique_s3_prefix(name, source_file), source_file
        )
        if created_s3 is not None:
            created_s3.append(backup_uri)

        # Create ZIP file from Python code
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            zip_file.write(source_file, "lambda_function.py")
        zip_buffer.seek(0)
        code = zip_buffer.read()

        # Create Lambda function
        lambda_client = boto3.client("lambda")
        function_name = f"SageMaker-evaluator-{name}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        handler_name = "lambda_function.lambda_handler"
        create_args = dict(
            Runtime=runtime or EVALUATOR_DEFAULT_RUNTIME,
            Timeout=timeout_seconds or EVALUATOR_DEFAULT_TIMEOUT_SECONDS,
            Role=role,
            Handler=handler_name,
            Code={"ZipFile": code},
        )

        try:
            lambda_response = lambda_client.create_function(
                FunctionName=function_name, **create_args
            )
        except lambda_client.exceptions.ResourceConflictException:
            # A function with this name exists, possibly another evaluator's. Create a new
            # one under a suffixed name rather than overwriting its code and config.
            lambda_response = lambda_client.create_function(
                FunctionName=f"{function_name}-{uuid.uuid4().hex[:6]}", **create_args
            )
        if created is not None:
            created.append(lambda_response[RESPONSE_KEY_FUNCTION_ARN])

        return EvaluatorMethod.BYOC, lambda_response[RESPONSE_KEY_FUNCTION_ARN]

    @classmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="Evaluator.get_all")
    def get_all(
        cls, type: Optional[str] = None, max_results: Optional[int] = None, sagemaker_session=None
    ):
        """List all evaluator entities in the hub.

        Args:
            max_results: Maximum number of results to return
            type: Filter by evaluator type (REWARD_PROMPT or REWARD_FUNCTION)

        Returns:
            Iterator for listed Evaluator resources
        """
        AIRHub._ensure_hub_name_initialized()

        sagemaker_session = TrainDefaults.get_sagemaker_session(sagemaker_session=sagemaker_session)
        client = sagemaker_session.sagemaker_client

        operation_input_args = {
            "HubName": AIRHub.hubName,
            "HubContentType": cls._get_hub_content_type_for_list(),
        }

        iterator = ResourceIterator(
            client=client,
            list_method="list_hub_contents",
            summaries_key="HubContentSummaries",
            summary_name="HubContentInfo",
            resource_cls=cls,
            list_method_kwargs=operation_input_args,
            custom_key_mapping={
                "hub_content_name": "name",
                "hub_content_arn": "arn",
                "hub_content_version": "version",
                "hub_content_status": "status",
                "creation_time": "created_time",
                "last_modified_time": "updated_time",
            },
        )

        if type:
            iterator = (e for e in iterator if e.type == type)

        return islice(iterator, max_results) if max_results else iterator

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="Evaluator.get_versions")
    def get_versions(self) -> List["Evaluator"]:
        """List all versions of this evaluator.

        Returns:
            List[Evaluator]: List of all versions of this evaluator
        """
        versions = AIRHub.list_hub_content_versions(
            self.hub_content_type, self.name, session=self.sagemaker_session
        )

        evaluators = []
        for v in versions:
            response = AIRHub.describe_hub_content(
                self.hub_content_type,
                self.name,
                v.get(RESPONSE_KEY_HUB_CONTENT_VERSION),
                session=self.sagemaker_session,
            )
            doc = json.loads(response[RESPONSE_KEY_HUB_CONTENT_DOCUMENT])
            try:
                keywords = {
                    kw.split(":")[0]: kw.split(":")[1]
                    for kw in response.get(RESPONSE_KEY_HUB_CONTENT_SEARCH_KEYWORDS, [])
                    if ":" in kw
                }
            except (IndexError, AttributeError):
                keywords = {}
            json_content = json.loads(doc.get(DOC_KEY_JSON_CONTENT, "{}"))
            reference = json_content.get(DOC_KEY_REFERENCE, "")
            # EvaluatorType lives in the JsonContent, not the envelope, as refresh() and
            # get() read it; create_version() relies on it to recreate the same type.
            type = json_content.get(DOC_KEY_SUB_TYPE, "")
            method_str = keywords.get(TAG_KEY_METHOD, EVALUATOR_DEFAULT_METHOD)

            evaluators.append(
                Evaluator(
                    name=response[RESPONSE_KEY_HUB_CONTENT_NAME],
                    arn=response[RESPONSE_KEY_HUB_CONTENT_ARN],
                    version=response[RESPONSE_KEY_HUB_CONTENT_VERSION],
                    type=type,
                    status=response[RESPONSE_KEY_HUB_CONTENT_STATUS],
                    method=EvaluatorMethod(method_str) if method_str else None,
                    reference=reference,
                    created_time=response.get(RESPONSE_KEY_CREATION_TIME),
                    updated_time=response.get(RESPONSE_KEY_LAST_MODIFIED_TIME),
                    **_schema_fields(json_content),
                )
            )

        return evaluators

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="Evaluator.create_version")
    def create_version(
        self,
        source: str,
        judge_models: Optional[List[Dict[str, Any]]] = None,
        output_metrics: Optional[List[Dict[str, Any]]] = None,
        timeout_seconds: Optional[int] = None,
        batch_size: Optional[int] = None,
        requires_ground_truth: Optional[bool] = None,
    ) -> bool:
        """Create a new version of this evaluator.

        The new version keeps this version's v2.1.0 fields (``JudgeModels``,
        ``OutputMetrics``, ``TimeoutSeconds``, ``BatchSize``, ``RequiresGroundTruth``),
        read from Hub, so a v2.1.0 evaluator stays v2.1.0 and evaluation criteria that
        reference its metrics still resolve. A field passed here replaces the kept value;
        a field left as None keeps it. The values come from the version this object
        names (``self.version``), not the latest one, so refresh a stale object first.
        A kept field cannot be cleared this way: create the version with
        :meth:`create` instead. A version built from a local file gets a new Lambda with
        the default role and runtime; the role and runtime of the earlier version's
        function are not carried over.

        Args:
            source: Lambda ARN, S3 URI, or local file path for the new version
            judge_models: Replaces ``JudgeModels``.
            output_metrics: Replaces ``OutputMetrics``.
            timeout_seconds: Replaces ``TimeoutSeconds``.
            batch_size: Replaces ``BatchSize``.
            requires_ground_truth: Replaces ``RequiresGroundTruth``.

        Returns:
            bool: True if version created successfully, False otherwise

        Raises:
            ValueError: The resulting fields break a rule :meth:`create` checks.
            RuntimeError: Any other failure to create the version.
        """
        overrides = {
            "judge_models": judge_models,
            "output_metrics": output_metrics,
            "timeout_seconds": timeout_seconds,
            "batch_size": batch_size,
            "requires_ground_truth": requires_ground_truth,
        }
        try:
            response = AIRHub.describe_hub_content(
                EVALUATOR_HUB_CONTENT_TYPE,
                self.name,
                self.version,
                session=self.sagemaker_session,
            )
            doc = json.loads(response[RESPONSE_KEY_HUB_CONTENT_DOCUMENT])
            json_content = json.loads(doc.get(DOC_KEY_JSON_CONTENT, "{}"))
            fields = {attr: json_content.get(key) for attr, key in _V2_1_FIELDS}
            fields.update({k: v for k, v in overrides.items() if v is not None})
            Evaluator.create(
                name=self.name,
                type=json_content.get(DOC_KEY_SUB_TYPE) or self.type,
                source=source,
                sagemaker_session=self.sagemaker_session,
                **fields,
            )
            return True
        except ValueError:
            # Invalid arguments (the type rules Evaluator.create checks, or an existing
            # Lambda whose timeout is too short) surface as create raises them.
            raise
        except Exception as e:
            raise RuntimeError(f"[PySDK Error] Failed to create new version: {str(e)}")
