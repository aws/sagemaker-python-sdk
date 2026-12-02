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
"""Holds the BedrockModelBuilder class."""

from __future__ import absolute_import

import json
import os
import re
import time
import logging
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Union
from urllib.parse import urlparse

from sagemaker.serve.utils.model_package_utils import is_restricted_model_package
from sagemaker.serve.bedrock_deployment import BedrockDeployment
from sagemaker.serve.model_reuse import (
    build_source_tag,
    find_active_bedrock_deployment_for_model,
    find_existing_bedrock_model,
    find_existing_imported_model,
    find_existing_model_import_job,
)
from sagemaker.core.training.utils import (
    build_nova_manifest_s3_uri,
    read_nova_checkpoint_uri_from_manifest,
    resolve_nova_checkpoint_uri,
)
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.helper.iam_role_resolver import resolve_and_validate_role
from sagemaker.core.resources import TrainingJob, ModelPackage
from sagemaker.core.utils.utils import Unassigned

from sagemaker.train.model_trainer import ModelTrainer
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer
from sagemaker.train.agent_rft_job import AgentRFTJob
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter, TelemetryParamType
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.utils.user_agent import register_created_by_user_agent

logger = logging.getLogger(__name__)


def _is_nova_model(container) -> bool:
    """Determine whether a model package container represents a Nova model.

    Checks both recipe_name and hub_content_name for the "nova" substring.

    Args:
        container: A container from ModelPackage.inference_specification.containers.

    Returns:
        True if the container represents a Nova model, False otherwise.
    """
    base_model = getattr(container, "base_model", None)
    if not base_model:
        return False

    recipe_name = getattr(base_model, "recipe_name", None) or ""
    hub_content_name = getattr(base_model, "hub_content_name", None) or ""

    return "nova" in recipe_name.lower() or "nova" in hub_content_name.lower()


_BEDROCK_API_LOG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "bedrock_api_logs"
)


def _log_bedrock_api_call(api_name: str, params: Dict[str, Any], response: Dict[str, Any]):
    """Log a Bedrock API call to a JSON file in bedrock_api_logs/."""
    log_dir = os.path.normpath(_BEDROCK_API_LOG_DIR)
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{api_name}_{timestamp}.json"
    filepath = os.path.join(log_dir, filename)
    log_entry = {
        "timestamp": timestamp,
        "api": api_name,
        "request": params,
        "response": {k: v for k, v in response.items() if k != "ResponseMetadata"},
    }
    with open(filepath, "w") as f:
        json.dump(log_entry, f, indent=2, default=str)
    logger.info("Bedrock API call logged to %s", filepath)
    print(f"[BedrockModelBuilder] API call logged to: {filepath}")


def _tar_member_relative_key(name: str) -> Optional[str]:
    """Normalize a tar member name into a key relative to the extraction prefix.

    Leading ``./`` segments and empty segments are removed so that archives
    created with ``tar -C <dir> .`` map to the same keys as archives created
    from the directory contents. Names that normalize to the same key (for
    example ``./a`` and ``a``) map to one key, and the later member wins, as
    it would when extracting the archive to a directory.

    Only ``/`` is treated as a separator when building the key, so a backslash
    in a name is kept as a literal character. Names that are rooted or contain
    a ``..`` segment under either separator are not supported, so that keys
    stay relative under both POSIX and Windows path conventions.

    Args:
        name: The tar member name.

    Returns:
        The normalized relative key, or None if the name is absolute, contains
        a ``..`` segment, or is empty after normalization.
    """
    if not name or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        return None
    if ".." in re.split(r"[\\/]", name):
        return None
    relative = "/".join(part for part in name.split("/") if part not in ("", "."))
    return relative or None


class BedrockModelBuilder:
    """Builder class for deploying models to Amazon Bedrock.

    This class provides functionality to deploy SageMaker models to Bedrock
    using either model import jobs or custom model creation, depending on
    the model type. Nova models use the ``create_custom_model`` +
    ``create_custom_model_deployment`` path; other (OSS) models use the
    ``create_model_import_job`` path.

    Resource reuse:
        ``deploy()`` accepts ``reuse_resources`` (default False). When True, it
        tags each custom model it creates with the model source and, on a
        subsequent deploy of the same source, reuses the existing custom model
        (and its active deployment if present) instead of creating duplicates,
        logging a warning rather than raising. To avoid redeploying the same
        model artifacts, opt into resource reuse with ``reuse_resources=True``.

    Deployment handle:
        Every successful ``deploy()`` sets ``deployment`` to a
        :class:`~sagemaker.serve.bedrock_deployment.BedrockDeployment` that holds the
        model ARN, plus the custom model deployment ARN on the Nova path.
        ``latest_deployment()`` returns that handle and raises ``ValueError`` before the
        first successful ``deploy()``. Call ``deployment.wait_until_ready()``, then
        ``deployment.invoke(body)`` or ``deployment.converse(messages)``.

    Args:
        model: The model to deploy. Can be a ModelTrainer, BaseTrainer
            (SFTTrainer, DPOTrainer, RLVRTrainer, RLAIFTrainer, etc.),
            MultiTurnRLTrainer, TrainingJob, ModelPackage instance, or an
            S3 URI string pointing to model artifacts
            (e.g., ``"s3://bucket/checkpoint/step_4/"``).
    """

    def __init__(
        self,
        model: Optional[
            Union[
                str,
                ModelTrainer,
                BaseTrainer,
                MultiTurnRLTrainer,
                AgentRFTJob,
                TrainingJob,
                ModelPackage,
            ]
        ] = None,
    ):
        """Initialize BedrockModelBuilder.

        Args:
            model: Model to deploy. Accepts a ModelTrainer, BaseTrainer (SFTTrainer,
                DPOTrainer, RLVRTrainer, etc.), MultiTurnRLTrainer, AgentRFTJob,
                TrainingJob, ModelPackage, or S3 URI string.
        """
        self._bedrock_client = None
        self._sagemaker_client = None
        self._imported_model_id = None
        self.deployment: Optional[BedrockDeployment] = None
        self.sagemaker_session = Session()
        self.boto_session = self.sagemaker_session.boto_session

        if isinstance(model, str):
            if not model.startswith("s3://"):
                raise ValueError(
                    f"When 'model' is a string, it must be an S3 URI starting with 's3://'. "
                    f"Got: '{model}'"
                )
            self.model = None
            self.model_package = None
            self._is_rmp = False
            self.s3_model_artifacts = model.rstrip("/") + "/"
        else:
            self.model = model
            self.model_package = self._fetch_model_package() if model else None
            self._is_rmp = is_restricted_model_package(self.model_package)
            self.s3_model_artifacts = self._get_s3_artifacts() if model else None

    def _get_bedrock_client(self):
        """Get or create Bedrock client singleton.

        Returns:
            boto3.client: Bedrock client instance.
        """
        if self._bedrock_client is None:
            self._bedrock_client = self.boto_session.client("bedrock")
        return self._bedrock_client

    def _get_sagemaker_client(self):
        """Get or create SageMaker client singleton.

        Returns:
            boto3.client: SageMaker client instance.
        """
        if self._sagemaker_client is None:
            self._sagemaker_client = register_created_by_user_agent(
                self.boto_session.client("sagemaker")
            )
        return self._sagemaker_client

    def _resolve_nova_model_source_id(self) -> Optional[str]:
        """Determine the model source identifier for reuse lookups.

        Resolution order:
        1. Checkpoint URI from training job manifest (Nova models)
        2. Model package ARN (RMP models)
        3. Training job / trainer S3 model artifacts
        4. Direct S3 artifact path

        Returns:
            Source identifier string, or None if cannot be determined.
        """
        try:
            # Nova models resolve to the checkpoint URI read from the manifest.
            if isinstance(self.model, TrainingJob) and self.model_package:
                spec = getattr(self.model_package, "inference_specification", None)
                containers = getattr(spec, "containers", None) if spec else None
                container = containers[0] if containers else None
                if container and _is_nova_model(container):
                    return self._get_checkpoint_uri_from_manifest_safe()

            # Restricted model packages resolve to their ARN.
            if self._is_rmp and self.model_package:
                return self.model_package.model_package_arn

            # TrainingJob and ModelTrainer/BaseTrainer both expose a training job
            # (directly or via _latest_training_job) carrying the artifacts.
            training_job = self._resolve_training_job()
            if training_job is not None:
                mp_arn = getattr(training_job, "output_model_package_arn", None)
                if isinstance(mp_arn, str) and mp_arn:
                    return mp_arn
                s3_path = self._s3_artifacts_from_training_job(training_job)
                if s3_path:
                    return s3_path

            if self.s3_model_artifacts:
                return self.s3_model_artifacts

        except Exception as e:
            logger.warning("Could not resolve model source identifier: %s", e)

        return None

    @staticmethod
    def _s3_artifacts_from_training_job(training_job) -> Optional[str]:
        """Return s3_model_artifacts from a training job's model_artifacts, if set."""
        artifacts = getattr(training_job, "model_artifacts", None)
        if artifacts and not isinstance(artifacts, Unassigned):
            s3_path = getattr(artifacts, "s3_model_artifacts", None)
            if isinstance(s3_path, str) and s3_path:
                return s3_path
        return None

    def _get_checkpoint_uri_from_manifest_safe(self) -> Optional[str]:
        """Attempt to read checkpoint URI from manifest, returning None on failure."""
        if not isinstance(self.model, TrainingJob):
            return None

        output_data_config = getattr(self.model, "output_data_config", None)
        s3_output_path = getattr(output_data_config, "s3_output_path", None)
        if not s3_output_path:
            return None

        try:
            return resolve_nova_checkpoint_uri(
                self.boto_session.client("s3"),
                s3_output_path,
                self.model.training_job_name,
            )
        except Exception as e:
            logger.warning("Could not read checkpoint URI from manifest: %s", e)
            return None

    def _is_nova_model_for_telemetry(self) -> bool:
        """Check if the model is a Nova model for telemetry tracking."""
        try:
            if not self.model_package:
                return False
            container = self.model_package.inference_specification.containers[0]
            return _is_nova_model(container)
        except Exception:
            return False

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="BedrockModelBuilder.deploy",
        telemetry_params=[
            ("model_package", TelemetryParamType.ATTR_EXISTS),
            ("_is_nova_model_for_telemetry", TelemetryParamType.ATTR_CALL),
            ("imported_model_kms_key_id", TelemetryParamType.KWARG_EXISTS),
            ("reuse_resources", TelemetryParamType.KWARG_EXISTS),
        ],
    )
    def deploy(
        self,
        job_name: Optional[str] = None,
        imported_model_name: Optional[str] = None,
        custom_model_name: Optional[str] = None,
        role_arn: Optional[str] = None,
        job_tags: Optional[list] = None,
        imported_model_tags: Optional[list] = None,
        model_tags: Optional[list] = None,
        client_request_token: Optional[str] = None,
        imported_model_kms_key_id: Optional[str] = None,
        deployment_name: Optional[str] = None,
        reuse_resources: bool = False,
    ) -> Dict[str, Any]:
        """Deploy the model to Bedrock.

        Automatically detects if the model is a Nova model and uses the appropriate
        Bedrock API (create_custom_model for Nova, create_model_import_job for OSS).
        For Nova models, creates a custom model deployment and polls until active.
        For OSS models, creates a model import job and polls until complete. Once
        deploy() returns, the model is ready for on-demand inference. For provisioned
        throughput, use the separate create_provisioned_throughput() method.

        When initialized with a direct S3 URI (no model package), the behavior
        depends on the parameters:
        - If ``custom_model_name`` is provided, uses the Nova create_custom_model
          + create_custom_model_deployment path.
        - Otherwise, uses the OSS create_model_import_job path.

        Args:
            job_name: Name for the model import job (OSS models only).
            imported_model_name: Name for the imported model (OSS models only).
            custom_model_name: Name for the custom model (Nova models, or direct
                S3 URI deployments that should use the custom model path).
            role_arn: IAM role ARN with permissions for Bedrock operations.
            job_tags: Tags for the import job (OSS models only).
            imported_model_tags: Tags for the imported model (OSS models only).
            model_tags: Tags for the custom model (Nova models only).
            client_request_token: Unique token for idempotency (OSS models only).
            imported_model_kms_key_id: KMS key ID for encryption (OSS models only).
            deployment_name: Name for the deployment (Nova models only). If not provided,
                defaults to custom_model_name suffixed with '-deployment'.
            reuse_resources: If False (default), always creates new resources. If
                True, checks for an existing custom model (and active deployment)
                with the same source tag and reuses them instead of creating
                duplicates. Newly created models are always tagged for future
                discovery regardless of this flag.

        Returns:
            For Nova models: the create_custom_model_deployment response. The
            response always includes a ``modelArn`` key identifying the custom
            model that was created or reused. When ``reuse_resources=True`` and a
            match is found, returns ``{"modelArn": ..., "customModelDeploymentArn":
            ...}`` for the reused model and its existing active deployment (or a
            newly created deployment on the reused model if none exists).
            For OSS models: the completed get_model_import_job response.

        Raises:
            ValueError: If no model source is available or required parameters are missing.
            RuntimeError: If the import job or deployment fails or times out.
        """
        if not self.model_package and not self.s3_model_artifacts:
            raise ValueError(
                "No model source available. Provide a valid model object, an S3 URI string, "
                "or set 's3_model_artifacts' during initialization."
            )

        spec = (
            getattr(self.model_package, "inference_specification", None)
            if self.model_package
            else None
        )
        containers = getattr(spec, "containers", None) if spec else None
        container = containers[0] if containers else None
        is_nova = _is_nova_model(container) if container else False

        # Direct S3 URI without model package: use Nova path if custom_model_name
        # is provided, otherwise fall through to OSS import path.
        if not self.model_package and self.s3_model_artifacts:
            if custom_model_name:
                is_nova = True

        if self._is_rmp or is_nova:
            if not custom_model_name:
                raise ValueError("custom_model_name is required for Nova model deployment.")
            # Resolve and validate the Bedrock role: the provided role_arn if given,
            # otherwise the caller's own identity role. A RoleValidationError
            # explains remediation if the resolved role is insufficient.
            role_arn = resolve_and_validate_role(
                provided_role=role_arn,
                role_type="bedrock",
                sagemaker_session=self.sagemaker_session,
            )

            source_id = self._resolve_nova_model_source_id()

            if source_id and reuse_resources:
                existing_arn = find_existing_bedrock_model(
                    self._get_bedrock_client(),
                    source_id,
                )
                if existing_arn:
                    model_arn = existing_arn
                    # Reuse an existing active deployment on the model if present;
                    # otherwise create a new deployment on the reused model.
                    existing_deployment = find_active_bedrock_deployment_for_model(
                        self._get_bedrock_client(), model_arn
                    )
                    if existing_deployment:
                        logger.info(
                            "Reusing existing custom model %s and deployment %s "
                            "(matched model-source tag). No new resources were created. "
                            "Pass reuse_resources=False to force new resources.",
                            model_arn,
                            existing_deployment,
                        )
                        response = {
                            "modelArn": model_arn,
                            "customModelDeploymentArn": existing_deployment,
                        }
                        self._record_deployment(response)
                        return response
                    logger.info(
                        "Reusing existing custom model %s (matched model-source tag); "
                        "creating a new deployment on it. Pass reuse_resources=False to "
                        "force a new model.",
                        model_arn,
                    )
                    deploy_name = deployment_name or f"{custom_model_name}-deployment"
                    response = self.create_deployment(
                        model_arn=model_arn, deployment_name=deploy_name
                    )
                    response.setdefault("modelArn", model_arn)
                    self._record_deployment(response)
                    return response

            if self._is_rmp:
                params = {
                    "modelName": custom_model_name,
                    "customModelDataSource": {
                        "modelPackageArnDataSource": {
                            "modelPackageArn": self.model_package.model_package_arn
                        }
                    },
                    "roleArn": role_arn,
                }
            else:
                params = {
                    "modelName": custom_model_name,
                    "modelSourceConfig": {"s3DataSource": {"s3Uri": self.s3_model_artifacts}},
                    "roleArn": role_arn,
                }

            merged_tags = list(model_tags) if model_tags else []
            if source_id:
                source_tag = build_source_tag(source_id)
                merged_tags = [t for t in merged_tags if t.get("key") != source_tag["key"]]
                merged_tags.append(source_tag)
            if merged_tags:
                params["modelTags"] = merged_tags

            params = {k: v for k, v in params.items() if v is not None}

            logger.info("Creating custom model %s for Nova deployment", custom_model_name)
            create_response = self._get_bedrock_client().create_custom_model(**params)
            _log_bedrock_api_call("create_custom_model", params, create_response)

            model_arn = create_response.get("modelArn")
            deploy_name = deployment_name or f"{custom_model_name}-deployment"
            response = self.create_deployment(model_arn=model_arn, deployment_name=deploy_name)
            response.setdefault("modelArn", model_arn)
            self._record_deployment(response)
            return response
        else:
            # Resolve and validate the Bedrock role: the provided role_arn if given,
            # otherwise the caller's own identity role. A RoleValidationError
            # explains remediation if the resolved role is insufficient.
            role_arn = resolve_and_validate_role(
                provided_role=role_arn,
                role_type="bedrock",
                sagemaker_session=self.sagemaker_session,
            )

            # Resolve model source identifier for reuse tagging.
            # Priority: model package ARN > S3 artifact URI > None (with warning).
            oss_source_id = None
            if self.model_package:
                mp_arn = getattr(self.model_package, "model_package_arn", None)
                if mp_arn and isinstance(mp_arn, str):
                    oss_source_id = mp_arn
            if (
                not oss_source_id
                and self.s3_model_artifacts
                and isinstance(self.s3_model_artifacts, str)
            ):
                oss_source_id = self.s3_model_artifacts
            if not oss_source_id:
                logger.warning(
                    "Cannot determine model source identifier for OSS model resource reuse. "
                    "Neither Model package ARN nor model artifacts S3 URI is available. "
                )

            # Reuse: first look for an already-completed imported model, then
            # fall back to an in-progress import job for the same source.
            if oss_source_id and reuse_resources:
                # 1. A completed imported model can be reused directly; there is
                #    no import job to wait on.
                model_arn = find_existing_imported_model(
                    self._get_bedrock_client(),
                    oss_source_id,
                )
                if model_arn:
                    logger.info(
                        "Reusing existing imported model %s (matched model-source tag). "
                        "No new import job was created. Pass reuse_resources=False to "
                        "force a new import.",
                        model_arn,
                    )
                    model_details = self._get_bedrock_client().get_imported_model(
                        modelIdentifier=model_arn
                    )
                    self._imported_model_id = model_details.get("modelName")
                    self._record_deployment(model_details)
                    return model_details

                # 2. Otherwise, an import job may already be running for this
                #    source; wait for it to complete instead of starting a new one.
                job_arn = find_existing_model_import_job(
                    self._get_bedrock_client(),
                    oss_source_id,
                )
                if job_arn:
                    logger.info(
                        "Reusing in-progress import job %s (matched model-source tag). "
                        "No new import job was created. Pass reuse_resources=False to "
                        "force a new import.",
                        job_arn,
                    )
                    self._wait_for_import_job_complete(job_arn)
                    job_details = self._get_bedrock_client().get_model_import_job(
                        jobIdentifier=job_arn
                    )
                    self._imported_model_id = job_details.get("importedModelName")
                    self._record_deployment(job_details)
                    return job_details

            # If artifacts are a tar.gz, extract to S3 first (Bedrock requires uncompressed format)
            if self.s3_model_artifacts.endswith(".tar.gz") or self.s3_model_artifacts.endswith(
                ".tar.gz/"
            ):
                extracted_uri = self._extract_tar_gz_to_s3(self.s3_model_artifacts.rstrip("/"))
                resolved_uri = self._resolve_hf_model_path(extracted_uri)
                model_data_source = {"s3DataSource": {"s3Uri": resolved_uri}}
            else:
                resolved_uri = self._resolve_hf_model_path(self.s3_model_artifacts)
                model_data_source = {"s3DataSource": {"s3Uri": resolved_uri}}

            # Auto-generate job_name if not provided
            if not job_name:
                job_name = f"{imported_model_name or 'import'}-{int(time.time())}"

            # Inject the source tag into both the imported model tags and the
            # import job tags. The model tags let a completed model be reused;
            # the job tags let an in-progress import job be discovered and reused
            # (reuse discovery matches the tag on the job ARN while the model
            # does not yet exist).
            merged_imported_tags = list(imported_model_tags) if imported_model_tags else []
            merged_job_tags = list(job_tags) if job_tags else []
            if oss_source_id:
                source_tag = build_source_tag(oss_source_id)
                merged_imported_tags = [
                    t for t in merged_imported_tags if t.get("key") != source_tag["key"]
                ]
                merged_imported_tags.append(source_tag)
                merged_job_tags = [t for t in merged_job_tags if t.get("key") != source_tag["key"]]
                merged_job_tags.append(source_tag)

            params = {
                "jobName": job_name,
                "importedModelName": imported_model_name,
                "roleArn": role_arn,
                "modelDataSource": model_data_source,
                "jobTags": merged_job_tags if merged_job_tags else None,
                "importedModelTags": merged_imported_tags if merged_imported_tags else None,
                "clientRequestToken": client_request_token,
                "importedModelKmsKeyId": imported_model_kms_key_id,
            }
            params = {k: v for k, v in params.items() if v is not None}

            logger.info("Creating model import job for OSS model deployment")
            print(f"[BedrockModelBuilder] Resolved S3 artifacts path: {self.s3_model_artifacts}")
            print(f"[BedrockModelBuilder] create_model_import_job params: {params}")
            import_response = self._get_bedrock_client().create_model_import_job(**params)
            logger.warning(
                "Bedrock create_model_import_job request: %s, response: %s", params, import_response
            )
            _log_bedrock_api_call("create_model_import_job", params, import_response)

            job_arn = import_response.get("jobArn")
            self._wait_for_import_job_complete(job_arn)

            # Return the completed job details and store imported model ID
            job_details = self._get_bedrock_client().get_model_import_job(jobIdentifier=job_arn)
            self._imported_model_id = job_details.get("importedModelName")
            self._record_deployment(job_details)
            return job_details

    def latest_deployment(self) -> BedrockDeployment:
        """Return the handle that the most recent successful ``deploy()`` set.

        Returns:
            The :class:`~sagemaker.serve.bedrock_deployment.BedrockDeployment` for the
            imported model or the Nova custom model deployment.

        Raises:
            ValueError: When ``deploy()`` has not run, or its response had no model ARN.
        """
        if self.deployment is None:
            raise ValueError(
                "No Bedrock deployment is available. Call deploy() first, then "
                "latest_deployment()."
            )
        return self.deployment

    def _record_deployment(self, response: Dict[str, Any]) -> None:
        """Set ``self.deployment`` from the response that ``deploy()`` returns.

        Args:
            response: The ``get_model_import_job`` response (``importedModelArn``), the
                ``get_imported_model`` response (``modelArn``), or the Nova response
                (``modelArn`` and ``customModelDeploymentArn``). A response with no model
                ARN resets ``self.deployment`` to None and logs a warning.
        """
        model_arn = response.get("importedModelArn") or response.get("modelArn")
        if not model_arn:
            logger.warning(
                "The Bedrock response carries no model ARN, so latest_deployment() is "
                "unavailable until the next deploy() call."
            )
            self.deployment = None
            return
        self.deployment = BedrockDeployment(
            model_arn=model_arn,
            boto_session=self.boto_session,
            deployment_arn=response.get("customModelDeploymentArn"),
        )

    def create_deployment(
        self,
        model_arn: str,
        deployment_name: Optional[str] = None,
        poll_interval: int = 60,
        max_wait: int = 3600,
        **kwargs,
    ) -> Dict[str, Any]:
        """Create a deployment for a Nova custom model.

        Polls the model status until it becomes Active before creating the deployment,
        then polls the deployment status until it becomes Active.

        Args:
            model_arn: ARN of the custom model to deploy.
            deployment_name: Name for the deployment.
            poll_interval: Seconds between status checks. Defaults to 60 for model,
                30 for deployment.
            max_wait: Maximum seconds to wait per polling phase. Defaults to 3600.
            **kwargs: Additional parameters for create_custom_model_deployment.

        Returns:
            Response from Bedrock create_custom_model_deployment API.

        Raises:
            RuntimeError: If the model or deployment fails or times out.
            ValueError: If model_arn is not provided.
        """
        if not model_arn:
            raise ValueError("model_arn is required for create_deployment.")

        self._wait_for_model_active(model_arn, poll_interval=poll_interval, max_wait=max_wait)

        params = {
            "modelDeploymentName": deployment_name,
            "modelArn": model_arn,
            **{k: v for k, v in kwargs.items() if v is not None},
        }
        params = {k: v for k, v in params.items() if v is not None}

        logger.info("Creating deployment %s for model %s", deployment_name, model_arn)
        response = self._get_bedrock_client().create_custom_model_deployment(**params)
        logger.warning(
            "Bedrock create_custom_model_deployment request: %s, response: %s", params, response
        )
        _log_bedrock_api_call("create_custom_model_deployment", params, response)

        deployment_arn = response.get("customModelDeploymentArn")
        if deployment_arn:
            self._wait_for_deployment_active(
                deployment_arn, poll_interval=poll_interval, max_wait=max_wait
            )

        return response

    def create_provisioned_throughput(
        self,
        model_id: Optional[str] = None,
        provisioned_model_name: str = None,
        model_units: int = 1,
        commitment_duration: Optional[str] = None,
        tags: Optional[list] = None,
        poll_interval: int = 60,
        max_wait: int = 3600,
    ) -> Dict[str, Any]:
        """Create provisioned throughput for an imported model on Bedrock.

        Calls CreateProvisionedModelThroughput and polls until the provisioned
        throughput reaches InService status.

        Args:
            model_id: ARN or name of the model. If not provided, uses the model
                ID from the most recent deploy() call.
            provisioned_model_name: Name for the provisioned throughput resource.
            model_units: Number of model units to provision. Defaults to 1.
            commitment_duration: Commitment duration. Valid values: 'OneMonth',
                'SixMonths'. If not provided, no commitment is set (on-demand).
            tags: Tags for the provisioned throughput resource.
            poll_interval: Seconds between status checks. Defaults to 60.
            max_wait: Maximum seconds to wait. Defaults to 3600.

        Returns:
            Response from Bedrock create_provisioned_model_throughput API.

        Raises:
            RuntimeError: If the provisioned throughput fails or times out.
            ValueError: If model_id cannot be determined or provisioned_model_name
                is not provided.
        """
        resolved_model_id = model_id or self._imported_model_id
        if not resolved_model_id:
            raise ValueError(
                "model_id is required for create_provisioned_throughput. "
                "Either pass it explicitly or call deploy() first."
            )
        if not provisioned_model_name:
            raise ValueError(
                "provisioned_model_name is required for create_provisioned_throughput."
            )

        params = {
            "modelId": resolved_model_id,
            "provisionedModelName": provisioned_model_name,
            "modelUnits": model_units,
        }
        if commitment_duration:
            params["commitmentDuration"] = commitment_duration
        if tags:
            params["tags"] = tags

        logger.info(
            "Creating provisioned throughput '%s' for model %s with %d model units",
            provisioned_model_name,
            resolved_model_id,
            model_units,
        )
        response = self._get_bedrock_client().create_provisioned_model_throughput(**params)

        provisioned_model_arn = response.get("provisionedModelArn")
        if provisioned_model_arn:
            self._wait_for_provisioned_throughput_in_service(
                provisioned_model_arn, poll_interval=poll_interval, max_wait=max_wait
            )

        return response

    def _wait_for_import_job_complete(
        self, job_arn: str, poll_interval: int = 60, max_wait: int = 3600
    ):
        """Poll Bedrock until the model import job reaches Completed status.

        Args:
            job_arn: ARN of the model import job.
            poll_interval: Seconds between status checks. Defaults to 60.
            max_wait: Maximum seconds to wait. Defaults to 3600.

        Raises:
            RuntimeError: If the import job fails or times out.
        """
        elapsed = 0
        status = None
        while elapsed < max_wait:
            resp = self._get_bedrock_client().get_model_import_job(jobIdentifier=job_arn)
            status = resp.get("status")
            logger.info("Import job status: %s (elapsed %ds)", status, elapsed)
            if status == "Completed":
                return
            if status == "Failed":
                failure_reason = resp.get("failureMessage", "Unknown")
                raise RuntimeError(f"Model import job {job_arn} failed. Reason: {failure_reason}")
            time.sleep(poll_interval)
            elapsed += poll_interval
        raise RuntimeError(
            f"Timed out after {max_wait}s waiting for import job {job_arn} to complete. "
            f"Last status: {status}"
        )

    def _wait_for_provisioned_throughput_in_service(
        self, provisioned_model_arn: str, poll_interval: int = 60, max_wait: int = 3600
    ):
        """Poll Bedrock until provisioned throughput reaches InService status.

        Args:
            provisioned_model_arn: ARN of the provisioned model throughput.
            poll_interval: Seconds between status checks. Defaults to 60.
            max_wait: Maximum seconds to wait. Defaults to 3600.

        Raises:
            RuntimeError: If the provisioned throughput fails or times out.
        """
        elapsed = 0
        status = None
        while elapsed < max_wait:
            resp = self._get_bedrock_client().get_provisioned_model_throughput(
                provisionedModelId=provisioned_model_arn
            )
            status = resp.get("status")
            logger.info("Provisioned throughput status: %s (elapsed %ds)", status, elapsed)
            if status == "InService":
                return
            if status == "Failed":
                failure_reason = resp.get("failureMessage", "Unknown")
                raise RuntimeError(
                    f"Provisioned throughput {provisioned_model_arn} failed. "
                    f"Reason: {failure_reason}"
                )
            time.sleep(poll_interval)
            elapsed += poll_interval
        raise RuntimeError(
            f"Timed out after {max_wait}s waiting for provisioned throughput "
            f"{provisioned_model_arn} to become InService. Last status: {status}"
        )

    def _wait_for_model_active(self, model_arn: str, poll_interval: int = 60, max_wait: int = 3600):
        """Poll Bedrock until the custom model reaches Active status.

        Args:
            model_arn: ARN of the custom model.
            poll_interval: Seconds between status checks.
            max_wait: Maximum seconds to wait.

        Raises:
            RuntimeError: If the model status is Failed or the wait times out.
        """
        elapsed = 0
        status = None
        while elapsed < max_wait:
            resp = self._get_bedrock_client().get_custom_model(modelIdentifier=model_arn)
            status = resp.get("modelStatus")
            logger.info("Custom model status: %s (elapsed %ds)", status, elapsed)
            if status == "Active":
                return
            if status == "Failed":
                raise RuntimeError(
                    f"Custom model {model_arn} failed. Cannot proceed with deployment."
                )
            time.sleep(poll_interval)
            elapsed += poll_interval
        raise RuntimeError(
            f"Timed out after {max_wait}s waiting for custom model {model_arn} to become Active. "
            f"Last status: {status}"
        )

    def _wait_for_deployment_active(
        self, deployment_arn: str, poll_interval: int = 30, max_wait: int = 3600
    ):
        """Poll Bedrock until the custom model deployment reaches Active status.

        Args:
            deployment_arn: ARN of the custom model deployment.
            poll_interval: Seconds between status checks. Defaults to 30.
            max_wait: Maximum seconds to wait. Defaults to 3600.

        Raises:
            RuntimeError: If the deployment status is Failed or the wait times out.
        """
        elapsed = 0
        status = None
        while elapsed < max_wait:
            resp = self._get_bedrock_client().get_custom_model_deployment(
                customModelDeploymentIdentifier=deployment_arn
            )
            status = resp.get("status")
            logger.info("Deployment status: %s (elapsed %ds)", status, elapsed)
            if status == "Active":
                return
            if status == "Failed":
                raise RuntimeError(f"Deployment {deployment_arn} failed.")
            time.sleep(poll_interval)
            elapsed += poll_interval
        raise RuntimeError(
            f"Timed out after {max_wait}s waiting for deployment {deployment_arn} to become Active. "
            f"Last status: {status}"
        )

    def _fetch_model_package(self) -> Optional[ModelPackage]:
        """Fetch the ModelPackage from the provided model.

        Extracts ModelPackage from ModelTrainer, MultiTurnRLTrainer, TrainingJob,
        or returns the ModelPackage directly if that's what was provided.

        Returns:
            ModelPackage instance or None if no model was provided.
        """
        if isinstance(self.model, ModelPackage):
            return self.model
        if isinstance(self.model, TrainingJob):
            arn = getattr(self.model, "output_model_package_arn", None)
            if arn and isinstance(arn, str):
                try:
                    return ModelPackage.get(arn)
                except Exception:
                    pass
            # No valid model package ARN — _get_s3_artifacts will resolve.
            return None
        if isinstance(self.model, (MultiTurnRLTrainer, AgentRFTJob)):
            # NOTE: Must check MultiTurnRLTrainer before BaseTrainer since it
            # extends BaseTrainer but requires output_model_package_arn (raises ValueError).
            arn = self.model.output_model_package_arn
            if not arn:
                job_name = None
                if isinstance(self.model, AgentRFTJob):
                    job_name = self.model.job_name
                elif hasattr(self.model, "_latest_job") and self.model._latest_job:
                    job_name = self.model._latest_job.job_name
                if job_name:
                    from sagemaker.core.resources import Job

                    job = Job.get(job_name=job_name, job_category="AgentRFT")
                    config = json.loads(job.job_config_document) if job.job_config_document else {}
                    arn = config.get("ServiceOutput", {}).get("OutputModelPackageArn")
            if not arn:
                raise ValueError(
                    "Model has no output_model_package_arn. "
                    "Ensure training has completed successfully."
                )
            return ModelPackage.get(arn)
        if isinstance(self.model, ModelTrainer):
            mp_arn = getattr(self.model, "_latest_training_job", None)
            if mp_arn:
                mp_arn = getattr(mp_arn, "output_model_package_arn", None)
            if mp_arn:
                return ModelPackage.get(mp_arn)
            # No model package (e.g., HyperPod) — _get_s3_artifacts will resolve.
            return None
        if isinstance(self.model, BaseTrainer):
            training_job = getattr(self.model, "_latest_training_job", None)
            if training_job:
                mp_arn = getattr(training_job, "output_model_package_arn", None)
                if mp_arn and isinstance(mp_arn, str):
                    try:
                        return ModelPackage.get(mp_arn)
                    except Exception:
                        pass
            # No model package — _get_s3_artifacts will resolve from training job.
            return None
        return None

    def _get_s3_artifacts(self) -> Optional[str]:
        """Extract S3 URI of model artifacts from the model package or training job.

        Resolution priority:
        1. If model_package exists and is a Nova model from a TrainingJob, fetches
           checkpoint URI from manifest.json in training job output.
        2. If model_package exists, returns the model data source S3 URI, resolving
           to the hf_merged checkpoint directory if it exists (required for Bedrock import).
        3. If no model_package and model is a TrainingJob/ModelTrainer/BaseTrainer,
           reads model_artifacts.s3_model_artifacts from the training job.
        4. If model_artifacts is empty (e.g., HyperPod jobs), falls back to resolving
           checkpoint from the Nova manifest in the training job's s3_output_path.

        Returns:
            S3 URI string of the model artifacts, or None if not available.
        """
        if self.model_package:
            if self._is_rmp:
                return None

            container = self.model_package.inference_specification.containers[0]
            is_nova = _is_nova_model(container)

            if is_nova and isinstance(self.model, TrainingJob):
                return self._get_checkpoint_uri_from_manifest()

            if hasattr(container, "model_data_source") and container.model_data_source:
                data_source = container.model_data_source
                if hasattr(data_source, "s3_data_source") and data_source.s3_data_source:
                    s3_uri = data_source.s3_data_source.s3_uri
                    if s3_uri:
                        return self._resolve_hf_model_path(s3_uri)
            return None

        # No model_package — resolve from the training job's model_artifacts,
        # whether the model is a TrainingJob or a trainer wrapping one.
        training_job = self._resolve_training_job()
        if training_job is not None:
            s3_path = self._s3_artifacts_from_training_job(training_job)
            if s3_path:
                logger.info("Resolved S3 artifacts from training job: %s", s3_path)
                return s3_path

            # For HyperPod jobs, model_artifacts may not be set. Try resolving
            # the checkpoint from the Nova manifest in s3_output_path.
            output_data_config = getattr(training_job, "output_data_config", None)
            s3_output_path = getattr(output_data_config, "s3_output_path", None)
            job_name = getattr(training_job, "training_job_name", None)
            if s3_output_path and job_name:
                try:
                    checkpoint_uri = resolve_nova_checkpoint_uri(
                        self.boto_session.client("s3"),
                        s3_output_path,
                        job_name,
                    )
                    if checkpoint_uri:
                        logger.info("Resolved checkpoint from manifest: %s", checkpoint_uri)
                        return checkpoint_uri
                except Exception as e:
                    logger.debug("Could not resolve checkpoint from manifest: %s", e)

        return None

    def _resolve_training_job(self):
        """Return the underlying TrainingJob for the model, if any.

        Handles a direct ``TrainingJob`` as well as ``ModelTrainer``/``BaseTrainer``
        instances that expose one via ``_latest_training_job``.
        """
        if isinstance(self.model, TrainingJob):
            return self.model
        if isinstance(self.model, (ModelTrainer, BaseTrainer)):
            return getattr(self.model, "_latest_training_job", None)
        return None

    def _resolve_hf_model_path(self, s3_uri: str) -> str:
        """Resolve the HuggingFace model directory within model artifacts.

        MTRL training jobs produce checkpoints under checkpoints/:
        - hf_merged/ contains full merged weights (config.json + model shards)
        - hf/ contains LoRA adapter only (adapter_config.json + adapter_model.safetensors)

        The s3_uri from the model package already includes the trailing model/ prefix,
        so this method appends checkpoints/hf_merged/ or checkpoints/hf/ directly.

        This method checks for hf_merged first (preferred for Bedrock import),
        then falls back to hf (LoRA adapter), then the original URI.

        Args:
            s3_uri: Base S3 URI from the model package container (typically ends with model/).

        Returns:
            S3 URI pointing to the resolved model directory.
        """
        s3_uri = s3_uri.rstrip("/") + "/"
        parsed_base = urlparse(s3_uri)
        bucket = parsed_base.netloc
        s3_client = self.boto_session.client("s3")

        print(f"[BedrockModelBuilder] Base s3_uri from model package: {s3_uri}")

        # Idempotency guard: if the given URI already points directly at a
        # resolved model directory (contains config.json), it is already
        # correct. Return it as-is instead of appending another checkpoints/
        # prefix, so repeated calls are a no-op.
        base_config_key = parsed_base.path.lstrip("/") + "config.json"
        try:
            s3_client.head_object(Bucket=bucket, Key=base_config_key)
            logger.info("s3_uri already resolved (config.json present) at %s", s3_uri)
            return s3_uri.rstrip("/")
        except Exception as e:
            logger.debug(f"[BedrockModelBuilder]{s3_uri} Not a resolved dir, continuing: {e}")

        hf_merged_uri = s3_uri + "checkpoints/hf_merged/"
        merged_config_key = urlparse(hf_merged_uri).path.lstrip("/") + "config.json"
        print(f"[BedrockModelBuilder] Probing for hf_merged: s3://{bucket}/{merged_config_key}")
        try:
            s3_client.head_object(Bucket=bucket, Key=merged_config_key)
            logger.info("Found merged HF model at %s", hf_merged_uri)
            print(f"[BedrockModelBuilder] Found hf_merged checkpoint, using: {hf_merged_uri}")
            return hf_merged_uri
        except Exception as e:
            print(f"[BedrockModelBuilder] hf_merged not found: {e}")

        hf_lora_uri = s3_uri + "checkpoints/hf/"
        lora_config_key = urlparse(hf_lora_uri).path.lstrip("/") + "adapter_config.json"
        try:
            s3_client.head_object(Bucket=bucket, Key=lora_config_key)
            logger.info("Found LoRA adapter at %s", hf_lora_uri)
            return hf_lora_uri
        except Exception:
            pass

        logger.info("No hf_merged or hf checkpoint found, using base path: %s", s3_uri)
        return s3_uri.rstrip("/")

    def _extract_tar_gz_to_s3(self, tar_gz_uri: str) -> str:
        """Extract a model.tar.gz from S3 and upload contents to a sibling S3 prefix.

        Streams the tar.gz, extracts all files, and uploads them to an
        ``extracted/`` directory alongside the original tar.gz. Skips
        extraction if the output directory already has content (idempotent).

        Args:
            tar_gz_uri: S3 URI to a .tar.gz file.

        Returns:
            S3 URI prefix where files were extracted.
        """
        import tarfile

        parsed = urlparse(tar_gz_uri)
        bucket = parsed.netloc
        tar_key = parsed.path.lstrip("/")

        parent_prefix = tar_key.rsplit("/", 1)[0] + "/"
        extract_prefix = parent_prefix + "extracted/"
        extract_uri = f"s3://{bucket}/{extract_prefix}"

        s3_client = self.boto_session.client("s3")

        # Idempotent — skip if already extracted
        try:
            resp = s3_client.list_objects_v2(Bucket=bucket, Prefix=extract_prefix, MaxKeys=1)
            if resp.get("KeyCount", 0) > 0:
                logger.info("Extracted directory already exists at %s", extract_uri)
                return extract_uri
        except Exception:
            pass

        logger.warning(
            "Model artifacts are in tar.gz format. Extracting to %s. "
            "This may take several minutes for large archives.",
            extract_uri,
        )

        response = s3_client.get_object(Bucket=bucket, Key=tar_key)
        stream = response["Body"]
        stream.seekable = lambda: False

        extracted_count = 0
        skipped_count = 0
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                relative_key = _tar_member_relative_key(member.name)
                if relative_key is None:
                    skipped_count += 1
                    logger.warning("Skipping archive member with unsupported path: %s", member.name)
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                dest_key = extract_prefix + relative_key
                size_mb = member.size / (1024 * 1024)
                extracted_count += 1
                logger.info("Extracting [%d]: %s (%.1f MB)", extracted_count, member.name, size_mb)
                s3_client.put_object(Bucket=bucket, Key=dest_key, Body=f.read())

        if extracted_count == 0:
            if skipped_count:
                raise RuntimeError(
                    f"No files extracted from {tar_gz_uri}: {skipped_count} archive member(s) "
                    "were skipped because their paths are absolute or contain '..' segments."
                )
            raise RuntimeError(f"No files found in {tar_gz_uri}.")
        if skipped_count:
            logger.warning(
                "Skipped %d archive member(s) with unsupported paths in %s.",
                skipped_count,
                tar_gz_uri,
            )

        logger.info("Extracted %d files to %s", extracted_count, extract_uri)
        return extract_uri

    def _get_checkpoint_uri_from_manifest(self) -> Optional[str]:
        """Get checkpoint URI from manifest.json for Nova models.

        Steps:
        1. Build the manifest.json path from the training job output_data_config
        2. Read and parse manifest.json
        3. Return checkpoint_s3_bucket value

        Returns:
            Checkpoint URI from manifest.json.

        Raises:
            ValueError: If manifest.json cannot be found or parsed, or if the
                model is not a TrainingJob instance.
        """
        if not isinstance(self.model, TrainingJob):
            raise ValueError("Model must be a TrainingJob instance for Nova models")

        # Nova serverless training jobs have no model_artifacts; the manifest
        # lives under the job's output_data_config path.
        output_data_config = getattr(self.model, "output_data_config", None)
        s3_output_path = getattr(output_data_config, "s3_output_path", None)
        if not s3_output_path:
            raise ValueError("No S3 output path found in training job output_data_config")

        manifest_uri = build_nova_manifest_s3_uri(s3_output_path, self.model.training_job_name)
        logger.info("Looking for manifest at %s", manifest_uri)

        try:
            return read_nova_checkpoint_uri_from_manifest(
                self.boto_session.client("s3"), manifest_uri
            )
        except ValueError:
            raise
        except Exception as e:
            raise ValueError("Error reading manifest.json: %s" % e)
