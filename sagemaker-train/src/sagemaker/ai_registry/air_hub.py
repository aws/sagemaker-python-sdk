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
"""AI Registry Hub client for managing hub content operations."""

from __future__ import annotations

import hashlib
import logging
from typing import Optional
from urllib.parse import urlparse
from sagemaker.ai_registry.utils import base32_encode
import boto3
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.utils.utils import SageMakerClient

from sagemaker.ai_registry.air_constants import (
    AIR_DEFAULT_PAGE_SIZE,
    AIR_HUB_CONTENT_DEFAULT_VERSION,
)
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter
from sagemaker.core.telemetry.constants import Feature

logger = logging.getLogger(__name__)


class AIRHub:
    """AI Registry Hub class for managing hub content operations."""

    # Boto3 clients are created lazily on first use so that importing this module
    # (and, transitively, sagemaker.mlops / sagemaker.serve) has no AWS side effects
    # and does not require a configured region. See issue #6542.
    _sagemaker_client = None
    _s3_client = None
    _sagemaker_session: Optional[Session] = None

    @classmethod
    def _get_sagemaker_session(cls) -> Session:
        """Return the shared SageMaker ``Session``, creating it on first use.

        The AI Registry has no session parameter on its public API, so it runs on the
        ambient boto3 credentials and region. Everything that needs the SDK default bucket
        goes through this ``Session`` so that the bucket name is derived, ownership-checked
        and created in exactly one place (``Session.default_bucket``).
        """
        if cls._sagemaker_session is None:
            cls._sagemaker_session = Session()
        return cls._sagemaker_session

    @classmethod
    def default_bucket(cls) -> str:
        """Return the SDK default bucket for the ambient credentials and region.

        Delegates to :meth:`sagemaker.core.helper.session_helper.Session.default_bucket`,
        which refuses the predictable ``sagemaker-{region}-{account_id}`` name when another
        account owns it and creates the bucket in the caller's account when it is absent.
        """
        return cls._get_sagemaker_session().default_bucket()

    @classmethod
    def _get_sagemaker_client(cls):
        """Return the shared SageMaker client, creating it on first use."""
        if cls._sagemaker_client is None:
            # Use production SageMaker endpoint (default)
            cls._sagemaker_client = SageMakerClient().sagemaker_client
        return cls._sagemaker_client

    @classmethod
    def _get_s3_client(cls):
        """Return the shared S3 client, creating it on first use."""
        if cls._s3_client is None:
            cls._s3_client = boto3.client("s3")
        return cls._s3_client

    @staticmethod
    def hub_name_for(region: str, account_id: str) -> str:
        """The derived AI Registry hub name of an account in a region.

        base32hex of ``SHA-256("AiRegistry-<region>-<account>")``, unpadded. Pure: no
        session, no client, so a caller bound to another region can derive it too.

        Args:
            region: AWS region name
            account_id: AWS account ID
        """
        hash_bytes = hashlib.sha256(
            AIRHub.hub_display_name_for(region, account_id).encode()
        ).digest()
        return base32_encode(hash_bytes).strip("=")

    @staticmethod
    def hub_display_name_for(region: str, account_id: str) -> str:
        """The derived AI Registry hub's display name: ``AiRegistry-<region>-<account>``."""
        return f"AiRegistry-{region}-{account_id}"

    @classmethod
    def _generate_hub_names(cls, region: str, account_id: str) -> None:
        """Generate hub name and display name based on region and account ID.

        Args:
            region: AWS region name
            account_id: AWS account ID
        """
        cls.hubName = cls.hub_name_for(region, account_id)
        cls.hubDisplayName = cls.hub_display_name_for(region, account_id)

    @classmethod
    def _ensure_hub_name_initialized(cls) -> None:
        """Ensure hubName is initialized."""
        if not hasattr(cls, "hubName"):
            sts_client = boto3.client("sts")
            account_id = sts_client.get_caller_identity()["Account"]
            region = boto3.session.Session().region_name
            cls._generate_hub_names(region, account_id)

    @classmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.get_hub_name")
    def get_hub_name(cls) -> str:
        """Get hub name, initializing it if not yet initialized.

        Returns:
            Hub name string
        """
        cls._ensure_hub_name_initialized()
        return cls.hubName

    @classmethod
    def _create_airegistry_hub_if_not_exists(
        cls, client=None, hub_name: Optional[str] = None
    ) -> None:
        """Ensure the target hub exists, creating it on demand if missing.

        For the derived AI Registry hub (``hub_name`` omitted), the hub is created
        on demand if missing, using the derived display name. For a caller-supplied
        ``hub_name``, the hub is likewise created on demand if missing, using the
        supplied name as both the hub name and display name. In either case, if the
        hub already exists it is left untouched.
        """
        if client is None:
            client = cls._get_sagemaker_client()

        # Caller-supplied hub: create on demand if missing, using the supplied
        # name for both HubName and HubDisplayName.
        if hub_name is not None:
            try:
                client.describe_hub(HubName=hub_name)
            except client.exceptions.ResourceNotFound:
                try:
                    logger.info("Hub '%s' does not exist; creating it on demand.", hub_name)
                    client.create_hub(
                        HubName=hub_name, HubDisplayName=hub_name, HubDescription="AI Registry Hub"
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to create hub '{hub_name}'. Ensure you have the "
                        f"necessary IAM permissions (sagemaker:CreateHub, sagemaker:DescribeHub). "
                        f"Error: {str(e)}"
                    ) from e
            except Exception as e:
                raise RuntimeError(
                    f"Failed to look up hub '{hub_name}'. Ensure you have the "
                    f"necessary IAM permissions (sagemaker:DescribeHub). Error: {str(e)}"
                ) from e
            return

        # Derived AI Registry hub: create on demand if missing.
        cls._ensure_hub_name_initialized()

        # Caller-supplied hub: create on demand if missing, using the supplied
        # name for both HubName and HubDisplayName.
        if hub_name is not None:
            try:
                client.describe_hub(HubName=hub_name)
            except client.exceptions.ResourceNotFound:
                try:
                    logger.info("Hub '%s' does not exist; creating it on demand.", hub_name)
                    client.create_hub(
                        HubName=hub_name, HubDisplayName=hub_name, HubDescription="AI Registry Hub"
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to create hub '{hub_name}'. Ensure you have the "
                        f"necessary IAM permissions (sagemaker:CreateHub, sagemaker:DescribeHub). "
                        f"Error: {str(e)}"
                    )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to look up hub '{hub_name}'. Ensure you have the "
                    f"necessary IAM permissions (sagemaker:DescribeHub). Error: {str(e)}"
                )
            return

        # Derived AI Registry hub: create on demand if missing.
        cls._ensure_hub_name_initialized()

        try:
            client.describe_hub(HubName=cls.hubName)
        except client.exceptions.ResourceNotFound:
            logger.info(
                "AI Registry hub '%s' does not exist; creating it on demand.",
                cls.hubName,
            )
            client.create_hub(
                HubName=cls.hubName,
                HubDisplayName=cls.hubDisplayName,
                HubDescription="AI Registry Hub",
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to create AI Registry hub '{cls.hubName}'. "
                f"Ensure you have the necessary IAM permissions (sagemaker:CreateHub, sagemaker:DescribeHub). "
                f"Error: {str(e)}"
            )

    @classmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.import_hub_content")
    def import_hub_content(
        cls,
        hub_content_type: str,
        hub_content_name: str,
        document_schema_version: str,
        hub_content_document: str,
        hub_content_version: str = AIR_HUB_CONTENT_DEFAULT_VERSION,
        tags: Optional[tuple] = None,
        session: Optional[Session] = None,
        hub_name: Optional[str] = None,
    ):
        """Import hub content into the AI Registry hub.

        Args:
            hub_content_type: Type of hub content
            hub_content_name: Name of the hub content
            document_schema_version: Schema version of the document
            hub_content_document: JSON document content
            tags: Optional tuple of (key, value) tags. Each tag is applied both
                as a HubContentSearchKeywords entry ("key:value") and as an
                ImportHubContent Tags entry ({"Key": key, "Value": value}).
            session: Boto3 session
            hub_name: Hub to import into. Defaults to the derived AI Registry hub.
                A caller-supplied hub is created on demand if it does not exist.

        Returns:
            Response from import_hub_content API call
        """
        client = session.sagemaker_client if session is not None else cls._get_sagemaker_client()

        # Always initialize before reading cls.hubName: the comparison below
        # reads it on both the supplied-name and default-name paths.
        cls._ensure_hub_name_initialized()
        if hub_name is None:
            hub_name = cls.hubName

        cls._create_airegistry_hub_if_not_exists(
            client, hub_name=hub_name if hub_name != cls.hubName else None
        )

        request = {
            "HubName": hub_name,
            "HubContentType": hub_content_type,
            "HubContentName": hub_content_name,
            "HubContentVersion": hub_content_version,
            "DocumentSchemaVersion": document_schema_version,
            "HubContentDocument": hub_content_document,
        }
        if tags:
            request["HubContentSearchKeywords"] = [f"{tag[0]}:{tag[1]}" for tag in tags]
            request["Tags"] = [{"Key": tag[0], "Value": tag[1]} for tag in tags]
        return client.import_hub_content(**request)

    @classmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.list_hub_content")
    def list_hub_content(
        cls,
        hub_content_type: str,
        max_results: Optional[int] = None,
        next_token: Optional[str] = None,
        session: Optional[Session] = None,
    ):
        """List hub content with detailed information.

        Args:
            hub_content_type: Type of hub content to list
            max_results: Maximum number of results to return
            next_token: Token for pagination
            session: Boto3 session

        Returns:
            Dictionary containing items list and next_token
        """
        cls._ensure_hub_name_initialized()

        client = session.sagemaker_client if session is not None else cls._get_sagemaker_client()

        request = {
            "HubName": cls.hubName,
            "HubContentType": hub_content_type,
            "MaxResults": max_results or AIR_DEFAULT_PAGE_SIZE,
        }

        if next_token:
            request["NextToken"] = next_token

        response = client.list_hub_contents(**request)
        summaries = response.get("HubContentSummaries", [])

        items = []
        for summary in summaries:
            hub_content_name = summary.get("HubContentName")
            detailed_response = cls.describe_hub_content(
                hub_content_type, hub_content_name, session=session
            )
            items.append(detailed_response)

        return {"items": items, "next_token": response.get("NextToken")}

    @classmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.describe_hub_content"
    )
    def describe_hub_content(
        cls,
        hub_content_type: str,
        hub_content_name: str,
        hub_content_version: Optional[str] = None,
        session: Optional[Session] = None,
        hub_name: Optional[str] = None,
    ):
        """Describe hub content details.

        Args:
            hub_content_type: Type of hub content
            hub_content_name: Name of the hub content
            hub_content_version: Optional version of the hub content
            session: Boto3 session
            hub_name: Hub to look in. Defaults to the derived AI Registry hub.
                Pass this whenever the content's hub is already known — e.g.
                parsed off a hub-content ARN — since content published to any
                other hub is not resolvable from the derived one.

        Returns:
            Hub content description response
        """
        if hub_name is None:
            cls._ensure_hub_name_initialized()
            hub_name = cls.hubName

        client = session.sagemaker_client if session is not None else cls._get_sagemaker_client()

        request = {
            "HubName": hub_name,
            "HubContentType": hub_content_type,
            "HubContentName": hub_content_name,
        }
        if hub_content_version:
            request["HubContentVersion"] = hub_content_version
        return client.describe_hub_content(**request)

    @classmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.list_hub_content_versions"
    )
    def list_hub_content_versions(
        cls, hub_content_type: str, hub_content_name: str, session: Optional[Session] = None
    ):
        """List all versions of a hub content.

        Args:
            hub_content_type: Type of hub content
            hub_content_name: Name of the hub content
            session: Boto3 session

        Returns:
            List of hub content version summaries
        """
        cls._ensure_hub_name_initialized()

        client = session.sagemaker_client if session is not None else cls._get_sagemaker_client()

        request = {
            "HubName": cls.hubName,
            "HubContentType": hub_content_type,
            "HubContentName": hub_content_name,
        }
        return client.list_hub_content_versions(**request).get("HubContentSummaries", [])

    @classmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.delete_hub_content")
    def delete_hub_content(
        cls,
        hub_content_type: str,
        hub_content_name: str,
        hub_content_version: str,
        session: Optional[Session] = None,
    ):
        """Delete a specific version of hub content.

        Args:
            hub_content_type: Type of hub content
            hub_content_name: Name of the hub content
            hub_content_version: Version of the hub content to delete
            session: Boto3 session

        Returns:
            Delete response
        """
        cls._ensure_hub_name_initialized()

        client = session.sagemaker_client if session is not None else cls._get_sagemaker_client()

        request = {
            "HubName": cls.hubName,
            "HubContentType": hub_content_type,
            "HubContentName": hub_content_name,
            "HubContentVersion": hub_content_version,
        }
        return client.delete_hub_content(**request)

    @classmethod
    def _default_bucket_expected_owner_args(cls, bucket: str) -> dict:
        """Return ExtraArgs enforcing bucket ownership for the SDK-derived default bucket.

        Delegates to :meth:`Session.s3_owner_kwargs`, the single ownership gate for the
        predictable default bucket name: ``{"ExpectedBucketOwner": account}`` when
        ``bucket`` is the SDK-derived default, ``{}`` for explicitly-provided (possibly
        cross-account) buckets. It fails closed if the caller's account cannot be
        resolved.
        """
        return cls._get_sagemaker_session().s3_owner_kwargs(bucket)

    @staticmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.upload_to_s3")
    def upload_to_s3(bucket: str, prefix: str, local_file_path: str) -> str:
        """Upload a local file to S3.

        Args:
            bucket: S3 bucket name
            prefix: S3 key prefix
            local_file_path: Path to local file

        Returns:
            S3 URI of uploaded file
        """
        extra_args = AIRHub._default_bucket_expected_owner_args(bucket)
        AIRHub._get_s3_client().upload_file(
            local_file_path, bucket, prefix, ExtraArgs=extra_args or None
        )
        return f"s3://{bucket}/{prefix}"

    @staticmethod
    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="AIRHub.download_from_s3")
    def download_from_s3(s3_uri: str, local_path: str) -> None:
        """Download a file from S3 to local path.

        Args:
            s3_uri: S3 URI of the file
            local_path: Local path to save the file
        """
        parsed = urlparse(s3_uri)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        extra_args = AIRHub._default_bucket_expected_owner_args(bucket)
        AIRHub._get_s3_client().download_file(bucket, key, local_path, ExtraArgs=extra_args or None)
