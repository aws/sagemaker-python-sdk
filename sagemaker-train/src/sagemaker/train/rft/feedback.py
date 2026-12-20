"""Rollout feedback client for reporting completion and rewards to the RFT Runtime Service."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, List, Optional, Union
from urllib.parse import urlparse

import requests as req_lib

from sagemaker.core.token_generator import generate_token
from sagemaker.train.rft.models import RolloutMetadata

logger = logging.getLogger(__name__)

_TRAJECTORY_ALREADY_PROCESSED_MARKERS = (
    "not in valid status",
    "Cannot transition trajectory",
)


def _is_trajectory_already_processed(error: str) -> bool:
    """Return True if the error indicates the trajectory was already completed."""
    return any(marker in error for marker in _TRAJECTORY_ALREADY_PROCESSED_MARKERS)


_DEFAULT_ENDPOINT = os.environ.get(
    "RFT_RUNTIME_ENDPOINT", "https://job-runtime.sagemaker.us-east-1.api.aws"
)


# AWS region names: us-east-1, us-gov-west-1, cn-north-1, eusc-de-east-1, us-isob-east-1, ...
_REGION_PATTERN = re.compile(r"^[a-z]{2,4}(?:-[a-z]+)+-[0-9]+$")
_UNSAFE_URL_CHARS = re.compile(r"[\x00-\x20\x7f\\]")
_INVALID_ENDPOINT_MESSAGE = (
    "Invalid RFT Runtime Service endpoint: expected an https URL like "
    "https://job-runtime.sagemaker.<region>.api.aws"
)
_STAGE_PATTERN = re.compile(r"^[a-z0-9-]+$")

# The service publishes ``job-runtime[.<stage>].sagemaker[-fips].<region>.<dualstack suffix>``;
# the dual-stack DNS suffix differs by partition (aws and aws-us-gov, aws-cn, aws-eusc, and
# the isolated partitions).
_RUNTIME_DNS_SUFFIXES = (
    "api.aws",
    "api.amazonwebservices.com.cn",
    "api.amazonwebservices.eu",
    "api.aws.ic.gov",
    "api.aws.scloud",
    "api.cloud-aws.adc-e.uk",
    "api.aws.hci.ic.gov",
)

_RUNTIME_HOST_PATTERN = re.compile(
    r"^job-runtime\.(?:[a-z0-9-]+\.)?sagemaker(?:-fips)?\.[a-z]{2,4}(?:-[a-z]+)+-[0-9]+\."
    r"(?:" + "|".join(re.escape(suffix) for suffix in _RUNTIME_DNS_SUFFIXES) + r")$"
)


def _validate_region(region: Any) -> str:
    """Return ``region`` if it is an AWS region name, else raise ValueError.

    The region is placed in the runtime service host name and used to sign the token, so
    it must not contain characters such as ``@``, ``/`` or ``.``.
    """
    if not isinstance(region, str) or not _REGION_PATTERN.fullmatch(region):
        raise ValueError(
            "Invalid AWS region for the RFT Runtime Service: expected a name like us-west-2"
        )
    return region


def _validate_runtime_endpoint(endpoint: Any) -> str:
    """Return ``endpoint`` if it is an RFT Runtime Service URL, else raise ValueError.

    The feedback client sends a bearer token to this URL, so a value taken from
    rollout metadata must be an https URL on the runtime service domain.
    """
    # urlparse silently drops tabs and newlines, so reject them (and backslashes, which
    # URL parsers disagree on) before parsing.
    if not isinstance(endpoint, str) or _UNSAFE_URL_CHARS.search(endpoint):
        raise ValueError(_INVALID_ENDPOINT_MESSAGE)
    try:
        parsed = urlparse(endpoint)
        hostname = parsed.hostname
        username, password = parsed.username, parsed.password
    except (AttributeError, TypeError, ValueError):
        hostname = username = password = None
        parsed = None
    if (
        parsed is None
        or parsed.scheme != "https"
        or username is not None
        or password is not None
        or not _RUNTIME_HOST_PATTERN.fullmatch(hostname or "")
    ):
        raise ValueError(_INVALID_ENDPOINT_MESSAGE)
    return endpoint


def _build_endpoint(region: str, stage: str = "") -> str:
    """Build the RFT Runtime Service endpoint URL for a given region and stage.

    Raises:
        ValueError: If the region or stage is malformed, or the resulting URL is not a
            runtime service URL.
    """
    _validate_region(region)
    if stage and stage != "prod":
        if not _STAGE_PATTERN.fullmatch(stage):
            raise ValueError("Invalid RFT stage: expected lowercase letters, digits and hyphens")
        prefix = f"job-runtime.{stage}."
    else:
        prefix = "job-runtime."
    return _validate_runtime_endpoint(f"https://{prefix}sagemaker.{region}.api.aws")


class RolloutFeedbackClient:
    """Client for reporting rollout completion to the RFT Runtime Service.

    Calls the runtime service's ``/complete-rollout`` and ``/update-reward``
    APIs using bearer token auth.

    Example::

        feedback = RolloutFeedbackClient(metadata)
        feedback.report_complete(reward=0.95)
    """

    def __init__(self, metadata: dict[str, Any] | RolloutMetadata) -> None:
        if isinstance(metadata, RolloutMetadata):
            metadata = metadata.model_dump()
        elif not isinstance(metadata, dict):
            raise TypeError(
                f"metadata must be a dict or RolloutMetadata, got {type(metadata).__name__}."
            )

        self._region = _validate_region(
            metadata.get("region") or os.environ.get("AWS_REGION") or "us-west-2"
        )
        metadata_endpoint = metadata.get("endpoint")
        if metadata_endpoint:
            _validate_runtime_endpoint(metadata_endpoint)
        self._endpoint = (
            metadata_endpoint
            or os.environ.get("RFT_RUNTIME_ENDPOINT")
            or _build_endpoint(self._region, os.environ.get("RFT_STAGE", ""))
        ).rstrip("/")
        self._job_arn = metadata.get("job_arn") or metadata.get("jobArn") or ""
        self._trajectory_id = (
            metadata.get("trajectory_id")
            or metadata.get("trajectoryId")
            or metadata.get("rolloutId")
            or ""
        )
        self._metadata = metadata

    def complete_rollout(self, status: str = "ready") -> None:
        """Report trajectory completion to the runtime service.

        Args:
            status: Target status - "ready" for success, "failed" for errors.
        """
        if not self._trajectory_id:
            logger.warning("No trajectory_id in metadata; skipping complete_rollout")
            return

        logger.info(
            "CompleteRollout: trajectory_id=%s status=%s",
            self._trajectory_id,
            status,
        )
        try:
            self._bearer_post(
                "/complete-rollout",
                json.dumps(
                    {
                        "JobArn": self._job_arn,
                        "TrajectoryId": self._trajectory_id,
                        "Status": status,
                    }
                ),
            )
        except Exception as e:
            err_str = str(e)
            if "404" in err_str:
                logger.warning(
                    "CompleteRollout 404: trajectory %s not found",
                    self._trajectory_id,
                )
            elif _is_trajectory_already_processed(err_str):
                logger.warning(
                    "CompleteRollout: trajectory %s already in terminal status, skipping",
                    self._trajectory_id,
                )
            else:
                raise

    def update_reward(self, reward: Union[float, List[float]]) -> None:
        """Report reward(s) to the runtime service.

        Args:
            reward: A single float or list of floats for per-turn rewards.
        """
        rewards = [reward] if isinstance(reward, (int, float)) else list(reward)

        if not self._trajectory_id:
            logger.warning("No trajectory_id in metadata; skipping update_reward")
            return

        logger.info(
            "UpdateReward: trajectory_id=%s rewards=%s",
            self._trajectory_id,
            rewards,
        )
        try:
            self._bearer_post(
                "/update-reward",
                json.dumps(
                    {
                        "JobArn": self._job_arn,
                        "TrajectoryId": self._trajectory_id,
                        "Rewards": rewards,
                    }
                ),
            )
        except Exception as e:
            err_str = str(e)
            if "404" in err_str:
                logger.warning(
                    "UpdateReward 404: trajectory %s not found",
                    self._trajectory_id,
                )
            elif _is_trajectory_already_processed(err_str):
                logger.warning(
                    "UpdateReward: trajectory %s already in terminal status, skipping",
                    self._trajectory_id,
                )
            else:
                raise

    def report_complete(self, reward: Union[float, List[float]]) -> None:
        """Complete the trajectory and report reward(s).

        Convenience method that calls complete_rollout() then update_reward().

        Args:
            reward: The computed reward(s) for this rollout.
        """
        self.complete_rollout(status="ready")
        self.update_reward(reward)

    def report_error(self, error: str, reward: Optional[float] = None) -> None:
        """Report a rollout error, marking the trajectory as failed.

        Args:
            error: Error description.
            reward: Optional partial reward (defaults to 0.0).
        """
        logger.error("Rollout error: trajectory_id=%s error=%s", self._trajectory_id, error)
        self.complete_rollout(status="failed")
        self.update_reward(reward if reward is not None else 0.0)

    def _bearer_post(self, path: str, body: str) -> None:
        """Send a bearer-token-authenticated POST to the runtime service."""
        url = f"{self._endpoint}{path}"
        try:
            token = generate_token(region=self._region)
            response = req_lib.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
                data=body,
                timeout=120,
            )
            if response.status_code != 200:
                logger.warning(
                    "Failed %s: status=%s body=%s", path, response.status_code, response.text[:500]
                )
            response.raise_for_status()
        except Exception as e:
            logger.warning("Failed %s: %s", path, e)
            raise
