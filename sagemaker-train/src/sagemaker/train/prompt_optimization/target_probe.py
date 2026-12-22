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
"""Target pre-flight probe (Decision 7) for an existing endpoint (Decision 4-E).

Before launching the (expensive, long-running) APO job we confirm the caller's
endpoint is actually usable and pick the right identifier for APO to invoke:

* ``DescribeEndpoint`` -> must be ``InService``.
* If the endpoint hosts inference components, APO must target a specific
  component, so the identifier becomes the **inference-component ARN**; a bare
  endpoint ARN otherwise.
* one real invocation (the pre-flight) so a misconfigured endpoint fails *now*
  with a named reason instead of after APO has been billed.

The probe is a seam: ``StubTargetProbe`` (offline default, no network) vs
``SageMakerTargetProbe`` (real DescribeEndpoint + InvokeEndpoint). ``boto3`` is
imported lazily in the real probe so the module stays import-light / offline.
"""

from __future__ import absolute_import

import abc
import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

_logger = logging.getLogger(__name__)


class PreflightReason(str, Enum):
    """Named outcomes of a target pre-flight, so a failure says exactly why."""

    OK = "ok"
    ENDPOINT_NOT_FOUND = "endpoint_not_found"
    ENDPOINT_NOT_IN_SERVICE = "endpoint_not_in_service"
    COMPONENT_REQUIRED = "component_required"  # endpoint hosts components; none given
    COMPONENT_NOT_FOUND = "component_not_found"
    INVOCATION_FAILED = "invocation_failed"
    BAD_RESPONSE = "bad_response"  # 200, but not the expected chat-completion shape


@dataclass
class ProbeResult:
    """Outcome of a pre-flight: the identifier APO should use, or a named reason."""

    ok: bool
    reason: PreflightReason
    identifier: Optional[str] = None  # endpoint ARN or inference-component ARN
    component_name: Optional[str] = None
    detail: Optional[str] = None


def _endpoint_arn(region: str, account: str, name: str) -> str:
    return "arn:aws:sagemaker:%s:%s:endpoint/%s" % (region, account, name)


def _component_arn(region: str, account: str, name: str) -> str:
    return "arn:aws:sagemaker:%s:%s:inference-component/%s" % (region, account, name)


class TargetProbe(abc.ABC):
    """Describes and pre-flights an existing endpoint before APO runs."""

    @abc.abstractmethod
    def probe(
        self,
        endpoint_name: str,
        component_name: Optional[str],
        region: str,
        account: str,
        max_tokens: int = 16,
        temperature: float = 0.0,
    ) -> ProbeResult:
        """Return the identifier APO should target, or a failing ProbeResult."""


class StubTargetProbe(TargetProbe):
    """Offline default: assumes the endpoint is healthy.

    It selects the identifier the real probe would (inference-component ARN when a component is
    named).
    """

    def probe(self, endpoint_name, component_name, region, account, max_tokens=16, temperature=0.0):
        """Pretend the endpoint is healthy and return the identifier the real probe would."""
        if component_name:
            identifier = _component_arn(region, account, component_name)
        else:
            identifier = _endpoint_arn(region, account, endpoint_name)
        _logger.info("pre-flight (stub): %s -> %s", endpoint_name, identifier)
        return ProbeResult(
            ok=True,
            reason=PreflightReason.OK,
            identifier=identifier,
            component_name=component_name,
        )


class SageMakerTargetProbe(TargetProbe):
    """Real probe: DescribeEndpoint and resolve the inference-component identifier.

    Then invoke the endpoint once to confirm it returns a chat completion.
    """

    def __init__(
        self,
        region: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        sagemaker_session: Any = None,
    ):
        self.region = region
        self.endpoint_url = endpoint_url
        # The caller's Session (D10) when the probe runs in the caller's process;
        # None in a step container (the container's role).
        self.sagemaker_session = sagemaker_session

    def probe(self, endpoint_name, component_name, region, account, max_tokens=16, temperature=0.0):
        """Describe the endpoint, resolve the identifier, then invoke it once to confirm a chat completion."""
        import boto3

        from .target_deploy import plane_sagemaker_client

        region = self.region or region or "us-west-2"
        # The run's plane: the default client, which follows AWS_ENDPOINT_URL_SAGEMAKER.
        sm = plane_sagemaker_client(
            region, getattr(self, "endpoint_url", None), getattr(self, "sagemaker_session", None)
        )

        try:
            desc = sm.describe_endpoint(EndpointName=endpoint_name)
        except Exception as exc:  # noqa: BLE001
            fallback = self._standard_plane_client(region, exc)
            if fallback is None:
                return ProbeResult(
                    False,
                    PreflightReason.ENDPOINT_NOT_FOUND,
                    detail="%s: %r" % (endpoint_name, exc),
                )
            try:
                desc = fallback.describe_endpoint(EndpointName=endpoint_name)
            except Exception as std_exc:  # noqa: BLE001
                return ProbeResult(
                    False,
                    PreflightReason.ENDPOINT_NOT_FOUND,
                    detail="%s: %r; standard plane: %r" % (endpoint_name, exc, std_exc),
                )
            _logger.warning(
                "pre-flight: %s is not on the run's plane; using it on the standard "
                "SageMaker plane, where APO and the evaluation jobs invoke it",
                endpoint_name,
            )
            sm = fallback
        status = desc.get("EndpointStatus")
        if status != "InService":
            return ProbeResult(
                False,
                PreflightReason.ENDPOINT_NOT_IN_SERVICE,
                detail="EndpointStatus=%s" % status,
            )

        # Discover whether the endpoint hosts inference components.
        hosted = []
        try:
            paginator = sm.get_paginator("list_inference_components")
            for page in paginator.paginate(EndpointNameEquals=endpoint_name):
                hosted.extend(
                    ic["InferenceComponentName"] for ic in page.get("InferenceComponents", [])
                )
        except Exception as exc:  # noqa: BLE001 -- treat as "no components" but note it
            _logger.warning("pre-flight: list_inference_components failed: %r", exc)

        resolved_component = component_name
        if hosted:
            if not component_name:
                if len(hosted) == 1:
                    resolved_component = hosted[0]  # unambiguous: use the only one
                else:
                    return ProbeResult(
                        False,
                        PreflightReason.COMPONENT_REQUIRED,
                        detail="endpoint hosts components %s; pass inference_component="
                        % sorted(hosted),
                    )
            elif component_name not in hosted:
                return ProbeResult(
                    False,
                    PreflightReason.COMPONENT_NOT_FOUND,
                    detail="%s not in %s" % (component_name, sorted(hosted)),
                )

        if resolved_component:
            identifier = _component_arn(region, account, resolved_component)
        else:
            identifier = desc.get("EndpointArn") or _endpoint_arn(region, account, endpoint_name)

        # Pre-flight: one real invocation with the same fixed chat body APO uses.
        reason, detail = self._preflight_invoke(
            boto3, region, endpoint_name, resolved_component, max_tokens, temperature
        )
        if reason != PreflightReason.OK:
            return ProbeResult(False, reason, identifier=identifier, detail=detail)

        _logger.info("pre-flight: %s healthy -> %s", endpoint_name, identifier)
        return ProbeResult(
            True, PreflightReason.OK, identifier=identifier, component_name=resolved_component
        )

    def _standard_plane_client(self, region, exc):
        """A SageMaker client on the standard plane.

        Used when the run's plane is another one and the endpoint was not found there; else
        ``None``.

        A run on a non-standard plane (beta) can target an endpoint that exists only
        on the standard plane: the runtime invoke (``sagemaker-runtime``) and the
        evaluation jobs reach it there (seen live: a beta run's evaluation job used a
        standard-plane endpoint). Only a not-found error falls back.
        """
        import os

        from .aws_clients import client

        custom = getattr(self, "endpoint_url", None) or os.environ.get("AWS_ENDPOINT_URL_SAGEMAKER")
        if not custom:
            return None
        code = (getattr(exc, "response", None) or {}).get("Error", {}).get("Code", "")
        if code != "ValidationException" or "Could not find endpoint" not in str(exc):
            return None
        return client(
            getattr(self, "sagemaker_session", None),
            "sagemaker",
            region,
            endpoint_url="https://api.sagemaker.%s.amazonaws.com" % region,
        )

    def _preflight_invoke(self, boto3, region, endpoint_name, component, max_tokens, temperature):
        from .aws_clients import client

        rt = client(getattr(self, "sagemaker_session", None), "sagemaker-runtime", region)
        body = {
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        kwargs = {
            "EndpointName": endpoint_name,
            "ContentType": "application/json",
            "Body": json.dumps(body).encode(),
        }
        if component:
            kwargs["InferenceComponentName"] = component
        try:
            resp = rt.invoke_endpoint(**kwargs)
        except Exception as exc:  # noqa: BLE001
            return PreflightReason.INVOCATION_FAILED, repr(exc)
        try:
            payload = json.loads(resp["Body"].read())
            _ = payload["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            return PreflightReason.BAD_RESPONSE, repr(exc)
        return PreflightReason.OK, None
