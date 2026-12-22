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
"""boto3 clients and the SageMaker plane from the caller's ``sagemaker_session`` (D10).

The process that calls ``PromptOptimizer.optimize()`` or a run method builds its
clients from the caller's ``sagemaker_session.boto_session`` (its credentials,
profile and region), carried on the run as ``RunContext.sagemaker_session``. Code
that runs inside a step container has no caller session: it gets the default
boto3 session (the container's role), exactly as before.

``boto3`` is imported lazily so the package stays import-light and offline.
"""

from __future__ import absolute_import

import os
from typing import Any, Optional

PLANE_ENV = "AWS_ENDPOINT_URL_SAGEMAKER"


def caller_session(source: Any) -> Any:
    """The caller's SageMaker ``Session`` behind ``source``, else None.

    ``source`` is a run context (or anything with ``sagemaker_session``), a SageMaker
    ``Session`` (anything with ``boto_session``), or None.
    """
    if source is None:
        return None
    if hasattr(source, "boto_session"):
        return source
    return getattr(source, "sagemaker_session", None)


def boto_session(source: Any) -> Any:
    """The caller's ``boto3.Session`` behind ``source``, else None (default session)."""
    session = caller_session(source)
    return getattr(session, "boto_session", None) if session is not None else None


def client(source: Any, service: str, region: Optional[str] = None, **kwargs):
    """A boto3 client for ``service``, from the caller's boto session when ``source`` has one.

    Otherwise it comes from the default session (``boto3.client``).

    ``region`` None keeps the session's own region. ``endpoint_url=None`` is dropped,
    so the client keeps its default (and ``AWS_ENDPOINT_URL_<SERVICE>``).
    """
    if kwargs.get("endpoint_url") is None:
        kwargs.pop("endpoint_url", None)
    if region:
        kwargs["region_name"] = region
    session = boto_session(source)
    if service == "sagemaker":
        from sagemaker.core.utils.utils import SageMakerClient

        return SageMakerClient(session=session, **kwargs).sagemaker_client
    if session is not None:
        return session.client(service, **kwargs)
    import boto3  # lazy: keep the package import-light / offline

    return boto3.client(service, **kwargs)


def session_plane(sagemaker_session: Any) -> Optional[str]:
    """The SageMaker plane of ``sagemaker_session``.

    That is its client's endpoint URL when custom (not the region's public endpoint), else None.
    """
    sm = getattr(sagemaker_session, "sagemaker_client", None)
    meta = getattr(sm, "meta", None)
    url = getattr(meta, "endpoint_url", None)
    if not url or not isinstance(url, str):
        return None
    region = getattr(meta, "region_name", None) or ""
    if url.rstrip("/") in (
        "https://api.sagemaker.%s.amazonaws.com" % region,
        "https://sagemaker.%s.amazonaws.com" % region,
    ):
        return None
    return url


def run_plane(sagemaker_session: Any = None) -> Optional[str]:
    """The run's SageMaker plane (D10).

    ``AWS_ENDPOINT_URL_SAGEMAKER`` when set, else the session's custom endpoint URL, else None (the
    regional default).
    """
    return os.environ.get(PLANE_ENV) or session_plane(sagemaker_session)
