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
"""Placeholder docstring"""

from __future__ import absolute_import

import json
import os
from string import ascii_letters, digits

import importlib_metadata

SDK_PREFIX = "AWS-SageMaker-Python-SDK"
STUDIO_PREFIX = "AWS-SageMaker-Studio"
NOTEBOOK_PREFIX = "AWS-SageMaker-Notebook-Instance"

NOTEBOOK_METADATA_FILE = "/etc/opt/ml/sagemaker-notebook-instance-version.txt"
STUDIO_METADATA_FILE = "/opt/ml/metadata/resource-metadata.json"

# Lets a hosting environment (e.g. a managed sandbox image) name itself for telemetry.
PLATFORM_ENV_VAR = "SAGEMAKER_PYSDK_PLATFORM"
NOTEBOOK_INSTANCE_PLATFORM = "NotebookInstance"

_USERAGENT_ALLOWED_CHARACTERS = ascii_letters + digits + "!$%&'*+-.^_`|~,"


def sanitize_user_agent_string_component(raw_str, allow_hash=False):
    """Sanitize a User-Agent string component by replacing disallowed characters with '-'.

    Args:
        raw_str (str): The input string to sanitize.
        allow_hash (bool): Whether '#' is considered an allowed character.

    Returns:
        str: The sanitized string.
    """
    return "".join(
        c if c in _USERAGENT_ALLOWED_CHARACTERS or (allow_hash and c == "#") else "-"
        for c in raw_str
    )


def _resolve_sdk_version():
    """Resolve the installed SDK version for telemetry/user-agent reporting.

    Prefers the ``sagemaker`` meta-package version (the V3 release number
    customers install), falling back to ``sagemaker-core`` when the SDK is
    installed standalone. Returns a static fallback if neither distribution's
    metadata is resolvable, so user-agent/telemetry construction never raises.
    """
    for distribution in ("sagemaker", "sagemaker-core"):
        try:
            return importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            continue
    return "3.0"


SDK_VERSION = _resolve_sdk_version()


def process_notebook_metadata_file():
    """Check if the platform is SageMaker Notebook, if yes, return the InstanceType

    Returns:
        str: The InstanceType of the SageMaker Notebook if it exists, otherwise None
    """
    if os.path.exists(NOTEBOOK_METADATA_FILE):
        with open(NOTEBOOK_METADATA_FILE, "r") as sagemaker_nbi_file:
            return sagemaker_nbi_file.read().strip()

    return None


def process_studio_metadata_file():
    """Check if the platform is SageMaker Studio, if yes, return the AppType

    Returns:
        str: The AppType of the SageMaker Studio if it exists, otherwise None
    """
    if os.path.exists(STUDIO_METADATA_FILE):
        with open(STUDIO_METADATA_FILE, "r") as sagemaker_studio_file:
            metadata = json.load(sagemaker_studio_file)
            return metadata.get("AppType")

    return None


def get_platform():
    """Return the platform the SDK is running on, for telemetry.

    Resolution order:
        1. The ``SAGEMAKER_PYSDK_PLATFORM`` environment variable, if set and non-empty.
        2. The SageMaker Studio ``AppType`` from the Studio metadata file.
        3. ``"NotebookInstance"`` if the SageMaker Notebook Instance metadata file exists.

    Returns:
        str: The platform name, or None if none of the above applies.
    """
    platform = os.environ.get(PLATFORM_ENV_VAR)
    if platform:
        return platform

    studio_app_type = process_studio_metadata_file()
    if studio_app_type:
        return studio_app_type

    if process_notebook_metadata_file():
        return NOTEBOOK_INSTANCE_PLATFORM

    return None


def get_user_agent_extra_suffix():
    """Get the user agent extra suffix string specific to SageMaker Python SDK

    Adhers to new boto recommended User-Agent 2.0 header format

    Returns:
        str: The user agent extra suffix string to be appended
    """
    suffix = "lib/{}#{}".format(SDK_PREFIX, SDK_VERSION)

    # Get the notebook instance type and prepend it to the user agent string if exists
    notebook_instance_type = process_notebook_metadata_file()
    if notebook_instance_type:
        suffix = "{} md/{}#{}".format(suffix, NOTEBOOK_PREFIX, notebook_instance_type)

    # Get the studio app type and prepend it to the user agent string if exists
    studio_app_type = process_studio_metadata_file()
    if studio_app_type:
        suffix = "{} md/{}#{}".format(suffix, STUDIO_PREFIX, studio_app_type)

    created_by_component = get_created_by_user_agent_component()
    if created_by_component:
        suffix = "{} {}".format(suffix, created_by_component)

    return suffix


_CREATED_BY_UA_PREFIX = "md/createdBy#"
_CREATED_BY_HANDLER_ID = "sagemaker-created-by-user-agent"


def get_created_by_user_agent_component():
    """Return the ``md/createdBy#<source>`` User-Agent component, or None if unset.

    Reads the attribution environment variable on every call, so the result follows
    ``set_attribution()`` whenever it runs.
    """
    # Imported here: sagemaker.core.telemetry imports this module at load time.
    from sagemaker.core.telemetry.attribution import _CREATED_BY_ENV_VAR

    created_by = os.environ.get(_CREATED_BY_ENV_VAR)
    if not created_by:
        return None
    return "{}{}".format(_CREATED_BY_UA_PREFIX, sanitize_user_agent_string_component(created_by))


def _add_created_by_to_user_agent(request, **kwargs):
    """A botocore ``before-send`` handler that adds the current attribution to User-Agent.

    A client's ``user_agent_extra`` is fixed when the client is built, so a cached
    client would keep whatever attribution existed then. This handler runs on every
    request attempt and appends the component only when attribution is set and the
    header has none yet, so retries of the same request do not add it twice.
    ``User-Agent`` is not part of the SigV4 signature, so changing it after signing
    is safe. It never raises: User-Agent metadata must not break an API call.
    """
    try:
        component = get_created_by_user_agent_component()
        if not component:
            return None
        user_agent = request.headers.get("User-Agent")
        if isinstance(user_agent, bytes):
            user_agent = user_agent.decode("utf-8", "replace")
        if not user_agent:
            request.headers["User-Agent"] = component
        elif _CREATED_BY_UA_PREFIX not in user_agent:
            request.headers["User-Agent"] = "{} {}".format(user_agent, component)
    except Exception:  # pylint: disable=broad-except
        pass
    return None


def register_created_by_user_agent(client):
    """Make ``client`` send the attribution current at request time in its User-Agent.

    Safe to call more than once: the handler has a fixed unique id, so botocore keeps
    one copy. Objects without a botocore event system (e.g. test doubles) are
    returned unchanged.

    Args:
        client: A botocore/boto3 client.

    Returns:
        The same client.
    """
    events = getattr(getattr(client, "meta", None), "events", None)
    if events is None or not hasattr(events, "register"):
        return client
    try:
        events.register(
            "before-send", _add_created_by_to_user_agent, unique_id=_CREATED_BY_HANDLER_ID
        )
    except Exception:  # pylint: disable=broad-except
        pass
    return client


# Trigger PR check: run full integ test suite.
