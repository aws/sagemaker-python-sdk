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
"""Helpers for building the SageMaker SDK user agent string."""

from __future__ import absolute_import

import json
import os

import importlib_metadata

from string import ascii_letters, digits

from sagemaker.core.telemetry.attribution import _CREATED_BY_ENV_VAR

SagemakerCore_PREFIX = "AWS-SageMakerCore"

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


STUDIO_PREFIX = "AWS-SageMaker-Studio"
NOTEBOOK_PREFIX = "AWS-SageMaker-Notebook-Instance"

NOTEBOOK_METADATA_FILE = "/etc/opt/ml/sagemaker-notebook-instance-version.txt"
STUDIO_METADATA_FILE = "/opt/ml/metadata/resource-metadata.json"

SagemakerCore_VERSION = importlib_metadata.version("sagemaker-core")


def process_notebook_metadata_file() -> str:
    """Check if the platform is SageMaker Notebook, if yes, return the InstanceType

    Returns:
        str: The InstanceType of the SageMaker Notebook if it exists, otherwise None
    """
    if os.path.exists(NOTEBOOK_METADATA_FILE):
        with open(NOTEBOOK_METADATA_FILE, "r") as sagemaker_nbi_file:
            return sagemaker_nbi_file.read().strip()

    return None


def process_studio_metadata_file() -> str:
    """Check if the platform is SageMaker Studio, if yes, return the AppType

    Returns:
        str: The AppType of the SageMaker Studio if it exists, otherwise None
    """
    if os.path.exists(STUDIO_METADATA_FILE):
        with open(STUDIO_METADATA_FILE, "r") as sagemaker_studio_file:
            metadata = json.load(sagemaker_studio_file)
            return metadata.get("AppType")

    return None


def get_user_agent_extra_suffix() -> str:
    """Get the user agent extra suffix string specific to SageMakerCore

    Adhers to new boto recommended User-Agent 2.0 header format

    Returns:
        str: The user agent extra suffix string to be appended
    """
    suffix = "lib/{}#{}".format(SagemakerCore_PREFIX, SagemakerCore_VERSION)

    # Get the notebook instance type and prepend it to the user agent string if exists
    notebook_instance_type = process_notebook_metadata_file()
    if notebook_instance_type:
        suffix = "{} md/{}#{}".format(suffix, NOTEBOOK_PREFIX, notebook_instance_type)

    # Get the studio app type and prepend it to the user agent string if exists
    studio_app_type = process_studio_metadata_file()
    if studio_app_type:
        suffix = "{} md/{}#{}".format(suffix, STUDIO_PREFIX, studio_app_type)

    # Add created_by metadata if attribution has been set
    created_by_component = get_created_by_user_agent_component()
    if created_by_component:
        suffix = "{} {}".format(suffix, created_by_component)

    return suffix


_CREATED_BY_UA_PREFIX = "md/createdBy#"
_CREATED_BY_HANDLER_ID = "sagemaker-created-by-user-agent"


def get_created_by_user_agent_component():
    """Return the ``md/createdBy#<source>`` User-Agent component, or None.

    Reads the attribution environment variable each time it is called. The
    request-time handler only adds the component when the User-Agent has none,
    so a client built with an attribution already in its static suffix keeps
    that value.
    """
    created_by = os.environ.get(_CREATED_BY_ENV_VAR)
    if not created_by:
        return None
    return "{}{}".format(_CREATED_BY_UA_PREFIX, sanitize_user_agent_string_component(created_by))


def _add_created_by_to_user_agent(request, **kwargs):
    """botocore ``before-send`` handler that appends the attribution component.

    A client's ``user_agent_extra`` is fixed when the client is created, so an
    attribution set afterwards, or a client built by a path that does not add
    it, would otherwise send no ``md/createdBy`` at all. This handler runs on
    every request attempt, adds the component only when attribution is set and
    the header does not already carry one, and never raises: User-Agent
    metadata must not break an API call. ``User-Agent`` is not part of the
    SigV4 signature, so changing it after signing is safe.

    Returns None so botocore sends the request normally.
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
    """Make ``client`` send the current attribution in its User-Agent on every request.

    Safe to call more than once on the same client: the handler is registered
    under a fixed unique id, so botocore keeps a single copy. Clients without a
    botocore event system (for example test doubles) are returned unchanged.

    Args:
        client: A botocore/boto3 client.

    Returns:
        The same client, for chaining.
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
