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
"""The single place the SDK builds and customizes SageMaker-family botocore clients.

Every SageMaker, SageMaker Runtime, Feature Store Runtime, Metrics and
training-session client the SDK creates goes through :func:`create_sagemaker_client`,
and every such client a caller hands to the SDK goes through
:func:`customize_sagemaker_client`. A per-request behaviour the SDK needs on those
clients is added once, in :func:`customize_sagemaker_client`, and reaches all of them.
A source ratchet in each package's unit tests fails on any SageMaker client built
some other way.
"""

from __future__ import absolute_import

from sagemaker.core.utils.user_agent import register_created_by_user_agent


def customize_sagemaker_client(client):
    """Apply the SDK's request customizations to an existing SageMaker-family client.

    Use this for clients the SDK did not build, such as a ``sagemaker_client`` passed
    to ``Session``. Safe to call more than once on the same client, and a no-op on
    objects that are not botocore clients (for example test doubles).

    Today this makes ``set_attribution()`` reach the client's User-Agent on every
    request, whenever attribution was set.

    Args:
        client: A botocore/boto3 client.

    Returns:
        The same client, for chaining.
    """
    register_created_by_user_agent(client)
    return client


def create_sagemaker_client(source, service_name="sagemaker", *args, **kwargs):
    """Build a SageMaker-family client from ``source`` with the SDK's customizations.

    ``source`` is whatever the caller would otherwise have called ``.client(...)`` on:
    the ``boto3`` module or a ``boto3.Session`` (or anything with the same ``client``
    method). Passing it explicitly, rather than reaching for ``boto3`` here, keeps the
    calling module's own ``boto3`` reference the one in use, so code and tests that
    replace it keep working.

    Args:
        source: The ``boto3`` module or a ``boto3.Session``.
        service_name (str): The botocore service name, for example ``"sagemaker"``,
            ``"sagemaker-runtime"`` or ``"sagemaker-featurestore-runtime"``.
        *args: Passed through to ``source.client``.
        **kwargs: Passed through to ``source.client`` (``region_name``, ``config``,
            ``endpoint_url``, ...).

    Returns:
        The new client, already passed through :func:`customize_sagemaker_client`.
    """
    return customize_sagemaker_client(source.client(service_name, *args, **kwargs))
