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
"""No unit test in sagemaker-train sends a real telemetry event.

Without this, a decorated call on a mocked session sends a real request to the
telemetry bucket, with the mock's ``get_caller_identity()["Account"]`` as the
account id. Every run then shows up in the usage dashboards as new customers.

Tests that check the events patch ``_send_telemetry_request`` themselves; their
patch is applied inside this one, so they still see each call.
"""

from __future__ import absolute_import

import os
from unittest.mock import patch

import pytest

from sagemaker.core.telemetry.attribution import _CREATED_BY_ENV_VAR
from sagemaker.core.utils.utils import SageMakerClient


@pytest.fixture(autouse=True)
def _reset_sagemaker_client_cache():
    """Keep SageMakerClient's process-wide cache from leaking clients between tests."""
    SageMakerClient.reset()
    yield
    SageMakerClient.reset()


@pytest.fixture(autouse=True)
def _block_telemetry_and_attribution():
    """Block telemetry sends and stop the attribution env var leaking between tests.

    The name must differ from any nested conftest's autouse fixture (for example
    ``_no_telemetry_sends`` in ``train/prompt_optimization``): pytest lets a nested
    fixture with the same name replace this one, which would skip the env var restore.
    """
    saved = os.environ.pop(_CREATED_BY_ENV_VAR, None)
    try:
        with patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request"):
            yield
    finally:
        os.environ.pop(_CREATED_BY_ENV_VAR, None)
        if saved is not None:
            os.environ[_CREATED_BY_ENV_VAR] = saved
