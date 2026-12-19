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
"""No unit test in this package sends a real telemetry event.

The core decorator reads ``TelemetryOptOut`` from the session before the call; a
``Mock`` session fails that read, so tests run as opted out (tests that check the
events patch it back to False).
"""

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _no_telemetry_sends(monkeypatch):
    from sagemaker.train.prompt_optimization import telemetry

    # job_runner.cli()/main() turn telemetry off for the process; undo per test.
    monkeypatch.setattr(telemetry, "_DISABLED", False)
    opted_out = patch(
        "sagemaker.core.telemetry.telemetry_logging.resolve_value_from_config",
        return_value=True,
    )
    with patch("sagemaker.train.prompt_optimization.telemetry.send_failure"):
        with patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request"):
            with opted_out:
                yield
