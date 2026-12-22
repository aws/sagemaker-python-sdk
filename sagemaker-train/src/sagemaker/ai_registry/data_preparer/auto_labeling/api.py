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
"""Public result types for auto-labeling client operations.

Hub registration and Hub validation are separate service operations. A successful
registration imports the data into the Hub, but does not prove that the Hub's
asynchronous validation has completed or succeeded.
"""

from __future__ import absolute_import

from dataclasses import dataclass
from typing import Literal, Optional, Tuple, TypedDict

HubRoleAssessment = Literal["expected_execution_role", "admin_likely_untrusted", "unknown"]
HubRegistrationState = Literal["registered", "unknown"]
HubValidationState = Literal["pending", "unknown"]


@dataclass(frozen=True)
class HubRegistrationPrecheck:
    """Best-effort information gathered before registering labeled Hub content.

    ``role_assessment`` is advisory. It never authorizes a registration or
    predicts a terminal Hub validation outcome. A false ``lineage_checked`` or
    ``append_permitted`` means registration must not append an existing version.

    Attributes:
        caller_arn: ARN reported by STS, when available.
        role_assessment: Whether the caller matches the expected execution role,
            looks like the known-untrusted Admin role, or cannot be classified.
        lineage_checked: Whether the Hub lineage guard completed successfully.
        append_permitted: Whether the completed lineage guard permits this import.
        diagnostics: Non-terminal details about unavailable or advisory checks.
    """

    caller_arn: Optional[str]
    role_assessment: HubRoleAssessment
    lineage_checked: bool
    append_permitted: bool
    diagnostics: Tuple[str, ...] = ()


class HubRegistrationResult(TypedDict, total=False):
    """Additive state returned by ``register_labeled_output``.

    ``registration_state == "registered"`` means only that Hub import returned
    an ARN. ``validation_state == "pending"`` means the Hub may validate later;
    it is not a successful validation result. ``unknown`` preserves uncertainty
    when a best-effort step cannot establish a state.
    """

    labels_s3_uri: str
    report_s3_uri: Optional[str]
    report_json_s3_uri: Optional[str]
    report_html_s3_uri: Optional[str]
    run_id: str
    hub_registered: bool
    hub_error: str
    hub_name: str
    content_name: str
    dataset_arn: str
    hub_precheck: HubRegistrationPrecheck
    registration_state: HubRegistrationState
    validation_state: HubValidationState
