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
"""Focused unit tests for safe Hub registration and validation state."""

from __future__ import absolute_import

import pytest

from sagemaker.ai_registry import HubRegistrationPrecheck as RegistryHubRegistrationPrecheck
from sagemaker.ai_registry.data_preparer import HubRegistrationPrecheck
from sagemaker.ai_registry.data_preparer.auto_labeling import HubRegistrationResult
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _s3
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import register

ACCT = "123456789012"
EXPECTED_ROLE_ARN = f"arn:aws:sts::{ACCT}:assumed-role/AmazonSageMakerBedrockExecutionRole/session"
ADMIN_ROLE_ARN = f"arn:aws:sts::{ACCT}:assumed-role/Admin/session"


class _FakeSm:
    def __init__(self, events, import_error=None):
        self.events = events
        self.import_error = import_error

    def import_hub_content(self, **kwargs):
        self.events.append(("import", kwargs))
        if self.import_error:
            raise self.import_error
        return {"HubContentArn": "arn:aws:sagemaker:us-west-2:123:hub-content/H/DataSet/x/1"}


def _configure_registration(monkeypatch, events, caller=EXPECTED_ROLE_ARN, import_error=None):
    sm = _FakeSm(events, import_error=import_error)
    monkeypatch.setattr(register, "_sts_caller_arn", lambda region: caller)
    monkeypatch.setattr(register, "_sts_account", lambda region: ACCT)
    monkeypatch.setattr(register, "_sm_client", lambda region: sm)
    monkeypatch.setattr(register, "_resolve_or_create_hub", lambda *args: "HUB")
    monkeypatch.setattr(register, "_append_guard", lambda *args: ("new", None))
    monkeypatch.setattr(
        _s3, "upload_file", lambda local_path, s3_uri, region: events.append(("upload", s3_uri))
    )
    return sm


@pytest.mark.parametrize(
    "caller, assessment",
    [
        (EXPECTED_ROLE_ARN, "expected_execution_role"),
        (ADMIN_ROLE_ARN, "admin_likely_untrusted"),
        (f"arn:aws:sts::{ACCT}:assumed-role/OtherRole/session", "unknown"),
    ],
)
def test_assess_hub_registration_caller_is_advisory(monkeypatch, caller, assessment):
    monkeypatch.setattr(register, "_sts_caller_arn", lambda region: caller)

    precheck = register._assess_hub_registration_caller("us-west-2")

    assert precheck.caller_arn == caller
    assert precheck.role_assessment == assessment
    assert not precheck.lineage_checked
    assert not precheck.append_permitted


def test_assess_hub_registration_caller_reports_unavailable_identity(monkeypatch):
    monkeypatch.setattr(
        register,
        "_sts_caller_arn",
        lambda region: (_ for _ in ()).throw(RuntimeError("STS unavailable")),
    )

    precheck = register._assess_hub_registration_caller("us-west-2")

    assert precheck.caller_arn is None
    assert precheck.role_assessment == "unknown"
    assert precheck.diagnostics == ("Caller ARN unavailable: RuntimeError: STS unavailable",)


def test_registered_content_is_pending_not_validated(monkeypatch, tmp_path):
    events = []
    _configure_registration(monkeypatch, events)
    labels = tmp_path / "labels.jsonl"
    labels.write_text('{"id": 1, "label": "billing"}\n')

    result = register.register_labeled_output(
        labels_path=str(labels),
        name="tickets",
        s3_prefix="s3://bucket/prefix",
        region="us-west-2",
        run_id="RUN1",
    )

    assert result["hub_registered"]
    assert result["registration_state"] == "registered"
    assert result["validation_state"] == "pending"
    assert result["hub_precheck"] == HubRegistrationPrecheck(
        caller_arn=EXPECTED_ROLE_ARN,
        role_assessment="expected_execution_role",
        lineage_checked=True,
        append_permitted=True,
    )
    assert [event[0] for event in events] == ["upload", "import"]


def test_unreachable_lineage_precheck_keeps_s3_delivery_and_state_unknown(monkeypatch, tmp_path):
    events = []
    _configure_registration(monkeypatch, events)
    monkeypatch.setattr(
        register,
        "_resolve_or_create_hub",
        lambda *args: (_ for _ in ()).throw(RuntimeError("Hub unavailable")),
    )
    labels = tmp_path / "labels.jsonl"
    labels.write_text('{"id": 1, "label": "billing"}\n')

    result = register.register_labeled_output(
        labels_path=str(labels),
        name="tickets",
        s3_prefix="s3://bucket/prefix",
        region="us-west-2",
        run_id="RUN1",
    )

    assert not result["hub_registered"]
    assert result["registration_state"] == "unknown"
    assert result["validation_state"] == "unknown"
    assert not result["hub_precheck"].lineage_checked
    assert not result["hub_precheck"].append_permitted
    assert events == [("upload", "s3://bucket/prefix/labeled/tickets/RUN1/labels.jsonl")]


def test_import_failure_preserves_known_precheck_but_not_validation(monkeypatch, tmp_path):
    events = []
    _configure_registration(monkeypatch, events, import_error=RuntimeError("Hub import failed"))
    labels = tmp_path / "labels.jsonl"
    labels.write_text('{"id": 1, "label": "billing"}\n')

    result = register.register_labeled_output(
        labels_path=str(labels),
        name="tickets",
        s3_prefix="s3://bucket/prefix",
        region="us-west-2",
        run_id="RUN1",
    )

    assert not result["hub_registered"]
    assert result["registration_state"] == "unknown"
    assert result["validation_state"] == "unknown"
    assert result["hub_precheck"].lineage_checked
    assert result["hub_precheck"].append_permitted
    assert result["hub_error"] == "RuntimeError: Hub import failed"
    assert [event[0] for event in events] == ["upload", "import"]


def test_hub_registration_types_are_public():
    assert RegistryHubRegistrationPrecheck is HubRegistrationPrecheck
    assert HubRegistrationResult.__name__ == "HubRegistrationResult"
