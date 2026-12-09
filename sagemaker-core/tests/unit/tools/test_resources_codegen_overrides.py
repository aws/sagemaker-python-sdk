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
"""Unit tests for the generator's per-resource overrides used by the leaderboard API.

Covers CREATE_OPERATION_OVERRIDES, RESOURCE_NAME_ATTRIBUTES and the list-summaries member
choice, plus the existing generator support the leaderboard resources rely on: the Get<Resource>
read-operation fallback and GET_ALL_INPUT_ATTRIBUTES.
"""

from __future__ import absolute_import

from unittest.mock import patch

import pytest

from sagemaker.core.tools import constants
from sagemaker.core.tools import resources_codegen
from sagemaker.core.tools.method import Method, MethodType
from sagemaker.core.tools.resources_codegen import ResourcesCodeGen
from sagemaker.core.tools.resources_extractor import ResourcesExtractor, read_operation_name
from sagemaker.core.tools.shapes_extractor import ShapesExtractor

# A Gizmo family shaped like the leaderboard candidates: created by AddGizmo, read by
# GetGizmo with a parent ARN plus an id, listed by ListGizmos whose summaries omit the parent.
SHAPES = {
    "AddGizmoRequest": {
        "type": "structure",
        "members": {"ParentArn": {"shape": "String"}, "Label": {"shape": "String"}},
        "required": ["ParentArn"],
    },
    "AddGizmoResponse": {"type": "structure", "members": {"GizmoId": {"shape": "String"}}},
    "GetGizmoRequest": {
        "type": "structure",
        "members": {"ParentArn": {"shape": "String"}, "GizmoId": {"shape": "String"}},
        "required": ["ParentArn", "GizmoId"],
    },
    "GetGizmoResponse": {
        "type": "structure",
        "members": {
            "GizmoId": {"shape": "String"},
            "ParentArn": {"shape": "String"},
            "Label": {"shape": "String"},
        },
    },
    "DeleteGizmoRequest": {
        "type": "structure",
        "members": {"ParentArn": {"shape": "String"}, "GizmoId": {"shape": "String"}},
        "required": ["ParentArn", "GizmoId"],
    },
    "DeleteGizmoResponse": {"type": "structure", "members": {}},
    "ListGizmosRequest": {
        "type": "structure",
        "members": {
            "ParentArn": {"shape": "String"},
            "NextToken": {"shape": "String"},
            "MaxResults": {"shape": "Integer"},
        },
        "required": ["ParentArn"],
    },
    "ListGizmosResponse": {
        "type": "structure",
        "members": {
            "ParentArn": {"shape": "String"},
            "Items": {"shape": "GizmoSummaryList"},
            "NextToken": {"shape": "String"},
        },
    },
    "GizmoSummaryList": {"type": "list", "member": {"shape": "GizmoSummary"}},
    "GizmoSummary": {
        "type": "structure",
        "members": {"GizmoId": {"shape": "String"}, "Label": {"shape": "String"}},
    },
    "String": {"type": "string"},
    "Integer": {"type": "integer"},
}

OPERATIONS = {
    "AddGizmo": {"input": {"shape": "AddGizmoRequest"}, "output": {"shape": "AddGizmoResponse"}},
    "GetGizmo": {"input": {"shape": "GetGizmoRequest"}, "output": {"shape": "GetGizmoResponse"}},
    "DeleteGizmo": {
        "input": {"shape": "DeleteGizmoRequest"},
        "output": {"shape": "DeleteGizmoResponse"},
    },
    "ListGizmos": {
        "input": {"shape": "ListGizmosRequest"},
        "output": {"shape": "ListGizmosResponse"},
    },
}


@pytest.fixture
def overrides():
    """Register the Gizmo overrides. The generator modules share these dict objects."""
    with (
        patch.dict(constants.CREATE_OPERATION_OVERRIDES, {"Gizmo": "AddGizmo"}),
        patch.dict(
            resources_codegen.GET_ALL_INPUT_ATTRIBUTES, {"Gizmo": {"ParentArn": "parent_arn"}}
        ),
    ):
        yield


@pytest.fixture
def codegen(overrides):
    """A ResourcesCodeGen over the Gizmo model, without running the generator."""
    generator = ResourcesCodeGen.__new__(ResourcesCodeGen)
    generator.operations = OPERATIONS
    generator.shapes = SHAPES
    # ShapesExtractor.__init__ writes shape_dag.py; the methods under test only read shapes.
    generator.shapes_extractor = ShapesExtractor.__new__(ShapesExtractor)
    generator.shapes_extractor.combined_shapes = SHAPES
    return generator


def _plan_row(resource_name):
    """Return the resource plan row of one resource for the Gizmo model."""
    plan = ResourcesExtractor().get_resource_plan()
    return plan[plan["resource_name"] == resource_name].iloc[0]


@pytest.fixture
def gizmo_model(tmp_path, monkeypatch):
    """Feed the Gizmo model to ResourcesExtractor, outside the source tree."""
    monkeypatch.chdir(tmp_path)  # the extractor writes resource_plan.csv to the cwd
    with (
        patch(
            "sagemaker.core.tools.resources_extractor.load_combined_shapes_data",
            return_value=SHAPES,
        ),
        patch(
            "sagemaker.core.tools.resources_extractor.load_combined_operations_data",
            return_value=OPERATIONS,
        ),
        patch(
            "sagemaker.core.tools.resources_extractor.load_additional_operations_data",
            return_value={},
        ),
    ):
        yield


class TestGetReadOperation:
    """A resource with Get<Resource> and no Describe<Resource> is read through Get<Resource>."""

    def test_read_operation_prefers_describe(self):
        """Describe<Resource> wins when both exist."""
        operations = {"DescribeEndpoint": {}, "GetEndpoint": {}}
        assert read_operation_name(operations, "Endpoint") == "DescribeEndpoint"

    def test_read_operation_falls_back_to_get(self):
        """Gizmo has only GetGizmo, so that is its read operation."""
        assert read_operation_name(OPERATIONS, "Gizmo") == "GetGizmo"

    def test_extractor_files_get_as_get_and_refresh(self, overrides, gizmo_model):
        """Get<Resource> backs get() and refresh(), as Describe<Resource> does."""
        row = _plan_row("Gizmo")

        assert "get" in row["class_methods"]
        assert "refresh" in row["object_methods"]

    def test_get_and_refresh_call_the_override(self, codegen):
        """get() and refresh() are generated against get_gizmo and its required identifiers."""
        get_method = codegen.generate_get_method("Gizmo")
        refresh_method = codegen.generate_refresh_method(
            "Gizmo", resource_attributes=["gizmo_id", "parent_arn", "label"]
        )

        assert "client.get_gizmo(**operation_input_args)" in get_method
        assert "parent_arn: StrPipeVar" in get_method
        assert "gizmo_id: StrPipeVar" in get_method
        assert "client.get_gizmo(**operation_input_args)" in refresh_method
        assert "'GizmoId': self.gizmo_id" in refresh_method.replace('"', "'")


class TestCreateOperationOverride:
    """CREATE_OPERATION_OVERRIDES routes an Add<Resource> operation to create()."""

    def test_extractor_files_the_override_as_create(self, overrides, gizmo_model):
        """The overriding operation becomes the create class method, with no add method."""
        row = _plan_row("Gizmo")

        assert "create" in row["class_methods"]
        assert "add" not in row["class_methods"]
        assert {"get", "get_all"} <= set(row["class_methods"])

    def test_without_an_override_add_stays_add(self, gizmo_model):
        """Resources without an entry keep the existing Add<Resource> handling."""
        row = _plan_row("Gizmo")

        assert "add" in row["class_methods"]
        assert "create" not in row["class_methods"]

    def test_create_operation_defaults_to_create_resource(self, codegen):
        """Without an override the create operation is Create<Resource>."""
        assert codegen._create_operation("Widget") == "CreateWidget"
        assert codegen._create_operation("Gizmo") == "AddGizmo"

    def test_create_method_calls_the_override_and_reads_back(self, codegen):
        """create() calls add_gizmo and hands off to get() with the response id."""
        method = codegen.generate_create_method("Gizmo", needs_defaults_decorator=False)

        assert "def create(" in method
        assert "client.add_gizmo(**operation_input_args)" in method
        assert "parent_arn=parent_arn" in method
        assert "gizmo_id=response['GizmoId']" in method.replace('"', "'")


class TestResourceNameAttribute:
    """RESOURCE_NAME_ATTRIBUTES sets the attribute get_name() returns."""

    def test_default_is_resource_name(self, codegen):
        """Without an entry get_name() looks for <resource>_name."""
        method = codegen.generate_get_name_method(resource_lower="widget", resource_name="Widget")

        assert "resource_name = 'widget_name'" in method

    def test_override_names_the_attribute(self, codegen):
        """With an entry get_name() looks for that attribute."""
        with patch.dict(constants.RESOURCE_NAME_ATTRIBUTES, {"Gizmo": "gizmo_id"}):
            method = codegen.generate_get_name_method(resource_lower="gizmo", resource_name="Gizmo")

        assert "resource_name = 'gizmo_id'" in method


class TestListSummariesMember:
    """_list_summaries_member picks the list member, not the first non-NextToken member."""

    def test_skips_scalar_members_before_the_list(self, codegen):
        """ListGizmos returns ParentArn before Items; Items holds the summaries."""
        key, member = codegen._list_summaries_member(SHAPES["ListGizmosResponse"]["members"])

        assert key == "Items"
        assert member["shape"] == "GizmoSummaryList"

    def test_first_member_when_there_is_no_list(self, codegen):
        """Without a list member the old behaviour, the first non-NextToken member, is kept."""
        key, _ = codegen._list_summaries_member(
            {"NextToken": {"shape": "String"}, "Only": {"shape": "String"}}
        )

        assert key == "Only"

    def test_only_next_token_is_a_clear_error(self, codegen):
        """A list output with nothing but NextToken fails with a message, not an IndexError."""
        with pytest.raises(ValueError, match="no summaries member"):
            codegen._list_summaries_member({"NextToken": {"shape": "String"}})

    def test_additional_list_method_uses_the_list_member(self, codegen):
        """Additional list methods pick Items too, not the ParentArn that precedes it."""
        method = Method(
            operation_name="ListGizmos",
            resource_name="Widget",
            method_name="list_gizmos",
            return_type="Gizmo",
            method_type=MethodType.CLASS.value,
            service_name="sagemaker",
            docstring_title=None,
        )
        code = codegen.generate_additional_get_all_method(method, resource_attributes=[])
        code = code.replace('"', "'")

        assert "summaries_key='Items'" in code
        assert "summary_name='GizmoSummary'" in code


class TestGetAllInputAttributes:
    """GET_ALL_INPUT_ATTRIBUTES copies list-request members onto listed objects."""

    def test_get_all_passes_the_request_member_as_extra_init_data(self, codegen):
        """get_all() is generated and seeds every listed object with the request's ParentArn."""
        method = codegen.generate_get_all_method("Gizmo").replace('"', "'")

        assert "def get_all(" in method
        assert "summaries_key='Items'" in method
        assert "extra_init_data={'parent_arn': parent_arn}" in method

    def test_unknown_request_member_is_refused(self, codegen):
        """A member that the list request does not carry is a configuration error."""
        with patch.dict(
            resources_codegen.GET_ALL_INPUT_ATTRIBUTES, {"Gizmo": {"Missing": "missing"}}
        ):
            with pytest.raises(KeyError, match="Missing"):
                codegen.generate_get_all_method("Gizmo")

    def test_without_an_entry_get_all_is_skipped(self, codegen):
        """Summaries lacking a required identifier still produce no get_all, as before."""
        with patch.dict(resources_codegen.GET_ALL_INPUT_ATTRIBUTES, {}, clear=True):
            assert codegen.generate_get_all_method("Gizmo") == ""
