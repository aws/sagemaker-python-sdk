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
"""Unit tests for the identifier aliases of sagemaker.core.tools.resources_codegen."""

from __future__ import absolute_import

from unittest.mock import patch

import pytest

from sagemaker.core.tools import constants
from sagemaker.core.tools.resources_codegen import ResourcesCodeGen
from sagemaker.core.tools.resources_extractor import ResourcesExtractor
from sagemaker.core.tools.shapes_extractor import ShapesExtractor

SHAPES = {
    "CreateWidgetRequest": {
        "type": "structure",
        "members": {
            "WidgetName": {"shape": "String"},
            "RoleArn": {"shape": "String"},
            "Tags": {"shape": "TagList"},
        },
        "required": ["WidgetName", "RoleArn"],
    },
    "CreateWidgetResponse": {"type": "structure", "members": {"WidgetArn": {"shape": "String"}}},
    "GetWidgetRequest": {
        "type": "structure",
        "members": {"WidgetNameOrArn": {"shape": "String"}},
        "required": ["WidgetNameOrArn"],
    },
    "GetWidgetResponse": {
        "type": "structure",
        "members": {
            "WidgetArn": {"shape": "String"},
            "WidgetName": {"shape": "String"},
            "RoleArn": {"shape": "String"},
            "Status": {"shape": "WidgetStatus"},
            "StatusReason": {"shape": "String"},
        },
    },
    "WidgetStatus": {
        "type": "string",
        "enum": ["Creating", "Active", "Deleting", "Failed", "DeleteFailed"],
    },
    "UpdateWidgetRequest": {
        "type": "structure",
        "members": {
            "WidgetNameOrArn": {"shape": "String"},
            "RoleArn": {"shape": "String"},
            "Enabled": {"shape": "Boolean"},
        },
        "required": ["WidgetNameOrArn"],
    },
    "UpdateWidgetResponse": {"type": "structure", "members": {"WidgetArn": {"shape": "String"}}},
    "DeleteWidgetRequest": {
        "type": "structure",
        "members": {"WidgetNameOrArn": {"shape": "String"}},
        "required": ["WidgetNameOrArn"],
    },
    "DeleteWidgetResponse": {"type": "structure", "members": {}},
    "ListWidgetsRequest": {
        "type": "structure",
        "members": {
            "TargetName": {"shape": "String"},
            "NextToken": {"shape": "String"},
            "MaxResults": {"shape": "Integer"},
        },
        "required": ["TargetName"],
    },
    "ListWidgetsResponse": {
        "type": "structure",
        "members": {
            "WidgetSummaries": {"shape": "WidgetSummaries"},
            "NextToken": {"shape": "String"},
        },
    },
    "WidgetSummaries": {"type": "list", "member": {"shape": "WidgetSummary"}},
    "WidgetSummary": {
        "type": "structure",
        "members": {"WidgetArn": {"shape": "String"}, "Status": {"shape": "WidgetStatus"}},
    },
    "GetWidgetRunRequest": {
        "type": "structure",
        "members": {"WidgetNameOrArn": {"shape": "String"}, "RunId": {"shape": "String"}},
        "required": ["WidgetNameOrArn", "RunId"],
    },
    "TagList": {"type": "list", "member": {"shape": "Tag"}},
    "Tag": {
        "type": "structure",
        "members": {"Key": {"shape": "String"}, "Value": {"shape": "String"}},
        "required": ["Key", "Value"],
    },
    "String": {"type": "string"},
    "Boolean": {"type": "boolean"},
    "Integer": {"type": "integer"},
}

OPERATIONS = {
    "CreateWidget": {
        "input": {"shape": "CreateWidgetRequest"},
        "output": {"shape": "CreateWidgetResponse"},
    },
    "GetWidget": {"input": {"shape": "GetWidgetRequest"}, "output": {"shape": "GetWidgetResponse"}},
    "UpdateWidget": {
        "input": {"shape": "UpdateWidgetRequest"},
        "output": {"shape": "UpdateWidgetResponse"},
    },
    "DeleteWidget": {
        "input": {"shape": "DeleteWidgetRequest"},
        "output": {"shape": "DeleteWidgetResponse"},
    },
    "ListWidgets": {
        "input": {"shape": "ListWidgetsRequest"},
        "output": {"shape": "ListWidgetsResponse"},
    },
    "GetWidgetRun": {
        "input": {"shape": "GetWidgetRunRequest"},
        "output": {"shape": "GetWidgetResponse"},
    },
}

WIDGET_ATTRIBUTES = ["widget_arn", "widget_name", "role_arn", "status", "status_reason"]


@pytest.fixture
def codegen():
    """A ResourcesCodeGen over the Widget model, without running the generator."""
    generator = ResourcesCodeGen.__new__(ResourcesCodeGen)
    generator.operations = OPERATIONS
    generator.shapes = SHAPES
    # ShapesExtractor.__init__ writes shape_dag.py; the methods under test only read shapes.
    generator.shapes_extractor = ShapesExtractor.__new__(ShapesExtractor)
    generator.shapes_extractor.combined_shapes = SHAPES
    generator.shapes_extractor.qualified_shape_names = frozenset()
    with patch.dict(
        constants.RESOURCE_IDENTIFIER_ALIASES, {"Widget": {"WidgetNameOrArn": "WidgetArn"}}
    ):
        yield generator


class TestReadOperation:
    """Test _read_operation."""

    def test_get_fallback(self, codegen):
        """The read operation of a Get-only resource is Get<Resource>."""
        assert codegen._read_operation("Widget") == "GetWidget"

    def test_none_without_read_operation(self, codegen):
        """A resource with neither Describe nor Get has no read operation."""
        assert codegen._read_operation("Gadget") is None


class TestAliasedIdentifiers:
    """Test _aliased_identifiers."""

    def test_alias_whose_attribute_exists(self, codegen):
        """The alias maps the snake-case member to the snake-case attribute."""
        assert codegen._aliased_identifiers("Widget", WIDGET_ATTRIBUTES) == {
            "widget_name_or_arn": "widget_arn"
        }

    def test_alias_without_the_attribute_is_dropped(self, codegen):
        """An alias is inert when the resource lacks the attribute that supplies it."""
        assert codegen._aliased_identifiers("Widget", ["widget_name"]) == {}

    def test_resource_without_aliases(self, codegen):
        """Resources without aliases get an empty mapping."""
        assert codegen._aliased_identifiers("Gadget", WIDGET_ATTRIBUTES) == {}


class TestOperationInputArgs:
    """Object methods pass self.<attribute> for an aliased identifier."""

    def test_necessary_args_use_the_attribute(self, codegen):
        """refresh/delete-style methods read the identifier from the aliased attribute."""
        aliases = codegen._aliased_identifiers("Widget", WIDGET_ATTRIBUTES)

        args = codegen._generate_operation_input_necessary_args(
            OPERATIONS["GetWidget"], WIDGET_ATTRIBUTES, identifier_aliases=aliases
        )

        assert args.strip() == "'WidgetNameOrArn': self.widget_arn,"

    def test_necessary_args_alias_wins_over_exclude_list(self, codegen):
        """update() passes its exclude list as resource_attributes; the alias still applies."""
        aliases = codegen._aliased_identifiers("Widget", WIDGET_ATTRIBUTES)

        args = codegen._generate_operation_input_necessary_args(
            OPERATIONS["UpdateWidget"], ["widget_name_or_arn"], identifier_aliases=aliases
        )

        assert [line.strip() for line in args.strip().splitlines()] == [
            "'WidgetNameOrArn': self.widget_arn,",
            "'RoleArn': role_arn,",
            "'Enabled': enabled,",
        ]

    def test_updated_args_for_object_methods(self, codegen):
        """Additional object methods map the alias and keep their own parameters."""
        aliases = codegen._aliased_identifiers("Widget", WIDGET_ATTRIBUTES)

        args = codegen._generate_operation_input_args_updated(
            OPERATIONS["GetWidgetRun"], False, WIDGET_ATTRIBUTES, identifier_aliases=aliases
        )

        assert [line.strip() for line in args.strip().splitlines()] == [
            "'WidgetNameOrArn': self.widget_arn,",
            "'RunId': run_id,",
        ]

    def test_updated_args_without_aliases_are_unchanged(self, codegen):
        """Without an alias the member stays a plain parameter."""
        args = codegen._generate_operation_input_args_updated(
            OPERATIONS["GetWidgetRun"], False, WIDGET_ATTRIBUTES
        )

        assert [line.strip() for line in args.strip().splitlines()] == [
            "'WidgetNameOrArn': widget_name_or_arn,",
            "'RunId': run_id,",
        ]


class TestGetArgs:
    """create() reads an aliased identifier from the response member that supplies it."""

    def test_get_args_read_the_aliased_response_member(self, codegen):
        """The Get identifier that create() cannot pass through comes from the response."""
        get_args = codegen._generate_get_args("Widget", "CreateWidgetRequest")

        assert get_args == "widget_name_or_arn=response['WidgetArn']"


class TestGenerateResourceClassWithAlias:
    """The emitted class of an aliased Get-read resource, end to end through the generator."""

    @pytest.fixture
    def widget_class(self, codegen):
        """Source of the generated Widget class over the Widget model."""
        with (
            patch(
                "sagemaker.core.tools.resources_extractor.load_additional_operations_data"
            ) as additional,
            patch("pandas.DataFrame.to_csv"),
        ):
            additional.return_value = {}
            codegen.resources_extractor = ResourcesExtractor(
                combined_shapes=SHAPES, combined_operations=OPERATIONS
            )
        codegen.resource_methods = {}
        row = (
            codegen.resources_extractor.get_resource_plan().set_index("resource_name").loc["Widget"]
        )
        return codegen.generate_resource_class(
            resource_name="Widget",
            class_methods=row["class_methods"],
            object_methods=row["object_methods"],
            additional_methods=row["additional_methods"],
            raw_actions=row["raw_actions"],
            resource_status_chain=row["resource_status_chain"],
            resource_states=row["resource_states"],
        )

    def test_identifying_attribute_is_the_aliased_response_member(self, widget_class):
        """The ARN is the required attribute; the Get identifier is not an attribute at all."""
        assert "widget_arn: StrPipeVar" in widget_class
        assert "widget_name_or_arn:" not in widget_class.split("def get_name")[0]

    def test_object_methods_pass_the_attribute(self, widget_class):
        """refresh/update/delete send self.widget_arn and take no identifier parameter."""
        for method in ("refresh", "update", "delete"):
            body = widget_class.split(f"def {method}(")[1].split("\n    def ")[0]
            assert "'WidgetNameOrArn': self.widget_arn" in body, method
            assert "widget_name_or_arn" not in body.split('"""')[0], method

    def test_create_hands_off_to_get_with_the_response_arn(self, widget_class):
        """create() reads the ARN from the Create response and calls get() with it."""
        assert "widget_name_or_arn=response['WidgetArn']" in widget_class

    def test_get_takes_the_api_identifier(self, widget_class):
        """get() keeps the API's own parameter, which accepts a name or an ARN."""
        get_signature = widget_class.split("def get(")[1].split(")")[0]
        assert "widget_name_or_arn: StrPipeVar" in get_signature

    def test_waiters_use_status_reason(self, widget_class):
        """Both waiters exist and report StatusReason."""
        assert "def wait_for_status(" in widget_class
        assert "def wait_for_delete(" in widget_class
        assert widget_class.count("reason=self.status_reason") == 2


class TestAliasGuards:
    """Generation-time errors for alias configurations the generator cannot honor."""

    def test_start_or_stop_on_an_aliased_resource_is_refused(self, codegen):
        """start()/stop() do not consult the alias, so generating them is an error."""
        with pytest.raises(NotImplementedError, match="start/stop"):
            codegen.generate_resource_class(
                resource_name="Widget",
                class_methods=["create", "get"],
                object_methods=["refresh", "stop"],
                additional_methods=[],
                raw_actions=[],
                resource_status_chain=[],
                resource_states=[],
            )

    def test_alias_absent_from_the_create_response_is_refused(self, codegen):
        """create() could not hand off to get() without the aliased member in its response."""
        with patch.dict(
            constants.RESOURCE_IDENTIFIER_ALIASES, {"Widget": {"WidgetNameOrArn": "WidgetName"}}
        ):
            with pytest.raises(
                KeyError, match="WidgetName is not a member of the CreateWidget response"
            ):
                codegen._generate_get_args("Widget", "CreateWidgetRequest")


class TestFailureReason:
    """Test _get_failure_reason_ref."""

    def test_status_reason_is_a_failure_reason(self, codegen):
        """A StatusReason member supplies the reason of FailedStatusError."""
        assert codegen._get_failure_reason_ref("Widget") == "self.status_reason"
