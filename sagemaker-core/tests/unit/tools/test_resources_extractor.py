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
"""Unit tests for sagemaker.core.tools.resources_extractor module."""

from __future__ import absolute_import

from unittest.mock import patch

from sagemaker.core.tools.resources_extractor import ResourcesExtractor, read_operation_name


class TestResourcesExtractorInit:
    """Test ResourcesExtractor initialization."""

    @patch("sagemaker.core.tools.resources_extractor.load_combined_shapes_data")
    @patch("sagemaker.core.tools.resources_extractor.load_combined_operations_data")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_init_basic(self, mock_additional, mock_ops, mock_shapes):
        """Test basic initialization."""
        mock_shapes.return_value = {}
        mock_ops.return_value = {"CreateResource": {}}
        mock_additional.return_value = {}

        with patch.object(ResourcesExtractor, "_extract_resources_plan"):
            extractor = ResourcesExtractor()

        assert extractor.operations is not None
        assert extractor.shapes is not None

    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_init_with_custom_data(self, mock_additional):
        """Test initialization with custom data."""
        custom_shapes = {"Shape1": {}}
        custom_ops = {"Op1": {}}
        mock_additional.return_value = {}

        with patch.object(ResourcesExtractor, "_extract_resources_plan"):
            extractor = ResourcesExtractor(
                combined_shapes=custom_shapes, combined_operations=custom_ops
            )

        assert extractor.shapes == custom_shapes
        assert extractor.operations == custom_ops


class TestFilterAdditionalOperations:
    """Test _filter_additional_operations method."""

    @patch("sagemaker.core.tools.resources_extractor.load_combined_shapes_data")
    @patch("sagemaker.core.tools.resources_extractor.load_combined_operations_data")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_filter_additional_operations(self, mock_additional, mock_ops, mock_shapes):
        """Test filtering additional operations."""
        mock_shapes.return_value = {}
        mock_ops.return_value = {"DescribeClusterNode": {}}
        mock_additional.return_value = {
            "Cluster": {
                "DescribeClusterNode": {"method_name": "describe_node", "return_type": "NodeInfo"}
            }
        }

        extractor = ResourcesExtractor()

        assert "Cluster" in extractor.resources
        assert "Cluster" in extractor.resource_methods


class TestFilterActionsForResources:
    """Test _filter_actions_for_resources method."""

    @patch("sagemaker.core.tools.resources_extractor.load_combined_shapes_data")
    @patch("sagemaker.core.tools.resources_extractor.load_combined_operations_data")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_filter_actions_for_resources_basic(self, mock_additional, mock_ops, mock_shapes):
        """Test filtering actions for resources."""
        mock_shapes.return_value = {
            "CreateModelInput": {"members": {}},
            "DescribeModelOutput": {"members": {}},
        }
        mock_ops.return_value = {
            "CreateModel": {"input": {"shape": "CreateModelInput"}},
            "DescribeModel": {"output": {"shape": "DescribeModelOutput"}},
            "DeleteModel": {},
            "ListModels": {},
        }
        mock_additional.return_value = {}

        extractor = ResourcesExtractor()

        assert "Model" in extractor.resource_actions
        assert len(extractor.resource_actions["Model"]) > 0


class TestExtractResourcesPlan:
    """Test _extract_resources_plan method."""

    @patch("sagemaker.core.tools.resources_extractor.load_combined_shapes_data")
    @patch("sagemaker.core.tools.resources_extractor.load_combined_operations_data")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_extract_resources_plan_creates_resources(self, mock_additional, mock_ops, mock_shapes):
        """Test that extract resources plan creates resources."""
        mock_shapes.return_value = {
            "CreateEndpointInput": {"members": {}},
            "DescribeEndpointOutput": {
                "members": {
                    "EndpointName": {"shape": "String"},
                    "EndpointStatus": {"shape": "EndpointStatus"},
                }
            },
            "EndpointStatus": {"type": "string", "enum": ["Creating", "InService", "Failed"]},
            "String": {"type": "string"},
        }
        mock_ops.return_value = {
            "CreateEndpoint": {"input": {"shape": "CreateEndpointInput"}},
            "DescribeEndpoint": {"output": {"shape": "DescribeEndpointOutput"}},
        }
        mock_additional.return_value = {}

        extractor = ResourcesExtractor()

        assert "Endpoint" in extractor.resources


class TestGetStatusChainAndStates:
    """Test get_status_chain_and_states method."""

    @patch("sagemaker.core.tools.resources_extractor.load_combined_shapes_data")
    @patch("sagemaker.core.tools.resources_extractor.load_combined_operations_data")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_get_status_chain_and_states_basic(self, mock_additional, mock_ops, mock_shapes):
        """Test getting status chain and states."""
        mock_shapes.return_value = {
            "DescribeEndpointOutput": {
                "members": {
                    "EndpointName": {"shape": "String"},
                    "EndpointStatus": {"shape": "EndpointStatus"},
                }
            },
            "EndpointStatus": {"type": "string", "enum": ["Creating", "InService", "Failed"]},
            "String": {"type": "string"},
        }
        mock_ops.return_value = {
            "DescribeEndpoint": {"output": {"shape": "DescribeEndpointOutput"}}
        }
        mock_additional.return_value = {}

        extractor = ResourcesExtractor()
        status_chain, states = extractor.get_status_chain_and_states("Endpoint")

        assert len(status_chain) > 0
        assert len(states) > 0

    @patch("sagemaker.core.tools.resources_extractor.load_combined_shapes_data")
    @patch("sagemaker.core.tools.resources_extractor.load_combined_operations_data")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_get_status_chain_and_states_nested(self, mock_additional, mock_ops, mock_shapes):
        """Test getting nested status chain."""
        mock_ops.return_value = {
            "DescribeResource": {"output": {"shape": "DescribeResourceOutput"}}
        }
        mock_shapes.return_value = {
            "DescribeResourceOutput": {"members": {"Resource": {"shape": "ResourceInfo"}}},
            "ResourceInfo": {"members": {"Status": {"shape": "ResourceStatus"}}},
            "ResourceStatus": {"type": "string", "enum": ["Active", "Inactive"]},
        }
        mock_additional.return_value = {}

        extractor = ResourcesExtractor()
        status_chain, states = extractor.get_status_chain_and_states("Resource")

        assert len(status_chain) > 0


class TestGetResourceMethods:
    """Test get_resource_methods method."""

    @patch("sagemaker.core.tools.resources_extractor.load_combined_shapes_data")
    @patch("sagemaker.core.tools.resources_extractor.load_combined_operations_data")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_get_resource_methods(self, mock_additional, mock_ops, mock_shapes):
        """Test getting resource methods."""
        mock_shapes.return_value = {}
        mock_ops.return_value = {"DescribeClusterNode": {}}
        mock_additional.return_value = {
            "Cluster": {
                "DescribeClusterNode": {"method_name": "describe_node", "return_type": "NodeInfo"}
            }
        }

        extractor = ResourcesExtractor()
        result = extractor.get_resource_methods()

        assert isinstance(result, dict)
        assert "Cluster" in result


GET_READ_SHAPES = {
    "CreateWidgetRequest": {
        "members": {"WidgetName": {"shape": "String"}},
        "required": ["WidgetName"],
    },
    "CreateWidgetResponse": {"members": {"WidgetArn": {"shape": "String"}}},
    "GetWidgetRequest": {
        "members": {"WidgetNameOrArn": {"shape": "String"}},
        "required": ["WidgetNameOrArn"],
    },
    "GetWidgetResponse": {
        "members": {
            "WidgetArn": {"shape": "String"},
            "WidgetName": {"shape": "String"},
            "Status": {"shape": "WidgetStatus"},
            "StatusReason": {"shape": "String"},
        }
    },
    "WidgetStatus": {
        "type": "string",
        "enum": ["Creating", "Active", "Deleting", "Failed", "DeleteFailed"],
    },
    "UpdateWidgetRequest": {
        "members": {"WidgetNameOrArn": {"shape": "String"}, "Enabled": {"shape": "Boolean"}},
        "required": ["WidgetNameOrArn"],
    },
    "UpdateWidgetResponse": {"members": {"WidgetArn": {"shape": "String"}}},
    "DeleteWidgetRequest": {
        "members": {"WidgetNameOrArn": {"shape": "String"}},
        "required": ["WidgetNameOrArn"],
    },
    "DeleteWidgetResponse": {"members": {}},
    "ListWidgetsRequest": {"members": {"NextToken": {"shape": "String"}}},
    "ListWidgetsResponse": {"members": {"WidgetSummaries": {"shape": "WidgetSummaries"}}},
    "WidgetSummaries": {"type": "list", "member": {"shape": "WidgetSummary"}},
    "WidgetSummary": {"members": {"WidgetArn": {"shape": "String"}}},
    "String": {"type": "string"},
    "Boolean": {"type": "boolean"},
}

GET_READ_OPERATIONS = {
    "CreateWidget": {
        "input": {"shape": "CreateWidgetRequest"},
        "output": {"shape": "CreateWidgetResponse"},
    },
    "GetWidget": {
        "input": {"shape": "GetWidgetRequest"},
        "output": {"shape": "GetWidgetResponse"},
    },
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
}


class TestReadOperationName:
    """Test read_operation_name: Describe<Resource> first, Get<Resource> as the fallback."""

    def test_describe_is_preferred(self):
        """Describe<Resource> wins when both exist."""
        operations = {"DescribeWidget": {}, "GetWidget": {}}
        assert read_operation_name(operations, "Widget") == "DescribeWidget"

    def test_get_is_the_fallback(self):
        """Get<Resource> is used when there is no Describe<Resource>."""
        assert read_operation_name({"GetWidget": {}}, "Widget") == "GetWidget"

    def test_exact_name_only(self):
        """Operations that merely start with Get and contain the resource name do not count."""
        operations = {"GetWidgetPolicy": {}, "GetOtherWidget": {}}
        assert read_operation_name(operations, "Widget") is None


class TestGetReadResource:
    """A resource whose read operation is Get<Resource> gets the Describe-style methods."""

    @patch("pandas.DataFrame.to_csv")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_plan_row(self, mock_additional, _to_csv):
        """The plan carries get/refresh/waiters and the status chain of the Get response."""
        mock_additional.return_value = {}

        extractor = ResourcesExtractor(
            combined_shapes=GET_READ_SHAPES, combined_operations=GET_READ_OPERATIONS
        )
        row = extractor.get_resource_plan().set_index("resource_name").loc["Widget"]

        assert row["class_methods"] == ["create", "get", "get_all"]
        assert row["object_methods"] == [
            "delete",
            "refresh",
            "update",
            "wait_for_delete",
            "wait_for_status",
        ]
        assert row["resource_status_chain"] == [{"name": "Status", "shape_name": "WidgetStatus"}]
        assert "DeleteFailed" in row["resource_states"]
        assert extractor.actions == set()

    @patch("pandas.DataFrame.to_csv")
    @patch("sagemaker.core.tools.resources_extractor.load_additional_operations_data")
    def test_status_chain_reads_the_get_response(self, mock_additional, _to_csv):
        """get_status_chain_and_states resolves the Get operation."""
        mock_additional.return_value = {}

        extractor = ResourcesExtractor(
            combined_shapes=GET_READ_SHAPES, combined_operations=GET_READ_OPERATIONS
        )
        status_chain, states = extractor.get_status_chain_and_states("Widget")

        assert status_chain == [{"name": "Status", "shape_name": "WidgetStatus"}]
        assert states == ["Creating", "Active", "Deleting", "Failed", "DeleteFailed"]
