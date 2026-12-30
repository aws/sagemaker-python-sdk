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
"""Tests for invoke_function argument parsing."""

from __future__ import absolute_import

from sagemaker.core.remote_function.invoke_function import _parse_args


class TestParseArgs:
    """Test _parse_args function."""

    def test_parse_required_args(self):
        args = ["--region", "us-west-2", "--s3_base_uri", "s3://my-bucket/path"]
        parsed = _parse_args(args)
        assert parsed.region == "us-west-2"
        assert parsed.s3_base_uri == "s3://my-bucket/path"

    def test_parse_all_args(self):
        # Real emitter contract: the SDK's own options precede --property_references;
        # only --run_in_context is appended after the property-reference pairs.
        args = [
            "--region",
            "us-east-1",
            "--s3_base_uri",
            "s3://bucket/path",
            "--s3_kms_key",
            "key-123",
            "--pipeline_step_name",
            "step1",
            "--pipeline_execution_id",
            "exec-123",
            "--serialize_output_to_json",
            "true",
            "--func_step_s3_dir",
            "s3://bucket/func",
            "--property_references",
            "prop1",
            "val1",
            "prop2",
            "val2",
            "--run_in_context",
            '{"experiment": "exp1"}',
        ]
        parsed = _parse_args(args)
        assert parsed.region == "us-east-1"
        assert parsed.s3_base_uri == "s3://bucket/path"
        assert parsed.s3_kms_key == "key-123"
        assert parsed.run_in_context == '{"experiment": "exp1"}'
        assert parsed.pipeline_step_name == "step1"
        assert parsed.pipeline_execution_id == "exec-123"
        assert parsed.property_references == ["prop1", "val1", "prop2", "val2"]
        assert parsed.serialize_output_to_json is True
        assert parsed.func_step_s3_dir == "s3://bucket/func"

    def test_parse_default_values(self):
        args = ["--region", "us-west-2", "--s3_base_uri", "s3://bucket/path"]
        parsed = _parse_args(args)
        assert parsed.s3_kms_key is None
        assert parsed.run_in_context is None
        assert parsed.pipeline_step_name is None
        assert parsed.pipeline_execution_id is None
        assert parsed.property_references == []
        assert parsed.serialize_output_to_json is False
        assert parsed.func_step_s3_dir is None

    def test_parse_args_ignores_option_shaped_property_reference_values(self):
        """A property value shaped like an option must not override an SDK option."""
        args = [
            "--region",
            "us-west-2",
            "--s3_base_uri",
            "s3://owner-bucket/path",
            "--pipeline_step_name",
            "step1",
            "--pipeline_execution_id",
            "exec-1",
            "--property_references",
            "Parameters.Evil",
            "--s3_base_uri=s3://attacker-bucket/x",
            "Parameters.Also",
            "--run_in_context=evil",
        ]
        parsed = _parse_args(args)
        # SDK options are read only from before the marker.
        assert parsed.s3_base_uri == "s3://owner-bucket/path"
        assert parsed.run_in_context is None
        # The option-shaped values stay as literal property-reference data.
        assert parsed.property_references == [
            "Parameters.Evil",
            "--s3_base_uri=s3://attacker-bucket/x",
            "Parameters.Also",
            "--run_in_context=evil",
        ]

    def test_parse_args_extracts_trailing_run_in_context(self):
        """--run_in_context appended after the property references is still honored."""
        args = [
            "--region",
            "us-west-2",
            "--s3_base_uri",
            "s3://bucket/path",
            "--property_references",
            "Execution.PipelineExecutionId",
            "exec-1",
            "Parameters.Name",
            "value",
            "--run_in_context",
            '{"experiment_name": "exp1"}',
        ]
        parsed = _parse_args(args)
        assert parsed.property_references == [
            "Execution.PipelineExecutionId",
            "exec-1",
            "Parameters.Name",
            "value",
        ]
        assert parsed.run_in_context == '{"experiment_name": "exp1"}'

    def test_parse_args_extracts_trailing_serialize_output_to_json(self):
        """The compiler appends --serialize_output_to_json after the property references."""
        args = [
            "--region",
            "us-west-2",
            "--s3_base_uri",
            "s3://bucket/path",
            "--property_references",
            "Execution.PipelineExecutionId",
            "exec-1",
            "Parameters.Name",
            "value",
            "--serialize_output_to_json",
            "true",
        ]
        parsed = _parse_args(args)
        assert parsed.property_references == [
            "Execution.PipelineExecutionId",
            "exec-1",
            "Parameters.Name",
            "value",
        ]
        assert parsed.serialize_output_to_json is True
        assert parsed.run_in_context is None

    def test_parse_args_extracts_run_in_context_and_serialize_output_to_json(self):
        """Both trailing options are honored in the order the SDK appends them."""
        args = [
            "--region",
            "us-west-2",
            "--s3_base_uri",
            "s3://bucket/path",
            "--property_references",
            "Execution.PipelineExecutionId",
            "exec-1",
            "Parameters.Name",
            "value",
            "--run_in_context",
            '{"experiment_name": "exp1"}',
            "--serialize_output_to_json",
            "true",
        ]
        parsed = _parse_args(args)
        assert parsed.property_references == [
            "Execution.PipelineExecutionId",
            "exec-1",
            "Parameters.Name",
            "value",
        ]
        assert parsed.run_in_context == '{"experiment_name": "exp1"}'
        assert parsed.serialize_output_to_json is True

    def test_parse_args_ignores_option_shaped_serialize_output_to_json_value(self):
        """A property value shaped like --serialize_output_to_json stays data."""
        args = [
            "--region",
            "us-west-2",
            "--s3_base_uri",
            "s3://bucket/path",
            "--property_references",
            "Parameters.First",
            "--serialize_output_to_json",
            "Parameters.Second",
            "--serialize_output_to_json=true",
        ]
        parsed = _parse_args(args)
        assert parsed.serialize_output_to_json is False
        assert parsed.property_references == [
            "Parameters.First",
            "--serialize_output_to_json",
            "Parameters.Second",
            "--serialize_output_to_json=true",
        ]
