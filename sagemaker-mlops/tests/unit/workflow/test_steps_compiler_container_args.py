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
"""Container arguments emitted for a function step must parse back in invoke_function."""

from __future__ import absolute_import

from unittest.mock import Mock

import pytest

from sagemaker.core.remote_function.invoke_function import _parse_args
from sagemaker.mlops.workflow._steps_compiler import CompiledStep, StepsCompiler


def _compiled_function_step(container_args):
    return CompiledStep(
        {
            "Name": "Producer",
            "Type": "Training",
            "Arguments": {"AlgorithmSpecification": {"ContainerArguments": container_args}},
        }
    )


@pytest.mark.parametrize("run_in_context", [None, '{"experiment_name": "exp1"}'])
def test_serialize_output_to_json_flag_set_by_compiler_is_parsed(run_in_context):
    # Same layout as job.py: SDK options, the marker, the property-reference pairs,
    # then an optional --run_in_context.
    container_args = [
        "--region",
        "us-west-2",
        "--s3_base_uri",
        "s3://bucket/path",
        "--pipeline_step_name",
        "Producer",
        "--property_references",
        "Execution.PipelineExecutionId",
        "exec-1",
        "Parameters.Name",
        "--serialize_output_to_json=false",
    ]
    if run_in_context:
        container_args += ["--run_in_context", run_in_context]
    step = _compiled_function_step(container_args)

    compiler = StepsCompiler(pipeline_name="P", sagemaker_session=Mock(), steps=[])
    compiler._steps_need_json_serialization.add("Producer")
    compiler._set_serialize_output_to_json_flag([step])

    parsed = _parse_args(step.arguments["AlgorithmSpecification"]["ContainerArguments"])

    assert parsed.serialize_output_to_json is True
    assert parsed.run_in_context == run_in_context
    assert parsed.property_references == [
        "Execution.PipelineExecutionId",
        "exec-1",
        "Parameters.Name",
        "--serialize_output_to_json=false",
    ]
