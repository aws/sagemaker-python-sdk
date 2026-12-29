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
"""Constants used in the code_generator modules."""

import os

CLASS_METHODS = set(["create", "add", "register", "import", "list", "get"])
OBJECT_METHODS = set(
    ["refresh", "delete", "update", "start", "stop", "deregister", "wait", "wait_for_status"]
)

TERMINAL_STATES = set(["Completed", "Stopped", "Deleted", "Failed", "Succeeded", "Cancelled"])

RESOURCE_WITH_LOGS = set(["TrainingJob", "ProcessingJob", "TransformJob"])

DEFAULT_TIMEOUT_MESSAGE = "Increase the timeout and try again."
RESOURCE_TIMEOUT_MESSAGES = {
    "TrainingJob": "Your training job is still running. Call .refresh() to check its current status.",
}

CONFIGURABLE_ATTRIBUTE_SUBSTRINGS = [
    "kms",
    "s3",
    "subnet",
    "tags",
    "role",
    "security_group",
]

BASIC_JSON_TYPES_TO_PYTHON_TYPES = {
    "string": "StrPipeVar",
    "integer": "int",
    "boolean": "bool",
    "long": "int",
    "float": "float",
    "map": "dict",
    "double": "float",
    "list": "list",
    "timestamp": "datetime.datetime",
    "blob": "Any",
}

BASIC_RETURN_TYPES = {"str", "int", "bool", "float", "datetime.datetime"}

SHAPE_DAG_FILE_PATH = os.getcwd() + "/src/sagemaker/core/utils/code_injection/shape_dag.py"

# Shape names that a resource class of the same name shadows inside resources.py.
# resources.py star-imports the shapes, then later defines ``class Tag(Base)`` (the
# ListTags resource). An unqualified ``Tag`` annotation written before that class means
# the shape only while annotations are evaluated eagerly; Python 3.14 evaluates them
# lazily (PEP 649), so it resolves to the resource class and rejects shape instances
# (issue #6554). Resource codegen emits these names as ``shapes.<Name>``. Other shared
# names (Device, Workteam, ...) are only referenced after their resource class, so they
# already resolve to the resource class on every Python version and are left alone.
RESOURCE_SHADOWED_SHAPE_NAMES = frozenset({"Tag"})
PYTHON_TYPES_TO_BASIC_JSON_TYPES = {
    "str": "string",
    "StrPipeVar": "string",
    "int": "integer",
    "IntPipeVar": "integer",
    "bool": "boolean",
    "float": "double",
    "datetime.datetime": "timestamp",
}

LICENCES_STRING = """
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
"""

LOGGER_STRING = """logger = get_textual_rich_logger(__name__)

"""

# TODO: The file name should be injected, we should update it to be more generic
ADDITIONAL_OPERATION_FILE_PATH = (
    os.getcwd() + "/src/sagemaker/core/tools/additional_operations.json"
)

# Get the package root directory (sagemaker-core/)
# When installed, __file__ points to site-packages, so we need to find the actual source/sample location
_PACKAGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))

SERVICE_JSON_FILE_PATH = os.path.join(_PACKAGE_ROOT, "sample/sagemaker/2017-07-24/service-2.json")
RUNTIME_SERVICE_JSON_FILE_PATH = os.path.join(
    _PACKAGE_ROOT, "sample/sagemaker-runtime/2017-05-13/service-2.json"
)
FEATURE_STORE_SERVICE_JSON_FILE_PATH = os.path.join(
    _PACKAGE_ROOT, "sample/sagemaker-featurestore-runtime/2020-07-01/service-2.json"
)
METRICS_SERVICE_JSON_FILE_PATH = os.path.join(
    _PACKAGE_ROOT, "sample/sagemaker-metrics/2022-09-30/service-2.json"
)

GENERATED_CLASSES_LOCATION = os.getcwd() + "/src/sagemaker/core"
UTILS_CODEGEN_FILE_NAME = "utils.py"
INTELLIGENT_DEFAULTS_HELPER_CODEGEN_FILE_NAME = "intelligent_defaults_helper.py"

RESOURCES_CODEGEN_FILE_NAME = "resources.py"

SHAPES_CODEGEN_FILE_NAME = "shapes.py"
SHAPES_CODEGEN_OUTPUT_DIR = os.getcwd() + "/src/sagemaker/core/shapes"

CONFIG_SCHEMA_FILE_NAME = "config_schema.py"

API_COVERAGE_JSON_FILE_PATH = os.getcwd() + "/src/sagemaker/core/tools/api_coverage.json"

# Resources whose create() is backed by an operation not named Create<Resource>.
# Key: resource name, Value: the operation that creates it. create() calls that operation and
# reads the resource back with its read operation, like any Create<Resource>. Without an entry,
# Add<Resource> is filed as a bare "add" class method and no method is generated for it.
CREATE_OPERATION_OVERRIDES = {
    "Candidate": "AddCandidate",
}

# Resources whose identifying attribute is not <resource>_name, for get_name().
# Key: resource name, Value: the snake_case attribute get_name() returns. A candidate has no
# name, only the server-generated candidate_id; without an entry get_name() logs an error and
# returns None (delete() logs "Deleting Candidate - None").
RESOURCE_NAME_ATTRIBUTES = {
    "Candidate": "candidate_id",
}

# Members that the service model marks as required but the API returns as optional.
# E.g. DescribeInferenceComponent returns empty ComputeResourceRequirements for adapter ICs.
REQUIRED_TO_OPTIONAL_OVERRIDES = {
    "InferenceComponentComputeResourceRequirements": ["MinMemoryRequiredInMb"],
    # ModelPackageName is not applicable to versioned model packages (group-based).
    # ModelPackageSecurityConfig.KmsKeyId is absent when no KMS key is configured.
    "DescribeModelPackageOutput": ["ModelPackageName"],
    "ModelPackageSecurityConfig": ["KmsKeyId"],
    # S3Uri is optional when ModelDataSource references escrow-managed artifacts (RMP).
    "S3ModelDataSource": ["S3Uri"],
    # DescribeEndpoint omits DataCaptureConfig.KmsKeyId when data capture is enabled
    # without a customer-managed KMS key (S3 default encryption is used instead).
    "DataCaptureConfigSummary": ["KmsKeyId"],
}

# Resources whose read operation names the resource by a member its response does not carry
# (GetModelMonitorConfig takes ModelMonitorConfigNameOrArn and returns ModelMonitorConfigArn).
# Key: resource name, Value: dict of that input member -> the response member that supplies it.
# The generator then treats the response member as the identifying attribute: create() reads
# it from the response, get_all() finds it in the summaries, and refresh/update/delete and the
# resource's additional object methods pass it where the input member is required.
RESOURCE_IDENTIFIER_ALIASES = {
    "ModelMonitorConfig": {"ModelMonitorConfigNameOrArn": "ModelMonitorConfigArn"},
}

# Members where the generated primitive type should be replaced with a PipelineVariable
# Key: shape name, Value: dict of member name -> replacement type.
PIPE_VAR_OVERRIDES = {
    "ResourceConfig": {
        "InstanceCount": "IntPipeVar",
        "VolumeSizeInGB": "IntPipeVar",
        "KeepAlivePeriodInSeconds": "IntPipeVar",
        "SelectedInstanceCount": "IntPipeVar",
    },
    "InstancePreference": {
        "InstanceCount": "IntPipeVar",
    },
    "ProcessingClusterConfig": {
        "InstanceCount": "IntPipeVar",
        "SelectedInstanceCount": "IntPipeVar",
    },
    "ProcessingInstancePreference": {
        "InstanceCount": "IntPipeVar",
    },
    "TransformResources": {
        "InstanceCount": "IntPipeVar",
    },
    # RandomSeed accepts a pipeline variable (e.g. a ParameterInteger) so tuning pipelines
    # can parameterize reproducibility (issue #5614 / #6171).
    "HyperParameterTuningJobConfig": {
        "RandomSeed": "IntPipeVar",
    },
}
