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
"""Helpers for building the SageMaker SDK user agent string.

Kept for existing imports. The implementation lives in :mod:`sagemaker.core.user_agent`,
so every SageMaker client the SDK creates sends the same
``lib/AWS-SageMaker-Python-SDK#<version>`` marker.
"""

from __future__ import absolute_import

from sagemaker.core.user_agent import (  # noqa: F401
    NOTEBOOK_METADATA_FILE,
    NOTEBOOK_PREFIX,
    SDK_PREFIX,
    SDK_VERSION,
    STUDIO_METADATA_FILE,
    STUDIO_PREFIX,
    get_created_by_user_agent_component,
    get_user_agent_extra_suffix,
    process_notebook_metadata_file,
    process_studio_metadata_file,
    register_created_by_user_agent,
    sanitize_user_agent_string_component,
)
