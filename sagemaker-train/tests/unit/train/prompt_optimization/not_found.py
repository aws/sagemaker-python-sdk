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
"""Shared test helper: the error SageMaker raises for a missing resource."""

from botocore.exceptions import ClientError


def not_found_error(what="endpoint", code="ValidationException"):
    return ClientError(
        {"Error": {"Code": code, "Message": "Could not find %s 'x'." % what}}, "Describe"
    )
