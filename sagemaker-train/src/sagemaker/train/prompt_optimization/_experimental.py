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
"""The ``@experimental`` marker for the prompt-optimization public API.

The pipeline step container runs this package without the SDK installed (only
boto3), so a top-level ``sagemaker.core`` import would break every step. There the
marker is a no-op; in a user's process it is ``sagemaker.core.experimental``.
"""

from __future__ import absolute_import

# The release the prompt-optimization API first ships in.
SINCE = "3.31.0"

try:
    from sagemaker.core.experimental import experimental
except ImportError:  # step container: no sagemaker installed

    def experimental(*, since, note=None):  # noqa: D103 -- same signature, no-op
        del since, note
        return lambda obj: obj


__all__ = ["SINCE", "experimental"]
