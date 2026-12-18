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
"""Client-side checks for SyntheticDataGeneration (``DataPreparer.generate``).

    * :func:`check_spec` — a structural check of a spec before it is uploaded;
      returns a :class:`~sagemaker.ai_registry.data_preparer.sdg.spec.SpecCheckResult`.
      The layouts and rules are in :mod:`~sagemaker.ai_registry.data_preparer.sdg.spec`.
    * :data:`SUPPORTED_OUTPUT_FORMATS` — the 9 record formats the service's format
      detector recognises; the keys each allows are in
      :mod:`~sagemaker.ai_registry.data_preparer.sdg.formats`.

Code artifacts a job runs instead of a spec are checked with
:func:`sagemaker.ai_registry.data_preparer.code_lint.lint_job_code` (``kind="sdg"``).
The spec check also runs from the command line::

    python -m sagemaker.ai_registry.data_preparer.sdg.spec_check SPEC.md [--has-input-data|--no-input-data]
"""

from __future__ import absolute_import

from sagemaker.ai_registry.data_preparer.sdg.formats import SUPPORTED_OUTPUT_FORMATS  # noqa: F401
from sagemaker.ai_registry.data_preparer.sdg.spec import check_spec  # noqa: F401

# The operator, then the names a caller compares against.
__all__ = [
    # operators
    "check_spec",
    # constants
    "SUPPORTED_OUTPUT_FORMATS",
]
