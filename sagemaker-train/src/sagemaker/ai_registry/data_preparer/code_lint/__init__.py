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
"""Check job code before it is uploaded: SDG code artifacts and DT custom code.

    * :func:`lint_job_code` — the check; returns a
      :class:`~sagemaker.ai_registry.data_preparer.code_lint.lint.CodeLintResult`.
    * :func:`module_lists` — the module lists imports are checked against.

The rules and the report shape are documented in
:mod:`~sagemaker.ai_registry.data_preparer.code_lint.lint`. The same check runs
from the command line::

    python -m sagemaker.ai_registry.data_preparer.code_lint --kind sdg generation.py verifiers.py
    python -m sagemaker.ai_registry.data_preparer.code_lint --kind byoc transformer.py
    python -m sagemaker.ai_registry.data_preparer.code_lint --list-modules sdg
"""

from __future__ import absolute_import

from sagemaker.ai_registry.data_preparer.code_lint.lint import (  # noqa: F401
    KINDS,
    lint_job_code,
    module_lists,
)

# The operator, then the helper its callers need beside it, then the names a caller
# compares against.
__all__ = [
    # operators
    "lint_job_code",
    # helpers
    "module_lists",
    # constants
    "KINDS",
]
