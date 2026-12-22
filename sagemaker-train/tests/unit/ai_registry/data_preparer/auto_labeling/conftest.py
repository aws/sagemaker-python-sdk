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
"""The auto-labeling tests use the experimental options on purpose: hide their warning.

``test_experimental_marks.py`` checks the warning itself with ``pytest.warns``, which records
it whatever the filters say.
"""

from __future__ import absolute_import

import warnings

import pytest

from sagemaker.core.experimental import SageMakerExperimentalWarning


@pytest.fixture(autouse=True)
def _hide_experimental_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SageMakerExperimentalWarning)
        yield
