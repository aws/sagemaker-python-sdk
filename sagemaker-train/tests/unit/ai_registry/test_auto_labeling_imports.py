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
"""Public import coverage for auto-labeling facade types."""

from __future__ import absolute_import

import sys


def test_auto_labeling_job_result_facade_is_exported_at_public_paths():
    from sagemaker.ai_registry import (  # pylint: disable=import-outside-toplevel
        LabelingJob as RegistryLabelingJob,
        LabelingResult as RegistryLabelingResult,
        LabelingUsage as RegistryLabelingUsage,
        submit_labeling as registry_submit_labeling,
    )
    from sagemaker.ai_registry.data_preparer import (  # pylint: disable=import-outside-toplevel
        LabelingJob as PreparerLabelingJob,
        LabelingResult as PreparerLabelingResult,
        LabelingUsage as PreparerLabelingUsage,
        submit_labeling as preparer_submit_labeling,
    )
    from sagemaker.ai_registry.data_preparer.auto_labeling import (  # pylint: disable=import-outside-toplevel
        LabelingJob,
        LabelingResult,
        LabelingUsage,
        submit_labeling,
    )

    assert RegistryLabelingJob is PreparerLabelingJob is LabelingJob
    assert RegistryLabelingResult is PreparerLabelingResult is LabelingResult
    assert RegistryLabelingUsage is PreparerLabelingUsage is LabelingUsage
    assert registry_submit_labeling is preparer_submit_labeling is submit_labeling


def test_public_facade_import_does_not_load_the_private_job_client():
    private_client = "sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.client"
    sys.modules.pop(private_client, None)

    from sagemaker.ai_registry import (  # pylint: disable=import-outside-toplevel
        LabelingJob,
        LabelingResult,
        LabelingUsage,
        submit_labeling,
    )
    from sagemaker.ai_registry.data_preparer import (  # pylint: disable=import-outside-toplevel
        LabelingJob as PreparerLabelingJob,
    )
    from sagemaker.ai_registry.data_preparer.auto_labeling import (  # pylint: disable=import-outside-toplevel
        LabelingJob as AutoLabelingJob,
    )
    from sagemaker.core.experimental import (
        is_experimental,
    )  # pylint: disable=import-outside-toplevel

    assert private_client not in sys.modules
    assert LabelingJob is PreparerLabelingJob is AutoLabelingJob
    assert all(
        is_experimental(symbol)
        for symbol in (LabelingJob, LabelingResult, LabelingUsage, submit_labeling)
    )
