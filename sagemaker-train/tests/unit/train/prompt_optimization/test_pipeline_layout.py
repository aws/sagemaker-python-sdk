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
"""APO job names (review S1)."""

from __future__ import absolute_import


# --- APO job names (review S1) ------------------------------------------------ #


def test_apo_job_name_keeps_the_whole_run_id_for_a_long_project():
    from sagemaker.train.prompt_optimization.pipeline_layout import (
        APO_JOB_NAME_MAX,
        apo_job_base_name,
        apo_resubmit_name,
        is_apo_job_of,
        new_run_id,
    )

    project = "a-very-long-project-identifier-that-goes-on-and-on"
    one, two = new_run_id(), new_run_id()
    base1, base2 = apo_job_base_name(project, one), apo_job_base_name(project, two)
    assert base1.endswith("-" + one) and base2.endswith("-" + two) and base1 != base2
    resubmit = apo_resubmit_name(base1, "arn:aws:bedrock:us-west-2:1:apo-job/abcdefghijklmnop")
    assert resubmit == base1 + "-rabcdefghijkl"
    assert len(resubmit) <= APO_JOB_NAME_MAX
    assert is_apo_job_of(base1, base1) and is_apo_job_of(resubmit, base1)
    assert not is_apo_job_of(base2, base1)
    assert not is_apo_job_of(base1 + "-other-run", base1)


def test_apo_job_name_short_project_is_kept_whole():
    from sagemaker.train.prompt_optimization.pipeline_layout import apo_job_base_name

    assert apo_job_base_name("proj", "po-20261104-abcd1234") == "apo-proj-po-20261104-abcd1234"
    assert apo_job_base_name("my proj!", "r1") == "apo-my-proj-r1"
