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
"""Tests for optimize_prompt (the run builder behind PromptOptimizer.build_run).

Offline-only so no AWS is touched: offline=True skips the real-backend builder,
so every seam stays unset (the phases fall back to their stubs).
"""

from sagemaker.train.prompt_optimization.api import optimize_prompt
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate

PROMPT = "Answer: {{query}}"


def test_offline_builds_no_real_backends():
    ctx = optimize_prompt("p", "m", prompt=PROMPT, offline=True).context
    assert ctx.prompt_store is None
    assert ctx.target_probe is None
    assert ctx.dataset_registrar is None


def test_string_prompt_is_wrapped():
    ctx = optimize_prompt("p", "m", prompt=PROMPT, offline=True).context
    assert isinstance(ctx.prompt, PromptTemplate)


def test_apo_mock_selects_the_mock_optimize_step():
    run = optimize_prompt("p", "m", prompt=PROMPT, offline=True, apo_mock=True)
    assert run.context.apo_mock is True
    assert run._orchestrator.optimize_step == "mock"
