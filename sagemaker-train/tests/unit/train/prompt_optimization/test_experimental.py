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
"""The prompt-optimization public API is marked experimental."""

import os
import subprocess
import sys
import warnings

import pytest

from sagemaker.core.experimental import SageMakerExperimentalWarning, list_experimental
from sagemaker.train.prompt_optimization import (
    Grader,
    PromptOptimizationResults,
    PromptOptimizationRun,
    PromptTemplate,
)
from sagemaker.train.prompt_optimization._experimental import SINCE

PUBLIC = [
    "sagemaker.train.prompt_optimization.optimizer.PromptOptimizer",
    "sagemaker.train.prompt_optimization.candidate.PromptOptimizationCandidate",
    "sagemaker.train.prompt_optimization.task.PromptOptimizationTask",
    "sagemaker.train.prompt_optimization.grader.Grader",
    "sagemaker.train.prompt_optimization.evaluation_config.PromptOptimizationEvalConfig",
]
# Built by the SDK for the caller: documented as experimental, but they do not warn.
SDK_BUILT = [PromptOptimizationRun, PromptOptimizationResults, PromptTemplate]


def test_every_user_built_class_is_listed_with_its_release():
    listed = {k: v for k, v in list_experimental().items() if ".prompt_optimization." in k}
    assert sorted(listed) == sorted(PUBLIC)
    assert all(info.since == SINCE == "3.31.0" for info in listed.values())


def test_building_a_user_class_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SageMakerExperimentalWarning)
        Grader(rubric="Score 1 if right.")
    assert any(issubclass(w.category, SageMakerExperimentalWarning) for w in caught)


def test_sdk_built_objects_do_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SageMakerExperimentalWarning)
        PromptTemplate("Solve it. {{query}}")
    assert not [w for w in caught if issubclass(w.category, SageMakerExperimentalWarning)]


@pytest.mark.parametrize("cls", SDK_BUILT, ids=lambda c: c.__name__)
def test_sdk_built_classes_still_say_experimental(cls):
    assert "**Experimental** (added in %s)" % SINCE in cls.__doc__


@pytest.mark.parametrize("module", ["job_runner", "prompt_template", "run"])
def test_the_step_container_imports_without_the_sdk(tmp_path, module):
    """The step container has no sagemaker: the marker must fall back to a no-op."""
    pkg = os.path.dirname(sys.modules["sagemaker.train.prompt_optimization"].__file__)
    code = (
        "import sys, types\n"
        "sys.modules['sagemaker'] = None\n"  # importing sagemaker.* now raises ImportError
        "p = types.ModuleType('smtrain'); p.__path__ = [%r]; sys.modules['smtrain'] = p\n"
        "import importlib\n"
        "importlib.import_module('smtrain.prompt_optimization.%s')\n"
    ) % (os.path.dirname(pkg), module)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
