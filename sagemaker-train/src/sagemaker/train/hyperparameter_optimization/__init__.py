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
"""Hyperparameter optimization for serverless fine-tunes (experimental).

``HyperparameterOptimizer.optimize()`` starts a Bayesian sweep as a SageMaker
Processing job and returns a ``HyperparameterOptimizationRun``.

Only the public surface is imported here. The sweep's own modules (``_sweep``,
``_optimizer_adapter`` and the rest) run inside the job and need ``syne-tune``,
which is not installed with this package.
"""

from __future__ import absolute_import

from sagemaker.train.hyperparameter_optimization._config import ConfigError, ConfigInvalid
from sagemaker.train.hyperparameter_optimization.configs import (
    HyperparameterOptimizationBudgetConfig,
    HyperparameterOptimizationDPOConfig,
    HyperparameterOptimizationEvalConfig,
    HyperparameterOptimizationRLAIFBuiltinConfig,
    HyperparameterOptimizationRLAIFCustomPromptConfig,
    HyperparameterOptimizationRLVRConfig,
    HyperparameterOptimizationSFTConfig,
)
from sagemaker.train.hyperparameter_optimization.optimizer import (
    HyperparameterOptimizer,
    SweepAlreadyRunning,
)
from sagemaker.train.hyperparameter_optimization.run import HyperparameterOptimizationRun

__all__ = [
    "ConfigError",
    "ConfigInvalid",
    "HyperparameterOptimizationBudgetConfig",
    "HyperparameterOptimizationDPOConfig",
    "HyperparameterOptimizationEvalConfig",
    "HyperparameterOptimizationRLAIFBuiltinConfig",
    "HyperparameterOptimizationRLAIFCustomPromptConfig",
    "HyperparameterOptimizationRLVRConfig",
    "HyperparameterOptimizationRun",
    "HyperparameterOptimizationSFTConfig",
    "HyperparameterOptimizer",
    "SweepAlreadyRunning",
]
