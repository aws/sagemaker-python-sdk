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
"""Prompt optimization for models a SageMaker project can hold.

A run is one execution of the project's SageMaker pipeline (``PipelineOrchestrator``);
``PromptOptimizer.optimize()`` upserts the pipeline, starts the execution and returns a
``PromptOptimizationRun``.

Public surface:
    The contract API: PromptOptimizer, PromptOptimizationCandidate,
    PromptOptimizationTask, Grader, PromptOptimizationEvalConfig;
    PromptTemplate, PromptOptimizationRun, PromptOptimizationResults,
    RunStatus, TargetRef, EndpointSource, PipelineOrchestrator.

Nothing here imports ``sagemaker.*`` at module load; the real backend calls are
deferred into the function bodies that make them, so the package stays light and
testable.
"""

from __future__ import absolute_import

from .candidate import PromptOptimizationCandidate
from .evaluation_config import PromptOptimizationEvalConfig
from .grader import Grader
from .optimizer import PromptOptimizer
from .task import PromptOptimizationTask
from .apo_backend import (
    APOBackend,
    BedrockAPOBackend,
    EchoAPOBackend,
    OptimizeResult,
)
from .context import RunContext
from .dataset_source import (
    DatasetSource,
    DatasetRegistrar,
    InlineDatasetSource,
    PreparedData,
    PreSplitDatasetSource,
    RegistryDatasetRegistrar,
    StubDatasetRegistrar,
    dataset_source_from_config,
    rows_to_apo_samples,
)
from .grader_bridge import (
    BedrockLambdaDeployer,
    GraderBridge,
    GraderConfig,
    GraderSpec,
    LambdaDeployer,
    StubLambdaDeployer,
    build_wrapper_source,
    check_judge_spec,
    grader_spec_from_evaluator,
    is_apo_judge_model,
)
from .evaluation import GenAIEvaluationJob, normalize_scores, render_and_upload
from .prompt_store import BedrockPromptStore, PromptStore, StubPromptStore
from .manifest import RunManifest, RunStatus
from .orchestrator import Orchestrator, PipelineOrchestrator
from .prompt_template import PromptTemplate, resolve_baseline_prompt
from .results import PromptOptimizationResults
from .run import PromptOptimizationFailed, PromptOptimizationRun
from .job_mode import RunConfig
from .target import EndpointSource, TargetRef
from .target_probe import (
    PreflightReason,
    ProbeResult,
    SageMakerTargetProbe,
    StubTargetProbe,
    TargetProbe,
)

__all__ = [
    "PromptOptimizer",
    "PromptOptimizationCandidate",
    "PromptOptimizationTask",
    "PromptOptimizationEvalConfig",
    "Grader",
    "APOBackend",
    "BedrockAPOBackend",
    "EchoAPOBackend",
    "OptimizeResult",
    "DatasetSource",
    "DatasetRegistrar",
    "InlineDatasetSource",
    "PreparedData",
    "PreSplitDatasetSource",
    "RegistryDatasetRegistrar",
    "StubDatasetRegistrar",
    "dataset_source_from_config",
    "rows_to_apo_samples",
    "GraderBridge",
    "GraderSpec",
    "GraderConfig",
    "LambdaDeployer",
    "StubLambdaDeployer",
    "BedrockLambdaDeployer",
    "build_wrapper_source",
    "grader_spec_from_evaluator",
    "check_judge_spec",
    "is_apo_judge_model",
    "GenAIEvaluationJob",
    "normalize_scores",
    "render_and_upload",
    "PromptStore",
    "StubPromptStore",
    "BedrockPromptStore",
    "PromptTemplate",
    "resolve_baseline_prompt",
    "PromptOptimizationRun",
    "PromptOptimizationFailed",
    "PromptOptimizationResults",
    "RunContext",
    "RunManifest",
    "RunStatus",
    "TargetRef",
    "EndpointSource",
    "TargetProbe",
    "StubTargetProbe",
    "SageMakerTargetProbe",
    "PreflightReason",
    "ProbeResult",
    "Orchestrator",
    "PipelineOrchestrator",
    "RunConfig",
]
