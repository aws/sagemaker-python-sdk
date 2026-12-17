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
"""RunContext: the mutable object the submit side and each pipeline step build and fill.

The submit side (``PromptOptimizer.build_run``) fills it with the run's inputs; each
pipeline step rebuilds it in its container from ``config.json`` (``job_mode.RunConfig``)
and the ``--in-*`` values its upstream steps pass, so no field crosses a step boundary
except through those files and parameters.
"""

from __future__ import absolute_import

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .prompt_template import PromptTemplate
from .target import TargetRef

EVAL_KEYS = ("initial", "optimized")  # every prompt that can get an eval job

# Decoding (D1): a value the caller set goes to APO, the pre-flight and the eval
# jobs; ``None`` (unset) keeps these defaults.
DEFAULT_TEMPERATURE = 0.0  # APO and the pre-flight when temperature is unset
PREFLIGHT_MAX_TOKENS = 16  # the pre-flight's cap when max_tokens is unset


def apo_temperature(ctx) -> float:
    """The temperature sent to APO and the pre-flight: the caller's, else 0."""
    value = getattr(ctx, "temperature", None)
    return DEFAULT_TEMPERATURE if value is None else float(value)


def preflight_max_tokens(ctx) -> int:
    """The pre-flight's ``max_tokens``: the caller's, else 16."""
    value = getattr(ctx, "max_tokens", None)
    return PREFLIGHT_MAX_TOKENS if value is None else int(value)


def eval_inference_params(ctx) -> Dict[str, str]:
    """``GenAIEvaluator`` ``inference_params`` for the eval jobs.

    Only what the caller set, as strings (unset => no key, so the model default applies).
    """
    params: Dict[str, str] = {}
    if getattr(ctx, "max_tokens", None) is not None:
        params["max_tokens"] = str(int(ctx.max_tokens))
    if getattr(ctx, "temperature", None) is not None:
        params["temperature"] = str(float(ctx.temperature))
    return params


@dataclass
class RunContext:
    """Inputs set at ``optimize_prompt`` plus everything the steps produce."""

    # --- inputs ---
    project_name: str
    model: str
    prompt: Optional[PromptTemplate] = None  # None => resolved at PREPARING_DATA (2.2 baseline)
    endpoint_name: Optional[str] = None
    inference_component: Optional[str] = None
    target_probe: Optional[Any] = None  # injected TargetProbe (Stub default; D7 pre-flight)
    # Decoding (D1). None = the caller did not set it: see ``apo_temperature`` etc.
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    region: Optional[str] = None
    s3_base: Optional[str] = None
    account: Optional[str] = None  # resolved from STS by Project; None offline
    role: Optional[str] = None  # execution role (pipeline steps / grader Lambda deploy)
    offline: bool = False  # True => stub backends, no AWS calls
    apo_mock: bool = False  # True => the optimize step is the mock (optimized==initial)
    apo_endpoint_url: Optional[str] = None  # Bedrock control plane for APO (None => prod)
    # The run's SageMaker plane (SDK setup's URL); None => the default client, which
    # follows AWS_ENDPOINT_URL_SAGEMAKER. Every SageMaker resource of the run goes here.
    sagemaker_endpoint_url: Optional[str] = None
    # The caller's SageMaker Session (D10): client-side boto3 clients come from its
    # boto_session (aws_clients). Never serialized; None in step containers.
    sagemaker_session: Optional[Any] = field(default=None, repr=False, compare=False)
    # --- the run is one pipeline execution (design 5.2) ---
    execution_arn: Optional[str] = None
    pipeline_version_id: Optional[Any] = None
    # --- option A: deploy the target from a JumpStart model (target_deploy) ---
    deploy_instance_type: Optional[str] = None  # None => the JumpStart config's default
    deploy_config_name: Optional[str] = None  # None => the top-ranked inference config
    deploy_role: Optional[str] = None  # the endpoint Model's execution role (None => role)
    deploy_accept_eula: bool = False  # accept a gated model's license
    # Backup instance types, in priority order (InstancePools), for capacity errors.
    deploy_fallback_instance_types: List[str] = field(default_factory=list)
    deploy_provision_timeout_s: Optional[int] = None  # 300-3600; None => SageMaker's default
    deploy_spec: Optional[Dict[str, Any]] = None  # resolved at start(), carried to steps

    # --- gen-2 eval inputs (Decision 6) ---
    evaluation_criteria: Optional[str] = None  # criteria hub-content ARN (authored upstream)
    eval_role_arn: Optional[str] = None  # Role B: the gen-2 eval job's execution role
    mlflow_resource_arn: Optional[str] = None  # mlflow-app ARN -> MLflow run -> leaderboard
    leaderboard_arn: Optional[str] = None  # where the row lands (provenance tag)
    project_id: Optional[str] = None  # project-id provenance tag
    eval_judge_model: Optional[str] = None  # judge model id for a judge criteria
    eval_primary_metric: Optional[str] = None  # which _scores.json metric is "quality"
    eval_sample_record_count: Optional[int] = None  # cap rows (smoke); None => full held-out set
    # Which prompts get an eval job: both (default), only "optimized"
    # (compare_with_initial_prompt=False) or none (no evaluation).
    eval_keys: List[str] = field(default_factory=lambda: list(EVAL_KEYS))
    # False: keep the endpoint the run deploys (no Release step; sweep and stop() skip it).
    cleanup_after_run: bool = True
    # task as an s3:// APO input file (S15): Prepare checks and copies it as is.
    apo_input_file: Optional[str] = None
    # The caller's tags (S17), beside sagemaker:project-id, on every resource of the run.
    tags: List[Dict[str, str]] = field(default_factory=list)

    # --- produced by phases ---
    dataset_version: Optional[str] = None  # PREPARING_DATA
    heldout_version: Optional[str] = None  # PREPARING_DATA
    target_ref: Optional[TargetRef] = None  # PROVISIONING_TARGET
    grader_arn: Optional[str] = None  # OPTIMIZING (Decision 5 bridge)
    apo_input_s3: Optional[str] = None  # OPTIMIZING
    apo_job_arn: Optional[str] = None  # OPTIMIZING
    apo_output_s3: Optional[str] = None  # OPTIMIZING
    initial_prompt_version_arn: Optional[str] = None  # PUBLISHING
    optimized_prompt_version_arn: Optional[str] = None  # PUBLISHING
    responses_s3: Dict[str, str] = field(default_factory=dict)  # EVALUATING
    eval_job_arns: Dict[str, str] = field(default_factory=dict)  # EVALUATING
    scores: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # EVALUATING
    winner_key: Optional[str] = None  # load_results: the better-scoring prompt

    # --- optimize results ---
    optimized_template: Optional[str] = None  # APO winner template
    apo_scores: Dict[str, Any] = field(default_factory=dict)  # APO before/after metrics

    # --- dataset (PREPARING_DATA) ---
    dataset_source: Optional[Any] = None  # injected DatasetSource (InlineDatasetSource default)
    dataset_registrar: Optional[Any] = None  # injected DatasetRegistrar (Stub default; 2.2)
    prompt_variable: str = "query"  # dataset column bound to the template's variable
    reference_field: str = "response"  # dataset column holding the gold answer
    apo_samples: List[Dict[str, Any]] = field(default_factory=list)  # APO evaluationSamples
    heldout_rows: List[Dict[str, Any]] = field(default_factory=list)  # held-out rows for scoring

    # --- grader (OPTIMIZING, Decision 5) ---
    grader_spec: Optional[Any] = None  # GraderSpec describing the project evaluator
    grader_bridge: Optional[Any] = None  # injected GraderBridge (offline default)
    grader_fields: Dict[str, Any] = field(default_factory=dict)  # APO grader fields

    # --- prompt publishing ---
    prompt_store: Optional[Any] = None  # injected PromptStore (Stub default)

    # --- run identity + grader (set by api / the prep step) ---
    run_id: Optional[str] = None  # unique per run; scopes Lambda name, S3 keys, prompt names
    grader_lambda_owned: bool = False  # True when a grader Lambda was deployed for this run
