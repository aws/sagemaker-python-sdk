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
"""What a pipeline step container needs to rebuild its run.

``RunConfig`` is the plain-data serialization of a run's inputs, staged as
``config.json`` next to the code; each step's ``job_runner`` reads it and rebuilds
the ``RunContext`` (live backend clients are rebuilt in the container, not
serialized). ``default_step_image`` and ``step_environment`` give the steps their
image and environment.
"""

from __future__ import absolute_import

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# The step containers run the staged package with the stdlib plus a pip-installed
# boto3, so any image with python3 >= 3.8, pip, bash and tar works. The default is
# the SageMaker scikit-learn processing image: SageMaker publishes it in every
# commercial region, every account can pull it, and it ships Python 3.12.
STEP_IMAGE_FRAMEWORK = "sklearn"
STEP_IMAGE_VERSION = "1.4-2-py312"


def default_step_image(region: str, instance_type: str = "ml.m5.large") -> str:
    """The region's SageMaker-owned image the run's step containers use by default."""
    from sagemaker.core import image_uris

    try:
        return image_uris.retrieve(
            STEP_IMAGE_FRAMEWORK,
            region=region,
            version=STEP_IMAGE_VERSION,
            instance_type=instance_type,
        )
    except Exception as exc:  # noqa: BLE001 -- name the fix, keep the cause
        raise ValueError(
            "[PySDK Error] could not resolve the default step image (%s %s) in %s; pass "
            "image_uri= to the orchestrator: %r"
            % (STEP_IMAGE_FRAMEWORK, STEP_IMAGE_VERSION, region, exc)
        )


def step_environment(region: str, sagemaker_endpoint_url: Optional[str] = None) -> Dict[str, str]:
    """Environment for a step container: the region, plus the caller's SageMaker plane.

    The steps' SageMaker calls (the held-out eval jobs, Hub reads) use the default
    client. Passing the plane the caller used (``sagemaker_endpoint_url``, else the
    caller's ``AWS_ENDPOINT_URL_SAGEMAKER``) keeps them next to the project's
    criteria, MLflow app and leaderboard. Nothing is added on the prod plane.
    """
    import os

    env = {"AWS_DEFAULT_REGION": region}
    plane = sagemaker_endpoint_url or os.environ.get("AWS_ENDPOINT_URL_SAGEMAKER")
    if plane:
        env["AWS_ENDPOINT_URL_SAGEMAKER"] = plane
    return env


@dataclass
class RunConfig:
    """Plain-data inputs a pipeline step needs to rebuild the run's context."""

    project_name: str
    model: str
    prompt_template: Optional[str]
    # Always None now: the run state is the execution, its step metadata and
    # summary.json (design 5.5). The field stays so a config.json written by an
    # earlier SDK version (which carried a manifest path) still loads.
    manifest_s3: Optional[str] = None
    prompt_variable: str = "query"
    reference_field: str = "response"
    dataset: Dict[str, Any] = field(default_factory=lambda: {"kind": "inline", "rows": []})
    grader: Optional[Dict[str, Any]] = None  # the caller's GraderSpec, as given
    region: Optional[str] = None
    s3_base: Optional[str] = None
    role: Optional[str] = None
    account: Optional[str] = None
    max_tokens: Optional[int] = None  # None => unset (D1)
    temperature: Optional[float] = None
    endpoint: Optional[str] = None
    inference_component: Optional[str] = None
    run_id: Optional[str] = None
    offline: bool = False
    apo_mock: bool = False
    apo_endpoint_url: Optional[str] = None
    deploy_instance_type: Optional[str] = None
    deploy_config_name: Optional[str] = None
    deploy_role: Optional[str] = None
    deploy_accept_eula: bool = False
    deploy_fallback_instance_types: List[str] = field(default_factory=list)
    deploy_provision_timeout_s: Optional[int] = None
    deploy_spec: Optional[Dict[str, Any]] = None  # resolved on the submit side
    evaluation_criteria: Optional[str] = None
    eval_role_arn: Optional[str] = None
    mlflow_resource_arn: Optional[str] = None
    leaderboard_arn: Optional[str] = None
    project_id: Optional[str] = None
    eval_judge_model: Optional[str] = None
    eval_primary_metric: Optional[str] = None
    eval_sample_record_count: Optional[int] = None
    eval_keys: List[str] = field(default_factory=lambda: ["initial", "optimized"])
    cleanup_after_run: bool = True
    apo_input_file: Optional[str] = None
    tags: List[Dict[str, str]] = field(default_factory=list)
    sagemaker_endpoint_url: Optional[str] = None  # the run's SageMaker plane

    @classmethod
    def from_ctx(
        cls, ctx, manifest_path: Optional[str] = None, role: Optional[str] = None
    ) -> "RunConfig":
        """Build a ``RunConfig`` from a run context."""
        from .dataset_source import InlineDatasetSource

        source = ctx.dataset_source or InlineDatasetSource([])
        dataset = (
            source.to_config() if hasattr(source, "to_config") else {"kind": "inline", "rows": []}
        )
        grader = asdict(ctx.grader_spec) if ctx.grader_spec is not None else None
        return cls(
            project_name=ctx.project_name,
            model=ctx.model,
            prompt_template=ctx.prompt.template if ctx.prompt else None,
            manifest_s3=manifest_path,
            prompt_variable=ctx.prompt_variable,
            reference_field=getattr(ctx, "reference_field", "response"),
            dataset=dataset,
            grader=grader,
            region=ctx.region,
            s3_base=ctx.s3_base,
            role=role if role is not None else getattr(ctx, "role", None),
            account=ctx.account,
            max_tokens=ctx.max_tokens,
            temperature=ctx.temperature,
            endpoint=ctx.endpoint_name,
            inference_component=ctx.inference_component,
            run_id=ctx.run_id,
            offline=getattr(ctx, "offline", False),
            apo_mock=getattr(ctx, "apo_mock", False),
            apo_endpoint_url=getattr(ctx, "apo_endpoint_url", None),
            deploy_instance_type=getattr(ctx, "deploy_instance_type", None),
            deploy_config_name=getattr(ctx, "deploy_config_name", None),
            deploy_role=getattr(ctx, "deploy_role", None),
            deploy_accept_eula=getattr(ctx, "deploy_accept_eula", False),
            deploy_fallback_instance_types=list(
                getattr(ctx, "deploy_fallback_instance_types", None) or []
            ),
            deploy_provision_timeout_s=getattr(ctx, "deploy_provision_timeout_s", None),
            deploy_spec=getattr(ctx, "deploy_spec", None),
            evaluation_criteria=ctx.evaluation_criteria,
            eval_role_arn=ctx.eval_role_arn,
            mlflow_resource_arn=ctx.mlflow_resource_arn,
            leaderboard_arn=ctx.leaderboard_arn,
            project_id=ctx.project_id,
            eval_judge_model=ctx.eval_judge_model,
            eval_primary_metric=ctx.eval_primary_metric,
            eval_sample_record_count=ctx.eval_sample_record_count,
            eval_keys=list(getattr(ctx, "eval_keys", ["initial", "optimized"])),
            cleanup_after_run=getattr(ctx, "cleanup_after_run", True),
            apo_input_file=getattr(ctx, "apo_input_file", None),
            tags=[dict(t) for t in getattr(ctx, "tags", None) or []],
            sagemaker_endpoint_url=getattr(ctx, "sagemaker_endpoint_url", None),
        )

    def to_json(self) -> str:
        """Serialize this config to a JSON string."""
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "RunConfig":
        """Build a ``RunConfig`` from the JSON that ``to_json`` writes."""
        return cls(**json.loads(text))

    def grader_spec(self):
        """Rebuild the GraderSpec from the serialized grader fields, if any."""
        if not self.grader:
            return None
        from .grader_bridge import GraderSpec

        return GraderSpec(**self.grader)

    def dataset_source(self):
        """Rebuild the dataset source from this config's ``dataset`` entry."""
        from .dataset_source import dataset_source_from_config

        return dataset_source_from_config(self.dataset)
