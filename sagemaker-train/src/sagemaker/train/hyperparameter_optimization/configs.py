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
"""Typed config blocks for :class:`HyperparameterOptimizer`.

One class per block: a fine-tune config per technique, an evaluation config and a
budget config. Each class checks its own types and refuses unknown fields when it
is built. Formats (S3 URIs, ARNs), ranges and the rules that span blocks are
checked when the optimizer is built, still with no AWS call.

Every config error is raised as :class:`ConfigInvalid`, which lists all problems.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
)

from sagemaker.core.experimental import experimental

from sagemaker.train.hyperparameter_optimization import _config
from sagemaker.train.hyperparameter_optimization._config import ConfigInvalid, Problem
from sagemaker.train.hyperparameter_optimization._experimental import SINCE

__all__ = [
    "HyperparameterOptimizationBudgetConfig",
    "HyperparameterOptimizationDPOConfig",
    "HyperparameterOptimizationEvalConfig",
    "HyperparameterOptimizationRLAIFBuiltinConfig",
    "HyperparameterOptimizationRLAIFCustomPromptConfig",
    "HyperparameterOptimizationRLVRConfig",
    "HyperparameterOptimizationSFTConfig",
]


def problems_from_validation_error(exc: ValidationError, owner: str) -> List[Problem]:
    """One :class:`Problem` per Pydantic error, named ``<owner>.<field>``."""
    problems = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error.get("loc", ()))
        path = ".".join(part for part in (owner, field) if part) or "(root)"
        inner = (error.get("ctx") or {}).get("error")
        if isinstance(inner, ConfigInvalid):
            # A block given as a dict was built by its own constructor; name its
            # problems from here, not from the block's class.
            for problem in inner.problems:
                cls_name, _, rest = problem.path.partition(".")
                renamed = f"{path}.{rest}" if rest else path
                problems.append(
                    Problem(renamed, problem.rule, problem.message.replace(cls_name, path, 1))
                )
            continue
        if error.get("type") == "extra_forbidden":
            message = f"{path}: expected one of the known fields, got an unknown field"
        elif error.get("type") == "missing":
            message = f"{path}: required, got missing"
        elif error.get("type") == "value_error":
            message = f"{path}: {str(error.get('msg')).replace('Value error, ', '', 1)}"
        else:
            message = f"{path}: {error.get('msg')}, got {error.get('input')!r}"
        problems.append(Problem(path, "schema", message))
    return problems


class _ConfigBlock(BaseModel):
    """Unknown fields refused; every error raised as :class:`ConfigInvalid`."""

    model_config = ConfigDict(extra="forbid")

    def __init__(self, **data: Any):
        if type(self) is _FinetuneConfigBase:  # pylint: disable=unidiomatic-typecheck
            raise TypeError(
                "use the config class for a technique, such as "
                "HyperparameterOptimizationSFTConfig"
            )
        try:
            super().__init__(**data)
        except ValidationError as exc:
            raise ConfigInvalid(problems_from_validation_error(exc, type(self).__name__)) from None


# Fine-tune


class _FinetuneConfigBase(_ConfigBlock):
    """Fields every fine-tune technique shares. Not used on its own.

    Use :class:`HyperparameterOptimizationSFTConfig`,
    :class:`HyperparameterOptimizationDPOConfig`,
    :class:`HyperparameterOptimizationRLVRConfig`,
    :class:`HyperparameterOptimizationRLAIFBuiltinConfig` or
    :class:`HyperparameterOptimizationRLAIFCustomPromptConfig`.

    Attributes:
        model (str): A SageMaker Hub model id, for example
            ``"huggingface-llm-qwen2-5-7b-instruct"``.
        training_dataset (str): An S3 URI or a dataset ARN.
        s3_output_path (str): An S3 URI for the fine-tunes' output.
        model_package_group (Optional[str]): Where tuned models are registered. A
            group for the sweep is created when this is not set.
        accept_eula (bool): ``True`` accepts the base model's EULA. Required for Meta
            models and for scoring with an evaluation. Default ``False``.
    """

    #: The technique this class runs; set by each subclass.
    technique: ClassVar[Optional[str]] = None

    model: StrictStr
    training_dataset: StrictStr
    s3_output_path: StrictStr
    model_package_group: Optional[StrictStr] = None
    accept_eula: StrictBool = False

    def _job_fields(self) -> Dict[str, Any]:
        """The ``finetune`` block of the job's config."""
        fields: Dict[str, Any] = {
            "technique": self.technique,
            "base_model": self.model,
            "training_dataset": self.training_dataset,
            "s3_output_path": self.s3_output_path,
        }
        if self.model_package_group is not None:
            fields["model_package_group_name"] = self.model_package_group
        # The job accepts only the literal true; False means "not accepted".
        if self.accept_eula:
            fields["accept_eula"] = True
        return fields

    def _to_json(self) -> Dict[str, Any]:
        return {"technique": self.technique, **self.model_dump(exclude_none=True)}


@experimental(since=SINCE)
class HyperparameterOptimizationSFTConfig(_FinetuneConfigBase):
    """Supervised fine-tuning (LoRA). No fields beyond the shared ones.

    Tunes ``learning_rate``, ``lora_rank`` and ``max_epochs``.
    """

    technique: ClassVar[Optional[str]] = "sft"


@experimental(since=SINCE)
class HyperparameterOptimizationDPOConfig(_FinetuneConfigBase):
    """Direct preference optimization (LoRA). No fields beyond the shared ones.

    Tunes ``learning_rate``, ``lora_rank``, ``max_epochs`` and ``adam_beta``.
    """

    technique: ClassVar[Optional[str]] = "dpo"


@experimental(since=SINCE)
class HyperparameterOptimizationRLVRConfig(_FinetuneConfigBase):
    """Reinforcement learning with a verifiable reward function.

    Tunes ``learning_rate``, ``lora_rank``, ``max_epochs`` and ``kl_loss_coef``.

    Attributes:
        custom_reward_function (str): The reward function's SageMaker Hub ARN.
    """

    technique: ClassVar[Optional[str]] = "rlvr"

    custom_reward_function: StrictStr

    def _job_fields(self) -> Dict[str, Any]:
        return {**super()._job_fields(), "custom_reward_function": self.custom_reward_function}


@experimental(since=SINCE)
class HyperparameterOptimizationRLAIFBuiltinConfig(_FinetuneConfigBase):
    """Reinforcement learning from AI feedback, with a built-in judge prompt.

    Tunes ``learning_rate``, ``lora_rank``, ``max_epochs`` and ``kl_loss_coef``.

    Attributes:
        reward_model_id (str): The Amazon Bedrock judge model id.
        reward_prompt (str): One of ``"summarize"``, ``"faithfulness"``, ``"cot"`` or
            ``"evaluate"``.
    """

    technique: ClassVar[Optional[str]] = "rlaif_builtin"

    reward_model_id: StrictStr
    reward_prompt: StrictStr

    def _job_fields(self) -> Dict[str, Any]:
        return {
            **super()._job_fields(),
            "reward_model_id": self.reward_model_id,
            "reward_prompt": self.reward_prompt,
        }


@experimental(since=SINCE)
class HyperparameterOptimizationRLAIFCustomPromptConfig(_FinetuneConfigBase):
    """Reinforcement learning from AI feedback, with your own judge prompt.

    Tunes ``learning_rate``, ``lora_rank``, ``max_epochs`` and ``kl_loss_coef``.

    Attributes:
        reward_model_id (str): The Amazon Bedrock judge model id.
        reward_prompt (str): The ARN of your judge prompt in SageMaker Hub.
    """

    technique: ClassVar[Optional[str]] = "rlaif_custom_prompt"

    reward_model_id: StrictStr
    reward_prompt: StrictStr

    def _job_fields(self) -> Dict[str, Any]:
        return {
            **super()._job_fields(),
            "reward_model_id": self.reward_model_id,
            "reward_prompt": self.reward_prompt,
        }


#: technique -> class, for JSON input.
FINETUNE_CLASSES = {
    cls.technique: cls
    for cls in (
        HyperparameterOptimizationSFTConfig,
        HyperparameterOptimizationDPOConfig,
        HyperparameterOptimizationRLVRConfig,
        HyperparameterOptimizationRLAIFBuiltinConfig,
        HyperparameterOptimizationRLAIFCustomPromptConfig,
    )
}


def finetune_from_json(value: Any) -> _FinetuneConfigBase:
    """Build the fine-tune class its ``technique`` names."""
    if not isinstance(value, dict):
        raise ConfigInvalid(
            [Problem("finetune", "schema", f"finetune: expected an object, got {value!r}")]
        )
    fields = dict(value)
    technique = fields.pop("technique", None)
    cls = FINETUNE_CLASSES.get(technique)
    if cls is None:
        raise ConfigInvalid(
            [
                Problem(
                    "finetune.technique",
                    "schema",
                    f"finetune.technique: expected one of {sorted(FINETUNE_CLASSES)}, "
                    f"got {technique!r}",
                )
            ]
        )
    return _renamed(cls, fields, "finetune")


def _renamed(cls, fields: Dict[str, Any], path: str):
    """``cls(**fields)``, with problems named from ``path`` instead of the class."""
    try:
        return cls(**fields)
    except ConfigInvalid as exc:
        raise ConfigInvalid(
            [
                Problem(
                    problem.path.replace(cls.__name__, path, 1),
                    problem.rule,
                    problem.message.replace(cls.__name__, path, 1),
                )
                for problem in exc.problems
            ]
        ) from None


# Evaluation


@experimental(since=SINCE)
class HyperparameterOptimizationEvalConfig(_ConfigBlock):
    """Score each tuned model with an evaluation job.

    Pass it as ``evaluation=`` to :class:`HyperparameterOptimizer`; every sweep needs
    one. It also needs ``accept_eula=True`` on the fine-tune config.

    Each trial's evaluation is a
    :class:`~sagemaker.train.evaluate.GenAIEvaluator` built from these fields plus the
    trial's own model. Every field except ``objective_metric`` and ``maximize`` has
    the name and meaning of the ``GenAIEvaluator`` field it is passed to, and
    ``GenAIEvaluator`` checks its value. The sweep sets the rest of
    ``GenAIEvaluator``'s fields itself: ``model``, ``inference_provider``,
    ``input_model_package_arn``, ``endpoint_arn``, ``inference_component_name``,
    ``accept_eula``, ``job_name``, ``region``, ``endpoint_url``,
    ``sagemaker_session`` and ``tags``. Each evaluation job carries the optimizer's
    ``tags``.

    Attributes:
        evaluation_criteria (str): The criteria's SageMaker Hub ARN, in the form
            ``arn:aws:sagemaker:<region>:<account>:hub-content/<hub>/JsonDoc/<name>/<version>``,
            in the sweep's own account.
        dataset (str): An S3 URI for the evaluation dataset.
        s3_output_path (str): An S3 URI for the evaluation output.
        objective_metric (str): The metric, from the evaluation's scores, that ranks
            trials.
        maximize (bool): ``True`` when a higher ``objective_metric`` is better.
        sample_record_count (Optional[int]): Records to score, 1 to 50. Not set
            scores the whole dataset.
        judge_model (Optional[str]): The judge model, for criteria that use one.
        inference_params (Optional[Dict[str, str]]): Inference parameters for each
            tuned model while it is evaluated, such as ``{"max_tokens": "4096"}``.
        rag_configuration (Optional[Dict[str, Any]]): Retrieval from an Amazon
            Bedrock Knowledge Base for each tuned model while it is evaluated.
        kms_key_arn (Optional[str]): The KMS key that encrypts the evaluation output.
        mlflow_resource_arn (Optional[str]): The MLflow app the evaluations log to.
            Not set means the sweep's MLflow app.
        mlflow_experiment_name (Optional[str]): The MLflow experiment the evaluations
            log to. Not set means the service's default.
        mlflow_run_name_prefix (Optional[str]): A prefix for each evaluation's MLflow
            run name. Not set means the service's default.
        role (Optional[str]): The IAM role the evaluation jobs run as. Not set means
            the optimizer's role.
    """

    evaluation_criteria: StrictStr
    dataset: StrictStr
    s3_output_path: StrictStr
    objective_metric: StrictStr
    maximize: StrictBool
    sample_record_count: Optional[StrictInt] = None
    judge_model: Optional[StrictStr] = None
    inference_params: Optional[Dict[StrictStr, StrictStr]] = None
    rag_configuration: Optional[Dict[StrictStr, Any]] = None
    kms_key_arn: Optional[StrictStr] = None
    mlflow_resource_arn: Optional[StrictStr] = None
    mlflow_experiment_name: Optional[StrictStr] = None
    mlflow_run_name_prefix: Optional[StrictStr] = None
    role: Optional[StrictStr] = None

    def _job_fields(self) -> Dict[str, Any]:
        """The ``objective.eval`` block of the job's config, under the same names."""
        return self.model_dump(exclude_none=True)


# Budget


@experimental(since=SINCE)
class HyperparameterOptimizationBudgetConfig(_ConfigBlock):
    """How many trials to run, and how many at once.

    The sweep starts at most ``n_trials * (1 + max_retries_per_trial)`` fine-tunes.

    Attributes:
        n_trials (int): Trials to run, default 15. A trial stopped early counts as
            one, so fewer than ``n_trials`` may score.
        max_concurrent_trials (int): Fine-tunes running at once, 1 to 8, default 3.
        max_retries_per_trial (int): Retries after a failed fine-tune, default 2.
    """

    n_trials: StrictInt = _config.DEFAULT_N_TRIALS
    max_concurrent_trials: StrictInt = _config.DEFAULT_MAX_CONCURRENT_TRIALS
    max_retries_per_trial: StrictInt = _config.DEFAULT_MAX_RETRIES_PER_TRIAL

    def _job_fields(self) -> Dict[str, Any]:
        """The ``budget`` block of the job's config."""
        return self.model_dump()


# All arguments together


class SweepArguments(BaseModel):
    """Every argument of :class:`HyperparameterOptimizer` except the session.

    Also the shape of the JSON file :meth:`HyperparameterOptimizer.from_config_file`
    reads: the same names, with each config block as an object.
    """

    model_config = ConfigDict(extra="forbid")

    project_name: StrictStr
    finetune: _FinetuneConfigBase
    evaluation: HyperparameterOptimizationEvalConfig
    budget: Optional[HyperparameterOptimizationBudgetConfig] = None
    role: Optional[StrictStr] = None
    account_id: Optional[StrictStr] = None
    base_job_name: Optional[StrictStr] = None
    project_id: Optional[StrictStr] = None
    mlflow_resource_arn: Optional[StrictStr] = None
    mlflow_experiment_name: Optional[StrictStr] = None
    tags: Optional[List[Dict[StrictStr, StrictStr]]] = None

    @field_validator("finetune", mode="before")
    @classmethod
    def _a_technique_config(cls, value: Any) -> Any:
        if isinstance(value, _FinetuneConfigBase) and value.technique is not None:
            return value
        raise ValueError(
            "expected a technique config such as HyperparameterOptimizationSFTConfig, "
            f"got {type(value).__name__}"
        )

    @classmethod
    def build(cls, owner: str, fields: Dict[str, Any]) -> "SweepArguments":
        """Validate ``fields``; every problem raised as :class:`ConfigInvalid`."""
        try:
            arguments = cls.model_validate(fields)
        except ValidationError as exc:
            raise ConfigInvalid(problems_from_validation_error(exc, owner)) from None
        return arguments

    def to_json(self) -> Dict[str, Any]:
        """The JSON file shape: unset values left out."""
        out: Dict[str, Any] = {"project_name": self.project_name}
        out["finetune"] = self.finetune._to_json()  # pylint: disable=protected-access
        out["evaluation"] = self.evaluation.model_dump(exclude_none=True)
        if self.budget is not None:
            out["budget"] = self.budget.model_dump()
        for name in (
            "role",
            "account_id",
            "base_job_name",
            "project_id",
            "mlflow_resource_arn",
            "mlflow_experiment_name",
            "tags",
        ):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out

    def job_config(
        self,
        region: str,
        endpoint_url: str,
        account_id: str,
        role: str,
        mlflow_resource_arn: Optional[str],
    ) -> Dict[str, Any]:
        """The config the sweep job runs from, in the job's own key names."""
        # pylint: disable=protected-access
        project: Dict[str, Any] = {
            "name": self.project_name,
            "sweep_label": self.base_job_name or self.project_name,
            "mlflow_experiment_name": self.mlflow_experiment_name or self.project_name,
        }
        if self.project_id is not None:
            project["sagemaker_project_id"] = self.project_id
        if mlflow_resource_arn is not None:
            project["mlflow_app_arn"] = mlflow_resource_arn
        data: Dict[str, Any] = {
            "aws": {
                "region": region,
                "endpoint_url": endpoint_url,
                "account_id": account_id,
                "role_arn": role,
            },
            "project": project,
            "finetune": self.finetune._job_fields(),
            "objective": {"source": "eval_score", "eval": self.evaluation._job_fields()},
            "budget": self.budget._job_fields() if self.budget is not None else {},
        }
        if self.tags:
            data["tags"] = [dict(tag) for tag in self.tags]
        return data
