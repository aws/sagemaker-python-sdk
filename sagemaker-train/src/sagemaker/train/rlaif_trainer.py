"""RLAIF (Reinforcement Learning from AI Feedback) trainer for SageMaker fine-tuning."""

from typing import Any, Callable, Dict, Optional, Union
import logging
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.common import TrainingType, CustomizationTechnique, JOB_TYPE
from sagemaker.core.resources import (
    TrainingJob,
    ModelPackageGroup,
    MlflowTrackingServer,
    ModelPackage,
)
from sagemaker.core.shapes import VpcConfig
from sagemaker.core.training.configs import TrainingJobCompute
from sagemaker.core.workflow.pipeline_capture import capture_training_request
from sagemaker.core.workflow.pipeline_context import PipelineSession, runnable_by_pipeline
from sagemaker.train.defaults import TrainDefaults
from sagemaker.train.utils import _get_unique_name, _get_jumpstart_tags
from sagemaker.train.common_utils.recipe_utils import _get_hub_content_metadata
from sagemaker.ai_registry.dataset import DataSet
from sagemaker.ai_registry.evaluator import Evaluator
from sagemaker.train.configs import StoppingCondition
from sagemaker.train.common_utils.finetune_utils import (
    _get_fine_tuning_options_and_model_arn,
    _validate_and_resolve_model_package_group,
    _extract_evaluator_arn,
    _resolve_model_and_name,
    _resolve_model_with_checkpoint,
    _create_input_data_config,
    _convert_input_data_to_channels,
    _create_output_config,
    _create_serverless_config,
    _create_mlflow_config,
    _create_model_package_config,
    _validate_eula_for_gated_model,
    _validate_hyperparameter_values,
)
from sagemaker.train.common_utils.data_utils import is_multimodal_data, validate_data_path_exists
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter, TelemetryParamType
from sagemaker.train.common_utils.telemetry_params import BASE_TRAINER_TELEMETRY_PARAMS
from sagemaker.core.telemetry.constants import Feature
from sagemaker.train.constants import get_sagemaker_hub_name, _ALLOWED_REWARD_MODEL_IDS

logger = logging.getLogger(__name__)


class RLAIFTrainer(BaseTrainer):
    """Class that performs Reinforcement Learning from AI Feedback (RLAIF) fine-tuning on foundation models.

    Example:

    .. code:: python

        from sagemaker.train import RLAIFTrainer
        from sagemaker.train.common import TrainingType

        trainer = RLAIFTrainer(
            model="meta-llama/Llama-2-7b-hf",
            training_type=TrainingType.LORA,
            model_package_group="my-model-group",
            reward_model_id="reward-model-id",
            reward_prompt="summarize",
            training_dataset="s3://bucket/rlaif_data.jsonl"
        )

        trainer.train()

        # Complete workflow: create -> wait -> get model package ARN
        trainer = RLAIFTrainer(
            model="meta-llama/Llama-2-7b-hf",
            model_package_group="my-rlaif-models",
            reward_model_id="reward-model-id",
            reward_prompt="summarize"
        )

        # Create training job (non-blocking)
        training_job = trainer.train(
            training_dataset="s3://bucket/rlaif_data.jsonl",
            wait=False
        )

        # Wait for completion
        training_job.wait()

        # Refresh job status
        training_job.refresh()

        # Get the fine-tuned model package ARN
        model_package_arn = training_job.output_model_package_arn

    Parameters:
        model (Union[str, ModelPackage]):
            The foundation model to fine-tune. Can be a model name string, model package ARN,
            or ModelPackage object.
        training_type (Union[TrainingType, str]):
            The fine-tuning approach. Valid values are TrainingType.LORA (default),
            TrainingType.FULL.
        model_package_group (Optional[Union[str, ModelPackageGroup]]):
            The model package group for storing the fine-tuned model. Can be a group name,
            ARN, or ModelPackageGroup object. Required when model is not a ModelPackage.
        reward_model_id (str):
            Bedrock model identifier for generating LLM feedback.
            Required for RLAIF training to provide reward signals.
        reward_prompt (Union[str, Evaluator]):
            The reward prompt or evaluator for AI feedback generation.
            Can be a prompt string or Evaluator object.
            For Builtin metric prompts refer:
            https://docs.aws.amazon.com/bedrock/latest/userguide/model-evaluation-metrics.html
        mlflow_resource_arn (Optional[Union[str, MlflowTrackingServer]]):
            The MLflow tracking server ARN for experiment tracking.
            If not specified, uses default MLflow experience.
            Serverful (SMTJ) compute: the job is linked to an MLflow run only when you also
            pass ``mlflow_experiment_id`` and ``mlflow_run_id`` of a run created in advance in
            this app. With the app and names alone, the container logs to the run its recipe
            names and nothing ties that run to the job.
        mlflow_experiment_name (Optional[str]):
            The MLflow experiment name for organizing runs.
        mlflow_run_name (Optional[str]):
            The MLflow run name for this training job.
        training_dataset (Optional[Union[str, DataSet]]):
            The training dataset. Can be a dataset ARN, or DataSet object.
        validation_dataset (Optional[Union[str, DataSet]]):
            The validation dataset. Can be a dataset ARN, or DataSet object.
        s3_output_path (Optional[str]):
            The S3 path for training job outputs.
            If not specified, defaults to s3://sagemaker-<region>-<account>/output.
        kms_key_id (Optional[str]):
            The KMS key ID for encrypting training job outputs.
        networking (Optional[VpcConfig]):
            The VPC configuration for the training job.
        stopping_condition (Optional[StoppingCondition]):
            The stopping condition to override training runtime limit.
            If not specified, uses SageMaker service default (24 hours for serverless training).
        sequence_length (Optional[str]):
            The sequence length for the training job. Valid values are
            "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K".
            If not specified, the service will use default recipe selection behavior.
        is_multimodal (Optional[bool]):
            Whether the training dataset contains multimodal data. If None (default),
            auto-detected from the training dataset at train time.
        notifications (Optional[Dict[str, Any]]):
            Configuration for SNS notifications on job status changes. Requires 'sns_topic_arn'.
            Optional keys: 'events' ["Completed", "Failed", "Stopped"], 'event_bus_arn',
            and 'job_name_prefix'. If not specified, no notifications are sent.
        compute (Optional[TrainingJobCompute]):
            Run on serverful SageMaker Training Job instances (``TrainingJobCompute`` with
            ``instance_type`` or ``instance_preferences``) instead of serverless. The recipe
            comes from the model, technique and training type (or ``recipe_name``), never from
            the instance. The judge is the Bedrock model in ``reward_model_id``; the job's
            execution role needs ``bedrock:InvokeModel`` on it. Custom evaluator prompts
            (an Evaluator, an evaluator ARN or a registered prompt name) are not available
            serverful; use a preset ``reward_prompt`` name.
            The verl RL recipes need an instance with 8 or more GPUs, because the recipe
            fixes ``trainer.n_gpus_per_node`` at 8.
            With ``instance_preferences`` the recipe is rendered once, from the first entry, and
            the whole ordered list is sent to the service, which may place the job on any entry.
            The recipe's node and GPU counts are fixed in the recipe (``trainer.num_nodes``,
            ``devices``, ``n_gpus_per_node``), not taken from the entry the job lands on, and
            the container reads the real topology at run time. The verl SFT and DPO recipes
            adapt to it; other families are not verified. A mixed list is therefore safe only
            for recipes that adapt.
            Default None (serverless).
        recipe_name (Optional[str]):
            Serverful (SMTJ) compute only. Name of the Hub recipe to use, as listed by
            ``list_serverful_recipes``. Without it the recipe is chosen from the model,
            technique and training type, never from the instance. The named instance(s) must
            fit the recipe's supported instances.
        mlflow_experiment_id (Optional[str]):
            Serverful (SMTJ) compute only. ID of the experiment that holds ``mlflow_run_id``.
            Needs ``mlflow_resource_arn`` and ``mlflow_run_id``.
        mlflow_run_id (Optional[str]):
            Serverful (SMTJ) compute only. ID of an MLflow run created in advance in the app
            ``mlflow_resource_arn``. The job is linked to it through the
            ``SageMaker.Mlflow*`` hyperparameters, so its metrics land in that run. Needs
            ``mlflow_resource_arn`` and ``mlflow_experiment_id``.
            Under a ``PipelineSession`` the id is written into the pipeline definition, so every
            execution of that pipeline logs to the same run.
        enforce_sequence_length (bool):
            Serverful (SMTJ) compute only. By default length options (``max_prompt_length``,
            ``max_response_length``) are not capped at the recipe's sequence length, so a larger
            value is sent as given and the instance must hold it. Set True to keep the recipe's
            sequence length as the ceiling. Serverless always keeps the ceiling.
    """

    _customization_technique = CustomizationTechnique.RLAIF.value

    def __init__(
        self,
        model: Union[str, ModelPackage],
        training_type: Union[TrainingType, str] = TrainingType.LORA,
        model_package_group: Optional[Union[str, ModelPackageGroup]] = None,
        reward_model_id: str = None,
        reward_prompt: Union[str, Evaluator] = None,
        mlflow_resource_arn: Optional[Union[str, MlflowTrackingServer]] = None,
        mlflow_experiment_name: Optional[str] = None,
        mlflow_run_name: Optional[str] = None,
        training_dataset: Optional[Union[str, DataSet]] = None,
        validation_dataset: Optional[Union[str, DataSet]] = None,
        s3_output_path: Optional[str] = None,
        # Additional OutputDataConfig parameters
        kms_key_id: Optional[str] = None,
        # vpc config
        networking: Optional[VpcConfig] = None,
        accept_eula: bool = False,
        stopping_condition: Optional[StoppingCondition] = None,
        sequence_length: Optional[str] = None,
        is_multimodal: Optional[bool] = None,
        notifications: Optional[Dict[str, Any]] = None,
        compute: Optional[TrainingJobCompute] = None,
        recipe_name: Optional[str] = None,
        mlflow_experiment_id: Optional[str] = None,
        mlflow_run_id: Optional[str] = None,
        enforce_sequence_length: bool = False,
        **kwargs,
    ):
        super().__init__(
            notifications=notifications,
            recipe_name=recipe_name,
            mlflow_experiment_id=mlflow_experiment_id,
            mlflow_run_id=mlflow_run_id,
            enforce_sequence_length=enforce_sequence_length,
            **kwargs,
        )

        self.compute = compute
        if compute is not None and not isinstance(compute, TrainingJobCompute):
            raise TypeError(
                "compute must be a TrainingJobCompute instance (serverful) or None "
                f"(serverless), got {type(compute).__name__}"
            )

        # Resolve model and model name
        self.model, self._model_name, self.model_source = _resolve_model_with_checkpoint(
            model,
            self.base_model_name,
            compute,
            self.sagemaker_session,
            resolve_fn=_resolve_model_and_name,
        )

        self.training_type = training_type
        if compute is None:
            self.model_package_group = _validate_and_resolve_model_package_group(
                model, model_package_group
            )
        else:
            self.model_package_group = model_package_group
        self.reward_model_id = self._validate_reward_model_id(reward_model_id)
        self.reward_prompt = reward_prompt
        self.mlflow_resource_arn = mlflow_resource_arn
        self.mlflow_experiment_name = mlflow_experiment_name
        self.mlflow_run_name = mlflow_run_name
        self.training_dataset = training_dataset
        self.validation_dataset = validation_dataset
        self.s3_output_path = s3_output_path
        self.kms_key_id = kms_key_id
        self.networking = networking
        self.stopping_condition = stopping_condition
        self.sequence_length = sequence_length
        self.is_multimodal = is_multimodal

        # Initialize fine-tuning options with beta session fallback
        self.hyperparameters, self._model_arn, is_gated_model = (
            _get_fine_tuning_options_and_model_arn(
                self._model_name,
                CustomizationTechnique.RLAIF.value,
                self.training_type,
                self.sagemaker_session
                or TrainDefaults.get_sagemaker_session(sagemaker_session=self.sagemaker_session),
                sequence_length=self.sequence_length,
                compute=self.compute,
                recipe_name=recipe_name if isinstance(compute, TrainingJobCompute) else None,
            )
        )

        # Validate and set EULA acceptance
        self.accept_eula = _validate_eula_for_gated_model(model, accept_eula, is_gated_model)

        # Process reward_prompt parameter
        self._process_hyperparameters()

        # Re-apply any hyperparameters passed at construction (see BaseTrainer),
        # which the FineTuningOptions rebuild above would otherwise drop.
        self._apply_user_hyperparameters(self._constructor_hyperparameters)

    def _validate_reward_model_id(self, reward_model_id):
        """Validate reward_model_id is one of the allowed values."""
        if not reward_model_id:
            return None

        if reward_model_id not in _ALLOWED_REWARD_MODEL_IDS:
            raise ValueError(
                f"Invalid reward_model_id '{reward_model_id}'. "
                f"Available models are: {list(_ALLOWED_REWARD_MODEL_IDS.keys())}"
            )

        # Check region compatibility
        session = (
            self.sagemaker_session
            if hasattr(self, "sagemaker_session") and self.sagemaker_session
            else TrainDefaults.get_sagemaker_session()
        )
        current_region = session.boto_region_name
        allowed_regions = _ALLOWED_REWARD_MODEL_IDS[reward_model_id]

        if current_region not in allowed_regions:
            raise ValueError(
                f"Reward model '{reward_model_id}' is not available in region '{current_region}'. "
                f"Available regions for this model: {allowed_regions}"
            )

        return reward_model_id

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="RLAIFTrainer.train",
        telemetry_params=BASE_TRAINER_TELEMETRY_PARAMS
        + [
            ("custom_reward_function", TelemetryParamType.ATTR_EXISTS),
            ("compute", TelemetryParamType.ATTR_TYPE),
        ],
    )
    @runnable_by_pipeline
    def train(
        self,
        training_dataset: Optional[Union[str, DataSet]] = None,
        validation_dataset: Optional[Union[str, DataSet]] = None,
        wait: bool = True,
        wait_timeout: Optional[int] = None,
        poll: int = 5,
        dry_run: bool = False,
        on_submit: Optional[Callable[[TrainingJob], None]] = None,
    ):
        """Execute the RLAIF training job.

        Parameters:
            training_dataset (Optional[Union[str, DataSet]]):
                The training dataset for this job. Overrides the dataset specified in __init__.
                Can be an S3 URI, dataset ARN, or DataSet object.
            validation_dataset (Optional[Union[str, DataSet]]):
                The validation dataset for this job. Overrides the dataset specified in __init__.
                Can be an S3 URI, dataset ARN, or DataSet object.
            wait (bool):
                Whether to wait for the training job to complete. Defaults to True.
            wait_timeout (Optional[int]):
                Maximum time in seconds to wait for the training job to complete. Only used when wait=True.
                If None, uses the default timeout from the wait utility.
            poll (int):
                Polling interval in seconds for checking training job status. Defaults to 5.
            dry_run (bool):
                If True, runs all validation (IAM, hyperparameters, infrastructure, data paths)
                without submitting a job. Returns None on success, raises on validation failure.
                Defaults to False.
            on_submit (Optional[Callable[[TrainingJob], None]]):
                Called once with the created ``TrainingJob`` as soon as the service accepts
                it, before any wait. Use it to record the job name or ARN of a long run.
                Not called for a ``dry_run``.

        Returns:
            TrainingJob: The SageMaker training job object, or None if dry_run=True.
        """
        if isinstance(self.compute, TrainingJobCompute):
            if getattr(self, "_evaluator_arn", None):
                raise ValueError(
                    "A custom reward_prompt (an Evaluator, an evaluator ARN or a registered "
                    "prompt name) is not available with serverful compute. Use a preset "
                    "reward_prompt name, or run on serverless compute."
                )
            return self._train_serverful_smtj(
                training_dataset=training_dataset,
                validation_dataset=validation_dataset,
                wait=wait,
                wait_timeout=wait_timeout,
                poll=poll,
                dry_run=dry_run,
                on_submit=on_submit,
            )

        sagemaker_session = TrainDefaults.get_sagemaker_session(
            sagemaker_session=self.sagemaker_session
        )

        role = TrainDefaults.get_role(role=self.role, sagemaker_session=sagemaker_session)
        current_training_job_name = _get_unique_name(
            self.base_job_name or f"{self._model_name}-rlaif"
        )

        logger.info(f"Training Job Name: {current_training_job_name}")

        # data
        input_data_config = _create_input_data_config(
            training_dataset or self.training_dataset, validation_dataset or self.validation_dataset
        )
        channels = _convert_input_data_to_channels(input_data_config)

        output_config = _create_output_config(
            s3_output_path=self.s3_output_path,
            sagemaker_session=sagemaker_session,
            kms_key_id=self.kms_key_id,
        )

        evaluator_arn = getattr(self, "_evaluator_arn", None)
        serverless_config = _create_serverless_config(
            model_arn=self._model_arn,
            customization_technique=CustomizationTechnique.RLAIF.value,
            training_type=self.training_type,
            accept_eula=self.accept_eula,
            evaluator_arn=evaluator_arn,
            sequence_length=self.sequence_length,
            job_type=JOB_TYPE,
        )

        mlflow_config = _create_mlflow_config(
            sagemaker_session,
            mlflow_resource_arn=self.mlflow_resource_arn,
            mlflow_experiment_name=self.mlflow_experiment_name,
            mlflow_run_name=self.mlflow_run_name,
            dry_run=dry_run,
        )

        # Enforce prompt + response fit the recipe's supported sequence length.
        self.hyperparameters.validate_length_constraints()

        final_hyperparameters = self.hyperparameters.to_dict()

        # Resolve is_multimodal: auto-detect from training dataset if not explicitly set
        if self.is_multimodal is None:
            effective_training_dataset = training_dataset or self.training_dataset
            if effective_training_dataset is not None:
                self.is_multimodal = is_multimodal_data(effective_training_dataset)

        _validate_hyperparameter_values(final_hyperparameters)

        model_package_config = _create_model_package_config(
            model_package_group_name=self.model_package_group,
            model=self.model,
            sagemaker_session=sagemaker_session,
        )

        vpc_config = self.networking if self.networking else None
        tags = _get_jumpstart_tags(self._model_name, get_sagemaker_hub_name())

        # Merge user-provided tags with the JumpStart tags
        tags.extend(self.tags or [])

        # Build TrainingJob.create() arguments
        create_args = {
            "training_job_name": current_training_job_name,
            "role_arn": role,
            "input_data_config": channels,
            "output_data_config": output_config,
            "serverless_job_config": serverless_config,
            "mlflow_config": mlflow_config,
            "hyper_parameters": final_hyperparameters,
            "model_package_config": model_package_config,
            "vpc_config": vpc_config,
            "session": sagemaker_session.boto_session,
            "region": sagemaker_session.boto_session.region_name,
            "tags": tags,
        }

        # Only pass stopping_condition if explicitly provided by user
        if self.stopping_condition is not None:
            create_args["stopping_condition"] = self.stopping_condition

        # Capture must come before data path validation: in pipeline mode the
        # data path may be a pipeline parameter that doesn't exist yet.
        if isinstance(sagemaker_session, PipelineSession):
            capture_training_request(sagemaker_session, create_args)
            return

        # Validate data paths exist before submission
        effective_training = training_dataset or self.training_dataset
        effective_validation = validation_dataset or self.validation_dataset
        if effective_training:
            validate_data_path_exists(
                effective_training, sagemaker_session, label="training dataset"
            )
        if effective_validation:
            validate_data_path_exists(
                effective_validation, sagemaker_session, label="validation dataset"
            )

        if dry_run:
            logger.info("Dry-run validation passed. No job submitted.")
            return None

        try:
            training_job = TrainingJob.create(**create_args)
        except Exception as e:
            logger.error("Error: %s", e)
            raise e
        self._record_submitted_job(training_job, on_submit)

        if wait:
            from sagemaker.train.common_utils.trainer_wait import wait as _wait
            from sagemaker.core.utils.exceptions import TimeoutExceededError

            try:
                wait_kwargs = {}
                if wait_timeout is not None:
                    wait_kwargs["timeout"] = wait_timeout
                wait_kwargs["poll"] = poll
                _wait(training_job, **wait_kwargs)
            except TimeoutExceededError as e:
                logger.error("Error: %s", e)

        return training_job

    def _process_hyperparameters(self):
        """Update hyperparameters based on constructor inputs and process reward_prompt."""
        if (
            not self.hyperparameters
            or not hasattr(self.hyperparameters, "_specs")
            or not self.hyperparameters._specs
        ):
            return

        # Remove keys that are handled by constructor inputs
        if hasattr(self.hyperparameters, "output_path"):
            delattr(self.hyperparameters, "output_path")
            self.hyperparameters._specs.pop("output_path", None)
        if hasattr(self.hyperparameters, "data_path"):
            delattr(self.hyperparameters, "data_path")
            self.hyperparameters._specs.pop("data_path", None)
        if hasattr(self.hyperparameters, "validation_data_path"):
            delattr(self.hyperparameters, "validation_data_path")
            self.hyperparameters._specs.pop("validation_data_path", None)

        # Update judge_model_id if reward_model_id is provided
        if hasattr(self, "reward_model_id") and self.reward_model_id:
            judge_model_value = f"bedrock/{self.reward_model_id}"
            self.hyperparameters.judge_model_id = judge_model_value

        # Process reward_prompt parameter
        if hasattr(self, "reward_prompt") and self.reward_prompt:
            if isinstance(self.reward_prompt, str):
                # Resolution order:
                #   1. Preset template name -> resolved locally against the recipe's
                #      judge_prompt_template enum (no API call). Accepts "Builtin.Summarize",
                #      "summarize", or "summarize.jinja".
                #   2. Evaluator ARN -> validated/assigned as-is.
                #   3. Otherwise -> HubContent name lookup (custom registered prompt),
                #      which raises a clear error if not found.
                if self._is_preset_reward_prompt(self.reward_prompt):
                    self._update_judge_prompt_template_direct(self.reward_prompt)
                else:
                    # Handle evaluator ARN or hub content name
                    self._process_non_builtin_reward_prompt()
            else:
                # Handle evaluator object
                if hasattr(self.hyperparameters, "judge_prompt_template"):
                    delattr(self.hyperparameters, "judge_prompt_template")
                    self.hyperparameters._specs.pop("judge_prompt_template", None)

                evaluator_arn = _extract_evaluator_arn(self.reward_prompt, "reward_prompt")
                self._evaluator_arn = evaluator_arn

    @staticmethod
    def _normalize_template_name(value: str) -> str:
        """Normalize a preset name or enum path to a comparable key.

        Handles an optional "Builtin." prefix, any path prefix, and an optional
        ".jinja" suffix, case-insensitively. For example "Builtin.Summarize",
        "summarize", "summarize.jinja", and "/opt/ml/code/verl/summarize.jinja"
        all normalize to "summarize".
        """
        name = (value or "").strip()
        if name.lower().startswith("builtin."):
            name = name.split(".", 1)[1]
        name = name.split("/")[-1]  # basename
        if name.lower().endswith(".jinja"):
            name = name[: -len(".jinja")]
        return name.lower()

    def _get_judge_prompt_template_enum(self):
        """Return the recipe's judge_prompt_template enum values (already in memory)."""
        if not self.hyperparameters or not getattr(self.hyperparameters, "_specs", None):
            return []
        judge_prompt_spec = self.hyperparameters._specs.get("judge_prompt_template", {})
        return judge_prompt_spec.get("enum", []) or []

    def _is_preset_reward_prompt(self, reward_prompt: str) -> bool:
        """True if reward_prompt matches a recipe preset template (local, no API call).

        An explicit "Builtin." prefix always routes to preset resolution so the
        user gets a clear "not available" error instead of a HubContent lookup.
        """
        if reward_prompt.startswith("Builtin"):
            return True
        enum_keys = {
            self._normalize_template_name(e) for e in self._get_judge_prompt_template_enum()
        }
        return self._normalize_template_name(reward_prompt) in enum_keys

    def _process_non_builtin_reward_prompt(self):
        """Process non-preset reward prompt (ARN or hub content name)."""
        # Remove judge_prompt_template for non-preset prompts
        if hasattr(self.hyperparameters, "judge_prompt_template"):
            delattr(self.hyperparameters, "judge_prompt_template")
            self.hyperparameters._specs.pop("judge_prompt_template", None)

        if self.reward_prompt.startswith("arn:aws:sagemaker:"):
            # Validate and assign ARN
            evaluator_arn = _extract_evaluator_arn(self.reward_prompt, "reward_prompt")
            self._evaluator_arn = evaluator_arn
        else:
            try:
                session = TrainDefaults.get_sagemaker_session(
                    sagemaker_session=self.sagemaker_session
                )
                hub_content = _get_hub_content_metadata(
                    hub_name=get_sagemaker_hub_name(),
                    hub_content_type="JsonDoc",
                    hub_content_name=self.reward_prompt,
                    session=session.boto_session,
                    region=session.boto_session.region_name,
                )
                # Store ARN for evaluator_arn
                self._evaluator_arn = hub_content.hub_content_arn
            except Exception as e:
                raise ValueError(
                    f"Custom prompt '{self.reward_prompt}' not found in HubContent: {e}"
                )

    def _update_judge_prompt_template_direct(self, reward_prompt):
        """Resolve a preset reward prompt name to the recipe's judge_prompt_template value.

        Accepts "Builtin.Summarize", "summarize", or "summarize.jinja" and matches
        it against the recipe's judge_prompt_template enum (normalized by basename,
        with an optional ".jinja" suffix). No API call is made.
        """
        # Get available templates from hyperparameters specs
        available_templates = self._get_judge_prompt_template_enum()

        if not available_templates:
            # If no enum found, use the current value as the only available option
            current_value = getattr(self.hyperparameters, "judge_prompt_template", None)
            if current_value:
                available_templates = [current_value]
            else:
                return

        # Normalize the requested name (strips optional "Builtin." prefix and ".jinja")
        template_name = self._normalize_template_name(reward_prompt)

        # Find matching template by normalized basename
        matching_template = None
        for template in available_templates:
            if self._normalize_template_name(template) == template_name:
                matching_template = template
                break

        if matching_template:
            self.hyperparameters.judge_prompt_template = matching_template
        else:
            available_options = [self._normalize_template_name(t) for t in available_templates]
            raise ValueError(
                f"Selected reward prompt '{reward_prompt}' is not an available preset. "
                f"Choose one from the available options: {available_options} "
                f"(pass the name directly, e.g. reward_prompt='{available_options[0]}', "
                f"or with the 'Builtin.' prefix). "
                f"Alternatively pass an evaluator ARN or a registered HubContent prompt name."
            )
