"""SFT (Supervised Fine-Tuning) trainer for SageMaker fine-tuning."""

from typing import Any, Callable, Dict, Optional, Union
import logging
from sagemaker.train.base_trainer import BaseTrainer
from sagemaker.train.common import TrainingType, CustomizationTechnique, JOB_TYPE
from sagemaker.core.resources import TrainingJob, ModelPackageGroup, ModelPackage
from sagemaker.core.shapes import VpcConfig
from sagemaker.core.workflow.pipeline_capture import capture_training_request
from sagemaker.core.workflow.pipeline_context import PipelineSession, runnable_by_pipeline
from sagemaker.train.defaults import TrainDefaults
from sagemaker.train.utils import _get_unique_name, _get_jumpstart_tags
from sagemaker.ai_registry.dataset import DataSet
from sagemaker.train.configs import StoppingCondition
from sagemaker.train.data_mixing_config import DataMixingConfig
from sagemaker.core.training.configs import TrainingJobCompute, HyperPodCompute
from sagemaker.train.common_utils.finetune_utils import (
    _get_fine_tuning_options_and_model_arn,
    _validate_and_resolve_model_package_group,
    _is_nova_model,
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
from sagemaker.train.common_utils.data_mixing_utils import (
    validate_data_mixing_model,
    validate_data_mixing_categories,
    validate_data_mixing_platform,
    resolve_datamix_recipe,
    resolve_hyperpod_datamix_context,
    build_hyperpod_datamix_recipe_from_context,
)
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter, TelemetryParamType
from sagemaker.train.common_utils.telemetry_params import BASE_TRAINER_TELEMETRY_PARAMS
from sagemaker.core.telemetry.constants import Feature
from sagemaker.train.constants import get_sagemaker_hub_name
from sagemaker.core.training.constants import TrainingPlatform

logger = logging.getLogger(__name__)


class SFTTrainer(BaseTrainer):
    """Class that performs Supervised Fine-Tuning (SFT) on foundation models using AWS SageMaker.

    Example:

    .. code:: python

        from sagemaker.train import SFTTrainer
        from sagemaker.train.common import TrainingType

        trainer = SFTTrainer(
            model="meta-llama/Llama-2-7b-hf",
            training_type=TrainingType.LORA,
            model_package_group="my-model-group",
            training_dataset="s3://bucket/train.jsonl",
            validation_dataset="s3://bucket/val.jsonl"
        )

        trainer.train()

        # Complete workflow:
        trainer = SFTTrainer(
            model="meta-llama/Llama-2-7b-hf",
            model_package_group="my-fine-tuned-models"
        )

        # Create training job (non-blocking)
        training_job = trainer.train(
            training_dataset="s3://bucket/train.jsonl",
            wait=False
        )

        # Wait for completion
        training_job.wait()

        # Refresh job status
        training_job.refresh()

        # Get the fine-tuned model artifacts ARN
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
        compute (Optional[Union[TrainingJobCompute, HyperPodCompute]]):
            Where to run: ``TrainingJobCompute`` for serverful SageMaker Training Job
            instances, ``HyperPodCompute`` for HyperPod, or None (default) for serverless.
            With ``instance_preferences`` the recipe is rendered once, from the first entry, and
            the whole ordered list is sent to the service, which may place the job on any entry.
            The recipe's node and GPU counts are fixed in the recipe (``trainer.num_nodes``,
            ``devices``, ``n_gpus_per_node``), not taken from the entry the job lands on, and
            the container reads the real topology at run time. The verl SFT and DPO recipes
            adapt to it; other families are not verified. A mixed list is therefore safe only
            for recipes that adapt.
        mlflow_resource_arn (Optional[str]):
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
            The training dataset. Can be dataset ARN, or DataSet object.
        validation_dataset (Optional[Union[str, DataSet]]):
            The validation dataset. Can be dataset ARN, or DataSet object.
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
        recipe (Optional[str]):
            Path to a user recipe YAML file (local path or S3 URI). When provided,
            enables 3-level recipe resolution: Hub defaults < recipe file < overrides dict.
            The recipe file can contain any training parameters in nested YAML format.
        overrides (Optional[dict]):
            Programmatic overrides dict with nested structure matching the recipe layout
            (e.g., ``{"training_config": {"learning_rate": 2e-5}}``). Takes highest precedence.
            When provided, resolved recipe values override matching hyperparameters at
            train() time. Use ``get_resolved_recipe()`` to inspect the final merged config.
        is_multimodal (Optional[bool]):
            Whether the training dataset contains multimodal data. If None (default),
            auto-detected from the training dataset at train time.
        base_model_name (Optional[str]):
            Base model name for recipe lookup when ``model`` is an S3 checkpoint
            path. Required when ``model`` starts with ``s3://`` so the SDK knows
            which recipe, container image, and validation spec to use.
            Example: ``"amazon.nova-2-lite-v1"``.
        disable_output_compression (Optional[bool]):
            Whether to disable compression of model output artifacts. When True,
            model artifacts are stored uncompressed in S3 (compression_type="NONE").
            Recommended for large model outputs. Defaults to False (gzip compression).
        notifications (Optional[Dict[str, Any]]):
            Configuration for SNS notifications on job status changes. Requires 'sns_topic_arn'.
            Optional keys: 'events' ["Completed", "Failed", "Stopped"], 'event_bus_arn',
            and 'job_name_prefix'. If not specified, no notifications are sent.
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
            Serverful (SMTJ) compute only. By default length options (``dataset_max_len``,
            ``max_prompt_length``, ``max_response_length``) are not capped at the recipe's
            sequence length, so a larger value is sent as given and the instance must hold it.
            Set True to keep the recipe's sequence length as the ceiling (the fine-tuning
            use case does this). Serverless always keeps the ceiling.
    """

    _customization_technique = CustomizationTechnique.SFT.value

    def __init__(
        self,
        model: Union[str, ModelPackage],
        training_type: Union[TrainingType, str] = TrainingType.LORA,
        model_package_group: Optional[Union[str, ModelPackageGroup]] = None,
        compute: Optional[Union[TrainingJobCompute, HyperPodCompute]] = None,
        mlflow_resource_arn: Optional[str] = None,
        mlflow_experiment_name: Optional[str] = None,
        mlflow_run_name: Optional[str] = None,
        training_dataset: Optional[Union[str, DataSet]] = None,
        validation_dataset: Optional[Union[str, DataSet]] = None,
        s3_output_path: Optional[str] = None,
        kms_key_id: Optional[str] = None,
        networking: Optional[VpcConfig] = None,
        accept_eula: Optional[bool] = False,
        stopping_condition: Optional[StoppingCondition] = None,
        sequence_length: Optional[str] = None,
        recipe: Optional[str] = None,
        overrides: Optional[dict] = None,
        is_multimodal: Optional[bool] = None,
        data_mixing_config: Optional[DataMixingConfig] = None,
        base_model_name: Optional[str] = None,
        disable_output_compression: Optional[bool] = False,
        notifications: Optional[Dict[str, Any]] = None,
        recipe_name: Optional[str] = None,
        mlflow_experiment_id: Optional[str] = None,
        mlflow_run_id: Optional[str] = None,
        enforce_sequence_length: bool = False,
        **kwargs,
    ):
        super().__init__(
            base_model_name=base_model_name,
            disable_output_compression=disable_output_compression,
            notifications=notifications,
            recipe_name=recipe_name,
            mlflow_experiment_id=mlflow_experiment_id,
            mlflow_run_id=mlflow_run_id,
            enforce_sequence_length=enforce_sequence_length,
            **kwargs,
        )

        self.model, self._model_name, self.model_source = _resolve_model_with_checkpoint(
            model,
            self.base_model_name,
            compute,
            self.sagemaker_session,
            resolve_fn=_resolve_model_and_name,
        )

        self.training_type = training_type

        self.compute = compute
        if compute is not None and not isinstance(compute, (TrainingJobCompute, HyperPodCompute)):
            raise TypeError(
                f"compute must be a TrainingJobCompute or HyperPodCompute instance, got {type(compute).__name__}"
            )

        if compute is None:
            self.model_package_group = _validate_and_resolve_model_package_group(
                model, model_package_group
            )
        else:
            self.model_package_group = model_package_group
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
        self._recipe_path = recipe
        self._overrides = overrides
        self._recipe_resolver = None
        self._resolved_recipe_cache = None
        self.is_multimodal = is_multimodal
        self.data_mixing_config = data_mixing_config

        # Initialize fine-tuning options with beta session fallback
        self.hyperparameters, self._model_arn, is_gated_model = (
            _get_fine_tuning_options_and_model_arn(
                self._model_name,
                CustomizationTechnique.SFT.value,
                self.training_type,
                self.sagemaker_session
                or TrainDefaults.get_sagemaker_session(sagemaker_session=self.sagemaker_session),
                sequence_length=self.sequence_length,
                compute=self.compute,
                recipe_name=recipe_name if isinstance(compute, TrainingJobCompute) else None,
            )
        )

        # Process hyperparameters
        self._process_hyperparameters()

        # Re-apply any hyperparameters passed at construction (see BaseTrainer),
        # which the FineTuningOptions rebuild above would otherwise drop.
        self._apply_user_hyperparameters(self._constructor_hyperparameters)

        # Validate and set EULA acceptance
        self.accept_eula = _validate_eula_for_gated_model(model, accept_eula, is_gated_model)

    def _process_hyperparameters(self):
        """Remove hyperparameter keys that are handled by constructor inputs."""
        if self.hyperparameters:
            # Remove keys that are handled by constructor inputs
            if hasattr(self.hyperparameters, "data_path"):
                delattr(self.hyperparameters, "data_path")
                self.hyperparameters._specs.pop("data_path", None)
            if hasattr(self.hyperparameters, "output_path"):
                delattr(self.hyperparameters, "output_path")
                self.hyperparameters._specs.pop("output_path", None)
            if hasattr(self.hyperparameters, "data_s3_path"):
                delattr(self.hyperparameters, "data_s3_path")
                self.hyperparameters._specs.pop("data_s3_path", None)
            if hasattr(self.hyperparameters, "output_s3_path"):
                delattr(self.hyperparameters, "output_s3_path")
                self.hyperparameters._specs.pop("output_s3_path", None)
            if hasattr(self.hyperparameters, "training_data_name"):
                delattr(self.hyperparameters, "training_data_name")
                self.hyperparameters._specs.pop("training_data_name", None)
            if hasattr(self.hyperparameters, "validation_data_name"):
                delattr(self.hyperparameters, "validation_data_name")
                self.hyperparameters._specs.pop("validation_data_name", None)
            if hasattr(self.hyperparameters, "validation_data_path"):
                delattr(self.hyperparameters, "validation_data_path")
                self.hyperparameters._specs.pop("validation_data_path", None)

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="SFTTrainer.train",
        telemetry_params=BASE_TRAINER_TELEMETRY_PARAMS
        + [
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
        """Execute the SFT training job.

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
        # Dispatch based on compute type
        if isinstance(self.compute, HyperPodCompute):
            if self.data_mixing_config is not None:
                validate_data_mixing_model(self._model_name)
                _session = TrainDefaults.get_sagemaker_session(
                    sagemaker_session=self.sagemaker_session
                )
                is_multimodal = self.is_multimodal if self.is_multimodal is not None else False
                training_type_str = "LORA" if self.training_type == TrainingType.LORA else "FULL"

                context = resolve_hyperpod_datamix_context(
                    model_name=self._model_name,
                    is_multimodal=is_multimodal,
                    sagemaker_session=_session,
                    training_type=training_type_str,
                    customization_technique="SFT",
                )
                validated_config = validate_data_mixing_categories(
                    self.data_mixing_config, context.categories
                )
                recipe_path, hp_image_uri = build_hyperpod_datamix_recipe_from_context(
                    context, validated_config
                )
                self._recipe_path = recipe_path
                if hp_image_uri and not self.training_image:
                    self.training_image = hp_image_uri

            return self._train_hyperpod(
                training_dataset=training_dataset,
                validation_dataset=validation_dataset,
                wait=wait,
                wait_timeout=wait_timeout,
                poll=poll,
                dry_run=dry_run,
                on_submit=on_submit,
            )
        if isinstance(self.compute, TrainingJobCompute):
            if self.data_mixing_config is not None:
                validate_data_mixing_platform(TrainingPlatform.SAGEMAKER_TRAINING_JOB_SERVERFUL)
            return self._train_serverful_smtj(
                training_dataset=training_dataset,
                validation_dataset=validation_dataset,
                wait=wait,
                wait_timeout=wait_timeout,
                poll=poll,
                dry_run=dry_run,
                on_submit=on_submit,
            )

        # Default: serverless compute (None)
        sagemaker_session = TrainDefaults.get_sagemaker_session(
            sagemaker_session=self.sagemaker_session
        )

        role = TrainDefaults.get_role(role=self.role, sagemaker_session=sagemaker_session)
        current_training_job_name = _get_unique_name(
            self.base_job_name or f"{self._model_name}-sft"
        )

        logger.info(f"Training Job Name: {current_training_job_name}")

        # data
        input_data_config = _create_input_data_config(
            training_dataset or self.training_dataset, validation_dataset or self.validation_dataset
        )
        channels = _convert_input_data_to_channels(
            input_data_config,
            s3_data_type="Converse" if _is_nova_model(self._model_name) else "S3Prefix",
        )

        output_config = _create_output_config(
            s3_output_path=self.s3_output_path,
            sagemaker_session=sagemaker_session,
            kms_key_id=self.kms_key_id,
            disable_output_compression=getattr(self, "disable_output_compression", False),
        )

        serverless_config = _create_serverless_config(
            model_arn=self._model_arn,
            customization_technique=CustomizationTechnique.SFT.value,
            training_type=self.training_type,
            accept_eula=self.accept_eula,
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

        final_hyperparameters = self.hyperparameters.to_dict()

        # Apply recipe/overrides if provided (overrides > recipe > Hub defaults)
        final_hyperparameters = self._apply_recipe_to_hyperparameters(final_hyperparameters)
        # Resolve is_multimodal: auto-detect from training dataset if not explicitly set
        if self.is_multimodal is None:
            effective_training_dataset = training_dataset or self.training_dataset
            if effective_training_dataset is not None:
                self.is_multimodal = is_multimodal_data(effective_training_dataset)

        if self.data_mixing_config is not None:
            validate_data_mixing_platform(TrainingPlatform.SAGEMAKER_TRAINING_JOB_SERVERLESS)
            validate_data_mixing_model(self._model_name)
            recipe_categories = resolve_datamix_recipe(
                self._model_name, self.is_multimodal, sagemaker_session
            )
            validated_config = validate_data_mixing_categories(
                self.data_mixing_config, recipe_categories
            )
            data_mixing_params = validated_config.to_hyperparameters()
            for param_name, param_value in data_mixing_params.items():
                final_hyperparameters[param_name] = param_value

        # Validate hyperparameter values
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
