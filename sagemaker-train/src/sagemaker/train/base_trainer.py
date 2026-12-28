"""Base trainer providing shared fine-tuning workflow logic for SageMaker trainers."""

import copy
import json
import logging
import re
import subprocess
import tarfile
import tempfile
import time
from abc import ABC, abstractmethod
from datetime import datetime as _datetime
from typing import Optional, Dict, Any, Callable, ClassVar, List, Union, TYPE_CHECKING
from urllib.parse import urlparse

import boto3
import yaml

from sagemaker.core.helper.pipeline_variable import PipelineVariable
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.utils.utils import SageMakerClient
from sagemaker.core.training.configs import (
    Tag,
    Networking,
    InputData,
    Channel,
    OutputDataConfig,
    HyperPodCompute,
    TrainingJobCompute,
)
from sagemaker.core.shapes import shapes
from sagemaker.core.shapes import S3DataSource
from sagemaker.core.resources import TrainingJob, ModelPackage

if TYPE_CHECKING:
    from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate
    from sagemaker.ai_registry.dataset import DataSet
from sagemaker.train.common import TrainingType, FineTuningOptions
from sagemaker.train.common_utils.recipe_utils import (
    _is_nova_model,
    get_resolved_recipe_from_context,
    NoRecipeError,
)
from sagemaker.core.s3.utils import resolve_s3_uri_placeholders
from sagemaker.train.recipe_resolver import flatten_resolved_recipe
from sagemaker.train.common_utils.finetune_utils import (
    get_training_image,
    get_hyperpod_training_image,
    get_hyperpod_recipe_path,
    get_recipe_s3_uri,
    list_serverful_recipes as _list_serverful_recipes,
    _get_fine_tuning_options_and_model_arn,
    resolve_serverful_recipe,
    _validate_hyperparameter_values,
    _get_smhp_replicas_enum,
    _get_smhp_instance_type_enum,
)
from sagemaker.train.common_utils.data_utils import validate_data_path_exists
from sagemaker.train.common_utils.metrics_visualizer import plot_training_metrics
from sagemaker.train.common_utils.mlflow_config_utils import resolve_mlflow_tracking_fields
from sagemaker.train.common_utils.notifications import (
    enable_notifications,
    delete_notification_rule,
    list_notification_rules,
)
from sagemaker.train.common_utils.validator import validate_hyperpod_compute
from sagemaker.train.common_utils.cloudwatch_metrics import (
    fetch_and_plot_metrics,
    _get_smhp_log_group,
)
from sagemaker.train.common_utils.log_streamer import LogStreamer, stream_log_loop
from sagemaker.core.telemetry.telemetry_logging import (
    _emit_failure_telemetry,
    _telemetry_emitter,
    TelemetryParamType,
)
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.train.defaults import TrainDefaults
from sagemaker.train.model_trainer import ModelTrainer
from sagemaker.train.agent_rft_job import AgentRFTJob
from sagemaker.train.utils import _get_unique_name

logger = logging.getLogger(__name__)

# CreateTrainingJob accepts at most this many ResourceConfig.InstancePreferences entries.
_MAX_INSTANCE_PREFERENCES = 5


class BaseTrainer(ABC):
    """Abstract base class for all SageMaker training workflows.

    This class provides the common interface and shared functionality for all trainer implementations
    including SFT, DPO, RLVR, and RLAIF trainers. It defines the standard parameters and abstract
    methods that concrete trainer classes must implement.

    Parameters:
        sagemaker_session (Optional[Session]):
            The SageMaker session for managing API calls and resources.
            If not specified, a default session will be created.
        role (Optional[str]):
            The IAM role ARN for the training job execution.
            If not specified, the default SageMaker execution role will be used.
        base_job_name (Optional[str]):
            The base name for training jobs. A unique suffix will be appended.
            If not specified, a default name will be generated based on the trainer type.
        tags (Optional[List[Tag]]):
            List of tags to apply to the training job for resource management and billing.
        hyperparameters (Optional[Dict[str, Any]]):
            Dictionary of hyperparameters for the training job.
            Trainer-specific defaults will be applied if not specified.
        output_data_config (Optional[shapes.OutputDataConfig]):
            Configuration for training job outputs including S3 paths and encryption.
            If not specified, default output configuration will be used.
        input_data_config (Optional[List[Union[Channel, InputData]]]):
            List of input data channels for the training job.
            Can include training and validation datasets.
        environment (Optional[Dict[str, str]]):
            Environment variables to set in the training container.
        training_image (Optional[str]):
            Custom training container image URI. If not provided, the image is
            auto-resolved from the model's recipe metadata in SageMaker Hub.
        notifications (Optional[Dict[str, Any]]):
            Configuration for SNS notifications on job status changes. Requires 'sns_topic_arn'.
            Optional keys: 'events' ["Completed", "Failed", "Stopped"], 'event_bus_arn',
            and 'job_name_prefix'. If not specified, no notifications are sent.
        notification_rule_arn (str):
            String of the EventBridge rule that is set up when enabling job notifications.
    """

    # On serverless compute, the service applies only the recipe's override-spec keys and
    # uses the recipe's own values for everything else. When True, ``overrides``/``recipe``
    # keys outside the spec raise at train() time instead of being sent and ignored.
    _serverless_overrides_spec_only: ClassVar[bool] = True

    # Class-level attributes with default values
    sagemaker_session: Optional[Session] = None
    role: Optional[str] = None
    base_job_name: Optional[str] = None
    tags: Optional[List[Tag]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    output_data_config: Optional[shapes.OutputDataConfig] = None
    input_data_config: Optional[List[Union[Channel, InputData]]] = None
    environment: Optional[Dict[str, str]] = None
    training_image: Optional[str] = None

    @property
    def latest_training_job(self) -> Optional[TrainingJob]:
        """The ``TrainingJob`` created by the most recent ``train()`` call.

        ``None`` until ``train()`` has submitted a job (a ``dry_run`` or a
        ``PipelineSession`` capture submits nothing). The resource is bound to the
        trainer's session and region, so ``refresh()``, ``wait()``, ``stop()`` and the
        ``training_job_name`` / ``training_job_arn`` attributes work without a second
        lookup. ``show_metrics()`` and ``stream_logs()`` read this same job.

        Assign a ``TrainingJob`` to re-attach a trainer to a job it did not create::

            trainer.latest_training_job = TrainingJob.get("my-job")

        Returns:
            Optional[TrainingJob]: The latest created training job, or ``None``.
        """
        return getattr(self, "_latest_training_job", None)

    @latest_training_job.setter
    def latest_training_job(self, training_job: Optional[TrainingJob]) -> None:
        if training_job is not None and not isinstance(training_job, TrainingJob):
            raise TypeError(
                "latest_training_job must be a sagemaker.core.resources.TrainingJob or None, "
                f"got {type(training_job).__name__}. Use TrainingJob.get(<name>) to attach "
                "an existing job."
            )
        self._latest_training_job = training_job

    def _record_submitted_job(
        self,
        training_job: TrainingJob,
        on_submit: Optional[Callable[[TrainingJob], None]] = None,
    ) -> None:
        """Store the job the service accepted and hand it to ``on_submit`` before any wait.

        A ``PipelineSession`` capture submits no job, so the handle is ``None`` and the
        callback is skipped.
        """
        self._latest_training_job = training_job
        if on_submit is not None and training_job is not None:
            on_submit(training_job)

    @classmethod
    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="BaseTrainer.list_supported_models",
    )
    def list_supported_models(cls, session=None) -> List[str]:
        """Return the models that support this trainer's fine-tuning technique.

        Queries SageMakerPublicHub for all models whose ``RecipeCollection``
        contains a FineTuning recipe for this trainer's customization technique
        (``cls._customization_technique``, e.g. ``"SFT"``, ``"DPO"``,
        ``"RLVR"``, ``"RLAIF"``, ``"CPT"``).

        Args:
            session: Optional boto3 session.

        Returns:
            Sorted list of hub content model names supporting the technique.
        """
        from sagemaker.train.common_utils.recipe_utils import _list_hub_models_by_recipe

        technique = getattr(cls, "_customization_technique", None)
        if not technique:
            raise NotImplementedError(
                f"{cls.__name__} does not define a customization technique and "
                "cannot list supported models."
            )
        return _list_hub_models_by_recipe(
            recipe_type="FineTuning", technique=technique, session=session
        )

    @classmethod
    def list_serverful_recipes(
        cls,
        model: str,
        training_type: Union[TrainingType, str] = TrainingType.LORA,
        session=None,
    ) -> List[Dict[str, Any]]:
        """List the serverful SMTJ Hub recipes for ``model`` and this trainer's technique.

        Read-only: nothing is launched. Use it to see which recipe a given instance type
        will use, or to pick ``recipe_name``.

        Args:
            model: Hub model name, e.g. ``"deepseek-llm-r1-distill-qwen-1-5b"``.
            training_type: ``TrainingType.LORA`` or ``TrainingType.FULL`` (or the strings).
            session: Optional SageMaker session.

        Returns:
            One dict per recipe: ``name``, ``family`` (``"verl"`` or ``"llmft"``) and
            ``supported_instance_types`` (the Hub list, or None). verl recipes run on any
            instance type; LLMFT recipes only on their listed types.
        """
        sagemaker_session = TrainDefaults.get_sagemaker_session(sagemaker_session=session)
        training_type_value = (
            training_type.value if hasattr(training_type, "value") else training_type
        )
        return _list_serverful_recipes(
            model_name=model,
            customization_technique=cls._customization_technique,
            training_type=training_type_value,
            sagemaker_session=sagemaker_session,
        )

    @classmethod
    def get_serverful_hyperparameters(
        cls,
        model: str,
        recipe_name: Optional[str] = None,
        training_type: Union[TrainingType, str] = TrainingType.LORA,
        session=None,
    ) -> "FineTuningOptions":
        """Return the hyperparameters of the serverful (SMTJ) recipe, before any launch.

        Read-only: no trainer, no job. The options are the ones a serverful trainer holds for
        the same ``model``, ``recipe_name`` and ``training_type``: the recipe's defaults, types
        and ``min``/``max``/``enum`` limits, and its sequence length. Without ``recipe_name``
        the recipe is the one the trainer picks (the first Hub recipe for the model, technique
        and training type); the instance never decides it.

        Args:
            model: Hub model name, e.g. ``"deepseek-llm-r1-distill-qwen-1-5b"``.
            recipe_name: Hub recipe name, as listed by ``list_serverful_recipes``.
            training_type: ``TrainingType.LORA`` or ``TrainingType.FULL`` (or the strings).
            session: Optional SageMaker session.

        Returns:
            FineTuningOptions: read an option as an attribute (``options.max_epochs``), all
            specs with ``options.to_spec_dict()``, the ceiling with ``options.sequence_length``.
            Values set on it are checked against the recipe's limits, as on a trainer.

        Raises:
            ValueError: ``recipe_name`` is not a recipe for this model and technique.

        Example:
            >>> from sagemaker.train import SFTTrainer
            >>> options = SFTTrainer.get_serverful_hyperparameters(
            ...     "deepseek-llm-r1-distill-qwen-1-5b", recipe_name="verl-sft-...-lora"
            ... )
            >>> options.to_spec_dict()["max_epochs"]
            {'default': 3, 'type': 'integer', 'min': 1, 'max': 10}
        """
        sagemaker_session = TrainDefaults.get_sagemaker_session(sagemaker_session=session)
        training_type_value = (
            training_type.value if hasattr(training_type, "value") else training_type
        )
        options, _, _ = _get_fine_tuning_options_and_model_arn(
            model_name=model,
            customization_technique=cls._customization_technique,
            training_type=training_type_value,
            sagemaker_session=sagemaker_session,
            recipe_name=recipe_name,
        )
        return options

    @classmethod
    def from_prompt(
        cls,
        prompt: "PromptTemplate",
        training_dataset: Union[str, "DataSet"],
        *,
        model: Optional[Union[str, ModelPackage]] = None,
        output_path: Optional[str] = None,
        role: Optional[str] = None,
        instance_type: str = "ml.m5.xlarge",
        instance_count: int = 1,
        volume_size_in_gb: int = 30,
        image_uri: Optional[str] = None,
        wait: bool = True,
        sagemaker_session: Optional[Session] = None,
        **kwargs: Any,
    ) -> "BaseTrainer":
        """Build a fine-tuning trainer that trains under an APO-optimized prompt.

        A fine-tuning trainer is dataset-driven, so the optimized ``prompt`` (an APO
        winner ``PromptTemplate``) is baked into the training data: each row's input is
        rewritten with the prompt and its target kept, and the trainer trains on the
        rewritten dataset. The prompt's system part is written to a **separate** field
        (OSS/``openai_chat``: a system-role message; Nova/``converse``: a top-level
        ``system[]``), never folded into the user turn. Inherited by every fine-tuning
        trainer (SFT, DPO, RLVR, RLAIF, MultiTurnRL); not supported for CPT (raw-text
        pre-training has no per-row prompt).

        The rewrite runs as a **SageMaker Processing job** so it scales and keeps the data
        in the account: the job streams the dataset S3 -> transform -> S3 (never staging
        the whole dataset on disk), so a small instance and volume handle any size. The
        input must therefore be S3-backed (an ``s3://`` URI or a registry ``DataSet``,
        matching what the trainer itself consumes); local paths and in-memory lists are
        not accepted.

        Args:
            prompt: the optimized ``PromptTemplate`` to bake into the training data.
            training_dataset: an ``s3://`` JSONL URI/prefix, or a registry ``DataSet``
                (its ``source`` S3 URI is used).
            model: the base model to fine-tune; defaults to ``prompt.target_model``.
            output_path: ``s3://`` destination for the rewritten dataset; defaults to the
                session default bucket under ``from_prompt/``.
            role: IAM role for the Processing job; defaults to the trainer default role.
            instance_type/instance_count/volume_size_in_gb: Processing compute. The job is
                I/O-bound and streams, so a small instance suits any dataset; override for
                multi-object parallelism.
            image_uri: container for the job; defaults to the AWS-managed SageMaker
                scikit-learn image resolved for the session region (any account can pull
                it in-region). Override for a custom or VPC-only image.
            wait: block until the transform job completes (default) before returning. With
                ``wait=False`` the returned trainer points at an output dataset that does
                not exist until the job finishes, so the caller must poll the job before
                calling ``train()``.
            sagemaker_session: session for S3/Processing; defaults to the trainer default.
            **kwargs: forwarded to the concrete trainer's constructor.

        Returns:
            An instance of the concrete trainer (``cls``) pointed at the S3 output dataset.

        Raises:
            ValueError: if the trainer is CPT, the input is not S3/``DataSet``, or the
                model cannot be resolved.
        """
        from .prompt_optimization.prompt_finetune import prompt_config

        if getattr(cls, "_customization_technique", None) == "CPT":
            raise ValueError(
                "from_prompt is not supported for continued pre-training (CPT): CPT trains "
                "on raw text and has no per-example prompt to optimize."
            )

        resolved_model = model or getattr(prompt, "target_model", None)
        if not resolved_model:
            raise ValueError(
                "model is required: pass model=... or use a prompt that carries target_model."
            )

        input_uri = cls._resolve_input_s3_uri(training_dataset)
        if output_path is not None and not str(output_path).startswith("s3://"):
            raise ValueError(
                "output_path must be an s3:// URI (the trainer consumes the rewritten "
                "dataset from S3); got %r" % (output_path,)
            )
        session = sagemaker_session or TrainDefaults.get_sagemaker_session()
        fmt = cls._resolve_output_format(resolved_model)
        cfg = prompt_config(prompt, fmt)
        output_uri = cls._run_transform_job(
            input_uri=input_uri,
            prompt_cfg=cfg,
            output_path=output_path,
            role=role,
            instance_type=instance_type,
            instance_count=instance_count,
            volume_size_in_gb=volume_size_in_gb,
            image_uri=image_uri,
            wait=wait,
            session=session,
        )

        return cls(model=resolved_model, training_dataset=output_uri, **kwargs)

    @classmethod
    def _resolve_output_format(cls, model: Any) -> str:
        """Determine the dataset format from the model and the trainer's technique.

        Matches the trainer's own data-channel rule (``_is_nova_model`` + the converse
        exception for RLVR/RLAIF): a Nova model on SFT/DPO uses the Nova/converse format;
        everything else (non-Nova, or Nova on RLVR/RLAIF) uses the OSS format. The caller
        never specifies this -- it is derived the same way the trainer derives its own
        data format, so the baked dataset always matches what the trainer expects.
        """
        from .prompt_optimization.prompt_finetune import NOVA, OSS

        # A ModelPackage stringifies to an object repr (no "nova" substring), so resolve it
        # to its base model id first; otherwise a Nova ModelPackage would misdetect as OSS.
        if isinstance(model, str):
            model_id = model
        else:
            from .common_utils.finetune_utils import _resolve_model_name

            try:
                model_id = _resolve_model_name(model)
            except Exception:
                model_id = str(model)

        is_nova = _is_nova_model(model_id)
        technique = getattr(cls, "_customization_technique", None)
        use_nova = is_nova and technique not in ("RLVR", "RLAIF")
        return NOVA if use_nova else OSS

    @staticmethod
    def _resolve_input_s3_uri(training_dataset: Union[str, "DataSet"]) -> str:
        """Resolve the input to an ``s3://`` URI; reject local paths and in-memory lists.

        A ``DataSet`` is reduced to its ``source`` S3 URI (a ``DataSet`` is a registry
        pointer to S3 data), so both input types flow through one S3 path.
        """
        if isinstance(training_dataset, str):
            if training_dataset.startswith("s3://"):
                return training_dataset
            raise ValueError(
                "from_prompt requires an s3:// dataset URI or a DataSet (the trainer trains "
                "on an S3 channel); local paths and in-memory lists are not supported."
            )
        source = getattr(training_dataset, "source", None)
        if isinstance(training_dataset, (list, dict)) or not hasattr(training_dataset, "source"):
            raise ValueError(
                "from_prompt requires an s3:// dataset URI or a DataSet (the trainer trains "
                "on an S3 channel); local paths and in-memory lists are not supported."
            )
        if isinstance(source, str) and source.startswith("s3://"):
            return source
        raise ValueError("DataSet has no usable 'source' S3 URI; refresh it or pass an s3:// path.")

    @classmethod
    def _run_transform_job(
        cls,
        *,
        input_uri: str,
        prompt_cfg: Dict[str, Any],
        output_path: Optional[str],
        role: Optional[str],
        instance_type: str,
        instance_count: int,
        volume_size_in_gb: int,
        image_uri: Optional[str],
        wait: bool,
        session: Session,
        sm_client: Any = None,
        s3_client: Any = None,
    ) -> str:
        """Dispatch the Processing job that bakes the prompt into the dataset in S3.

        Streams the code + prompt-config to S3, submits a Processing job that runs
        ``prompt_finetune_job`` (which streams the dataset S3 -> transform -> S3), and
        returns the output S3 URI. ``sm_client``/``s3_client`` are injectable for testing.
        """
        import io
        import json
        import os
        import shlex
        import tarfile
        import time
        import uuid
        from urllib.parse import urlparse

        region = session.boto_region_name
        s3 = s3_client or session.boto_session.client("s3")
        sm = sm_client or SageMakerClient(session=session.boto_session).sagemaker_client
        job_role = role or TrainDefaults.get_role(sagemaker_session=session)

        run_id = uuid.uuid4().hex[:12]
        bucket = session.default_bucket()
        staging = "from_prompt/%s" % run_id
        output_uri = output_path or "s3://%s/%s/output" % (bucket, staging)

        # Stage the prompt config and the package code the job imports.
        s3.put_object(
            Bucket=bucket,
            Key="%s/prompt_config.json" % staging,
            Body=json.dumps(prompt_cfg).encode(),
        )
        pkg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_optimization")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            # Empty package __init__s so importing the subpackage in the job does not run
            # the full prompt_optimization __init__ (which pulls the whole skeleton that is
            # not shipped to the container). Only the three transform modules are staged.
            for pkg_init in (
                "sagemaker/__init__.py",
                "sagemaker/train/__init__.py",
                "sagemaker/train/prompt_optimization/__init__.py",
            ):
                info = tarfile.TarInfo(pkg_init)
                info.size = 0
                tar.addfile(info, io.BytesIO(b""))
            for module in ("prompt_template.py", "prompt_finetune.py", "prompt_finetune_job.py"):
                tar.add(
                    os.path.join(pkg_dir, module),
                    arcname="sagemaker/train/prompt_optimization/" + module,
                )
        s3.put_object(Bucket=bucket, Key="%s/code/source.tar.gz" % staging, Body=buf.getvalue())

        image = image_uri or cls._default_transform_image(region)
        code_uri = "s3://%s/%s/code/" % (bucket, staging)
        config_uri = "s3://%s/%s/prompt_config.json" % (bucket, staging)
        # The full command is staged as run.sh (SageMaker caps each ContainerEntrypoint
        # member at 256 chars, which the inline command + S3 URIs exceed).
        run_sh = (
            "#!/bin/bash\nset -euo pipefail\n"
            "pip install -q -U boto3 botocore\n"
            "mkdir -p /opt/ml/processing/pkg\n"
            "tar -xzf /opt/ml/processing/code/source.tar.gz -C /opt/ml/processing/pkg\n"
            "PYTHONPATH=/opt/ml/processing/pkg python3 -m "
            "sagemaker.train.prompt_optimization.prompt_finetune_job "
            "--input %s --output %s "
            "--prompt-config /opt/ml/processing/config/prompt_config.json\n"
        ) % (shlex.quote(input_uri), shlex.quote(output_uri))
        s3.put_object(Bucket=bucket, Key="%s/code/run.sh" % staging, Body=run_sh.encode())

        job_name = ("apo-from-prompt-%s" % run_id)[:63]
        sm.create_processing_job(
            ProcessingJobName=job_name,
            RoleArn=job_role,
            AppSpecification={
                "ImageUri": image,
                "ContainerEntrypoint": ["bash", "/opt/ml/processing/code/run.sh"],
            },
            ProcessingInputs=[
                {
                    "InputName": "code",
                    "S3Input": {
                        "S3Uri": code_uri,
                        "LocalPath": "/opt/ml/processing/code",
                        "S3DataType": "S3Prefix",
                        "S3InputMode": "File",
                    },
                },
                {
                    "InputName": "config",
                    "S3Input": {
                        "S3Uri": config_uri,
                        "LocalPath": "/opt/ml/processing/config",
                        "S3DataType": "S3Prefix",
                        "S3InputMode": "File",
                    },
                },
            ],
            ProcessingResources={
                "ClusterConfig": {
                    "InstanceCount": instance_count,
                    "InstanceType": instance_type,
                    "VolumeSizeInGB": volume_size_in_gb,
                }
            },
            StoppingCondition={"MaxRuntimeInSeconds": 86400},
            Environment={"AWS_DEFAULT_REGION": region or "us-west-2"},
            Tags=[{"Key": "apo-from-prompt", "Value": "true"}],
        )
        logger.info("from_prompt: submitted Processing job %s", job_name)

        if wait:
            while True:
                status = sm.describe_processing_job(ProcessingJobName=job_name)[
                    "ProcessingJobStatus"
                ]
                if status in ("Completed", "Failed", "Stopped"):
                    break
                time.sleep(30)
            if status != "Completed":
                raise RuntimeError(
                    "from_prompt transform job %s ended with status %s" % (job_name, status)
                )
        # Normalise a prefix output to the single object the job writes.
        parsed = urlparse(output_uri)
        if not parsed.path.endswith(".jsonl"):
            return output_uri.rstrip("/") + "/from_prompt.jsonl"
        return output_uri

    # AWS-managed Scikit-learn DLC account per region. These images are AWS-owned and
    # pullable cross-account by any customer in-region, so from_prompt needs no image from
    # the caller. The container is only a Python runtime for the S3 -> transform -> S3
    # script (it does not need sklearn); override with image_uri for a custom/VPC image.
    _SKLEARN_DLC_ACCOUNTS = {
        "us-east-1": "683313688378",
        "us-east-2": "257758044811",
        "us-west-1": "746614075791",
        "us-west-2": "246618743249",
        "eu-west-1": "141502667606",
        "eu-central-1": "492215442770",
        "ap-northeast-1": "354813040037",
        "ap-southeast-1": "121021644041",
        "ap-southeast-2": "783357654285",
        "ap-south-1": "720646828776",
    }
    _SKLEARN_DLC_TAG = "sagemaker-scikit-learn:1.2-1"

    @classmethod
    def _default_transform_image(cls, region: str) -> str:
        """Resolve the AWS-managed image for the transform job in ``region``.

        Raises a clear error (listing known regions) when the region is not mapped, so the
        caller can pass ``image_uri`` explicitly rather than hit an opaque pull failure.
        """
        account = cls._SKLEARN_DLC_ACCOUNTS.get(region)
        if not account:
            raise ValueError(
                "from_prompt has no built-in transform image for region %r; pass image_uri=... "
                "with an ECR image your account can pull. Known regions: %s"
                % (region, sorted(cls._SKLEARN_DLC_ACCOUNTS))
            )
        return "%s.dkr.ecr.%s.amazonaws.com/%s" % (account, region, cls._SKLEARN_DLC_TAG)

    def __init__(
        self,
        sagemaker_session: Optional[Session] = None,
        role: Optional[str] = None,
        base_job_name: Optional[str] = None,
        tags: Optional[List[Tag]] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        output_data_config: Optional[shapes.OutputDataConfig] = None,
        input_data_config: Optional[List[Union[Channel, InputData]]] = None,
        environment: Optional[Dict[str, str]] = None,
        training_image: Optional[str] = None,
        base_model_name: Optional[str] = None,
        disable_output_compression: Optional[bool] = False,
        notifications: Optional[Dict[str, Any]] = None,
        recipe_name: Optional[str] = None,
        mlflow_run_id: Optional[str] = None,
        mlflow_experiment_id: Optional[str] = None,
        enforce_sequence_length: bool = False,
    ):
        self.sagemaker_session = sagemaker_session or TrainDefaults.get_sagemaker_session()
        self.role = role
        self.base_job_name = base_job_name
        self.tags = tags
        self.hyperparameters = hyperparameters or {}
        # Preserve the constructor-supplied hyperparameters. The fine-tuning trainers
        # replace ``self.hyperparameters`` with a spec-backed FineTuningOptions after
        # this runs; they re-apply these captured values via _apply_user_hyperparameters
        # so a dict passed at construction is not silently dropped.
        self._constructor_hyperparameters = hyperparameters or {}
        self.output_data_config = output_data_config
        self.input_data_config = input_data_config
        self.environment = environment or {}
        self.training_image = training_image
        self.base_model_name = base_model_name
        self.disable_output_compression = disable_output_compression
        # Serverful (SMTJ) only: pin the Hub recipe by name, and link the job to an MLflow
        # run created in advance in the app given as ``mlflow_resource_arn``.
        self.recipe_name = recipe_name
        self.mlflow_run_id = mlflow_run_id
        self.mlflow_experiment_id = mlflow_experiment_id
        # Serverful (SMTJ) only: when False (default) length options are not capped at the
        # recipe's sequence length; set True to keep the recipe length as the ceiling.
        self.enforce_sequence_length = enforce_sequence_length
        self.notification_rule_arn = None
        self.source_code = None
        self._latest_training_job: Optional[TrainingJob] = None

        # Set up notifications if configured
        if notifications:
            self.notification_rule_arn = self._setup_notifications(notifications)
        self._checkpoint_s3_uri = None

    def _apply_sequence_length_policy(self) -> None:
        """Serverful compute does not cap length options at the recipe's sequence length.

        Serverless keeps the ceiling. On serverful the caller picks the settings and an
        instance that holds them, unless ``enforce_sequence_length=True`` asks to keep the
        recipe length as the ceiling.
        """
        options = getattr(self, "hyperparameters", None)
        if not hasattr(options, "set_sequence_length_enforcement"):
            return
        serverful = isinstance(getattr(self, "compute", None), TrainingJobCompute)
        options.set_sequence_length_enforcement(
            not serverful or bool(getattr(self, "enforce_sequence_length", False))
        )

    def _apply_user_hyperparameters(self, user_hyperparameters: Optional[Dict[str, Any]]) -> None:
        """Apply constructor-supplied hyperparameters onto the resolved FineTuningOptions.

        The fine-tuning trainers replace ``self.hyperparameters`` with a
        ``FineTuningOptions`` built from the model's recipe override-params spec, which
        would otherwise discard any ``hyperparameters`` dict passed at construction. This
        re-applies those user-provided values by routing each one through
        ``FineTuningOptions.__setattr__``, so a dict passed at construction behaves
        exactly like the ``trainer.hyperparameters.<name> = value`` path and is validated
        against the recipe spec:

        * an unknown option name raises ``AttributeError``;
        * an out-of-spec or off-enum value for a known name raises ``ValueError``.

        Values are never silently dropped in favor of the recipe default, which would
        otherwise launch a billable job on a configuration the caller did not set.

        No-op when nothing was supplied or when ``self.hyperparameters`` is not a
        spec-backed ``FineTuningOptions`` (e.g. ``ModelTrainer``'s plain dict).

        Args:
            user_hyperparameters: The hyperparameters dict captured from construction.

        Raises:
            AttributeError: If a supplied name is not a valid option for the recipe.
            ValueError: If a supplied value fails the recipe spec (type/range/enum).
        """
        apply_policy = getattr(self, "_apply_sequence_length_policy", None)
        if apply_policy is not None:
            apply_policy()
        if not user_hyperparameters:
            return
        if not isinstance(getattr(getattr(self, "hyperparameters", None), "_specs", None), dict):
            return
        for name, value in user_hyperparameters.items():
            setattr(self.hyperparameters, name, value)

    def _is_nova_model_for_telemetry(self) -> bool:
        """Check if the model is a Nova model for telemetry tracking."""
        model_name = getattr(self, "_model_name", None)
        return _is_nova_model(model_name) if model_name else False

    def get_resolved_recipe(self) -> Dict[str, Any]:
        """Return the fully resolved recipe configuration.

        Shows the final merged result of base defaults + user recipe + overrides
        after interpolation resolution and validation. Callable before or after train().

        When neither ``recipe`` nor ``overrides`` were provided at construction time
        but hyperparameters have been set directly (e.g. ``trainer.hyperparameters.x = val``),
        those user-set values are treated as implicit overrides so the resolved recipe
        still reflects the user's intent.

        Returns:
            dict: Deep copy of the resolved recipe configuration.

        Raises:
            ValueError: If no recipe, overrides, or direct hyperparameter assignments
                were provided.
        """
        # Fetch full recipe template from Hub to preserve YAML structure
        full_recipe_template = self._fetch_full_recipe_template()

        resolved = get_resolved_recipe_from_context(
            recipe_path=getattr(self, "_recipe_path", None),
            overrides=getattr(self, "_overrides", None),
            hyperparameters=self.hyperparameters if hasattr(self, "hyperparameters") else None,
            resolved_cache=getattr(self, "_resolved_recipe_cache", None),
            template_section="training_config",
            protected_keys={"model_type", "model_name_or_path", "dataset_catalog"},
            full_recipe_template=full_recipe_template,
            compute=getattr(self, "compute", None),
        )

        # Post-resolution patches for display accuracy
        self._patch_resolved_recipe(resolved)

        self._resolved_recipe_cache = resolved
        return copy.deepcopy(resolved)

    def _fetch_full_recipe_template(self) -> Optional[Dict[str, Any]]:
        """Fetch the full recipe template from Hub to preserve YAML structure.

        Returns None if the template can't be fetched (fallback to synthetic template).
        """
        frt = (
            getattr(self.hyperparameters, "_full_recipe_template", None)
            if hasattr(self, "hyperparameters")
            else None
        )
        if isinstance(frt, dict):
            return frt

        if not hasattr(self, "_model_name") or not hasattr(self, "_customization_technique"):
            return None

        try:
            from sagemaker.train.common_utils.finetune_utils import (
                _get_recipe_entry_and_override_spec,
                _extract_recipe_from_helm_template,
            )

            is_hyperpod = isinstance(getattr(self, "compute", None), HyperPodCompute)
            sagemaker_session = TrainDefaults.get_sagemaker_session(
                sagemaker_session=self.sagemaker_session
            )
            platform = "hyperpod" if is_hyperpod else "smtj"

            recipe_name = None if is_hyperpod else getattr(self, "_smtj_recipe_name", None)
            recipe_entry, _ = _get_recipe_entry_and_override_spec(
                model_name=self._model_name,
                customization_technique=self._customization_technique,
                training_type=self.training_type,
                sagemaker_session=sagemaker_session,
                platform=platform,
                **({"recipe_name": recipe_name} if recipe_name else {}),
            )

            s3_client = sagemaker_session.boto_session.client("s3")

            if is_hyperpod:
                hp_uri = recipe_entry["HpEksPayloadTemplateS3Uri"]
                bucket, key = hp_uri.replace("s3://", "").split("/", 1)
                raw = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
                return yaml.safe_load(
                    _extract_recipe_from_helm_template(
                        raw,
                        customization_technique=(
                            self._customization_technique
                            if _is_nova_model(self._model_name)
                            else None
                        ),
                    )
                )
            else:
                smtj_uri = resolve_s3_uri_placeholders(
                    recipe_entry["SmtjRecipeTemplateS3Uri"], sagemaker_session
                )
                uri_path = smtj_uri.replace("s3://", "")
                if uri_path.startswith("arn:"):
                    match = re.match(r"(arn:aws:s3:[^:]*:[^:]*:accesspoint/[^/]+)/(.*)", uri_path)
                    bucket, key = (
                        (match.group(1), match.group(2)) if match else uri_path.split("/", 1)
                    )
                else:
                    bucket, key = uri_path.split("/", 1)
                tmp = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False)
                s3_client.download_file(bucket, key, tmp.name)
                with open(tmp.name, "r") as f:
                    return yaml.safe_load(f)
        except Exception as e:
            logger.debug(f"Could not fetch full recipe template: {e}")
            return None

    def _patch_resolved_recipe(self, resolved: Dict[str, Any]) -> None:
        """Apply post-resolution patches to make the preview match actual job config."""
        from sagemaker.train.recipe_resolver import _set_nested_value, _build_key_path_map

        # Build a map of where keys live in the resolved structure
        patch_values = {}

        # base_job_name → name
        if self.base_job_name:
            patch_values["name"] = _get_unique_name(self.base_job_name)

        # output_s3_path and data_s3_path from trainer config
        if getattr(self, "s3_output_path", None):
            patch_values["output_s3_path"] = self.s3_output_path
        if getattr(self, "training_dataset", None):
            patch_values["data_s3_path"] = self.training_dataset

        # Subclass-specific hyperparameters (e.g. reward_lambda_arn for RLVR)
        patch_values.update(self._get_extra_smtj_hyperparameters())

        if not patch_values:
            return

        # Find where each key lives in the resolved dict and set it
        key_path_map = _build_key_path_map(resolved, set(patch_values.keys()))
        for key, value in patch_values.items():
            dotpath = key_path_map.get(key)
            if dotpath:
                _set_nested_value(resolved, dotpath, value)

    def _get_user_provided_recipe_keys(self) -> set:
        """Return the set of leaf keys the user explicitly provided.

        Collects keys from every source that represents an explicit user choice:

        * direct hyperparameter assignments (``trainer.hyperparameters.x = val``),
          tracked in ``hyperparameters._user_set``;
        * the programmatic ``overrides`` dict passed at construction;
        * the user recipe YAML file passed at construction.

        These are the keys that should be forwarded to a serverless training job,
        alongside the Hub override spec. Full recipe-template internal keys that
        the user never touched are intentionally excluded.

        Returns:
            Set of leaf key names the user explicitly provided. Empty when the
            user provided nothing beyond Hub defaults.
        """
        keys: set = set()

        # Direct hyperparameter assignments (always members of the Hub spec).
        user_set = getattr(getattr(self, "hyperparameters", None), "_user_set", None)
        if isinstance(user_set, set):
            keys.update(user_set)

        # Programmatic overrides dict (may contain non-spec recipe keys).
        overrides = getattr(self, "_overrides", None)
        if isinstance(overrides, dict) and overrides:
            keys.update(flatten_resolved_recipe(overrides).keys())

        # User recipe YAML file (may contain non-spec recipe keys).
        recipe_path = getattr(self, "_recipe_path", None)
        if recipe_path:
            try:
                from sagemaker.train.recipe_resolver import _load_user_recipe

                user_recipe = _load_user_recipe(recipe_path)
                keys.update(flatten_resolved_recipe(user_recipe).keys())
            except Exception as e:  # pragma: no cover - best-effort key discovery
                logger.debug("Could not load user recipe to collect keys: %s", e)

        return keys

    @staticmethod
    def _recipe_leaf_values(recipe: Any) -> Dict[str, Any]:
        """Map each leaf name in a nested recipe dict to its value.

        Lists are kept whole as values. A dotted key (``"training_config.save_steps"``) is
        reduced to its last segment, the name the resolver and the service use. If a leaf
        name appears more than once, the last one wins, as in ``flatten_resolved_recipe``.
        """
        leaves: Dict[str, Any] = {}

        def _walk(obj):
            for key, value in obj.items():
                if isinstance(value, dict):
                    _walk(value)
                else:
                    leaves[str(key).rsplit(".", 1)[-1]] = value

        if isinstance(recipe, dict):
            _walk(recipe)
        return leaves

    def _validate_serverless_override_keys(self) -> set:
        """Reject ``recipe``/``overrides`` changes serverless training would ignore.

        Serverless training builds the job's recipe from the override-spec keys only
        (``self.hyperparameters._specs``); every other recipe field keeps the recipe's
        value. A ``recipe`` or ``overrides`` key outside the spec would be recorded on the
        job but have no effect, so this raises before the job is submitted. This matches
        the ``hyperparameters`` path, where a name outside the spec raises
        ``AttributeError``.

        A key outside the spec whose value equals the recipe's value is allowed, so a
        recipe file copied from the Hub template still works.

        Returns:
            The leaf names provided through ``recipe`` and ``overrides``, with dotted keys
            reduced to their last segment.

        Raises:
            ValueError: If ``recipe`` or ``overrides`` changes one or more recipe values
                that are not configurable hyperparameters for the model.
        """
        from sagemaker.train.recipe_resolver import _load_user_recipe

        user_values: Dict[str, Any] = {}
        recipe_path = getattr(self, "_recipe_path", None)
        if recipe_path:
            user_values.update(self._recipe_leaf_values(_load_user_recipe(recipe_path)))
        overrides = getattr(self, "_overrides", None)
        if isinstance(overrides, dict):
            user_values.update(self._recipe_leaf_values(overrides))

        spec_keys = set(self.hyperparameters._specs)
        candidates = {k: v for k, v in user_values.items() if k not in spec_keys}
        if not candidates:
            return set(user_values)

        template_values = self._recipe_leaf_values(self._fetch_full_recipe_template())

        def _same(a, b):
            return a == b or str(a) == str(b)

        def _bound_spec_key(recipe_value):
            """Spec key a template field is bound to through a {{placeholder}}, if any."""
            if not isinstance(recipe_value, str):
                return None
            match = re.fullmatch(r"\{\{\s*(\w+)\s*\}\}", recipe_value)
            return match.group(1) if match and match.group(1) in spec_keys else None

        rejected = {}
        for key, value in candidates.items():
            if key in template_values:
                bound = _bound_spec_key(template_values[key])
                # A field bound to a spec key takes that key's value, so compare to it.
                base = getattr(self.hyperparameters, bound, None) if bound else template_values[key]
                if _same(value, base):
                    continue
            rejected[key] = template_values.get(key)
        if not rejected:
            return set(user_values)

        lines = []
        for key in sorted(rejected):
            recipe_value = rejected[key]
            bound = _bound_spec_key(recipe_value)
            if bound:
                lines.append(f"  - {key}: set the hyperparameter '{bound}' instead")
            elif key in template_values:
                lines.append(f"  - {key}: not configurable (recipe value: {recipe_value!r})")
            else:
                lines.append(f"  - {key}: not in the recipe")
        model = getattr(self, "_model_name", None) or "this model"
        exc = ValueError(
            f"Serverless training for {model} can't apply these keys from 'recipe' or "
            f"'overrides':\n" + "\n".join(lines) + "\n"
            "Serverless training only applies the model's configurable hyperparameters, so "
            "the job would run with the recipe's values for these keys. Configurable "
            f"hyperparameters: {sorted(spec_keys)}. Remove these keys, or see "
            "trainer.hyperparameters.get_info() for each option's range."
        )
        _emit_failure_telemetry(
            Feature.MODEL_CUSTOMIZATION, "BaseTrainer._validate_serverless_override_keys", exc
        )
        raise exc

    def _apply_recipe_to_hyperparameters(
        self,
        final_hyperparameters: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply resolved recipe values to final_hyperparameters dict.

        If recipe/overrides were provided, or if the user set hyperparameters
        directly via ``.hyperparameters.*``, merges resolved recipe values into
        the hyperparameters dict. All leaf values from the resolved recipe are
        applied — including keys not in the Hub spec subset — enabling
        power users to override any parameter in the full recipe.
        Values are converted to strings (matching the SageMaker API
        expectation for hyperparameter values).

        For serverless training (``self.compute`` is None), only user-provided
        keys (from .hyperparameters.*, recipe or overrides dict) are included because
        CreateTrainingJob limits HyperParameters to
        100 members and the full resolved recipe can exceed that. Serverless training
        also applies only the recipe's override-spec keys, so a ``recipe``/``overrides``
        key outside the spec whose value differs from the recipe raises instead of being
        sent and ignored (see ``_validate_serverless_override_keys``).

        Args:
            final_hyperparameters: The hyperparameters dict from to_dict().

        Returns:
            The updated hyperparameters dict with recipe values applied.

        Raises:
            ValueError: On serverless compute, if ``recipe`` or ``overrides`` changes a
                recipe value that is not a configurable hyperparameter for the model.
        """
        if not hasattr(self, "hyperparameters") or not isinstance(
            getattr(self.hyperparameters, "_specs", None), dict
        ):
            return final_hyperparameters

        try:
            resolved = self.get_resolved_recipe()
        except NoRecipeError:

            return final_hyperparameters

        flat = flatten_resolved_recipe(resolved)

        # Serverless (compute is None) → only user-provided keys + defaults;
        allowed_keys = None
        if getattr(self, "compute", None) is None:
            override_leaf_keys: set = set()
            if self._serverless_overrides_spec_only:
                # Raises before anything is submitted if a non-spec value was changed.
                override_leaf_keys = self._validate_serverless_override_keys()
            try:
                allowed_keys = self._get_user_provided_recipe_keys()
            except Exception as e:
                logger.warning(
                    "Failed to determine user-provided recipe keys (%s); "
                    "falling back to submitting the full resolved recipe.",
                    e,
                )
                allowed_keys = None
            if self._serverless_overrides_spec_only:
                # Serverless applies spec keys only; never send the rest.
                spec_keys = set(self.hyperparameters._specs)
                allowed_keys = (
                    spec_keys
                    if allowed_keys is None
                    else (set(allowed_keys) | override_leaf_keys) & spec_keys
                )

        for k, v in flat.items():
            if v is None:
                continue
            if allowed_keys is not None and k not in allowed_keys:
                continue
            # A pipeline variable the user set wins over the recipe value, as a literal does.
            if isinstance(final_hyperparameters.get(k), PipelineVariable):
                continue
            final_hyperparameters[k] = str(v) if not isinstance(v, str) else v

        return final_hyperparameters

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="BaseTrainer.estimate_cost")
    def estimate_cost(self, **kwargs):
        """Estimate this training run's cost from the trainer's own model, dataset and hyperparameters.

        Before :meth:`train`, an SFT trainer returns the exact cost and an RL trainer returns the most the run
        can bill if every response reaches the sampling cap. After ``train()`` on a
        :class:`MultiTurnRLTrainer`, it returns a range read from the job's billed tokens.

        Supported: :class:`SFTTrainer` and :class:`MultiTurnRLTrainer`. RLVR jobs are billed per hour of
        training, not per token, so :class:`RLVRTrainer` raises ``NotImplementedError``.

        Args:
            dataset: Rows to estimate from, instead of reading ``training_dataset``.
            max_rows: Read at most this many rows of the training dataset.
            job: The job (or its name) to read billed usage from; defaults to the last job ``train()`` started.
            max_turns: For :class:`MultiTurnRLTrainer` before launch: the most model calls the agent makes per
                rollout (``1`` for a single-turn agent). The job config does not record it.
            context_limit: For a multi-turn agent, the context window to price each call at; read from the
                tokenizer when omitted.
            max_budget_usd: Sets ``fits_budget`` on the result.
            price_per_1m: Optional. Your own prices (for example private pricing) as USD per 1M tokens for
                ``prefill``, ``sample`` and ``train``, used instead of the list price.
            **kwargs: Hyperparameter overrides (``prompts_per_step``, ``rollouts_per_prompt``, ``steps``,
                ``max_tokens``,
                ``epochs``) and pricing or tokenizer options passed to
                :func:`sagemaker.train.budget.estimate_cost`.

        Returns:
            sagemaker.train.budget.Estimate: ``summary()`` gives one line, for example
            ``Max $6.99 at list price if every response reaches max_tokens=8192. ...``.
        """
        from sagemaker.train.budget.trainer import estimate_trainer_cost

        return estimate_trainer_cost(self, **kwargs)

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="BaseTrainer.show_metrics",
        telemetry_params=[
            ("compute", TelemetryParamType.ATTR_TYPE),
        ],
    )
    def show_metrics(
        self,
        metrics: Optional[List[str]] = None,
        starting_step: Optional[int] = None,
        ending_step: Optional[int] = None,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
    ) -> Any:
        """Plot training metrics from CloudWatch logs (Nova) or MLflow (OSS).

        For Nova models, parses CloudWatch logs for training_loss, lr, and reward_score.
        For non-Nova (OSS) models, pulls metrics from MLflow (requires mlflow_resource_arn
        to be configured on the trainer or auto-resolved).

        Args:
            metrics: Optional list of metric names to plot. If None, plots all
                available metrics for the training technique.
            starting_step: Only plot metrics from this global step onwards.
            ending_step: Only plot metrics up to this global step.
            start_time: Optional start time for log retrieval. Accepts a
                datetime object or epoch milliseconds (int). When not provided,
                auto-resolved from the training job's start time.
            end_time: Optional end time for log retrieval. Accepts a
                datetime object or epoch milliseconds (int). When not provided,
                defaults to now.

        Returns:
            pandas.DataFrame containing the extracted metrics.

        Raises:
            NotImplementedError: If the training technique does not support metric
                extraction (e.g., DPO).
            PermissionError: If CloudWatch logs cannot be read because the caller's
                credentials are expired/invalid or lack CloudWatch Logs permissions.
            ValueError: If no training job has been run yet, no logs/metrics
                are found, or MLflow is not configured for OSS models.
        """
        # Resolve the job reference. Prefer latest_training_job (CreateTrainingJob),
        # fall back to _latest_job (generic CreateJob API used by MTRL).
        resolved_job = self.latest_training_job
        if resolved_job is None:
            latest_job = getattr(self, "_latest_job", None)
            if latest_job is None:
                raise ValueError(
                    "No training job found. Call .train() first, then call .show_metrics() "
                    "to view training metrics. If training has already completed, attach "
                    "the job with trainer.latest_training_job = TrainingJob.get('<job-name>') "
                    "or trainer._latest_job = '<job-name>'."
                )
            # For AgentRFTJob (MTRL), delegate to its own get_training_metrics()
            # which fetches metrics from MLflow via the Job API (not TrainingJob).
            if isinstance(latest_job, AgentRFTJob):
                return latest_job.get_training_metrics()
            resolved_job = (
                latest_job.job_name if hasattr(latest_job, "job_name") else str(latest_job)
            )

        # Route based on model type
        model_name = getattr(self, "_model_name", None)
        is_nova = _is_nova_model(model_name) if model_name else False

        if is_nova:
            return self._show_metrics_cloudwatch(
                resolved_job, metrics, starting_step, ending_step, start_time, end_time
            )
        else:
            return self._show_metrics_mlflow(resolved_job, metrics, starting_step, ending_step)

    def _show_metrics_mlflow(
        self,
        resolved_job,
        metrics: Optional[List[str]] = None,
        starting_step: Optional[int] = None,
        ending_step: Optional[int] = None,
    ) -> None:
        """Pull and plot training metrics from MLflow for non-Nova models."""
        training_job = resolved_job

        # Resolve the TrainingJob object if it's a string
        if isinstance(training_job, str):
            logger.info(f"Resolving training job: {training_job}")
            training_job = TrainingJob.get(training_job_name=training_job)

        # Validate MLflow is configured
        mlflow_config = getattr(training_job, "mlflow_config", None)
        if not mlflow_config or not getattr(mlflow_config, "mlflow_resource_arn", None):
            raise ValueError(
                "show_metrics() for non-Nova models requires MLflow to be configured. "
                "Either pass mlflow_resource_arn when creating the trainer, or ensure "
                "your account has an MLflow app set up."
            )

        mlflow_details = getattr(training_job, "mlflow_details", None)
        if not mlflow_details or not getattr(mlflow_details, "mlflow_run_id", None):
            raise ValueError(
                "No MLflow run ID found on the training job. "
                "MLflow metrics are only available after the job completes. "
                "If the job is still running, wait for it to finish and try again. "
                f"MLflow app ARN: {mlflow_config.mlflow_resource_arn}"
            )

        logger.info(
            f"Fetching metrics from MLflow app: {mlflow_config.mlflow_resource_arn}, "
            f"run: {mlflow_details.mlflow_run_id}"
        )

        plot_training_metrics(training_job, metrics=metrics)

    def _show_metrics_cloudwatch(
        self,
        resolved_job,
        metrics: Optional[List[str]] = None,
        starting_step: Optional[int] = None,
        ending_step: Optional[int] = None,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
    ) -> Any:
        """Parse and plot training metrics from CloudWatch logs (Nova models)."""

        training_job = resolved_job
        if hasattr(training_job, "training_job_name"):
            job_id = training_job.training_job_name
        elif isinstance(training_job, str):
            job_id = training_job
        else:
            job_id = str(training_job)

        # Determine platform from compute config
        compute = getattr(self, "compute", None)

        # Get customization technique
        customization_technique = getattr(self, "_customization_technique", None)
        if not customization_technique:
            raise ValueError(
                "Could not determine training technique. "
                "show_metrics() requires a trainer with a known customization technique."
            )

        # Resolve session
        sagemaker_session = TrainDefaults.get_sagemaker_session(
            sagemaker_session=self.sagemaker_session
        )

        # Resolve start_time: user-provided > training job metadata > None
        start_time_ms = None
        if start_time is not None:
            if isinstance(start_time, _datetime):
                start_time_ms = int(start_time.timestamp() * 1000)
            else:
                start_time_ms = int(start_time)
        elif hasattr(training_job, "training_start_time") and training_job.training_start_time:
            try:
                start_time_ms = int(training_job.training_start_time.timestamp() * 1000)
            except Exception:
                pass

        # Resolve end_time: user-provided > None (defaults to now in fetch layer)
        end_time_ms = None
        if end_time is not None:
            if isinstance(end_time, _datetime):
                end_time_ms = int(end_time.timestamp() * 1000)
            else:
                end_time_ms = int(end_time)

        return fetch_and_plot_metrics(
            job_id=job_id,
            compute=compute,
            customization_technique=customization_technique,
            sagemaker_session=sagemaker_session,
            metrics=metrics,
            starting_step=starting_step,
            ending_step=ending_step,
            start_time=start_time_ms,
            end_time=end_time_ms,
        )

    def _setup_notifications(self, notifications: Optional[Dict[str, Any]]) -> Optional[str]:
        """Set up EventBridge notifications for the training job.

        Called internally by trainer.train() after job submission when a
        notifications config is provided.

        Args:
            notifications: Notification configuration dict with keys:
                - sns_topic_arn (str, required): ARN of the SNS topic.
                - events (list[str], optional): Job statuses to notify on.
                    Defaults to ["Completed", "Failed", "Stopped"].
                - event_bus_arn (str, optional): EventBridge bus ARN.
                    Defaults to the account's default bus.
                - job_name_prefix (str, optional): Only notify for jobs
                    with names matching this prefix.

        Returns:
            The EventBridge rule ARN if notifications were set up, None otherwise.

        Raises:
            NotImplementedError: If compute is HyperPodCompute.
            ValueError: If the config is invalid.
            PermissionError: If the caller lacks required permissions.
        """
        if not notifications:
            return None

        # Validate compute type
        if isinstance(getattr(self, "compute", None), HyperPodCompute):
            raise NotImplementedError("Job notifications are not supported for HyperPod compute.")

        # Validate config
        if not isinstance(notifications, dict):
            raise ValueError(
                "notifications must be a dict with at least 'sns_topic_arn'. "
                "Example: {'sns_topic_arn': 'arn:aws:sns:us-east-1:123456789012:my-topic'}"
            )

        sns_topic_arn = notifications.get("sns_topic_arn")
        if not sns_topic_arn:
            raise ValueError(
                "notifications config requires 'sns_topic_arn'. "
                "Example: {'sns_topic_arn': 'arn:aws:sns:us-east-1:123456789012:my-topic'}"
            )

        rule_arn = enable_notifications(
            sns_topic_arn=sns_topic_arn,
            sagemaker_session=TrainDefaults.get_sagemaker_session(
                sagemaker_session=self.sagemaker_session
            ),
            events=notifications.get("events"),
            event_bus_arn=notifications.get("event_bus_arn"),
            job_name_prefix=notifications.get("job_name_prefix"),
        )

        logger.debug("Notification rule ARN: %s", rule_arn)
        return rule_arn

    def delete_notification_rule(
        self,
        rule_arn: str,
        event_bus_arn: Optional[str] = None,
    ) -> str:
        """Delete an SDK-created EventBridge notification rule.

        Args:
            rule_arn: The ARN of the rule to delete.
            event_bus_arn: Optional EventBridge bus ARN. Defaults to "default".

        Returns:
            The name of the deleted rule.
        """
        return delete_notification_rule(
            sagemaker_session=TrainDefaults.get_sagemaker_session(
                sagemaker_session=self.sagemaker_session
            ),
            rule_arn=rule_arn,
            event_bus_arn=event_bus_arn,
        )

    def list_notification_rules(
        self,
        event_bus_arn: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """List all SDK-created EventBridge notification rules.

        Returns:
            List of dicts with 'name', 'arn', and 'state' for each rule.
        """
        return list_notification_rules(
            sagemaker_session=TrainDefaults.get_sagemaker_session(
                sagemaker_session=self.sagemaker_session
            ),
            event_bus_arn=event_bus_arn,
        )

    @_telemetry_emitter(
        feature=Feature.MODEL_CUSTOMIZATION,
        func_name="BaseTrainer.stream_logs",
        telemetry_params=[
            ("compute", TelemetryParamType.ATTR_TYPE),
        ],
    )
    def stream_logs(
        self, poll: int = 5, start_time: Optional[Any] = None, tail_lines: Optional[int] = None
    ) -> None:
        """Stream CloudWatch logs in real-time (like ``kubectl logs -f``).

        Continuously polls for new log events and prints them as they arrive.
        Blocks until the training job reaches a terminal state (SMTJ) or
        the user interrupts with Ctrl+C (HyperPod).

        Args:
            poll: Polling interval in seconds between log fetches. Defaults to 5.
            start_time: Optional start time to stream logs from. Accepts a
                datetime object or epoch milliseconds (int). Useful when
                attaching to a job that's already running. If not provided,
                auto-resolved from the training job's start time (SMTJ) or
                defaults to now (HyperPod).
            tail_lines: Optional maximum number of most recent log lines to
                print. Logs are returned in chronological order; when specified,
                only the last ``tail_lines`` entries are shown (similar to
                ``kubectl logs --tail``). Useful for quickly checking the latest
                output of long-running jobs without scrolling through the full
                history. If not provided, streams all logs until the job
                completes.

        Raises:
            ValueError: If no training job has been run yet.
        """
        # Resolve the job reference. Prefer latest_training_job (CreateTrainingJob),
        # fall back to _latest_job (generic CreateJob API used by MTRL).
        resolved_job = self.latest_training_job
        if resolved_job is None:
            latest_job = getattr(self, "_latest_job", None)
            if latest_job is None:
                raise ValueError(
                    "No training job found. Call .train(wait=False) first, "
                    "then call .stream_logs() to stream logs in real-time. "
                    "If training has already completed, attach the job with "
                    "trainer.latest_training_job = TrainingJob.get('<job-name>') or "
                    "trainer._latest_job = '<job-name>'."
                )
            # For AgentRFTJob (MTRL), delegate to its own stream_logs which
            # uses the correct log group (/aws/sagemaker/Job/AgentRFT).
            if isinstance(latest_job, AgentRFTJob):
                latest_job.sagemaker_session = self.sagemaker_session
                latest_job.stream_logs(poll=poll, start_time=start_time)
                return
            resolved_job = (
                latest_job.job_name if hasattr(latest_job, "job_name") else str(latest_job)
            )

        # Resolve start_time for SMHP jobs
        start_time_ms = None
        if start_time is not None:
            if isinstance(start_time, _datetime):
                start_time_ms = int(start_time.timestamp() * 1000)
            else:
                start_time_ms = int(start_time)

        training_job = resolved_job
        compute = getattr(self, "compute", None)

        if isinstance(compute, HyperPodCompute):
            self._stream_logs_smhp(
                training_job, compute, poll, start_time_ms, tail_lines=tail_lines
            )
        else:
            self._stream_logs_smtj(training_job, poll, start_time_ms, tail_lines=tail_lines)

    def _stream_logs_smtj(
        self, training_job, poll: int, start_time_ms=None, tail_lines: Optional[int] = None
    ) -> None:
        """Stream logs for an SMTJ training job."""

        if hasattr(training_job, "training_job_name"):
            job_name = training_job.training_job_name
        else:
            job_name = str(training_job)

        log_group = "/aws/sagemaker/TrainingJobs"

        sagemaker_session = TrainDefaults.get_sagemaker_session(
            sagemaker_session=self.sagemaker_session
        )

        streamer = LogStreamer(
            log_group=log_group,
            job_name=job_name,
            sagemaker_session=sagemaker_session,
            start_time_ms=start_time_ms,
        )

        logger.info("Streaming logs for job: %s", job_name)
        logger.info("Log group: %s", log_group)

        def _get_status() -> str:
            job = TrainingJob.get(training_job_name=job_name)
            return job.training_job_status

        stream_log_loop(streamer, poll, _get_status, tail_lines=tail_lines)

    def _stream_logs_smhp(
        self, training_job, compute, poll: int, start_time_ms=None, tail_lines: Optional[int] = None
    ) -> None:
        """Stream logs for a HyperPod job using LogStreamer with filter mode.

        Delegates to stream_log_loop for consistent behavior with SMTJ/MTRL paths.
        HyperPod jobs have no simple status API, so the status function always
        returns "InProgress" — the loop exits via KeyboardInterrupt or tail_lines.
        """

        if isinstance(training_job, str):
            job_id = training_job
        elif hasattr(training_job, "training_job_name"):
            job_id = training_job.training_job_name
        else:
            job_id = str(training_job)

        sagemaker_session = TrainDefaults.get_sagemaker_session(
            sagemaker_session=self.sagemaker_session
        )
        log_group = _get_smhp_log_group(compute.cluster_name, sagemaker_session.sagemaker_client)

        logger.info(f"Streaming logs for HyperPod job: {job_id}")
        logger.info(f"Cluster: {compute.cluster_name}")
        logger.info(f"Log group: {log_group}")
        logger.info("Press Ctrl+C to stop streaming.")

        # Pick start time (user-provided > training job start time > now)
        if start_time_ms is None:
            if hasattr(training_job, "training_start_time") and training_job.training_start_time:
                try:
                    start_time_ms = int(training_job.training_start_time.timestamp() * 1000)
                except Exception:
                    start_time_ms = int(time.time() * 1000)
            else:
                start_time_ms = int(time.time() * 1000)

        streamer = LogStreamer(
            log_group=log_group,
            job_name=job_id,
            sagemaker_session=sagemaker_session,
            filter_pattern=f'"{job_id}"',
            start_time_ms=start_time_ms,
        )

        # HyperPod jobs have no simple status API — always report "InProgress"
        # so the loop runs until KeyboardInterrupt or tail_lines completes.
        def _get_status() -> str:
            return "InProgress"

        stream_log_loop(streamer, poll, _get_status, tail_lines=tail_lines)

    def _validate_instance_count(self, instance_count, sagemaker_session, compute):
        """Validate instance/node count against allowed values from SMHP recipe.

        For HyperPod compute, raises ValueError on mismatch since the recipe's
        node count constraints are hard requirements for distributed training.
        For SMTJ compute, logs a warning instead since SMTJ may support counts
        not listed in the SMHP recipe depending on the model.
        """
        return self._validate_instance_counts([instance_count], sagemaker_session, compute)

    def _validate_instance_counts(self, instance_counts, sagemaker_session, compute):
        """Validate every instance/node count in ``instance_counts`` (see above).

        ``instance_preferences`` entries each carry their own count, so each distinct count is
        checked once; an unset count (None) is skipped. The Hub enum is read once.
        """
        smhp_replicas_enum = _get_smhp_replicas_enum(
            model_name=self._model_name,
            customization_technique=self._customization_technique,
            training_type=self.training_type,
            sagemaker_session=sagemaker_session,
        )
        checked = []
        for instance_count in instance_counts:
            if instance_count is None or instance_count in checked:
                continue
            checked.append(instance_count)
            if smhp_replicas_enum and instance_count not in smhp_replicas_enum:
                if isinstance(compute, HyperPodCompute):
                    raise ValueError(
                        f"Node/Instance count '{instance_count}' is not supported. "
                        f"Allowed values: {sorted(smhp_replicas_enum)}."
                    )
                logger.warning(
                    f"Instance count '{instance_count}' is not in the recommended values "
                    f"{sorted(smhp_replicas_enum)} from the model recipe. "
                    f"This may or may not work depending on the model. "
                    f"Proceeding anyway for SMTJ compute."
                )
        return smhp_replicas_enum

    def _validate_instance_type(self, instance_type, sagemaker_session):
        """Validate instance type against allowed values from SMHP recipe."""
        smhp_instance_type_enum = _get_smhp_instance_type_enum(
            model_name=self._model_name,
            customization_technique=self._customization_technique,
            training_type=self.training_type,
            sagemaker_session=sagemaker_session,
        )

        if smhp_instance_type_enum and instance_type not in smhp_instance_type_enum:
            raise ValueError(
                f"Instance type '{instance_type}' is not supported. "
                f"Allowed values: {sorted(smhp_instance_type_enum)}."
            )
        return smhp_instance_type_enum

    @abstractmethod
    def train(
        self,
        input_data_config: List[InputData],
        wait: bool = True,
        logs: bool = True,
        wait_timeout: Optional[int] = None,
        dry_run: bool = False,
        on_submit: Optional[Callable[[TrainingJob], None]] = None,
    ):
        """Common training method that calls the specific implementation.

        ``on_submit`` is called once with the created ``TrainingJob`` as soon as the
        service accepts the job and before any wait, so a caller can record the job
        name or ARN of a long run without ``wait=False`` plus a second lookup.
        """

    def _get_extra_smtj_hyperparameters(self) -> Dict[str, Any]:
        """Return extra hyperparameters to inject for SMTJ training.

        Subclasses can override this to add trainer-specific hyperparameters
        (e.g. RLVRTrainer adds ``reward_lambda_arn``).

        Returns:
            Dict of additional hyperparameters to merge.
        """
        return {}

    def _build_serverful_mlflow_hyperparameters(
        self,
        mlflow_tracking_uri: str,
        mlflow_experiment_name: str,
        mlflow_run_name: str,
    ) -> Dict[str, str]:
        """Return the ``SageMaker.Mlflow*`` hyperparameters that link a serverful job to MLflow.

        Empty when no MLflow app is set. ``SageMaker.MlflowExperimentId`` and
        ``SageMaker.MlflowRunId`` are added when the caller passes a run created in advance
        (``mlflow_experiment_id`` and ``mlflow_run_id``, both required together).

        Raises:
            ValueError: a run id is given without an MLflow app, or only one of the run id
                and the experiment id is given.
        """
        run_id = getattr(self, "mlflow_run_id", None)
        experiment_id = getattr(self, "mlflow_experiment_id", None)
        if (run_id or experiment_id) and not mlflow_tracking_uri:
            raise ValueError(
                "mlflow_run_id and mlflow_experiment_id need mlflow_resource_arn "
                "(the MLflow app the run lives in)."
            )
        if bool(run_id) != bool(experiment_id):
            raise ValueError(
                "mlflow_run_id and mlflow_experiment_id must be given together: the run "
                "belongs to an experiment, and the job links to both."
            )
        if not mlflow_tracking_uri:
            return {}
        hyperparameters = {
            "SageMaker.MlflowResourceArn": mlflow_tracking_uri,
            "SageMaker.MlflowExperimentName": mlflow_experiment_name,
            "SageMaker.MlflowRunName": mlflow_run_name,
        }
        if run_id:
            hyperparameters["SageMaker.MlflowExperimentId"] = str(experiment_id)
            hyperparameters["SageMaker.MlflowRunId"] = str(run_id)
        return hyperparameters

    def _train_serverful_smtj(
        self,
        training_dataset=None,
        validation_dataset=None,
        wait=True,
        wait_timeout=None,
        poll=5,
        dry_run=False,
        on_submit=None,
    ):
        """Execute training on serverful SageMaker Training Job (SMTJ) compute.

        Uses ModelTrainer.from_recipe() with the model's recipe template from
        SageMaker Hub, running on user-specified instances.

        This method is shared across SFT, DPO, and RLVR trainers. The only
        trainer-specific variation is the ``customization_technique`` (derived
        from ``self._customization_technique``) and any extra hyperparameters
        from ``_get_extra_smtj_hyperparameters()``.
        """
        sagemaker_session = TrainDefaults.get_sagemaker_session(
            sagemaker_session=self.sagemaker_session
        )
        role = self.role

        compute = self.compute
        customization_technique = self._customization_technique

        # Candidate instance types, in priority order: the ``instance_preferences`` entries,
        # or the single ``instance_type``.
        instance_preferences = getattr(compute, "instance_preferences", None)
        if not isinstance(instance_preferences, (list, tuple)) or not instance_preferences:
            instance_preferences = None
        if instance_preferences and len(instance_preferences) > _MAX_INSTANCE_PREFERENCES:
            raise ValueError(
                f"instance_preferences accepts at most {_MAX_INSTANCE_PREFERENCES} entries, "
                f"got {len(instance_preferences)}."
            )
        if instance_preferences:
            candidate_instance_types = [p.instance_type for p in instance_preferences]
            # Each entry carries its own count, or shares the job-level one (see
            # ``validate_instance_preferences``). The first entry is the one the recipe is
            # rendered from (``ModelTrainer.from_recipe``).
            candidate_instance_counts = [
                (
                    p.instance_count
                    if isinstance(getattr(p, "instance_count", None), int)
                    else compute.instance_count
                )
                for p in instance_preferences
            ]
        else:
            candidate_instance_types = [compute.instance_type]
            candidate_instance_counts = [compute.instance_count]

        # The recipe comes from the model and technique (or an explicit ``recipe_name``),
        # never from the instance; the named instance(s) are then checked against it. The
        # same recipe is used for the template, the override spec and the image below.
        selected_recipe_name = None
        recipe_family = None
        if not _is_nova_model(self._model_name):
            selected_recipe, recipe_family = resolve_serverful_recipe(
                model_name=self._model_name,
                customization_technique=customization_technique,
                training_type=self.training_type,
                sagemaker_session=sagemaker_session,
                instance_types=candidate_instance_types,
                recipe_name=getattr(self, "recipe_name", None),
            )
            selected_recipe_name = selected_recipe.get("Name")
            self._smtj_recipe_name = selected_recipe_name
            logger.info(
                "Serverful recipe '%s' (%s) selected for %s",
                selected_recipe_name,
                recipe_family,
                candidate_instance_types,
            )

        # Resolve the recipe S3 URI from hub metadata
        recipe_s3_uri = get_recipe_s3_uri(
            model_name=self._model_name,
            customization_technique=customization_technique,
            training_type=self.training_type,
            sagemaker_session=sagemaker_session,
            **({"recipe_name": selected_recipe_name} if selected_recipe_name else {}),
        )

        logger.debug(f"SMTJ recipe S3 URI: {recipe_s3_uri}")

        # Download recipe from S3 to a local temp file
        recipe_s3_uri = resolve_s3_uri_placeholders(recipe_s3_uri, sagemaker_session)

        s3_client = sagemaker_session.boto_session.client("s3")
        uri_path = recipe_s3_uri.replace("s3://", "")

        # Handle S3 access point ARN URIs
        if uri_path.startswith("arn:"):
            match = re.match(r"(arn:aws:s3:[^:]*:[^:]*:accesspoint/[^/]+)/(.*)", uri_path)
            if match:
                bucket = match.group(1)
                key = match.group(2)
            else:
                raise ValueError(f"Cannot parse S3 access point ARN: {uri_path}")
        else:
            bucket, key = uri_path.split("/", 1)

        recipe_tmp = tempfile.NamedTemporaryFile(
            prefix="smtj_recipe_", suffix=".yaml", delete=False
        )
        s3_client.download_file(bucket, key, recipe_tmp.name)
        recipe_local_path = recipe_tmp.name

        # Resolve datasets up front so their paths can be injected into the recipe
        # before rendering. The recipe maps data.train_files -> {{data_path}} and
        # data.val_files -> {{validation_data_path}}; these are mounted into the
        # container as SageMaker input channels (train/validation), so the recipe
        # must point at the local channel mount paths, not be left empty.
        resolved_training_dataset = training_dataset or self.training_dataset
        resolved_validation_dataset = validation_dataset or self.validation_dataset

        def _channel_mount_path(dataset_uri, channel_name):
            """Map an S3 dataset URI to the container path where its channel mounts."""
            mount_dir = "/opt/ml/input/data/" + channel_name
            # A pipeline variable has no value until the run, and the recipe is
            # rendered when the step is built, so only the channel directory is known.
            if isinstance(dataset_uri, PipelineVariable):
                return mount_dir
            basename = dataset_uri.rstrip("/").rsplit("/", 1)[-1]
            # A trailing object key with an extension is mounted as that file; an
            # S3 prefix (directory) is mounted as the channel directory itself.
            if "." in basename:
                return mount_dir + "/" + basename
            return mount_dir

        # Render {{placeholder}} values in the recipe template with defaults
        from sagemaker.train.common_utils.finetune_utils import (
            _render_recipe_placeholders,
            _get_smtj_override_spec,
            _resolve_base_model_weights_s3_uri,
        )

        override_spec = _get_smtj_override_spec(
            model_name=self._model_name,
            customization_technique=customization_technique,
            training_type=self.training_type,
            sagemaker_session=sagemaker_session,
            **({"recipe_name": selected_recipe_name} if selected_recipe_name else {}),
        )

        # The SMHP (HyperPod) override spec is the default recipe's: it has no ``recipe_name``
        # and cannot describe a recipe pinned by name. So its instance-type and node-count
        # enums apply only when the recipe was not pinned. A pinned recipe is checked against
        # its own Hub ``SupportedInstanceTypes`` by ``resolve_serverful_recipe`` above.
        recipe_pinned = bool(getattr(self, "recipe_name", None))

        # Validates instance type using SMHP override spec as SMTJ override spec doesn't
        # contain instance type. The enum belongs to the LLMFT recipe's SMHP spec, so the
        # check applies when the chosen recipe is LLMFT; a verl recipe's Hub list is a
        # tested set, not a limit (see _recipe_supports_instance).
        smhp_instance_type_enum = None
        if recipe_family != "verl" and not recipe_pinned:
            for _instance_type in candidate_instance_types:
                smhp_instance_type_enum = self._validate_instance_type(
                    _instance_type, sagemaker_session
                )
            if not smhp_instance_type_enum:
                logger.warning(
                    f"SMHP recipe for {self._model_name}/{self._customization_technique} did not "
                    f"provide a valid instance_type enum. "
                    "Instance type validation will be skipped."
                )

        # Validate each instance count against allowed values from the SMHP recipe.
        smhp_replicas_enum = None
        if not recipe_pinned:
            smhp_replicas_enum = self._validate_instance_counts(
                candidate_instance_counts, sagemaker_session, compute
            )

        if smhp_replicas_enum:
            override_spec.setdefault("replicas", {})["enum"] = smhp_replicas_enum
            if hasattr(self, "hyperparameters") and hasattr(self.hyperparameters, "_specs"):
                self.hyperparameters._specs.setdefault("replicas", {})["enum"] = smhp_replicas_enum
                if not hasattr(self.hyperparameters, "replicas"):
                    # The count of the entry the recipe is rendered from.
                    object.__setattr__(
                        self.hyperparameters, "replicas", candidate_instance_counts[0]
                    )
        elif not recipe_pinned:
            logger.warning(
                f"SMHP recipe for {self._model_name}/{self._customization_technique} did not provide a "
                f"valid replicas enum. "
                "Instance count validation will be skipped."
            )

        # Inject the resolved dataset channel paths so the rendered recipe's
        # train_files / val_files are non-empty (the container aborts otherwise).
        def _set_spec_default(spec, key, value):
            entry = spec.get(key)
            if isinstance(entry, dict):
                entry["default"] = value
            else:
                spec[key] = {"default": value, "type": "string"}

        # For OSS/LLMFT models the recipe's model_name_or_path feeds straight into
        # AutoModelForCausalLM.from_pretrained(), so it must point at HF-format weights
        # on the local filesystem. When the Hub override spec leaves it empty, deliver
        # the SageMaker-prepared base weights via a dedicated "model" input channel and
        # point model_name_or_path at that channel's local mount.
        # Scoped to non-Nova: Nova recipes resolve model_name_or_path through
        # _get_args_from_nova_recipe (into the base_model hyperparameter), so this
        # OSS-specific workaround must never touch the Nova flow.
        base_model_weights_uri = (
            getattr(self, "model_source", None) if not _is_nova_model(self._model_name) else None
        )
        if not _is_nova_model(self._model_name):
            model_name_or_path_spec = override_spec.get("model_name_or_path")
            if model_name_or_path_spec is not None:
                current_default = (
                    model_name_or_path_spec.get("default", "")
                    if isinstance(model_name_or_path_spec, dict)
                    else model_name_or_path_spec
                )
                if not current_default and not base_model_weights_uri:
                    base_model_weights_uri = _resolve_base_model_weights_s3_uri(
                        model_name=self._model_name,
                        sagemaker_session=sagemaker_session,
                    )
                if base_model_weights_uri:
                    _set_spec_default(
                        override_spec,
                        "model_name_or_path",
                        "/opt/ml/input/data/model",
                    )

        if resolved_training_dataset:
            _set_spec_default(
                override_spec,
                "data_path",
                _channel_mount_path(resolved_training_dataset, "train"),
            )
        if resolved_validation_dataset:
            _set_spec_default(
                override_spec,
                "validation_data_path",
                _channel_mount_path(resolved_validation_dataset, "validation"),
            )

        # Point the recipe's output/training dir at the local SageMaker model dir so the
        # trained model is written there and SageMaker uploads it to s3_output_path as
        # model.tar.gz. Without this, the recipe's {{output_path}} renders empty and the
        # container writes the model to a local cwd that never gets uploaded (job succeeds
        # but no artifact lands in S3). The llmft container uses local paths for output
        # (e.g. the metering callback writes to /opt/ml/metering), so /opt/ml/model is the
        # correct target. Scoped to non-Nova: Nova uses a managed escrow output mechanism.
        if not _is_nova_model(self._model_name) and "output_path" in override_spec:
            _set_spec_default(override_spec, "output_path", "/opt/ml/model")

        # MLflow configuration: inject tracking URI, experiment name, and run name
        # into the recipe override spec so they render into {{mlflow_*}} placeholders.
        # Uses the shared resolve helper to default empty names to base_job_name when
        # a tracking URI is set (prevents OSS container recipe validation failures).
        job_base_name = self.base_job_name or f"{self._model_name}-{customization_technique}"
        mlflow_tracking_uri, mlflow_experiment_name, mlflow_run_name = (
            resolve_mlflow_tracking_fields(
                mlflow_tracking_uri=getattr(self, "mlflow_resource_arn", None),
                mlflow_experiment_name=getattr(self, "mlflow_experiment_name", None),
                mlflow_run_name=getattr(self, "mlflow_run_name", None),
                base_job_name=job_base_name,
            )
        )
        if mlflow_tracking_uri:
            _set_spec_default(override_spec, "mlflow_tracking_uri", mlflow_tracking_uri)
            _set_spec_default(override_spec, "mlflow_experiment_name", mlflow_experiment_name)
            _set_spec_default(override_spec, "mlflow_run_name", mlflow_run_name)
            # The recipe's mlflow.run_id placeholder: without it the trainer starts its own
            # run instead of logging to the one the caller pre-created.
            if getattr(self, "mlflow_run_id", None):
                _set_spec_default(override_spec, "mlflow_run_id", str(self.mlflow_run_id))

        if (
            mlflow_tracking_uri
            and not getattr(self, "mlflow_run_id", None)
            and not _is_nova_model(self._model_name)
        ):
            logger.warning(
                "mlflow_resource_arn is set without mlflow_run_id. The job carries the MLflow "
                "app and the experiment and run names as hyperparameters, but the container logs "
                "to the run its recipe names, not to %r, and nothing ties that run to this job. "
                "Create a run in the app first and pass mlflow_experiment_id and mlflow_run_id "
                "to link the job to it.",
                mlflow_run_name,
            )

        if getattr(self, "mlflow_run_id", None) and isinstance(sagemaker_session, PipelineSession):
            logger.warning(
                "mlflow_run_id %s is written into the pipeline definition when the pipeline is "
                "built, so every execution and retry of that pipeline logs to this one MLflow "
                "run. Create a run per execution and rebuild the pipeline to give each its own.",
                self.mlflow_run_id,
            )

        # Link the job to an MLflow run: serverful jobs reject CreateTrainingJob.MlflowConfig,
        # so the link is the ``SageMaker.Mlflow*`` hyperparameters the container reads. The
        # run is created by the caller beforehand; the SDK does not create it. Not for Nova:
        # its recipes take their MLflow settings through the recipe placeholders above, and
        # its jobs never carried these keys.
        mlflow_job_hyperparameters = (
            {}
            if _is_nova_model(self._model_name)
            else self._build_serverful_mlflow_hyperparameters(
                mlflow_tracking_uri, mlflow_experiment_name, mlflow_run_name
            )
        )

        # Inject user-set hyperparameters into the recipe before rendering.
        # For LLMFT/SMTJ the recipe YAML is the source of truth: ModelTrainer.from_recipe
        # ignores the hyperparameters dict for non-Nova recipes, so values the user set on
        # self.hyperparameters (e.g. global_batch_size, learning_rate, max_epochs) must be
        # rendered into the recipe's {{placeholders}} or they are silently dropped in favor
        # of the Hub spec defaults.
        def _yaml_safe_default(value):
            # Render floats in decimal form: scientific notation like "5e-06" is parsed
            # as a string by YAML, which breaks numeric recipe fields.
            if isinstance(value, float):
                s = format(value, ".12f").rstrip("0")
                return s + "0" if s.endswith(".") else s
            return value

        for hp_key in getattr(self.hyperparameters, "_user_set", None) or []:
            if hp_key in override_spec:
                hp_value = getattr(self.hyperparameters, hp_key, None)
                if hp_value is not None:
                    _set_spec_default(override_spec, hp_key, _yaml_safe_default(hp_value))

        # Enforce selected lengths fit the recipe's supported sequence length.
        if hasattr(self.hyperparameters, "validate_length_constraints"):
            self.hyperparameters.validate_length_constraints()

        # Build hyperparameters early to inject into recipe template before runtime.
        final_hyperparameters = self.hyperparameters.to_dict()
        _validate_hyperparameter_values(final_hyperparameters)

        # Allow subclasses to inject extra hyperparameters
        extra_hp = self._get_extra_smtj_hyperparameters()
        if extra_hp:
            final_hyperparameters.update(extra_hp)

        # Merge user-provided recipe/overrides into hyperparameters
        final_hyperparameters = self._apply_recipe_to_hyperparameters(final_hyperparameters)

        # Inject all final hyperparameters into the override spec
        for hp_key, hp_value in final_hyperparameters.items():
            if hp_value is not None and hp_value != "":
                _set_spec_default(override_spec, hp_key, hp_value)

        # Serverful compute renders the recipe when the step is built, before a pipeline
        # variable has a value, and the recipe containers do not read HyperParameters.
        pipeline_variable_keys = [
            spec_key
            for spec_key, spec in override_spec.items()
            if isinstance(spec.get("default") if isinstance(spec, dict) else spec, PipelineVariable)
        ]
        if pipeline_variable_keys:
            raise ValueError(
                f"Hyperparameters {pipeline_variable_keys} are pipeline variables. Serverful "
                "compute writes hyperparameters into the recipe when the pipeline is built, so "
                "they must be literal values. Pass literal values and update the pipeline to "
                "change them, or use serverless compute."
            )

        # Job-level ``SageMaker.*`` hyperparameters ride along to ModelTrainer.from_recipe,
        # which keeps them while dropping the recipe-level ones.
        final_hyperparameters = {**final_hyperparameters, **mlflow_job_hyperparameters}

        with open(recipe_local_path, "r") as f:
            recipe_content = f.read()
        if getattr(self, "mlflow_run_id", None) and "{{mlflow_run_id}}" not in recipe_content:
            logger.warning(
                "The recipe template has no {{mlflow_run_id}} placeholder, so mlflow_run_id %s "
                "does not reach the container, which then logs to a run of its own.",
                self.mlflow_run_id,
            )
        recipe_content = _render_recipe_placeholders(recipe_content, override_spec)

        # Inject model_source into the recipe as model_name_or_path for iterative
        # training (resuming from a previously trained checkpoint).
        # Only applies to Nova models — OSS models handle this via the input channel.
        if getattr(self, "model_source", None) and _is_nova_model(self._model_name):
            recipe_dict = yaml.safe_load(recipe_content)

            applied = False
            if "run" in recipe_dict and isinstance(recipe_dict["run"], dict):
                recipe_dict["run"]["model_name_or_path"] = self.model_source
                applied = True

            if not applied:
                logger.warning(
                    "model checkpoint path was provided but the expected recipe path for "
                    "'model_name_or_path' was not found. The checkpoint path will not be applied."
                )
            else:
                recipe_content = yaml.dump(recipe_dict, default_flow_style=False, sort_keys=False)
                logger.info(f"Overriding model_name_or_path with checkpoint: {self.model_source}")

        with open(recipe_local_path, "w") as f:
            f.write(recipe_content)

        logger.debug(f"Recipe downloaded and rendered to: {recipe_local_path}")

        # Resolve training image
        training_image = self.training_image
        if not training_image:
            training_image = get_training_image(
                model_name=self._model_name,
                customization_technique=customization_technique,
                training_type=self.training_type,
                sagemaker_session=sagemaker_session,
                **({"recipe_name": selected_recipe_name} if selected_recipe_name else {}),
            )
        if not training_image:
            raise ValueError(
                "training_image is required for SMTJ compute but could not be resolved "
                "from model metadata. Pass it explicitly via the trainer's "
                "training_image parameter."
            )

        # Build compute config for ModelTrainer
        if instance_preferences:
            # The ordered list goes to CreateTrainingJob as is (plan-backed entries first).
            # ``instance_type`` is left unset: the two are mutually exclusive.
            trainer_compute = TrainingJobCompute(
                instance_preferences=list(instance_preferences),
                instance_count=compute.instance_count,
                volume_size_in_gb=compute.volume_size_in_gb,
                keep_alive_period_in_seconds=compute.keep_alive_period_in_seconds,
                training_plan_arn=compute.training_plan_arn,
            )
        else:
            trainer_compute = TrainingJobCompute(
                instance_type=compute.instance_type,
                instance_count=compute.instance_count,
                volume_size_in_gb=compute.volume_size_in_gb,
                keep_alive_period_in_seconds=compute.keep_alive_period_in_seconds,
                training_plan_arn=compute.training_plan_arn,
            )

        # Build input data config (datasets resolved earlier for recipe injection)
        # Build input data config
        resolved_training_dataset = training_dataset or self.training_dataset
        resolved_validation_dataset = validation_dataset or self.validation_dataset

        # Use "Converse" S3DataType for Nova SFT and DPO datasets
        is_nova = _is_nova_model(self._model_name)
        use_converse = is_nova and customization_technique not in ("RLVR", "RLAIF")
        s3_data_type = "Converse" if use_converse else "S3Prefix"

        input_data_list = []
        if resolved_training_dataset:
            input_data_list.append(
                InputData(
                    channel_name="train",
                    data_source=S3DataSource(
                        s3_uri=resolved_training_dataset,
                        s3_data_type=s3_data_type,
                        s3_data_distribution_type="FullyReplicated",
                    ),
                )
            )
        if resolved_validation_dataset:
            input_data_list.append(
                InputData(
                    channel_name="validation",
                    data_source=S3DataSource(
                        s3_uri=resolved_validation_dataset,
                        s3_data_type=s3_data_type,
                        s3_data_distribution_type="FullyReplicated",
                    ),
                )
            )

        # For OSS/LLMFT models, deliver the SageMaker-prepared base model weights as a
        # "model" channel (mounted at /opt/ml/input/data/model). The recipe's
        # model_name_or_path was pointed at that mount above.
        if base_model_weights_uri:
            input_data_list.append(
                InputData(
                    channel_name="model",
                    data_source=S3DataSource(
                        s3_uri=base_model_weights_uri,
                        s3_data_type="S3Prefix",
                        s3_data_distribution_type="FullyReplicated",
                    ),
                )
            )

        # Build networking config
        networking = None
        if self.networking:
            networking = Networking(
                security_group_ids=getattr(self.networking, "security_group_ids", None),
                subnets=getattr(self.networking, "subnets", None),
            )

        # Create ModelTrainer from recipe
        base_job_name = self.base_job_name or f"{self._model_name}-{customization_technique}"

        # Build output data config from s3_output_path if provided
        output_data_config = None
        if self.s3_output_path:
            output_config_kwargs = {"s3_output_path": self.s3_output_path}
            if getattr(self, "disable_output_compression", False):
                output_config_kwargs["compression_type"] = "NONE"
            output_data_config = OutputDataConfig(**output_config_kwargs)

        model_trainer = ModelTrainer.from_recipe(
            training_recipe=recipe_local_path,
            compute=trainer_compute,
            networking=networking,
            stopping_condition=self.stopping_condition,
            training_image=training_image,
            input_data_config=input_data_list if input_data_list else None,
            output_data_config=output_data_config,
            hyperparameters=final_hyperparameters,
            environment=self.environment or None,
            sagemaker_session=sagemaker_session,
            role=role,
            base_job_name=base_job_name,
            tags=self.tags,
        )

        # In a PipelineSession, ModelTrainer.train returns its step arguments. Hand them
        # back so the pipeline replays the inner call and captures its CreateTrainingJob
        # request. This comes before data path validation: the path may be a pipeline
        # parameter that doesn't exist yet.
        if isinstance(sagemaker_session, PipelineSession):
            return model_trainer.train(wait=False, logs=False)

        # Validate data paths exist before submission
        if resolved_training_dataset:
            validate_data_path_exists(
                resolved_training_dataset, sagemaker_session, label="training dataset"
            )
        if resolved_validation_dataset:
            validate_data_path_exists(
                resolved_validation_dataset, sagemaker_session, label="validation dataset"
            )

        if dry_run:
            logger.info("Dry-run validation passed. No job submitted.")
            return None

        # Execute training. The job is submitted first and waited on afterwards, so the
        # callback sees it before the wait starts.
        model_trainer.train(wait=False, logs=False)
        self._record_submitted_job(model_trainer.latest_training_job, on_submit)
        if wait and self._latest_training_job is not None:
            self._latest_training_job.wait(logs=True)

        if wait:
            job_name = None
            if hasattr(self._latest_training_job, "training_job_name"):
                job_name = self._latest_training_job.training_job_name
            elif hasattr(self._latest_training_job, "name"):
                job_name = self._latest_training_job.name
            if job_name:
                try:
                    checkpoint_path = self._resolve_checkpoint_from_manifest(
                        job_name=job_name,
                        output_s3_path=self.s3_output_path,
                        sagemaker_session=sagemaker_session,
                    )
                    if checkpoint_path:
                        self._latest_training_job.model_artifacts = shapes.ModelArtifacts(
                            s3_model_artifacts=checkpoint_path
                        )
                        logger.info("Resolved checkpoint for %s: %s", job_name, checkpoint_path)
                except Exception as e:
                    logger.warning(
                        "Could not resolve checkpoint from manifest for %s: %s",
                        job_name,
                        e,
                    )

        return self._latest_training_job

    @staticmethod
    def _resolve_checkpoint_from_manifest(
        job_name: str,
        output_s3_path: Optional[str],
        sagemaker_session=None,
    ) -> Optional[str]:
        """Resolve the model checkpoint S3 path from a training job's manifest.

        Supports both platforms:
        - **SMHP (HyperPod)**: reads ``{output_s3_path}/{job_name}/manifest.json``
          directly from S3.
        - **SMTJ (Serverful)**: downloads
          ``{output_s3_path}/{job_name}/output/output.tar.gz``, extracts
          ``manifest.json`` from the archive.

        The manifest contains a ``checkpoint_s3_bucket`` field pointing to the
        final checkpoint location on S3 (e.g. in the customer-escrow bucket).

        Args:
            job_name: The training job name.
            output_s3_path: The S3 output path configured for the training job.
            sagemaker_session: SageMaker session (used for region/boto client).

        Returns:
            The S3 URI of the checkpoint, or None if unavailable.
        """
        if not output_s3_path:
            return None

        parsed = urlparse(output_s3_path)
        bucket = parsed.netloc
        base_key = parsed.path.lstrip("/").rstrip("/")

        region = None
        if sagemaker_session and hasattr(sagemaker_session, "boto_session"):
            region = sagemaker_session.boto_session.region_name

        s3_client = boto3.client("s3", region_name=region) if region else boto3.client("s3")

        manifest = None

        # Try SMHP format first: manifest.json directly in S3
        manifest_key = f"{base_key}/{job_name}/manifest.json"
        try:
            response = s3_client.get_object(Bucket=bucket, Key=manifest_key)
            manifest = json.loads(response["Body"].read())
        except Exception:
            pass

        # Try SMTJ format: manifest.json inside output.tar.gz
        if manifest is None:
            tar_key = f"{base_key}/{job_name}/output/output.tar.gz"
            try:
                with tempfile.NamedTemporaryFile() as tmp_file:
                    s3_client.download_file(bucket, tar_key, tmp_file.name)
                    with tarfile.open(tmp_file.name, "r:gz") as tar:
                        manifest_file = tar.extractfile("manifest.json")
                        if manifest_file is not None:
                            manifest = json.loads(manifest_file.read())
            except Exception:
                pass

        if manifest is None:
            return None

        checkpoint_path = manifest.get("checkpoint_s3_bucket")
        if not checkpoint_path or not checkpoint_path.strip():
            return None

        # The manifest may store a relative path (SMHP convention). If it
        # doesn't start with s3://, it's relative and we cannot resolve it
        # without knowing the escrow bucket. Return as-is if it's absolute.
        if not checkpoint_path.startswith("s3://"):
            return None

        checkpoint_path = checkpoint_path.strip()

        return checkpoint_path

    def _train_hyperpod(
        self,
        training_dataset=None,
        validation_dataset=None,
        wait=True,
        wait_timeout=None,
        poll=5,
        dry_run=False,
        on_submit=None,
    ):
        """Execute training on a SageMaker HyperPod cluster.

        Uses the HyperPod CLI to connect to the cluster and submit a training job
        using a recipe-based approach. Shared across trainers that support HyperPod
        (SFT, DPO, RLVR, CPT).

        Returns:
            TrainingJob: A handle named after the submitted HyperPod job, the same object
            ``on_submit`` gets and ``latest_training_job`` holds, or ``None`` for a
            ``dry_run``. Read ``training_job_name`` for the job name.
        """

        sagemaker_session = TrainDefaults.get_sagemaker_session(
            sagemaker_session=self.sagemaker_session
        )

        compute = self.compute

        if not compute.cluster_name:
            raise ValueError("cluster_name is required in HyperPodCompute for HyperPod training.")

        # HyperPod submits via the HyperPod CLI running as the *caller's* identity,
        # so there is no execution role to resolve here; this verifies the caller's
        # cluster-connect permissions (warn, non-blocking).
        TrainDefaults.verify_hyperpod_caller_permissions(
            sagemaker_session=sagemaker_session,
            cluster_name=compute.cluster_name,
        )

        # Validate HyperPod cluster capacity before proceeding
        is_nova = _is_nova_model(self._model_name)
        validate_hyperpod_compute(
            compute=compute,
            sagemaker_session=sagemaker_session,
            is_nova=is_nova,
        )

        namespace = compute.namespace or "kubeflow"

        # Connect to the HyperPod cluster
        try:
            subprocess.run(
                [
                    "hyperpod",
                    "connect-cluster",
                    "--cluster-name",
                    compute.cluster_name,
                    "--namespace",
                    namespace,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "The 'hyperpod' CLI is not installed or not on PATH. "
                "Install it with: pip install hyperpod"
            )

        # Resolve training image
        # Try SMHP image first (since we're in _train_hyperpod), then fall back
        # to SMTJ image with tag replacement as a fallback.
        training_image = self.training_image
        if not training_image:
            training_image = get_hyperpod_training_image(
                model_name=self._model_name,
                customization_technique=self._customization_technique,
                training_type=self.training_type,
                sagemaker_session=sagemaker_session,
            )
            if not training_image:
                smtj_image = get_training_image(
                    model_name=self._model_name,
                    customization_technique=self._customization_technique,
                    training_type=self.training_type,
                    sagemaker_session=sagemaker_session,
                )
                if smtj_image:
                    training_image = smtj_image.replace("SM-TJ-", "SM-HP-")

        # RFT/RLVR on HyperPod requires the TRAIN-specific image tag.
        if training_image and "SM-HP-RFT-" in training_image and "TRAIN" not in training_image:
            training_image = training_image.replace("SM-HP-RFT-", "SM-HP-RFT-TRAIN-")

        if not training_image:
            raise ValueError(
                "training_image is required for HyperPod compute but could not be resolved "
                f"from model metadata for model '{self._model_name}' with customization "
                f"technique '{self._customization_technique}'. Pass it explicitly via the "
                "trainer's training_image parameter."
            )

        job_base_name = self.base_job_name or f"{self._model_name}-{self._customization_technique}"

        # Validate node_count against allowed values from SMHP recipe
        self._validate_instance_count(compute.node_count, sagemaker_session, compute)

        # Resolve and validate the recipe (3-level merge: base → user recipe → overrides)
        try:
            resolved = self.get_resolved_recipe()
            additional_overrides = flatten_resolved_recipe(resolved)
        except NoRecipeError:
            additional_overrides = {}

        # Add HyperPod-specific fields not in the recipe
        additional_overrides["name"] = _get_unique_name(job_base_name)
        if compute.node_count:
            additional_overrides["replicas"] = compute.node_count

        # Data paths
        resolved_training_dataset = training_dataset or self.training_dataset
        resolved_validation_dataset = validation_dataset or self.validation_dataset
        if resolved_training_dataset:
            additional_overrides["data_s3_path"] = resolved_training_dataset
        if resolved_validation_dataset:
            additional_overrides["validation_data_s3_path"] = resolved_validation_dataset

        # Output path
        if self.s3_output_path:
            additional_overrides["output_s3_path"] = self.s3_output_path

        # MLflow configuration
        mlflow_uri, mlflow_exp, mlflow_run = resolve_mlflow_tracking_fields(
            mlflow_tracking_uri=getattr(self, "mlflow_resource_arn", None),
            mlflow_experiment_name=getattr(self, "mlflow_experiment_name", None),
            mlflow_run_name=getattr(self, "mlflow_run_name", None),
            base_job_name=job_base_name,
        )
        if mlflow_uri:
            additional_overrides["mlflow_tracking_uri"] = mlflow_uri
            additional_overrides["mlflow_experiment_name"] = mlflow_exp
            additional_overrides["mlflow_run_name"] = mlflow_run

        # Render recipe with all overrides baked in and write to CLI directory
        recipe_cli_path = get_hyperpod_recipe_path(
            model_name=self._model_name,
            customization_technique=self._customization_technique,
            training_type=self.training_type,
            sagemaker_session=sagemaker_session,
            job_name=job_base_name,
            additional_overrides=additional_overrides,
        )
        logger.info(f"HyperPod recipe resolved: {recipe_cli_path}")

        # Only instance_type, container, and model_name_or_path remain as override parameters
        override_parameters = {}
        if compute.instance_type:
            override_parameters["instance_type"] = compute.instance_type
        if training_image:
            override_parameters["container"] = training_image
        if getattr(self, "model_source", None):
            override_parameters["recipes.run.model_name_or_path"] = self.model_source

        # Validate data paths exist before submission
        if resolved_training_dataset:
            validate_data_path_exists(
                resolved_training_dataset, sagemaker_session, label="training dataset"
            )
        if resolved_validation_dataset:
            validate_data_path_exists(
                resolved_validation_dataset, sagemaker_session, label="validation dataset"
            )

        if dry_run:
            logger.info("Dry-run validation passed. No job submitted.")
            return None

        # Submit job
        start_job_cmd = [
            "hyperpod",
            "start-job",
            "--namespace",
            namespace,
            "--recipe",
            recipe_cli_path,
        ]
        if override_parameters:
            start_job_cmd.extend(["--override-parameters", json.dumps(override_parameters)])

        logger.info(f"Submitting HyperPod job: {' '.join(start_job_cmd)}")

        try:
            start_result = subprocess.run(
                start_job_cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to start HyperPod job: {e.stderr}")
            raise

        # Extract job name from output
        matched = re.search(r"NAME: (\S+)", start_result.stdout)
        if not matched:
            raise ValueError(
                f"Could not find job name in HyperPod CLI output: {start_result.stdout}"
            )

        job_name = matched.group(1)
        logger.info(f"HyperPod job submitted: {job_name}")

        training_job = TrainingJob(training_job_name=job_name)
        self._record_submitted_job(training_job, on_submit)
        if wait:
            try:
                checkpoint_path = self._resolve_checkpoint_from_manifest(
                    job_name=job_name,
                    output_s3_path=self.s3_output_path,
                    sagemaker_session=sagemaker_session,
                )
                if checkpoint_path:
                    training_job.model_artifacts = shapes.ModelArtifacts(
                        s3_model_artifacts=checkpoint_path
                    )
            except Exception as e:
                logger.warning("Could not resolve checkpoint from manifest for %s: %s", job_name, e)

        return training_job
