Model Training
===============

SageMaker Python SDK V3 provides a unified **ModelTrainer** class that replaces the framework-specific estimators from V2. This single class handles PyTorch, TensorFlow, Scikit-learn, XGBoost, and custom containers through a consistent interface.

Key Benefits of V3 Training
---------------------------

* **Unified Interface**: Single ``ModelTrainer`` class replaces multiple framework-specific estimators
* **Simplified Configuration**: Object-oriented API with auto-generated configs aligned with AWS APIs
* **Reduced Boilerplate**: Streamlined workflows with intuitive interfaces

Quick Start Example
-------------------

.. code-block:: python

   from sagemaker.train import ModelTrainer
   from sagemaker.train.configs import InputData

   trainer = ModelTrainer(
       training_image="my-training-image",
       role="arn:aws:iam::123456789012:role/SageMakerRole"
   )

   train_data = InputData(
       channel_name="training",
       data_source="s3://my-bucket/train"
   )

   trainer.train(input_data_config=[train_data])



Local Container Training
------------------------


Run training jobs in Docker containers on your local machine for rapid development and debugging before deploying to SageMaker cloud instances. Local mode requires Docker to be installed and running.

**Session Setup and Image Retrieval:**

.. code-block:: python

   from sagemaker.core.helper.session_helper import Session
   from sagemaker.core import image_uris

   sagemaker_session = Session()
   region = sagemaker_session.boto_region_name

   training_image = image_uris.retrieve(
       framework="pytorch",
       region=region,
       version="2.0.0",
       py_version="py310",
       instance_type="ml.m5.xlarge",
       image_scope="training"
   )

**Configuring Local Container Training:**

.. code-block:: python

   from sagemaker.train.model_trainer import ModelTrainer, Mode
   from sagemaker.train.configs import SourceCode, Compute, InputData

   source_code = SourceCode(
       source_dir="./source",
       entry_script="train.py",
   )

   compute = Compute(
       instance_type="local_cpu",
       instance_count=1,
   )

   train_data = InputData(
       channel_name="train",
       data_source="./data/train",
   )

   model_trainer = ModelTrainer(
       training_image=training_image,
       sagemaker_session=sagemaker_session,
       source_code=source_code,
       compute=compute,
       input_data_config=[train_data],
       base_job_name="local-training",
       training_mode=Mode.LOCAL_CONTAINER,
   )

   model_trainer.train()

Key points:

- Use ``instance_type="local_cpu"`` or ``"local_gpu"`` for local execution
- Set ``training_mode=Mode.LOCAL_CONTAINER`` to run in Docker
- Local data paths are mounted directly into the container
- Training artifacts are saved to the current working directory

:doc:`Full example notebook <../v3-examples/training-examples/local-training-example>`



Distributed Local Training
--------------------------


Test multi-node distributed training locally using multiple Docker containers before deploying to cloud. This uses the ``Torchrun`` distributed driver to coordinate training across containers.

**Configuring Distributed Local Training:**

.. code-block:: python

   from sagemaker.train.model_trainer import ModelTrainer, Mode
   from sagemaker.train.configs import SourceCode, Compute, InputData
   from sagemaker.train.distributed import Torchrun

   source_code = SourceCode(
       source_dir="./source",
       entry_script="train.py",
   )

   distributed = Torchrun(
       process_count_per_node=1,
   )

   compute = Compute(
       instance_type="local_cpu",
       instance_count=2,  # Two containers for distributed training
   )

   model_trainer = ModelTrainer(
       training_image=training_image,
       sagemaker_session=sagemaker_session,
       source_code=source_code,
       distributed=distributed,
       compute=compute,
       input_data_config=[train_data, test_data],
       base_job_name="distributed-local-training",
       training_mode=Mode.LOCAL_CONTAINER,
   )

   model_trainer.train()

Key points:

- ``instance_count=2`` launches two Docker containers
- ``Torchrun`` handles process coordination across containers
- ``process_count_per_node`` controls how many training processes run per container
- Temporary directories (``shared``, ``algo-1``, ``algo-2``) are cleaned up automatically after training

:doc:`Full example notebook <../v3-examples/training-examples/distributed-local-training-example>`



Hyperparameter Management
-------------------------


ModelTrainer supports loading hyperparameters from JSON files, YAML files, or Python dictionaries. File-based hyperparameters provide better version control and support for complex nested structures.

**Loading Hyperparameters from JSON:**

.. code-block:: python

   from sagemaker.train.model_trainer import ModelTrainer
   from sagemaker.train.configs import SourceCode

   source_code = SourceCode(
       source_dir="./source",
       requirements="requirements.txt",
       entry_script="train.py",
   )

   trainer = ModelTrainer(
       training_image=training_image,
       hyperparameters="hyperparameters.json",  # Path to JSON file
       source_code=source_code,
       base_job_name="hp-json-training",
   )

   trainer.train()

**Loading Hyperparameters from YAML:**

.. code-block:: python

   trainer = ModelTrainer(
       training_image=training_image,
       hyperparameters="hyperparameters.yaml",  # Path to YAML file
       source_code=source_code,
       base_job_name="hp-yaml-training",
   )

   trainer.train()

**Using a Python Dictionary:**

.. code-block:: python

   trainer = ModelTrainer(
       training_image=training_image,
       hyperparameters={
           "epochs": 10,
           "learning_rate": 0.001,
           "batch_size": 32,
           "model_config": {"hidden_size": 256, "num_layers": 3},
       },
       source_code=source_code,
       base_job_name="hp-dict-training",
   )

   trainer.train()

Key points:

- JSON and YAML files support complex nested structures (dicts, lists, booleans, floats)
- Hyperparameters are passed to the training script as command-line arguments
- They are also available via the ``SM_HPS`` environment variable as a JSON string
- All three approaches (JSON, YAML, dict) produce identical training behavior

:doc:`Full example notebook <../v3-examples/training-examples/hyperparameter-training-example>`



JumpStart Training
------------------


Train pre-configured models from the SageMaker JumpStart hub using ``ModelTrainer.from_jumpstart_config()``. JumpStart provides optimized training scripts, default hyperparameters, and curated datasets for hundreds of models.

**Training a HuggingFace BERT Model:**

.. code-block:: python

   from sagemaker.train.model_trainer import ModelTrainer
   from sagemaker.core.jumpstart import JumpStartConfig
   from sagemaker.core.helper.session_helper import Session, get_execution_role

   sagemaker_session = Session()
   role = get_execution_role()

   bert_config = JumpStartConfig(
       model_id="huggingface-spc-bert-base-cased",
   )

   bert_trainer = ModelTrainer.from_jumpstart_config(
       jumpstart_config=bert_config,
       base_job_name="jumpstart-bert",
       hyperparameters={
           "epochs": 1,
           "learning_rate": 5e-5,
           "train_batch_size": 32,
       },
       sagemaker_session=sagemaker_session,
   )

   bert_trainer.train()

**Training an XGBoost Classification Model:**

.. code-block:: python

   xgboost_config = JumpStartConfig(
       model_id="xgboost-classification-model",
   )

   xgboost_trainer = ModelTrainer.from_jumpstart_config(
       jumpstart_config=xgboost_config,
       base_job_name="jumpstart-xgboost",
       hyperparameters={
           "num_round": 10,
           "max_depth": 5,
           "eta": 0.2,
           "objective": "binary:logistic",
       },
       sagemaker_session=sagemaker_session,
   )

   xgboost_trainer.train()

**Discovering Available JumpStart Models:**

.. code-block:: python

   from sagemaker.core.jumpstart.notebook_utils import list_jumpstart_models
   from sagemaker.core.jumpstart.search import search_public_hub_models

   # List all available models
   models = list_jumpstart_models()

   # Filter by framework
   hf_models = list_jumpstart_models(filter="framework == huggingface")

   # Search with queries
   results = search_public_hub_models(query="bert")

   # Complex queries with filters
   text_gen = search_public_hub_models(query="@task:text-generation")

**Reading a Hub Model's Metadata:**

.. code-block:: python

   from datetime import timedelta

   from sagemaker.core.resources import HubContent

   # Every model of the public hub, with the fields the hub tags it with. get_all serves the
   # hub catalog cache, built like the JumpStart models cache: an LRU cache of hubs in memory
   # (6 hour horizon) backed by one JSON file per hub. The first call describes every model
   # on a thread pool, a call inside the horizon makes no request, and a call after it lists
   # the hub and describes only the models whose version changed.
   small_sft_models = [
       content.hub_content_name
       for content in HubContent.get_all(hub_name="SageMakerPublicHub", hub_content_type="Model")
       if content.supports_technique("sft") and content.model_size in ("<1b", "1b-10b")
   ]

   # The ListHubContents filters apply to the cached catalog, so a filtered call costs no request.
   newest_qwen3 = HubContent.get_all(
       hub_name="SageMakerPublicHub",
       hub_content_type="Model",
       name_contains="qwen3",
       sort_by="CreationTime",
       sort_order="Descending",
   )
   HubContent.set_cache_kwargs(cache_expiration_horizon=timedelta(days=1))

   # One model; the document fills in fields the 50-keyword cap dropped
   content = HubContent.get(
       hub_name="SageMakerPublicHub",
       hub_content_type="Model",
       hub_content_name="meta-textgeneration-llama-3-2-1b",
   )
   print(content.license, content.provider, content.tasks, content.fine_tuning_techniques())

   # Server-side search on the document fields, paged for you. A Metadata value matches the
   # document spelling, case-sensitive: Apache-2.0 and meta, not apache-2.0 and Meta.
   from sagemaker.core.hub_content import HubContentFilter

   apache_meta_models = HubContent.search(
       "SageMakerPublicHub",
       filters=[
           HubContentFilter.metadata("license", "Apache-2.0"),
           HubContentFilter.metadata("provider", "meta"),
       ],
   )

Key points:

- ``from_jumpstart_config()`` auto-configures training image, instance type, and default hyperparameters
- Override any default hyperparameters while keeping proven defaults for the rest
- JumpStart provides built-in datasets so you can start training immediately
- Supports HuggingFace, XGBoost, CatBoost, LightGBM, and many more frameworks
- Use ``list_jumpstart_models()`` and ``search_public_hub_models()`` to discover available models
- ``HubContent`` exposes ``tasks``, ``license``, ``provider``, ``model_size``, ``context_window``, ``languages``, ``capabilities``, and ``recipes`` read from its search keywords and document, so no caller parses ``HubContentSearchKeywords`` by hand
- ``HubContent.search()`` filters a hub server side on ``Metadata.<Field>`` through ``HubContentFilter``, inside the 20-filter and 1024-character service limits, and returns the matching ``HubContent`` list. A ``Metadata`` value is case-sensitive and matches the document spelling (``Apache-2.0``, ``meta``), while the keyword accessors return the lowercase keyword
- ``HubContent.get_all()`` serves a hub from ``HubCatalogCache``, the same ``LRUCache`` shape as ``JumpStartModelsCache`` (20 hubs, 6 hour horizon), backed by one JSON file per hub under ``SAGEMAKER_HUB_CACHE_DIR`` or the user cache directory. It describes only the contents whose ``HubContentVersion`` changed, on a thread pool of the host default size with adaptive retries, and applies the ``ListHubContents`` filters to the cached catalog. ``refresh_cache()`` lists again and reports the counts, ``clear_cache()`` drops the memory and the file, and ``set_cache_kwargs()`` tunes the horizon, the item cap, the worker count, and the directory

:doc:`Full example notebook <../v3-examples/training-examples/jumpstart-training-example>`



Custom Distributed Training Drivers
------------------------------------


Create custom distributed training drivers by extending ``DistributedConfig`` for specialized coordination logic, framework integration, or advanced debugging.

**Defining a Custom Driver:**

.. code-block:: python

   from sagemaker.train.distributed import DistributedConfig

   class CustomDriver(DistributedConfig):
       process_count_per_node: int = None

       @property
       def driver_dir(self) -> str:
           return "./custom_drivers"

       @property
       def driver_script(self) -> str:
           return "driver.py"

The driver script (``driver.py``) receives environment variables including ``SM_DISTRIBUTED_CONFIG``, ``SM_HPS``, ``SM_SOURCE_DIR``, and ``SM_ENTRY_SCRIPT`` to coordinate training.

**Using the Custom Driver with ModelTrainer:**

.. code-block:: python

   from sagemaker.train.model_trainer import ModelTrainer
   from sagemaker.train.configs import SourceCode

   source_code = SourceCode(
       source_dir="./scripts",
       entry_script="entry_script.py",
   )

   custom_driver = CustomDriver(process_count_per_node=2)

   model_trainer = ModelTrainer(
       training_image=training_image,
       hyperparameters={"epochs": 10},
       source_code=source_code,
       distributed=custom_driver,
       base_job_name="custom-distributed",
   )

   model_trainer.train()

Key points:

- Extend ``DistributedConfig`` and implement ``driver_dir`` and ``driver_script`` properties
- The driver script manages process launching and coordination
- Environment variables provide access to hyperparameters, source code location, and distributed config
- Useful for custom frameworks, specialized coordination patterns, or advanced debugging

:doc:`Full example notebook <../v3-examples/training-examples/custom-distributed-training-example>`



Instance Preferences
--------------------


Provide an ordered list of candidate instance types and the platform launches the job on the first type with available capacity, instead of failing when one scarce type is unavailable.

**Ordered Candidates:**

.. code-block:: python

   from sagemaker.core import image_uris
   from sagemaker.train.model_trainer import ModelTrainer
   from sagemaker.core.training.configs import Compute, SourceCode
   from sagemaker.core.shapes import InstancePreference

   # The image is fixed at submission time while the instance type is not:
   # resolve it from one of the candidates and list only types that can run it.
   gpu_training_image = image_uris.retrieve(
       framework="pytorch",
       region=region,
       version="2.0.0",
       py_version="py310",
       instance_type="ml.p5.48xlarge",
       image_scope="training",
   )

   compute = Compute(
       instance_preferences=[
           InstancePreference(instance_type="ml.p5.48xlarge"),
           InstancePreference(instance_type="ml.p4d.24xlarge"),
           InstancePreference(instance_type="ml.g5.12xlarge"),
       ],
       instance_count=2,
   )

   model_trainer = ModelTrainer(
       training_image=gpu_training_image,
       source_code=SourceCode(source_dir="./source", entry_script="train.py"),
       compute=compute,
       base_job_name="instance-preferences-training",
   )

   model_trainer.train()

**Per-Candidate Instance Counts and Training Plans:**

.. code-block:: python

   compute = Compute(
       instance_preferences=[
           InstancePreference(
               instance_type="ml.p5.48xlarge",
               instance_count=2,
               training_plan_arns=[p5_plan_arn],
           ),
           InstancePreference(instance_type="ml.p4d.24xlarge", instance_count=4),
       ],
   )

**Identifying the Instance Type That Ran:**

.. code-block:: python

   training_job = model_trainer.latest_training_job
   training_job.refresh()

   resource_config = training_job.resource_config
   print(resource_config.selected_instance_type)   # None until a candidate is selected
   print(resource_config.selected_instance_count)

Key points:

- Up to 5 candidates per job, each instance type at most once, and exactly one type is selected
- ``instance_preferences`` is mutually exclusive with ``instance_type``, ``instance_groups``, ``instance_placement_config``, and managed spot training
- Not supported in local mode, with training recipes or JumpStart models, or for jobs submitted through AWS Batch training queues; jobs that leave ``instance_preferences`` unset are unaffected
- Counts use exactly one of two modes: a top-level ``instance_count`` shared by whichever candidate wins, or an ``instance_count`` on every candidate to size each type differently. Mixed, partial, and omitted counts are rejected
- A candidate with ``training_plan_arns`` draws from that plan's reserved capacity (one plan, whose instance type must match the candidate's); one without a plan uses on-demand. Per-candidate plans are mutually exclusive with the job-level ``training_plan_arn``, which instead applies to whichever candidate matches its type
- Selection is based on capacity, not on workload fit: cross-type differences such as architecture or GPU memory are not validated, so list only types your job can genuinely run on
- While no candidate has capacity the job stays pending and keeps retrying the list. ``max_pending_time_in_seconds`` bounds the total time spent working through the list rather than each candidate, and takes effect only when the list includes an accelerated instance type (``ml.p``, ``ml.g``, ``ml.trn``)
- The winner is reported as ``selected_instance_type`` / ``selected_instance_count`` on describe; the top-level instance type is not returned
- Job-level settings such as volume size, volume KMS key, and keep-alive period apply to the selected type, as does billing

:doc:`Full example notebook <../v3-examples/training-examples/instance-preferences-example>`



Detailed Observability
----------------------


Turn on detailed metrics for a training job, and SageMaker collects them from the job's instances and publishes them to Amazon CloudWatch, where you can query them with PromQL. Choose a level for each metric group you want; a group that you leave out is disabled.

.. important::

   Before you turn on detailed observability, make sure the training job's execution role has
   ``cloudwatch:PutMetricData``, the same permission that the job's standard training metrics use.
   If CloudWatch rejects the metrics, for example because the role lacks this permission, the
   metrics are dropped and training continues. See `Publish custom metrics with OpenTelemetry
   <https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/metrics-otel-send.html>`_.

**Configuring Detailed Observability:**

.. code-block:: python

   from sagemaker.core import image_uris
   from sagemaker.train.model_trainer import ModelTrainer
   from sagemaker.core.training.configs import (
       Compute,
       DcgmMetrics,
       DetailedObservabilityConfig,
       HostMetrics,
       NcclMetrics,
       NetworkMetrics,
       SourceCode,
   )

   gpu_training_image = image_uris.retrieve(
       framework="pytorch",
       region=region,
       version="2.10.0",
       py_version="py313",
       instance_type="ml.p5.48xlarge",
       image_scope="training",
   )

   model_trainer = ModelTrainer(
       training_image=gpu_training_image,
       source_code=SourceCode(source_dir="./source", entry_script="train.py"),
       compute=Compute(instance_type="ml.p5.48xlarge", instance_count=2),
       base_job_name="detailed-observability-training",
   ).with_detailed_observability_config(
       DetailedObservabilityConfig(
           dcgm_metrics=DcgmMetrics(metric_level="BASIC"),
           host_metrics=HostMetrics(metric_level="BASIC"),
           nccl_metrics=NcclMetrics(metric_level="ENABLED"),
           network_metrics=NetworkMetrics(metric_level="ENABLED"),
       )
   )

   model_trainer.train()

Key points:

- ``with_detailed_observability_config()`` returns the trainer, so it chains after the constructor or ``from_recipe()``
- ``dcgm_metrics`` covers NVIDIA GPU metrics from NVIDIA Data Center GPU Manager (DCGM), and ``host_metrics`` covers CPU, memory, and disk I/O, with more host metrics at ``ADVANCED``; both take ``DISABLED``, ``BASIC``, or ``ADVANCED``
- ``nccl_metrics`` covers NVIDIA Collective Communications Library (NCCL) operations, and ``network_metrics`` covers Elastic Fabric Adapter (EFA) traffic; both take ``DISABLED`` or ``ENABLED``
- ``dcgm_metrics`` and ``nccl_metrics`` need an instance type with NVIDIA GPUs, and ``network_metrics`` needs an instance type that supports EFA. ``host_metrics`` runs on any instance type. If the job uses more than one instance type, at least one of them must qualify, and only the hosts that qualify collect the group
- AWS Trainium instances do not support ``dcgm_metrics`` or ``nccl_metrics``. They can use ``host_metrics`` and, on instance types that support EFA, ``network_metrics``
- ``nccl_metrics`` cannot be combined with an ``environment`` that sets ``NCCL_PROFILER_PLUGIN``, ``NCCL_INSPECTOR_ENABLE``, ``NCCL_INSPECTOR_PROM_DUMP``, ``NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS``, or ``NCCL_INSPECTOR_DUMP_DIR``, because NCCL loads only one profiler plugin per process
- ``nccl_metrics`` also needs NCCL 2.28 or later and glibc 2.34 or later in the training container, as in the SageMaker PyTorch 2.10 training image, and training code that does not set ``NCCL_PROFILER_PLUGIN`` itself. The service cannot check these before the job starts; if the container does not meet them, the job runs without NCCL metrics
- Not supported for model customization jobs, including ``SFTTrainer``, ``DPOTrainer``, and ``RLVRTrainer`` on serverful compute (``TrainingJobCompute``), Amazon Nova training jobs, jobs that use a built-in algorithm, hyperparameter tuning jobs, or local mode. ``HyperparameterTuner.tune()`` and local mode training raise an error if a ``ModelTrainer`` sets the configuration
- Available only in the AWS Regions listed in `Supported AWS Regions <https://docs.aws.amazon.com/sagemaker/latest/dg/training-detailed-observability.html#training-detailed-observability-regions>`_ in the Amazon SageMaker AI Developer Guide
- When you call ``train()``, the service rejects a request that breaks any of the other rules with an error that explains why, and no job is created
- To query the metrics with PromQL, you need ``cloudwatch:GetMetricData`` and ``cloudwatch:ListMetrics``. See `IAM permissions for PromQL <https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch-PromQL.html#CloudWatch-PromQL-IAM>`_
- CloudWatch bills the metrics that the job publishes to your account; higher levels publish more metrics. See `Amazon CloudWatch Pricing <https://aws.amazon.com/cloudwatch/pricing/>`_
- The configuration is returned on describe as ``detailed_observability_config``

:doc:`Full example notebook <../v3-examples/training-examples/detailed-observability-example>`



AWS Batch Training Queues
-------------------------


Submit training jobs to AWS Batch job queues for automatic scheduling and resource management. Batch handles capacity allocation and job execution order.

**Setting Up and Submitting Jobs:**

.. code-block:: python

   from sagemaker.train.model_trainer import ModelTrainer
   from sagemaker.train.configs import SourceCode, Compute, StoppingCondition
   from sagemaker.train.aws_batch.training_queue import TrainingQueue

   source_code = SourceCode(command="echo 'Hello World'")

   model_trainer = ModelTrainer(
       training_image=image_uri,
       source_code=source_code,
       base_job_name="batch-training-job",
       compute=Compute(instance_type="ml.g5.xlarge", instance_count=1),
       stopping_condition=StoppingCondition(max_runtime_in_seconds=300),
   )

   # Create a queue reference and submit jobs
   queue = TrainingQueue("my-sm-training-fifo-jq")
   queued_job = queue.submit(training_job=model_trainer, inputs=None)

**Creating Batch Resources Programmatically:**

.. code-block:: python

   from sagemaker.train.aws_batch.boto_client import get_batch_boto_client
   from utils.aws_batch_resource_management import AwsBatchResourceManager, create_resources

   resource_manager = AwsBatchResourceManager(get_batch_boto_client())
   resources = create_resources(
       resource_manager,
       job_queue_name="my-sm-training-fifo-jq",
       service_environment_name="my-sm-training-fifo-se",
       max_capacity=1,
   )

Key points:

- ``TrainingQueue`` wraps AWS Batch job queues for SageMaker training
- ``queue.submit()`` submits a ModelTrainer job to the queue
- Batch manages capacity allocation and job scheduling automatically
- Resources (Service Environments, Job Queues) can be created via console or programmatically
- Supports FIFO and priority-based scheduling
- Queued jobs request a single ``instance_type``; ``instance_preferences`` is not supported

:doc:`Full example notebook <../v3-examples/training-examples/aws_batch/sm-training-queues_getting_started_with_model_trainer>`


Migration from V2
------------------


Training Classes and Imports
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - V2
     - V3
   * - ``sagemaker.estimator.Estimator``
     - ``sagemaker.train.model_trainer.ModelTrainer``
   * - ``sagemaker.pytorch.PyTorch``
     - ``sagemaker.train.model_trainer.ModelTrainer``
   * - ``sagemaker.tensorflow.TensorFlow``
     - ``sagemaker.train.model_trainer.ModelTrainer``
   * - ``sagemaker.huggingface.HuggingFace``
     - ``sagemaker.train.model_trainer.ModelTrainer``
   * - ``sagemaker.sklearn.SKLearn``
     - ``sagemaker.train.model_trainer.ModelTrainer``
   * - ``sagemaker.xgboost.XGBoost``
     - ``sagemaker.train.model_trainer.ModelTrainer``
   * - ``sagemaker.jumpstart.JumpStartEstimator``
     - ``ModelTrainer.from_jumpstart_config(JumpStartConfig(...))``
   * - ``sagemaker.tuner.HyperparameterTuner``
     - ``sagemaker.core.resources.HyperParameterTuningJob``


Methods and Patterns
~~~~~~~~~~~~~~~~~~~~~


.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - V2
     - V3
   * - ``estimator.fit({"train": "s3://..."})``
     - ``trainer.train(input_data_config=[InputData(...)])``
   * - ``estimator.deploy()``
     - ``ModelBuilder(model=trainer).deploy()``
   * - ``instance_type="ml.m5.xlarge"``
     - ``Compute(instance_type="ml.m5.xlarge")``
   * - ``entry_point="train.py"``
     - ``SourceCode(entry_script="train.py")``
   * - ``source_dir="./src"``
     - ``SourceCode(source_dir="./src")``
   * - ``sagemaker.inputs.TrainingInput(s3_data=...)``
     - ``InputData(channel_name=..., data_source=...)``
   * - ``hyperparameters={"lr": 0.01}``
     - ``hyperparameters={"lr": 0.01}`` or ``hyperparameters="config.json"``
   * - ``max_run=3600``
     - ``StoppingCondition(max_runtime_in_seconds=3600)``


Session and Utilities
~~~~~~~~~~~~~~~~~~~~~~


.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - V2
     - V3
   * - ``sagemaker.session.Session()``
     - ``sagemaker.core.helper.session_helper.Session()``
   * - ``sagemaker.get_execution_role()``
     - ``sagemaker.core.helper.session_helper.get_execution_role()``
   * - ``sagemaker.image_uris.retrieve(...)``
     - ``sagemaker.core.image_uris.retrieve(...)``
   * - ``import sagemaker`` (bare import)
     - Use explicit imports from subpackages
   * - ``boto3.client('sagemaker')``
     - ``sagemaker.core.resources.*`` (TrainingJob, Model, Endpoint, etc.)


V3 Package Structure
~~~~~~~~~~~~~~~~~~~~~


.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - V3 Package
     - Purpose
   * - ``sagemaker-core``
     - Low-level resource management, session, image URIs, lineage, JumpStart
   * - ``sagemaker-train``
     - ModelTrainer, Compute, SourceCode, InputData, distributed training
   * - ``sagemaker-serve``
     - ModelBuilder, InferenceSpec, SchemaBuilder, deployment
   * - ``sagemaker-mlops``
     - Pipelines, processing, model registry, monitoring, Clarify


Training Examples
-----------------

.. toctree::
   :maxdepth: 1

   Local Container mode <../v3-examples/training-examples/local-training-example>
   Distributed Local Training <../v3-examples/training-examples/distributed-local-training-example>
   Hyperparameter Training <../v3-examples/training-examples/hyperparameter-training-example>
   Training with JumpStart Models <../v3-examples/training-examples/jumpstart-training-example>
   Custom Distributed Training <../v3-examples/training-examples/custom-distributed-training-example>
   Instance Preferences <../v3-examples/training-examples/instance-preferences-example>
   Detailed Observability <../v3-examples/training-examples/detailed-observability-example>
   AWS Batch for Training <../v3-examples/training-examples/aws_batch/sm-training-queues_getting_started_with_model_trainer>
