# Changelog

## v1.34.0 (2026-12-23)

### New Features

- feature: add an inference proxy for RFT rollouts (#6659)
- feat(train): telemetry for training sessions, MT RFT and budget (#6654)
- feat(train): support stopping_condition (MaxRuntimeInSeconds) in MultiTurnRLTrainer (#6661)

### Bug Fixes

- fix: replace six with stdlib equivalents in core and train (#6682)
- fix: honor trailing serialize_output_to_json in invoke_function (#6684)
- fix: prevent invoke_function from parsing pipeline parameter values as options (#6668)
- fix: harden MPI driver environment setup (#6671)
- fix: tighten evaluation pipeline definition handling (#6670)

### Tests

- fix(ci): fix the tests and codestyle-test failures (#6664)


## v1.33.0 (2026-12-16)

### New Features

- feature: add DetailedObservabilityConfig to ModelTrainer (#6651)

### Bug Fixes

- fix(train): validate symlinks stay within source root when staging to S3 (#6570)
- fix(ai_registry): record lineage on promoted human-corrected versions (#6644)
- fix(auto-labeling): Read a Label Set written as plain bullets (#6636)
- fix: prevent remote function bootstrap arg injection via pipeline parameters (#6611)


## v1.32.0 (2026-12-09)

### New Features

- feat(data_preparer): add DataPreparer.analyze() for GapAnalysis jobs (#6629)
- feat(train): add budget controls for training sessions and AgentRFT jobs (#6621)

### Bug Fixes

- fix(train): use budget wait defaults in AgentRFTJob.wait (#6626)
- fix(auto-labeling): record and report the labeling job's Bedrock tokens (#6613)
- fix(auto-labeling): row estimate, BYOC overlay check, resumable partial review (#6608)


## v1.31.0 (2026-11-29)

### New Features

- feat(evaluate): GenAIEvaluator for the unified evaluation job API, on the GA GenAIEvaluation 1.0.0 schema, with SAGEMAKER candidates, LLM-as-judge, inference params, RagConfiguration, HPO and prompt optimization (#2148, #2268, #2309, #2412, #2552)
- feat(evaluate): PipelineSession support and pipeline-variable candidates for evaluation jobs (#2228, #2282)
- feat: write AWS/Evaluator v2.1.0 and read v0.1.0 criteria verdicts (#2434)
- feat(prompt-opt): Prompt Optimization (APO), experimental: grader bridge, APO on SageMaker models, PromptOptimizer on a per-step APO pipeline, BaseTrainer.from_prompt (#2319, #2324, #2333, #2366, #2384, #2473)
- feat(prompt-opt): from_hub_model takes a hosting config name; tag eval jobs and resources for the managed policy (#2451, #2482, #2525)
- feat(train): experimental HPO for serverless fine-tunes; require an HPO evaluation and pass GenAIEvaluator options through (#2485, #2519)
- feat(train): Serverful SMTJ recipe selection, instance preferences, MLflow link (#2491)
- feat: trainer job handles (#2351)

### Bug Fixes

- fix(prompt-opt): fill every variable in multi-variable eval rows; label each APO eval row's base model; never start with an empty TargetModel (#2392, #2471, #2494)
- fix(prompt-opt): prompt modelId, model packages, composite grader, train-row checks, version lookup and step-code loading (#2397, #2436, #2439)
- fix(prompt-opt): move APO telemetry to code 24; stop adding a resource policy to the grader Lambda (#2448, #2549)
- fix(evaluate): resolve a bare GenAIEvaluator judge id to its profile; close Evaluator.create gaps for S3, Lambda and versions (#2380, #2443)
- fix(train): pipeline variables as fine-tune dataset and hyperparameters, serverful channel mapping and validation (#2403, #2408, #2409)
- fix: capture serverful SFT training and evaluator jobs as one pipeline step (#2404, #2406)
- fix(train): tag HPO eval jobs with the project id (#2552)
- fix(data_preparer): default one output-location field; read SDG progress from S3OutputPath (#2552)
- fix(train): use the verl length budget when it rounds down to SequenceLength (#6573)
- fix: _get_prod_sm_client honors the AWS_ENDPOINT_URL_SAGEMAKER env var (#2123)

### Tests

- test(train): put sagemaker-mlops on the unit-test PYTHONPATH (#2558); unit-test isolation and codestyle (#2561)
- test(train): use placeholder endpoint in HPO trailing slash test (#2503)
- test(integ): look up reused fixtures by account-derived name (#6588)

### Dependencies

- Raise the sagemaker-core minimum version to 2.31.0


## v1.30.0 (2026-11-16)

### New Features

- feature: add DataPreparer for data generation, quality evaluation, and transformation jobs (#6585)
- feat: Add `dataset_file_format` parameter to DataSet.create() — allows specifying the dataset format (e.g. "HF_Prompt_Completion", "Bedrock_Converse", "Verl"). Defaults to "Custom"
- feat: Add `document_schema_version` parameter to DataSet.create() — allows overriding the schema version (valid: "2.0.0", "3.0.0", "4.0.0", "5.0.0"). Defaults to "5.0.0"

### Bug Fixes

- fix: preserve AgentCore context in RFT handlers (#6571)
- fix: validate RFT rewards before reporting rollout success (#6572)
- fix: Python 3.14 tuner tags (#6554) and tuner source staging bucket (#6555) (#6578)
- fix: apply ModelTrainer output KMS key to tuner source upload (#6555) (#6559)
- fix: expose local training result from ModelTrainer.train (#6556) (#6560)
- fix: create AI Registry boto3 clients lazily to avoid import-time region errors (#6558)
- fix: training-sessions - drop the static model list (#6568)
- fix: use the shifted input form in training session loss input examples (#6584)
- fix: Update DataSet.create() default document_schema_version from "2.0.0" to "5.0.0" to enable lineage tracking, UI display, and Data Quality evaluation
- fix: Produce v5-compatible hub content document (DatasetFileFormat, DatasetType: BYOD) instead of legacy v2 fields rejected by the v5 schema


## v1.29.0 (2026-11-04)

### Bug Fixes

- fix: align recipe git clone error handling with git_utils (#6544)
- fix(train): shell-quote values written to the training env file (#6517)

### Tests

- test(train): fix shallow SFT integ tests for recipe-catalogue drift (#6562)
- test(train): make hyperparameters-file tests robust to global open/exists calls (#6561)


## v1.28.0 (2026-10-29)

### Bug Fixes

- fix: keep job name in pipeline request for ModelTrainer and HyperparameterTuner (#6323)
- Fix s3 sse kms validate path (#5931)
- fix: preserve volume KMS key in HyperparameterTuner training job definition (#6522)

### Tests

- test(train): make SFT recipe-override integ tests recipe-proof (#6548)


## v1.27.0 (2026-10-21)

### Bug Fixes

- fix: carry ModelTrainer checkpoint and retry config into the tuning job definition (#6511)
- fix: discover base models by Training Sessions capability (#6506)


## v1.26.0 (2026-10-19)

### Bug Fixes

- fix: emit boto-style tag keys in ModelTrainer pipeline requests (#6485)
- fix: normalize ModelTrainer Tag objects inherited by HyperparameterTuner (#6482)

### Tests

- test(train): patch mocks at the lookup site so unit tests stop calling AWS (#6491)


## v1.25.0 (2026-10-13)

### New Features

- feat(train): add the interactive Training Sessions client surface (#6452)

### Bug Fixes

- fix(train): bound pydantic to <3.0.0 for cross-package consistency (#6363)
- fix(train): set input_data_config to None (#6154)

### Tests

- test(train): bound capacity wait in gated JumpStart train test (#6397)
- test(train): bound capacity wait in SMTJ SFT integ test (#6409)
- test(train): fail fast in HyperPod SFT integ tests (#6449)


## v1.24.0 (2026-10-07)

### New Features

- feat(train): add args field to SourceCode for command-based training (#6356)
- feat(train): add output_data property to ModelTrainer (#6355)
- feat(train): allow configurable S3 key prefix for ModelTrainer input uploads (#6354)

### Bug Fixes

- fix(train): fix incorrect model_trainer method call to load hyperparameters from file (#5771)
- fix(train): handle CRLF line endings (#6088)
- fix(train): preserve content_type when HyperparameterTuner converts InputData to Channel (#6321)
- fix(train): allow PipelineVariable keys in HyperparameterTuner hyperparameter_ranges annotation (#6314)
- fix(train): accept a PipelineVariable for HyperparameterTuner random_seed (#6320)
- fix(train): apply output KMS key to ModelTrainer source-code S3 uploads (#6339)
- fix(train): do not apply user ignore_patterns to the sm_drivers driver channel (#6316)

### Tests

- test(train): serialize Nova serverless integ jobs (#6387)
- test(train): stop MTRL training integ tests churning fixture MPG (#6362)
- test(train): stop test_sourcecode_args from depending on an ambient HOME (#6383)


## v1.23.0 (2026-09-24)

### New Features

- feat(train): finetuningoptions validation telemetry (#6286)
- feat(train): apply constructor hyperparameters in fine-tuning trainers (#6293)

### Bug Fixes

- fix(train): raise on invalid constructor hyperparameters (#6306)

### Tests

- fix PR check tests (#6272)
- fix: codestyle-doc-tests pass in all four submodules (#6294)


## v1.22.1 (2026-09-17)

### Bug Fixes

- fix(train): enforce S3 ownership on ai_registry default bucket (#6275)


## v1.22.0 (2026-09-14)

### New Features

- feat(train): add list_hyperparameters() for pre-trainer hyperparameter discovery (#6149)
- feat(train): validate raw base model names in SageMaker Hub (#6227)
- feat(train): add InstancePreferences for multi-instance-type training (#6249)

### Bug Fixes

- fix(train): add PipelineSession support to SFT, DPO, RLAIF, and RLVR trainers (#6213)
- fix(train): resolve private Hub models and aliased references for ModelTrainer (#6201)
- fix(train): validate evaluator models against the live supported-model list (#6217)
- fix(train): complete PipelineSession support for SFT, DPO, RLAIF, and RLVR trainers (#6235)
- fix(train): preserve training_plan_arn during serverful compute reconstruction (#6258)
- fix(local): detect docker compose v2+ when version has no 'v' prefix (#6231)

### Tests

- fix(ci,train): stop integ tests from rerunning the shallow suite (#6216)
- docs(train): add guidance for maintaining shallow integration tests (#6219)
- fix(train): refresh MTRL attached-job integration fixtures (#6259)
- fix(train): add training_plan_arn to serverful test fixtures (#6270)

## v1.21.0 (2026-08-25)

### New Features

- feat(train): Add inherited list_supported_models to BaseTrainer (#6187)

### Bug Fixes

- fix(rlaif): accept preset reward_prompt template names (#6192)

### Tests

- change(train): gate deep integ tests behind gpu_intensive, add shallow submit-then-stop suite (#6176)
- fix(ci,train): run fast-integ-tests in CodeBuild and give shallow RLVR cases a reward signal (#6207)
- fix(train): make CPT integ tests dry run for optimize for capacity constraints (#6194)
- test(train): add unit test to prevent future regression of preset reward function (#6182)


## v1.20.0 (2026-08-14)

### Bug Fixes

- fix(train): revert preset reward function deletion from hyperparams dict (#6181)

### Tests

- test(train): Fix RLVR integ test (#6183)
- test(train): update timeout of RLVR sequence_length test (#6180)


## v1.19.0 (2026-08-10)

### New Features

- feat(train): Add SequenceLength support for SFT, DPO, RLVR, RLAIF trainers (#5965)
- feat(train): Job notifications, log streaming, and metrics visualization for training jobs (#6051)


## v1.18.0 (2026-07-30)

### Bug Fixes

- fix(train): assign SDK-managed channels to instance groups on heterogeneous clusters (#6116)
- fix: infer logic of agent_run_time from the attached input trainer (#6115)


## v1.17.0 (2026-07-24)

### Bug Fixes

- fix(train): correct Networking field names in ModelTrainer intelligent defaults (#6064)
- fix: resolve MTRL eval base-model ARN against the configured hub (#6040)
- fix(train): Fall back to public hub when private hub lacks base model (#6092)
- fix: datamixing recipe path fix (#6073)

### Tests

- test: Doc update and added SFT integ test (#6018)
- test: Fix role issue in mtrl integ tests (#6070)
- test: Fix gpu integ test failure due to outdated MPG (#6097)
- test(integ): absorb iam:SimulatePrincipalPolicy throttling across suites (#6081)
- test(integ): let exhausted IAM throttling fail instead of skipping (#6094)

## v1.16.0 (2026-07-15)

### Bug Fixes

- fix: filter full recipe template from serverless train() (#6021)
- Fix sm-train unit tests + use single logger in base trainer (#6030)

## v1.15.1 (2026-07-09)

### New Features

- feat: Add granular telemetry signals decorator params and error classification (#5963)

### Bug Fixes

- fix: always apply evaluator identity keywords and allow explicit domain_id (#5989)
- fix: refresh LLMAsJudgeEvaluator allowed evaluator models (#5987)
- fix: define LAMBDA_ARN_REGEX in finetune_utils to fix RLVRTrainer NameError (#5988)
- fix: RLVR validation bugfix (#6000)
- fix: drop claude-sonnet-4-20250514 from evaluator allowlist (#6009)

### Other

- test: Fix/v3 tests (#5996)
- test: wip nova hyperpod integ tests (#5990)

## v1.15.0 (2026-06-22)

### New Features

- feat(train): Add 3-level recipe override support with `get_resolved_recipe()` (#2034)
- feat: Recipe override handling (#2056)
- feat: Add Nova-specific recipe validations (#2052)
- feat(train): Auto-resolve HyperPod recipe from Hub (#2050)
- feat(train): Add Serverless / SMTJ / HyperPod support to trainers and evaluators (#2045)
- feat: Add infra validation (#2049)
- feat(train): Enable Data Mixing for Nova models (#2054)
- feat: Add `is_multimodal` utils function for multimodal data auto-detection (#2033)
- feat: RLVRTrainer Lambda ARN support (#2025)
- feat: RLVR reward Lambda validation (#2036)
- feat: InspectAI evaluator (#2039)
- feat: Add Nova as a target for LLM-as-a-Judge (LLMAJ) (#2059)
- feat: Support serverful training job checkpoint resolution in InspectAI evaluator (#2066)
- feat: IAM role creation — auto-create least-privilege execution roles, SDK-wide (#2041)
- feat: HyperPod IAM creation (#2057)
- feat(train): Add iterative training with `base_model_name` param (#2085)

### Bug Fixes

- fix: Reject unknown recipe overrides (serverless + serverful) and untrusted IAM roles (#2071)
- fix: Apply recipe overrides to hyperparameters in SMTJ serverful path (#2070)
- fix: Recipe override errors in evaluator (#2067)
- fix: Hub-content IAM perms, recipe dataset paths, and log markup escaping (#2065)
- fix: Harden auto-created IAM roles and protect curated recipe keys (#2058)
- fix: Add HyperPod validation in train and evaluate (#2051)
- fix: Evaluation on HyperPod (#2061)
- fix: Resolve HyperPod training image from EKS payload template (#2069)
- fix: Skip `model_package_group` validation when HyperPod compute is provided in CPTTrainer (#2068)
- fix: Use compute param in get fine-tuning utils (#2060)
- fix: Set Converse as S3DataType for Nova models in SMTJ Serverful for SFT and DPO (#2064)
- fix(train): Use Converse S3DataType for Nova SFT/DPO in serverless flow (#2079)
- fix: MLflow error causing OSS model eval to fail (#2075)
- fix: RLVR setup and reward Lambda handling (#2076)
- fix(iam): Validate roles by default, opt-in creation, and add MLflow perms (#2080)
- fix(train): Validate recipe and instance count override for SMTJ serverful (#2082)
- fix(train): Route `.hyperparameters.*` through recipe resolver (#2078)
- fix: Check S3 permission before saving recipe.yaml (#2083)
- fix: `get_resolved_recipe()` includes all overrides and displays as nested dictionary (#2084)

## v1.14.0 (2026-06-18)

### Bug Fixes

- fix: fall back to SageMakerPublicHub when model not found in private hub (#5959)
- fix: always use SageMakerPublicHub for base model ARN in evaluations (#5959)
- fix: fall back to subscription recipes for models without base recipes (#5946)

### Other

- chore: deprecate Python 3.9 support (#5941)

## v1.13.1 (2026-06-04)

### Bug Fixes

- fix: Address MTRL Eval Hyperparameters issue

## v1.13.0 (2026-06-02)

### New Features

- **feat: Model customization** - Add new finetuning Trainer - MultiTurnRLTrainer(Multi-Turn Reinforcement Learning)
- **feat: Model customization** - Add new evaluator - MultiTurnRLEvaluator

### Bug Fixes

- fix: apply gpu_intensive mark at test-level instead of module-level (#5896)

## v1.12.0 (2026-05-19)

### Other

- Update module dependencies

## v1.11.0 (2026-05-12)

### New Features

- Auto-detect subscription recipe hyperparameters in SFTTrainer for Nova Forge datamix support

## v1.10.1 (2026-05-07)

### Bug Fixes

- Fix base_model_arn construction to use private hub when SAGEMAKER_HUB_NAME is set
- Fix imports for Model Customization interfaces
- Increase default timeout for training jobs

## v1.10.0 (2026-05-01)

### New Features

- Add CodeArtifact support for ModelTrainer and FrameworkProcessor requirements.txt installation

### Bug Fixes

- Fix failing train tests for v3

### Other

- Update service-2.json with latest public botocore service model

## v1.9.0 (2026-04-23)

### New Features

- **Train**: Add `wait_timeout` parameter to `train()` for SFT, DPO, RLAIF, RLVR, and BaseTrainer
- **Evaluate**: Add MLflow experiment link to eval output
- **JumpStart**: Allow `SAGEMAKER_HUB_NAME` environment variable to override the `HUB_NAME` constant

### Bug Fixes

- **HyperparameterTuner**: Pass through full `OutputDataConfig` from `ModelTrainer` so `kms_key_id`, `compression_type`, and other fields are preserved
- **HyperparameterTuner / ModelTrainer**: Propagate environment variables that were previously dropped
- **Evaluate**: Skip `None` hyperparameters in `to_dict` instead of converting them to the string `"None"`
- **Nova**: Add `us-west-2` to Nova supported regions

## v1.8.0 (2026-04-16)

- Update module dependencies

## v1.7.1 (2026-03-31)

### Features

- **Telemetry**: Added telemetry emitter to `ScriptProcessor` and `FrameworkProcessor`, enabling SDK usage tracking for processing jobs via the telemetry attribution module (new `PROCESSING` feature enum added to telemetry constants)

### Bug Fixes

- **ModelBuilder**: Fixed `accept_eula` handling in ModelBuilder's LoRA deployment path — previously hardcoded to `True`, now respects the user-provided value and raises a `ValueError` if not explicitly set to `True`
- **Evaluate**: Fixed Lambda handler name derivation in the Evaluator — hardcoded the handler to `lambda_function.lambda_handler` instead of deriving it from the source filename, which caused invocation failures when the source file had a non-default name

## v1.7.0 (2026-03-25)

### Bug fixes and Other Changes

- **Feature**: Add support for AWS Batch Quota Management job submission and job priority update (#5659)
- **Feature**: Extend list_jobs_by_share for quota_share_name (#5669)
- **Feature**: MLflow metrics visualization, enhanced wait UI, and eval job links (#5662)
- **Feature**: Support IAM role for BaseEvaluator (#5671)
- **Fix**: Remove GPT OSS model evaluation restriction (#5658)
- **Tests**: AWS Batch integ test resources are now uniquely named by test run (#5666)

## v1.6.0 (2026-03-19)

### Bug fixes and Other Changes

- **Fix**: Include sm_drivers channel in HyperparameterTuner jobs (#5634)
- **Fix**: resolve PermissionError during local mode cleanup of root-owned Docker files (#5629)
- **Fix**: Add PipelineVariable support to ModelTrainer fields (#5608)
  
## v1.5.0 (2026-03-02)

### Features

- **Feature**: Add support for listing Batch jobs by share identifier (#5585)
- **Feature**: Add stop condition to model customization trainers (#5579)

### Bug fixes and Other Changes

- **Fix**: Remove default for stopping condition for MC trainer (#5586)
- **Fix**: Skip default instance_type/instance_count when instance_groups is set (#5564)
- **Fix**: Bug fixes for Model Customization (#5558)

## v1.4.1 (2026-02-10)

### Bug fixes and Other Changes

- **Fix**: Correct Tag class usage in pipeline creation (#5526)
- **Fix**: HyperparameterTuner now includes ModelTrainer internal channels (#5516)
- **Fix**: Support PipelineVariables in hyperparameters (#5519)

## v1.4.0 (2026-01-22)

### Bug fixes and Other Changes

* Add Nova training support in Model Trainer

## v1.3.1 (2026-01-12)

### Bug fixes and Other Changes
* Removing experiment_config parameter for aws_batch as it is no longer needed with the removal of Estimator

## v1.3.0 (2025-12-19)

### Features
* AWS_Batch: queueing of training jobs with ModelTrainer

## v1.2.0 (2025-12-18)

### Features
* Evaluator handshake with trainer
* Datasets Format validation


## v1.1.1 (2025-12-10)

### Bug fixes and Other Changes
* Add validation to bedrock reward models
* Hyperparameter issue fixes, Add validation s3 output path
* Fix the recipe selection for multiple recipe scenario
* Train wait() timeout exception handling
* Update example notebooks to reflect recent code changes
* Update `model_package_group_name`  param to `model_package_group`  in finetuning interfaces
* remove `dataset` param for benchmark evaluator

## v1.1.0 (2025-12-03)

### Features

* Fine-tuning SDK: SFT, RLVR, and RLAIF techniques with standardized parameter design
* AIRegistry Integration: Added CRUD operations for datasets and evaluators
* Enhanced Training Experience: Implemented MLFlow metrics tracking and deployment workflows

## v1.0.1 (2025-11-19)

* Update project dependencies to include submodules: sagemaker-core, sagemaker-train, sagemaker-serve, sagemaker-mlops

