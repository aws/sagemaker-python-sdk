# Changelog

## v1.34.0 (2026-12-23)

### Bug Fixes

- fix: encrypt the staged repack source with the model KMS key (#6649)

### Tests

- fix(ci): fix the tests and codestyle-test failures (#6664)


## v1.33.0 (2026-12-16)

### Changes

- Version bump for dependency alignment with the 3.33.0 release (no functional changes).


## v1.32.0 (2026-12-09)

### Changes

- Version bump for dependency alignment with the 3.32.0 release (no functional changes).


## v1.31.0 (2026-11-29)

### New Features

- feat(prompt-opt): BedrockAdvancedPromptOptimizationStep and PromptOptimizer on a per-step APO pipeline (#2384)
- feat(evaluate): GenAIEvaluator SAGEMAKER candidates and pipeline-variable evaluation candidates in pipelines (#2268, #2282)
- feature: register a fine-tuned model package with a base model (#2419)

### Bug Fixes

- fix(train): accept pipeline variables as fine-tune dataset and hyperparameters (#2403)

### Dependencies

- Raise the sagemaker-core, sagemaker-train and sagemaker-serve minimum versions to 2.31.0, 1.31.0 and 1.31.0


## v1.30.0 (2026-11-16)

### New Features

- feat: support managed pipelines in Pipeline.start and Pipeline.get_all (#6581)
- feat(workflow): Add IfExpression and Omit for step arguments (#6567)
- feature: Add pipeline version alias support to Pipeline (#6574)
- feature: Add HubContentStep and Session.import_hub_content (#6565)

### Bug Fixes

- fix: use a distinct source URI for the FP pipeline version context (#6540)


## v1.29.0 (2026-11-04)

### Tests

- test(mlops): add prompt field to DPO preference integ dataset (#6553)


## v1.28.0 (2026-10-29)

### New Features

- feat(mlops): Add AthenaStep pipeline step (#6508)

### Bug Fixes

- fix: set VolumeKmsKeyId on ModelStep runtime repack job (#6537)
- fix: use pipeline code_hash for FrameworkProcessor sourcedir upload (#6494)


## v1.27.0 (2026-10-21)

### New Features

- feat(mlops): Add ForEach pipeline step (#6473)
- feat(mlops): Add CleanupStep pipeline step (#6468)


## v1.26.0 (2026-10-19)

### New Features

- feat(mlops): Add run conditions to step dependencies (#6475)

### Bug Fixes

- fix: put the check steps' output KMS key on ProcessingOutputConfig and send CheckJobConfig tags (#6497)
- fix: generate repack step for ModelBuilder.register/build in ModelStep (#5828, #5829) (#6338)
- fix: keep source_code for a pipeline-variable model URI and stop repack mutating caller source (#6490)


## v1.25.0 (2026-10-13)

### Bug Fixes

- No functional changes; version bump for dependency-pin alignment with core 2.25.0 / train 1.25.0 / serve 1.25.0.


## v1.24.0 (2026-10-07)

### New Features

- feat(mlops): add JobStep and shared pipeline capture for CreateJob producers (#6292)

### Bug Fixes

- fix(mlops): clean up temp CSV in AthenaQuery.as_dataframe (#6344)
- fix(mlops): set full s3_input fields on QualityCheckStep baseline_dataset pipeline-variable input (#6322)
- fix(mlops): convert ParallelismConfiguration to request dict before boto pipeline calls (#6315)
- fix(mlops): write repack launcher with LF endings so pipelines built on Windows work (#6313)


## v1.23.0 (2026-09-24)

### New Features

- feat(pipeline): add inference and lineage step types (#6224)

### Tests

- fix: codestyle-doc-tests pass in all four submodules (#6294)


## v1.22.1 (2026-09-17)

- Update module dependencies


## v1.22.0 (2026-09-14)

### New Features

- feat(feature-store): add UpdateRecord API and Standard_V2 storage type (#6247)

### Bug Fixes

- fix(feature-store): register HubContent Dataset from DatasetBuilder CSV paths (#6212)

### Tests

- test(mlops): add PipelineSession integration coverage for V3 trainers (#6235)

## v1.21.0 (2026-08-25)

### Bug Fixes

- fix(core,mlops): honor caller region in feature_store ingest_dataframe and stop telemetry from blocking SDK calls (#6197)


## v1.20.0 (2026-08-14)

### Bug Fixes

- fix(mlops): Add pre-validation for Bedrock and MLflow role permissions (#6162)


## v1.19.0 (2026-08-10)

- Update module dependencies


## v1.18.0 (2026-07-30)

### New Features

- feat(feature-store): Add lineage registration to DatasetBuilder (#6014)


## v1.17.0 (2026-07-24)

### New Features

- feat: Wire BatchWriteRecord and ListRecords into ingest_dataframe (#6026)

### Tests

- test(feature-processor): Isolate pipeline names to fix flaky integ tests (#6095)
- test(integ): absorb iam:SimulatePrincipalPolicy throttling across suites (#6081)
- test(integ): let exhausted IAM throttling fail instead of skipping (#6094)

## v1.16.0 (2026-07-15)

### Tests

- test(mlops): Skip non-PEP440 version keys in sklearn_latest_version (#6022)

## v1.15.1 (2026-07-09)

### New Features

- feat: Add granular telemetry signals decorator params and error classification (#5963)

## v1.15.0 (2026-06-22)

### New Features

- feat: IAM role creation — auto-create least-privilege execution roles, SDK-wide (#2041)

### Bug Fixes

- fix(iam): Validate roles by default, opt-in creation, and add MLflow perms (#2080)
- fix: Resolve MLflow app discovery issues (#5924)

## v1.14.0 (2026-06-18)

### Other

- Update module dependencies
- chore: deprecate Python 3.9 support (#5941)

## v1.13.1 (2026-06-04)

- Update module dependencies
  
## v1.13.0 (2026-06-02)

- Update module dependencies

## v1.12.0 (2026-05-19)

### New Features

- Add configurable `use_lake_formation_credentials` parameter to the `@feature_processor` decorator for Lake Formation credential vending (#5816)
- Dynamic Spark image resolution supporting Spark 3.5 with Python 3.12 (#5816)
- Export `IcebergProperties` to the `feature_store` public API surface (#5816)

## v1.11.0 (2026-05-12)

### New Features

- Add Feature Store reference to Implement MLOps documentation page

## v1.10.1 (2026-05-07)

### Bug Fixes

- Fix KMS key propagation in QualityCheckStep and ClarifyCheckStep

## v1.10.0 (2026-05-01)

### New Features

- Make _PipelineExecution a public class

### Other

- Update service-2.json with latest public botocore service model

## v1.9.0 (2026-04-23)

- Update module dependencies

## v1.8.0 (2026-04-16)

### New Features

- **Feature Group Manager**: Feature Group Manager support

## v1.7.1 (2026-03-31)

### Features

- **Telemetry**: Added telemetry emitter to `ScriptProcessor` and `FrameworkProcessor`, enabling SDK usage tracking for processing jobs via the telemetry attribution module (new `PROCESSING` feature enum added to telemetry constants)

### Bug Fixes

- **ModelBuilder**: Fixed `accept_eula` handling in ModelBuilder's LoRA deployment path — previously hardcoded to `True`, now respects the user-provided value and raises a `ValueError` if not explicitly set to `True`
- **Evaluate**: Fixed Lambda handler name derivation in the Evaluator — hardcoded the handler to `lambda_function.lambda_handler` instead of deriving it from the source filename, which caused invocation failures when the source file had a non-default name

## v1.7.0 (2026-03-25)

- Update module dependencies

## v1.6.0 (2026-03-19)

### Features

- **Feature Processor**: Port feature processor to v3
  
## v1.5.0 (2026-03-02)

- feat: Add Feature Store Support to V3 (#5539)
- feat: EMRStep smart output with `output_args` (#5535)
- chore: Add license to sagemaker-mlops (#5553)

## v1.4.1 (2026-02-10)

- fix: Don't apply default experiment config for pipelines in non-Eureka GA regions (#5500)
- test: Added integration test for pipeline train registry (#5519)

## v1.4.0 (2026-01-22)

* feat: add emr-serverless step for SageMaker Pipelines

## v1.3.1 (2026-01-12)

* sagemaker-mlops bug fix - Correct source code 'dependencies' parameter to 'requirements'
  
## v1.3.0 (2025-12-19)

* Update module dependencies

## v1.2.0 (2025-12-18)

* Update module dependencies

## v1.1.1 (2025-12-10)

* Update project dependencies to include submodules latest versions: sagemaker-core, sagemaker-train, sagemaker-serve, sagemaker-mlops
  
## v1.1.0 (2025-12-03)

* Update project dependencies to include submodules latest versions: sagemaker-core, sagemaker-train, sagemaker-serve, sagemaker-mlops
  
## v1.0.1 (2025-11-19)

* Update project dependencies to include submodules: sagemaker-core, sagemaker-train, sagemaker-serve, sagemaker-mlops
