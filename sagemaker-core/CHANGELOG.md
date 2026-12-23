# Changelog

## v2.34.0 (2026-12-23)

### Bug Fixes

- fix: replace six with stdlib equivalents in core and train (#6682)
- fix: honor trailing serialize_output_to_json in invoke_function (#6684)
- fix: prevent invoke_function from parsing pipeline parameter values as options (#6668)
- fix: harden MPI driver environment setup (#6671)

### Tests

- fix(ci): fix the tests and codestyle-test failures (#6664)


## v2.33.0 (2026-12-16)

### New Features

- feature: add DetailedObservabilityConfig shapes for training jobs; raise the boto3 minimum to 1.45.0 (#6651)
- change: update platform telemetry to support sandbox (#6645)

### Bug Fixes

- fix(jumpstart): clear error for hub models with no image (#6631)
- fix: prevent remote function bootstrap arg injection via pipeline parameters (#6611)
- fix(telemetry): tag all SDK SageMaker calls with the PySDK user agent (#6635)


## v2.32.0 (2026-12-09)

### New Features

- feat: add Text Embeddings Inference (TEI) 1.9.3 and 1.9.4 image URI configs (#6624)

### Bug Fixes

- fix(telemetry): flush telemetry on process exit (#6615)
- fix(telemetry): change HPO feature code from 25 to 26 (#6617)
- fix(telemetry): stop DataPreparer and unit tests from polluting usage telemetry (#6623)


## v2.31.0 (2026-11-29)

### New Features

- feature: Leaderboard and Candidate resources for the leaderboard API, with candidate Dimensions, optional DatasetArn and the launch model (#2387, #2432, #2553)
- feat(core): ModelMonitorConfig resource for the model monitoring API (#2328)
- feat(core): add an experimental API marker that warns on every experimental use (#2445, #2464)
- feat: TracingConfig for endpoint configs (#2241)
- feat: hub catalog search and caching, endpoint diagnostics and SDK helpers (#2351)
- change: update image_uri_configs 11-19-2026
- change: add missing regions to TensorFlow inference 2.20.0 image URI config (#6566)

### Bug Fixes

- fix(telemetry): resolve SDK version dynamically in user agent (#6546)
- fix(core): update TracingConfig to the CreateEndpointConfig tracing contract (#2495)
- fix(core): tolerate server-added fields on JumpStart config entries (#2560)
- fix(core): bundle tools data files (#2562)
- fix: match tags in either key casing in tag_exists and remove_tag_with_key (#2287)
- fix: correct format_tag bugs (#2278)


## v2.30.0 (2026-11-16)

### New Features

- feat: update SDK to use latest LMI v30 image for sdk v3.x (#6483)
- feat(workflow): Add IfExpression and Omit for step arguments (#6567)
- feature: Add Session.import_hub_content (#6565)
- change: update image_uri_configs 11-06-2026, 11-09-2026, 11-13-2026 and 11-16-2026
- change: Daily Sync with Botocore v1.44.2 (#6583)

### Bug Fixes

- fix: Python 3.14 tuner tags (#6554) and tuner source staging bucket (#6555) (#6578)


## v2.29.0 (2026-11-04)

### New Features

- change: update image_uri_configs 11-02-2026

### Bug Fixes

- fix: validate symlinks stay within source root during model packaging (#6545)


## v2.28.0 (2026-10-29)

### New Features

- add: metadata for huggingface vllm v0.30 and v0.31 (#6526)
- change: add eusc-de-east-1 to PyTorch inference 2.6.0 image URI config (#6538)
- change: add sa-west-1 to PyTorch training image URI config (#6516)

### Bug Fixes

- fix(codegen): restore codestyle-doc-tests compliance after botocore sync (#6523)


## v2.27.0 (2026-10-21)

### Bug Fixes

- fix: keep the Transformer's configured session when waiting on or stopping a transform job (#6509)
- fix: add g7e, p6-b200 and trn2 to volume size unsupported instance families (#6505)


## v2.26.0 (2026-10-19)

### New Features

- Add sa-west-1 to JumpStart region_config and djl-neuronx image_uri config (#6478)
- Add me-west-1 (RUH) JumpStart bucket info to region_config.json (#6455)


## v2.25.0 (2026-10-13)

### Bug Fixes

- fix(core): prevent false-positive RoleValidationError under conditional access (#6029)
- fix(core): resolve HuggingFace version alias in image URI tag (#5722)
- fix(local): align local mode with the SageMaker service (#6317)
- fix: make local mode health-check timeout configurable via session config (#5778)
- fix(model-monitor): honor base_job_name for job definition names (#6372)
- fix(processing): fix V3 shape regressions + KMS/requirements gaps in processors (#6364)
- fix: accept CUSTOMIZATION capability in JumpStart hub documents (#6456)

### Tests

- chore(core): sync the bundled SageMaker service model with botocore (#6453)


## v2.24.0 (2026-10-07)

### New Features

- feat(core): add image_uris list_frameworks/list_versions/list_py_versions helpers (#6357)
- feat(core): advertise Python 3.13 support (#6348)
- feat(core): add shared pipeline capture for CreateJob producers (#6292)

### Bug Fixes

- fix(core): fall back to ARN in ModelPackage.refresh for versioned packages (#6378)
- fix(core): allow Constraints.set_monitoring to disable monitoring for non-string features (#6312)
- fix(core): respect session region when waiting for processing jobs (#6369)
- fix(core): reject unsupported container_version instead of returning a bad URI (#6376)
- fix(core): SageMakerClient honors the passed boto3 session and config (#6273)
- fix(core): close temp tarball before reading it (#6319)
- fix(core): make all pipeline Parameters hashable (#6351)
- fix(core): stop LineIterator hanging when the stream ends without a trailing newline (#6279)
- fix(core): stop mutating global logging state on import (#6341)
- fix(core): freeze credentials before signing bearer token (#6360)
- fix(core): make DataCaptureConfigSummary.kms_key_id optional (#6346)
- fix(core): lazily initialize DEFAULT_JUMPSTART_SAGEMAKER_SESSION (#6330)
- fix(core): add PyTorch 2.6 graviton (arm64) inference image (#6342)

### Tests

- test(image_uris): derive pytorch-amzn2023 versions from config (#6385)

### Other

- change: update image_uri_configs (#6374)
- docs: fix typo in shapes.py docstring (#5545)


## v2.23.0 (2026-09-24)

### Bug Fixes

- fix(core): recognize new duplicate-name wording; actionable train() errors (#6256)
- fix(core): keep environment variable names intact when parsing private hub model documents (#6204)
- fix: migrate llama-cpp-arm64 to cpu processor schema and align image_uri unit tests (#6290)

### Other

- change: update image_uri_configs 09-23-2026 (#6308)
- change: update image_uri_configs 09-22-2026 (#6304)
- add: metadata for huggingface vllm v0.29 (#6300)

### Tests

- fix: codestyle-doc-tests pass in all four submodules (#6294)


## v2.22.1 (2026-09-17)

### Bug Fixes

- fix(jumpstart): name JumpStart in the content bucket error (#6243)
- fix(core): send NextToken when Hub.list_models pages through hub contents (#6263)

### Other

- add: metadata for hf-vllm 0.22.1, 0.25.1, 0.26, 0.27.1 and 0.28 (#6060)
- add sklearn 1.9-0 image URI config (#6037)


## v2.22.0 (2026-09-14)

### New Features

- feat(core): add InstancePreferences for multi-instance-type training and processing (#6249)
- feat(feature-store): add UpdateRecord API and Standard_V2 storage type (#6247)

### Bug Fixes

- fix(local): detect docker compose v2+ when version has no 'v' prefix (#6231)
- fix(core): resolve default training role from sagemaker config (#6228)

### Other

- change(core): add image URI configs for DLC serving frameworks and Amazon Linux 2023 PyTorch (#6220)
- change(core): add image URI configs for vLLM and SGLang (#6218)
- ci(core): add botocore-sync workflows (#6226)
- change(core): add TensorFlow inference 2.20 and training 2.21 image URI configs (#6230)
- change(core): add Ray/llama-cpp CPU images and device-selectable DLC serving configs (#6229)
- change(core): refresh generated image URI configs (55c2a9bd)

## v2.21.0 (2026-08-25)

### Bug Fixes

- fix(core,mlops): honor caller region in feature_store ingest_dataframe and stop telemetry from blocking SDK calls (#6197)
- fix(core): anchor tar member validation to extract_path (#6195)


## v2.20.0 (2026-08-14)

### Bug Fixes

- fix(core): propagate user-supplied tags to created resources (#6167)


## v2.19.0 (2026-08-10)

### New Features

- feat(core): Nova follow-ups — IAM role resolution and training utils (#6051)


## v2.18.0 (2026-07-30)

### Bug Fixes

- fix(sagemaker-core): remove dev-only endpoint override and fix client singleton pinning (#6120)
- fix(sagemaker-core): use caller session for sagemaker control-plane client (#6107)
- fix(sagemaker-core): drop tags before rebuilding TransformJob in transform() (#6110)
- fix: Telemetry INFO logging to print only once per process (#6083)


## v2.17.0 (2026-07-24)

### New Features

- feat: update SDK to use latest LMI v27 image for sdk v3.x (#5976)

### Bug Fixes

- fix: Fix source_dir in FrameworkProcessor (#6047)

## v2.16.0 (2026-07-15)

### New Features

- feat: actionable guidance for removed v2 interfaces (#6004)
- feat(feature-store): add BatchWriteRecord and ListRecords to FeatureGroup (#5983)

### Bug Fixes

- fix(iam): scope repo-level ECR actions to prevent false deny in preflight validation (#6024)

## v2.15.1 (2026-07-09)

### New Features

- feat: Add granular telemetry signals decorator params and error classification (#5963)

### Bug Fixes

- fix: Correct DJL-LMI ISO/ADC accounts + add THF/ISO-E (djl-lmi, huggingface-llm-neuronx) (#5980)
- fix: ModelBuilder resolves private hub artifacts correctly (session_helper) (#5985)

### Other

- Add Triton Server v26.05 image URI config (#5999)
- Add sklearn 1.4-2-py312 and xgboost 3.2-0 image URI configs (#6008)

## v2.15.0 (2026-06-22)

### New Features

- feat: IAM role creation — auto-create least-privilege execution roles, SDK-wide (#2041)

### Bug Fixes

- fix(iam): Validate roles by default, opt-in creation, and add MLflow perms (#2080)

## v2.14.0 (2026-06-18)

### Other

- Update SDK to use latest LMI image for v3.x (#5954)
- chore: deprecate Python 3.9 support (#5941)

## v2.13.1 (2026-06-04)
### Other 
- Update version
  
## v2.13.0 (2026-06-02)

### Bug Fixes

- Fix: Restore BatchTransformInput.destination attribute in v3 (#5865)

## v2.12.0 (2026-05-19)

### New Features

- Embed the `aws-sagemaker-token-generator` library into `sagemaker.core` so users can generate SageMaker bearer tokens without installing a separate wheel (#5868)
- Add Lake Formation credential vending, Spark 3.5/Python 3.12 support, stored function signing key, and export `IcebergProperties` in feature processor (#5816)

### Bug Fixes

- Fix `AttributeError` on `vpc_config` in networking and telemetry region fallback for classmethods (#5839)
- Add missing `CustomAttributes` field to `DefaultPayloadsModel` (#5870)
- Preserve falsy values in `serialize()` output — `False`, `0`, and `""` were silently dropped due to truthy check (#5860)

## v2.11.0 (2026-05-12)

### New Features

- Create asymmetric ECDSA signing key in feature processor step compiler for remote function payload verification

## v2.10.1 (2026-05-07)

### Bug Fixes

- Fix image retriever tests

## v2.10.0 (2026-05-01)

### New Features

- Add CodeArtifact support for ModelTrainer and FrameworkProcessor requirements.txt installation

### Bug Fixes

- Fix S3 bucket operations
- Fix potential S3 path traversal
- Wire FrameworkProcessor code_location into code upload paths
- Improve subprocess exception handling in git_utils

### Other

- Update service-2.json with latest public botocore service model

## v2.9.0 (2026-04-23)

### Bug Fixes

- **Waiters**: Improve error messages for waiter timeouts
- **DJL LMI**: Update ISO account mappings in image URI config

## v2.8.0 (2026-04-16)

### New Features

- **Image Upgrades**: Updated image URI configurations

### Bug Fixes

- **ModelBuilder**: Add MLFlowConfig to Base Model
- **Local Mode**: Support for docker compose > v2
- **Dependencies**: Remove Pytorch hard dependency

## v2.7.1 (2026-03-31)

### Features

- **Telemetry**: Added telemetry emitter to `ScriptProcessor` and `FrameworkProcessor`, enabling SDK usage tracking for processing jobs via the telemetry attribution module (new `PROCESSING` feature enum added to telemetry constants)

### Bug Fixes

- **ModelBuilder**: Fixed `accept_eula` handling in ModelBuilder's LoRA deployment path — previously hardcoded to `True`, now respects the user-provided value and raises a `ValueError` if not explicitly set to `True`
- **Evaluate**: Fixed Lambda handler name derivation in the Evaluator — hardcoded the handler to `lambda_function.lambda_handler` instead of deriving it from the source filename, which caused invocation failures when the source file had a non-default name

## v2.7.0 (2026-03-25)

### Bug fixes and Other Changes

- **Enhancement**: Add telemetry attribution module for SDK usage provenance (#5661)
- **Enhancement**: Updated SDK to use latest LMIv22 image for v3.x (#5640)
- **Enhancement**: Resources codegen update for eval job links (#5662)

## v2.6.0 (2026-03-19)

### Bug fixes and Other Changes

- **Fix**: resolve PermissionError during local mode cleanup of root-owned Docker files (#5629)
- **Enhancement**: Add EUSC region config for JumpStart
  
## v2.5.1 (2026-03-12)

### Bug Fixes

- Fix handling of training step dependencies to allow successful pipeline creation (#5618)
- Fix model registration with a model card to support both `ModelCard` and `ModelPackageModelCard` objects (#5611)
- Fix local mode cleanup by handling root-owned files from Docker containers with `PermissionError` recovery (#5601)
- Fix local mode processing to allow `file://` scheme URIs for output S3 paths (#5601)
- Relax `rich` dependency upper bound back to 15.0.0 (#5620)

### Enhancements

- Add EUCS region (`eusc-de-east-1`) to JumpStart region config (#5615)
- Add ISO regions to DJL-LMI image URI config (#5595)
- Update DJL-LMI to latest image `lmi21.0.0-cu129` for SDK v3.x (#5616)
- Add additional ISO region domains (`us-iso-west-1`, `us-isob-west-1`) to alternate domains config

### Removals

- Remove unused legacy `_convert_expression` method from JumpStart search (#5593)

## v2.5.0 (2026-03-02)

### Features

- Feature Store V3 support (#5539)
- Support transform AMI version in SageMaker transform jobs (#5521)

### Bug Fixes

- Update inference processor from 'inf2' to 'neuronx' (#5488)
- Correct HF neuronx pytorch version (#5501)

## v2.4.1 (2026-02-10)

### Bug fixes and Other Changes

- fix: Support PipelineVariables in ModelTrainer hyperparameters (#5519)
- enhancement: Added ISO regions for JumpStart (#5505)
- enhancement: Added AutoGluon versions 1.4 and 1.5 (#5538)
- test: Added unit and integration tests for JumpStart search functionality (#5544)

## v2.4.0 (2026-01-22)

### Bug fixes and Other Changes

  - Add Partner-app Auth provider
  - Add sagemaker dependency for remote function by default V3

## v2.3.1 (2026-01-12)

### Bug Fixes
* ProcessingJob fix - Remove tags in Processor while Job creation

## v2.3.0 (2025-12-19)

### Feature
* AWS_Batch: queueing of training jobs with ModelTrainer

## v2.2.0 (2025-12-18)

### Bug Fixes
* Add xgboost 3.0-5 to release
* Fix get_child_process_ids parsing issue
* Fix pip installation issues

## v2.1.1 (2025-12-10)

### Bug fixes

 * Fixed Unit and integ tests

## v2.0.1 (2025-11-21)

 * Fixed telemetry for PySDK V3 and SageMaker Core V2 usage

## v2.0 (2025-11-19)

 * Released SageMaker Core 2.0 as part of Python SDK 3.0 release

## v1.0.26 (2025-03-25)

 * Daily Sync with Botocore v1.37.19 on 2025/03/25 (#267)
 * UNIT TEST FIXES FROM BOTOCORE GENERATION  (#263)
 * Add CODEOWNERS file (#240)

## v1.0.25 (2025-02-27)

 * Daily Sync with Botocore v1.37.2 on 2025/02/27 (#251)

## v1.0.24 (2025-02-21)

 * Daily Sync with Botocore v1.36.25 on 2025/02/21 (#247)

## v1.0.23 (2025-02-20)

 * Daily Sync with Botocore v1.36.24 on 2025/02/20 (#246)

## v1.0.22 (2025-02-14)

 * Daily Sync with Botocore v1.36.20 on 2025/02/14 (#245)

## v1.0.21 (2025-02-05)

 * Daily Sync with Botocore v1.36.13 on 2025/02/05 (#239)

## v1.0.20 (2025-02-03)

 * Daily Sync with Botocore v1.36.11 on 2025/02/03 (#238)

## v1.0.19 (2025-01-20)

 * Daily Sync with Botocore v1.36.2 on 2025/01/20 (#236)

## v1.0.18 (2025-01-17)

 * Daily Sync with Botocore v1.36.1 on 2025/01/17 (#235)
 * Latest Botocore changes and unit test updates (#233)
 * fix: fetch version dynamically for useragent string and fix workflows (#230)
 * Use OIDC Role in workflows (#229)

## v1.0.17 (2024-12-04)

 * Daily Sync with Botocore v1.35.75 on 2024/12/04 (#227)
 * Add support for map-in-list, list-in-list structures (#224)

## v1.0.16 (2024-11-25)

 * Daily Sync with Botocore v1.35.68 on 2024/11/25 (#223)

## v1.0.15 (2024-11-19)

 * fix: update pydantic dep version (#222)

## v1.0.14 (2024-11-15)

 * Daily Sync with Botocore v1.35.62 on 2024/11/15 (#221)
 * Support BatchDeleteClusterNodes from sagemaker (#220)

## v1.0.13 (2024-11-01)

 * Daily Sync with Botocore v1.35.53 on 2024/11/01 (#219)

## v1.0.12 (2024-10-31)

 * Daily Sync with Botocore v1.35.52 on 2024/10/31 (#218)

## v1.0.11 (2024-10-30)

 * Daily Sync with Botocore v1.35.51 on 2024/10/30 (#217)

## v1.0.10 (2024-10-03)

 * Daily Sync with Botocore v1.35.32 on 2024/10/03 (#215)
 * fix: set rich panel to transient (#214)
 * Feature: Add wait with logs to subset of Job types (#201)

## v1.0.9 (2024-09-27)

 * Daily Sync with Botocore v1.35.28 on 2024/09/27 (#210)

## v1.0.8 (2024-09-25)

 * Daily Sync with Botocore v1.35.26 on 2024/09/25 (#209)
 * Support BatchGetMetrics from sagemaker-metrics (#207)

## v1.0.7 (2024-09-23)

 * Daily Sync with Botocore v1.35.24 on 2024/09/23 (#206)

## v1.0.6 (2024-09-20)

 * Daily Sync with Botocore v1.35.23 on 2024/09/20 (#205)
 * Update all PR Checks to have collab check (#202)

## v1.0.5 (2024-09-16)

 * Daily Sync with Botocore v1.35.19 on 2024/09/16 (#200)
 * Issue template (#196)
 * Collab check (#195)
 * Support APIs from sagemaker-featurestore-runtime and sagemaker-metrics (#181)

## v1.0.4 (2024-09-10)

 * Daily Sync with Botocore v1.35.15 on 2024/09/10 (#182)

## v1.0.3 (2024-09-06)

 * Daily Sync with Botocore v1.35.13 on 2024/09/06 (#180)
 * Add test to check API coverage (#165)
 * Update README.rst (#178)

## v1.0.2 (2024-09-04)

 * Daily Sync with Botocore v1.35.11 on 2024/09/04 (#179)
 * Add serialization for all methods (#177)
 * Add forbid extra for pydantic BaseModel (#173)
 * Add black check (#174)

## v1.0.1 (2024-08-30)

 * fix: SMD pydantic issue (#170)
 * feat: Add get started notebook (#160)
 * update notebooks (#168)
 * fix pyproject.toml (#167)

## v0.1.10 (2024-08-28)


## v0.1.9 (2024-08-28)

 * Update counting method of botocore api coverage (#159)
 * Example notebook for tracking local pytorch experiment (#158)
 * Add gen AI examples (#155)
 * Fix _serialize_args() for dict parameters (#157)

## v0.1.8 (2024-08-21)

 * Daily Sync with Botocore v1.35.2 on 2024/08/21 (#153)

## v0.1.7 (2024-08-13)

 * Daily Sync with Botocore v1.34.159 on 2024/08/13 (#150)
 * feat: add param validation with pydantic validate_call (#149)
 * Update create-release.yml
 * Support textual rich logging for wait methods (#146)
 * Refactor Package structure (#144)
 * Separate environment variable for Sagemaker Core (#147)
 * Add styling for textual rich logging (#145)
 * Replace all Sagemaker V2 Calls (#142)
 * Daily Sync with Botocore v1.34.153 on 2024/08/05 (#143)
 * Update auto-approve.yml
 * Use textual rich logging handler for all loggers (#138)
 * Update auto-approve.yml
 * Add user agent to Sagemaker Core (#140)
 * Switch to sagemaker-bot account (#137)
 * Metrics for boto API coverage (#136)
 * Fix volume_size_in_g_b attribute in example notebooks (#130)

## v0.1.6 (2024-07-25)

 * Add private preview feedback for denesting simplifications (#128)
 * Put Metrics only for Daily Sync API (#125)

## v0.1.5 (2024-07-22)

 * Daily Sync with Botocore v1.34.145 on 2024/07/22 (#127)

## v0.1.4 (2024-07-22)

 * Cleanup Resources created by Integration tests (#120)
 * Enable Botocore sync workflow (#92)

## v0.1.3 (2024-07-18)

 * Daily Sync with Botocore v1.34.143 on 2024/07/11 (#91)
 * Update license classifier (#119)
 * Metrics (#118)
 * Support wait_for_delete method (#114)

## v0.1.2 (2024-07-08)

 * Add additional methods to the unit test framework (#83)
 * Integration tests (#82)
 * Add exception and return type docstring for additional methods (#58)
 * Support SagemakerServicecatalogPortfolio resource (#49)
 * Support last few additional methods (#52)
 * Integration tests (#53)
 * Fix Intelligent defaults decorator conversion (#51)
 * Fix for Issues that came up in integration tests (#50)
 * Resource Unit test Framework and tests (#46)
 * Support resources by create method and move methods under EdgeDeploymentStage to EdgeDeploymentPlan (#48)
 * Support resources that have the List operation but do not have the Describe operation (#45)
 * Fix class method (#44)
 * Update docstring for additional methods (#43)
 * Add Python 3.11 and 3.12 to PR checks (#42)
 * change: update s3 bucket in notebooks and add cell to delete resources (#41)
 * Fix pascal_to_snake for consecutive capitalized characters (#38)
 * Intelligent Defaults with Snake cased arguments (#40)

## v0.1.1 (2024-06-14)

 * Rollback CHANGELOG.md
 * Rollback VERSION
 * prepare release v0.1.2
 * prepare release v0.1.1
 * Add resource class docstring (#37)
 * Create CHANGELOG.md (#39)

## v0.1.0 (2024-06-14)

 * Initial release of SageMaker Core
