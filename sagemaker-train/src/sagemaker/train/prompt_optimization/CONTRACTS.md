# Prompt optimization: SDK contract (`PromptOptimizer`)

The code in this package is the source of truth. This file describes what it does
today. The agreed contract is the
[PySDK contract doc](https://artifactory.amazon.dev/view/apo-for-sagemaker-hosted-977e73);
where the code differs from it, the tables say so and name the decision (D1-D12 in
the redesign plan, `sdk-contract-plan.md` section 3).

`PromptOptimizer` is the only public entry point. `api.optimize_prompt(...)` is the
private builder behind `PromptOptimizer.build_run()` (D12); it is not exported from the
package and always builds a pipeline run.

Module: `sagemaker.train.prompt_optimization`. Every SDK error is a `ValueError`
whose message starts with `[PySDK Error]`, unless a row says otherwise.

## 1. The call

```python
from sagemaker.train.prompt_optimization import (
    PromptOptimizer, PromptOptimizationCandidate, PromptOptimizationTask, Grader,
    PromptOptimizationEvalConfig, PromptOptimizationRun)

candidate = PromptOptimizationCandidate.from_hub_model(
    hub_model_arn, accept_eula=True, cleanup_after_run=True)
# candidate = PromptOptimizationCandidate.from_hub_model(
#     hub_model_arn, hosting_config_name="<a config name of the model>")  # default: top-ranked
# candidate = PromptOptimizationCandidate.from_model_package(package_arn)
# candidate = PromptOptimizationCandidate.from_bedrock_model("us.amazon.nova-lite-v1:0")
# candidate = PromptOptimizationCandidate.from_endpoint("support-llama-prod", inference_component="llama-sft")

task = PromptOptimizationTask(
    prompt="Classify the ticket as billing, shipping or other. One word.\n\nTicket: {{ticket}}",
    dataset=opt_rows,                 # at most 100 rows, none shared with the eval rows
    reference_field="response",
    grader=Grader(evaluator=exact),   # or lambda_arn=, rubric=, evaluators=+weights=
)
evaluation = PromptOptimizationEvalConfig(
    dataset=eval_rows, criteria=criteria_arn,
    # leaderboard_arn=...,  # omitted: the project's Leaderboard; None: no rows (2.5)
)
run = PromptOptimizer(
    candidate=candidate,
    task=task,                        # or "s3://.../apo-input.jsonl"
    evaluation=evaluation,
    max_tokens=None, temperature=None,
    project_id="support-triage",
).optimize()                          # upserts apo-<project_id>, starts one execution

run.status, run.current_step          # "Executing" ... ; "Prepare", "Endpoint", ...
results = run.wait(timeout=4 * 3600)  # raises PromptOptimizationFailed(step, reason)
run = PromptOptimizationRun.from_arn(run.arn)
run.retry()                           # after a failure
run.stop(); run.release()
results.optimized_prompt.text, results.optimized_prompt.prompt_version_arn
results.initial_prompt_version_arn, results.winner_key
```

## 2. Contract

### 2.1 PromptOptimizer

`PromptOptimizer(...).optimize()` checks the keys and the cross-field rules,
mints the run id, upserts the project's pipeline, starts one execution and returns
a `PromptOptimizationRun` at once. It is pipeline-only (D12). Unknown keys raise
`ValueError` naming the key and the allowed keys (`contract_keys.reject_unknown`);
the same holds for every `PromptOptimizationCandidate.from_*`,
`PromptOptimizationTask`, `Grader` and `PromptOptimizationEvalConfig`.

| Key | Type | Required / default | What it does | Differs from the doc |
|---|---|---|---|---|
| `candidate` | `PromptOptimizationCandidate` | yes | What is optimized. Anything else raises. | |
| `task` | `PromptOptimizationTask` or `s3://` string | yes | The task object, or the S3 URI of a caller-built APO input file (see 2.3). A non-`s3://` string raises. | |
| `evaluation` | `PromptOptimizationEvalConfig` | no, `None` | Omitted: no eval steps, no Leaderboard rows, `winner` is `None`. | |
| `max_tokens` | int >= 1 | no, `None` | Set: sent to APO as `inferenceConfig.maxTokens`, used by the pre-flight, and sent to the eval jobs as `inference_params["max_tokens"]`. Below 4000: `UserWarning` (APO applies it to its own rewriter too; its rewrites can be cut and APO returns the prompt unchanged). Unset: not sent to APO; the pre-flight uses 16; the eval jobs send no key (model default). | D1. |
| `temperature` | number in [0, 1] | no, `None` | Set: sent to APO as `inferenceConfig.temperature` (APO applies it to its rewriter too), used by the pre-flight, and sent to the eval jobs as `inference_params["temperature"]`. Unset: 0 to APO and the pre-flight; the eval jobs send no key (model default). | D1. |
| `project_id` | string | no, `None` | `sagemaker:project-id` tag on everything the run creates (2.10); names the pipeline `apo-<project_id>`. Absent: `UserWarning` "outputs belong to no project", pipeline `apo-prompt-optimization`. Empty string raises. A ProjectId (`p-...`, what Verse tags carry) or a ProjectName. | Defaults the Leaderboard (2.5, see `leaderboard_arn`). |
| `tags` | list of `{Key, Value}` | no, `[]` | Extra tags, same spread as the project tag. At most 40. AWS key/value rules. Refused: `aws:` prefix, duplicate keys, `sagemaker:project-id` (use `project_id`), the run's own markers (2.10). | |
| `role` | IAM role ARN | no, caller identity | Pipeline and step role; default `model_execution_role`, eval role and grader `lambda_role`. | |
| `sagemaker_session` | `Session` | no, new `Session()` | Region, account, default bucket (and prefix) for the S3 base; the run's plane when its client has a custom endpoint URL and `AWS_ENDPOINT_URL_SAGEMAKER` is unset; the boto session for every client-side boto3 call (3.8). | D10. |
| `_offline` | bool | no, `False` | Tests only, not in the contract. Every backend stays on its stub; the mock APO step is used. | D12 |

| Method | Returns | What it does |
|---|---|---|
| `build_run()` | un-started run | All checks, run id, `RunContext`; no AWS create call. |
| `optimize()` | `PromptOptimizationRun` | `build_run()`, then `run.start()`: sweep, stage code and config, `Pipeline.upsert`, start. |

### 2.2 PromptOptimizationCandidate

Built by exactly one of four class methods. Each takes only its own keys.

| Constructor | What the run does | APO `modelId` |
|---|---|---|
| `from_hub_model(hub_model_arn, accept_eula=False, instance_type=None, model_execution_role=None, cleanup_after_run=True, hosting_config_name=None)` | Deploys `po-<run id>` as a single-model endpoint (`Model`, `EndpointConfig`, `Endpoint` steps). | endpoint ARN |
| `from_model_package(model_package_arn, instance_type=None, model_execution_role=None, cleanup_after_run=True)` | Deploys `po-<run id>` and `Prepare` creates ONE inference component `po-<run id>` on it. Not live-tested. | component ARN |
| `from_bedrock_model(model_id)` | Nothing deployed, no pre-flight. | the id |
| `from_endpoint(endpoint, inference_component=None)` | Nothing deployed, never deleted. `endpoint` may be a name, an ARN or an `Endpoint` object. The component (named, or the endpoint's only one, resolved at `optimize()`) also goes to both eval jobs as `ModelIdentity.InferenceComponentName` (not live-tested). | endpoint ARN, or component ARN when the endpoint hosts components |

| Key | Type | Constructors | Required / default | What it does |
|---|---|---|---|---|
| `hub_model_arn` | hub-content Model ARN | hub | yes | Bare JumpStart ids raise. |
| `model_package_arn` | `arn:...:sagemaker:...:model-package/...` | package | yes | |
| `model_id` | string | bedrock | yes | Bedrock model id, inference profile id or Bedrock ARN. A non-Bedrock ARN raises. |
| `endpoint` | name, ARN or `Endpoint` | endpoint | yes | Must be a valid endpoint name. |
| `accept_eula` | literal bool | hub | `False` | Passed to the deploy. A non-bool raises. A gated model (its hub document, read with `DescribeHubContent` at `optimize()`, names a `HostingEulaUri`) without `accept_eula=True` is refused before anything is created. An unreadable document skips the check (warning). |
| `instance_type` | `ml.*` string | hub, package | hosting config | |
| `hosting_config_name` | non-empty string (surrounding whitespace stripped) | hub (`SageMakerPublicHub` only) | `None` (the hub's top-ranked config) | One of the model's named JumpStart hosting (inference) configs; it sets the serving image and environment of the temporary endpoint. With no `instance_type`, the config's default instance type is used. Persisted in the run config (`deploy_config_name`), so a resumed or re-attached run reuses it. |
| `model_execution_role` | IAM role ARN | hub, package | `PromptOptimizer.role` | |
| `cleanup_after_run` | literal bool | hub, package | `True` | `True`: the `Release` step deletes the endpoint after a successful run. `False`: no `Release` step, endpoint tagged `apo-keep-endpoint` (the sweep never deletes it); `stop()` does not release. |
| `inference_component` | string | endpoint | `None` | Required when the endpoint hosts several components; refused when it hosts one or none; must exist (checked with `ListInferenceComponents` at `optimize()`). A single hosted component is picked there (no need to name it). |

### 2.3 PromptOptimizationTask

`Prepare` renders it into APO's single input line.

| Key | Type | Required / default | What it does |
|---|---|---|---|
| `prompt` | `PromptTemplate` or string | yes | Needs at least one `{{placeholder}}`; each names a dataset column. Empty raises. |
| `dataset` | `DataSet`, hub-content DataSet ARN, `s3://` JSONL, local JSONL path, or list of row dicts | yes | The optimization rows. A local file is read at `optimize()` and sent inline. |
| `reference_field` | string | `"response"` | The gold-answer column. Must not also be a placeholder. |
| `grader` | `Grader` | yes (see note) | Exactly one grader. |
| `dataset_arn` | DataSet hub-content ARN | no, `None` | Lineage only: the DataSet version that inline `dataset` rows (or a path / S3 URI) came from. The rows sent are still `dataset`; lineage links this DataSet to the APO job (3.5). Ignored when `dataset` is a DataSet or DataSet ARN. Any other value raises. |

Differs from the doc: omitting `grader` when `evaluation.criteria` names one
evaluator is not built. With `evaluation` set it raises `NotImplementedError`;
without it, `ValueError`. The doc's DataSet/ARN forms are accepted, plus S3, local
and inline rows.

`task` as a string (`s3://...`, S15): a caller-built APO input file, copied into
the run as is (no rendering). Checked at `optimize()` when the caller can read it,
else in `Prepare` with the pipeline role: one line (one `templateId`),
`promptTemplate` present, 1-100 `evaluationSamples`, every placeholder in every
sample's `inputVariables`, exactly one of `evaluationMetricLambdaArn` /
`customLLMJConfig` (no APO default judge, D3), no `steeringCriteria` beside it. Eval
rows then need the file's placeholders and `response`. Not live-tested.

### 2.4 Grader

APO's one scoring method. Exactly one of four forms; anything else raises.

| Key | Type | Form | Default | What it does | Differs from the doc |
|---|---|---|---|---|---|
| `evaluator` | `Evaluator` or hub-content ARN | registered | | Code scorer (`RewardFunction`, needs inline `source`): wrapped in APO's single-file scorer Lambda `SageMakerPromptOptimization-<16 hex of sha256(source)>`, reused, never deleted. Judge (`RewardPrompt`): its rubric becomes `customLLMJConfig`; no rubric text raises (no silent swap). An ARN is resolved with one Hub read at `optimize()`. | D3 |
| `lambda_arn` | Lambda function ARN | existing Lambda | | Sent as `evaluationMetricLambdaArn`. Never deleted. | |
| `rubric` | string | judge rubric | | Sent as `customLLMJConfig`. | |
| `evaluators` | list of code `Evaluator`s or ARNs | composite | | ONE generated scorer Lambda (one `.py`, only `math` added, APO-scanned): `score = sum(weight_i * component_i)`, each component also returned as an extra field for APO's feedback analyzer. Each component must return finite values in [0, 1] (the Lambda raises otherwise). Names must be unique and not `score` / `scores`. Judges refused. | D2 (doc said "pick first"; the code builds the composite). Not live-tested. |
| `weights` | list of number | composite | | One per evaluator, each >= 0, sum 1 (tolerance 1e-9). Refused with any other form. | D2 |
| `metric_label` | string | any | per form | `customEvaluationMetricLabel`. Defaults: evaluator name; Lambda function name; `weighted-composite-<8 hex>` (hash of metric names + weights); `"Quality Score"` for a rubric. | |
| `judge_model` | string | rubric, judge evaluator | `us.anthropic.claude-sonnet-4-6` | APO's judge. Must be on `APO_JUDGE_MODELS` (`grader_bridge.py`), optionally with a cross-region prefix, or an application inference profile ARN. Refused with `lambda_arn` and `evaluators`. | D4. Doc: the caller never names a model. |
| `lambda_role` | IAM role ARN | code scorer, composite | `PromptOptimizer.role` | Execution role of the generated Lambda (must trust `lambda.amazonaws.com`; deploy needs `iam:PassRole`). Refused with `lambda_arn`, `rubric`. | D3. Not in the doc. |

The generated Lambda is named `SageMakerPromptOptimization-<hash>` (the prefix the
managed policy and MCCA grant on) and tagged `sagemaker:prompt-optimization-managed`,
`sagemaker:prompt-optimization-grader-hash` and `sagemaker:project-id`; never the
caller's tags (the policy's key allowlist would deny the create). Its execution
role (`lambda_role`, default `PromptOptimizer.role`) must be named
`SageMakerForLambda*`: MCCA passes no other role to Lambda, and the deployer warns
at construction when it is not. No `steering` or `default` form (D3).

### 2.5 PromptOptimizationEvalConfig

Its presence on `PromptOptimizer.evaluation` turns evaluation on.

| Key | Type | Required / default | What it does | Differs from the doc |
|---|---|---|---|---|
| `dataset` | same forms as `task.dataset` | yes | Held-out rows. | |
| `criteria` | hub-content JsonDoc ARN | yes | The project's evaluation criteria. `optimize()` reads it with `DescribeHubContent` (caller's credentials) and refuses one that does not exist, before anything is created; any other read error is logged and the check skipped. | Without the check, a missing criteria failed only at the eval steps, reported as `Rate exceeded`. |
| `compare_with_initial_prompt` | literal bool | `True` | `True`: `EvaluateInitial` + `EvaluateOptimized`, 2 rows, `winner` set. `False`: `EvaluateOptimized` only, 1 row, `winner=None`. | D5. Doc default `False`. |
| `leaderboard_arn` | SageMaker ARN or `None` | omitted: the project's Leaderboard | Sent to each eval job as the `sagemaker:leaderboard-arn` tag. Omitted: a `project_id` that is a ProjectId (`p-...`) is matched to its ProjectName in `ListProjects`; then `DescribeProject(ProjectName=...)` and its `ProjectConfigDetails.LeaderboardArn` (the board the project was created with, which may be user-named). Only when that field is absent: `arn:<partition>:sagemaker:<region>:<account>:leaderboard/<ProjectName>-<ProjectId>` with a `UserWarning`. `PromptOptimizer.leaderboard_source` says which path ran (`caller`, `none`, `project-field`, `derived-name`). Omitted without `project_id`, an unknown ProjectId or an unreadable project: `ValueError` naming the fix. Explicit `None`: no ingestion, the eval jobs carry no Leaderboard tag (`UserWarning`). | `ListProjects` by id and the field path are not live-tested. |
| `judge_model` | string | `None` | The eval job's judge for a built-in LLM-as-judge criterion. Not APO's judge. | |
| `role` | IAM role ARN | `PromptOptimizer.role` | The eval job role. | Not in the doc. |
| `mlflow_resource_arn` | SageMaker ARN | `None` | Passed to the eval job. | Not in the doc. |

### 2.6 PromptOptimizationRun

The handle `optimize()` returns. Its state is the service's; no manifest.

| Key | Type | What it does |
|---|---|---|
| `arn` | string | The pipeline execution ARN. |
| `run_id` | `po-<yyyymmdd>-<8 hex>` (UTC date) | Minted by `optimize()`; names everything the run creates. Old `po-<8 hex>` ids still parse. |
| `run_prefix` | `s3://.../prompt-optimization/<run id>/` | Where every file of the run lives. |
| `status` | string | `PipelineExecutionStatus` as is: `Executing`, `Stopping`, `Stopped`, `Failed`, `Succeeded`. `None` before start. |
| `current_step` | string or `None` | The step now `Executing` / `Starting` (D9 names). |
| `results` | `PromptOptimizationResults` or `None` | `None` until `Succeeded`. |

| Method | Returns | What it does | Differs from the doc |
|---|---|---|---|
| `wait(timeout=None, release_on_failure=False)` | `PromptOptimizationResults` | Polls to a terminal status. `Failed` / `Stopped` raises `PromptOptimizationFailed(step, reason, execution_arn)` (a `RuntimeError`), after `release()` only when `release_on_failure=True`. Timeout raises `TimeoutError` and leaves the run running. `reason` is the step's `FailureReason`; for a processing step it carries the container's own error (`<type>: <message>`, first 1 KB, written to `/opt/ml/output/message`), and when the step reason lacks it the job's `ExitMessage` is read and put first. | D7: default `False`, so `retry()` can reuse the endpoint. |
| `retry()` | the run | `RetryPipelineExecution` on the same `Failed` execution: reruns the failed step and its dependents; completed steps kept. Other statuses raise. `resume()` is an alias for one release. | |
| `stop(wait_s=900)` | `None` | (1) `StopPipelineExecution` while `Executing`; (2) `StopJob` on each eval job still running; (3) `StopAdvancedPromptOptimizationJob` on the run's APO job if running (by the ARN in `optimize.json`, else by job name); (4) wait up to `wait_s` until all are terminal; (5) `release()` unless `cleanup_after_run=False`. If the wait times out it does not release. Idempotent. | D8. Release-on-stop still awaits jamjee's confirmation. |
| `release()` | `None` | Deletes the run's own inference component (package runs), endpoint, endpoint config and models, by the names the deploy steps report. Only resources tagged `apo-skeleton-owned` with this run's `apo-run-id` are touched; never a caller's endpoint or a per-hash grader Lambda. Idempotent. Raises while `Executing` / `Stopping`. | |
| `describe()` | dict | `{execution, steps: {name: {status, start, end, failure_reason}}, results}`. `failure_reason` is the step's own, with no `ExitMessage` lookup (one fewer call per step); `wait()`'s `PromptOptimizationFailed.reason` adds it. | |
| `from_arn(arn, sagemaker_session=None)` | run | Class method. Plane: `AWS_ENDPOINT_URL_SAGEMAKER`, else the session's custom endpoint URL (D10, as `optimize()`); clients from the session's `boto_session`. Restores run id, S3 base and settings from the run's `config.json`. Reads pre-D9 step names for one release. A string that is not a pipeline execution ARN, or an execution that does not exist on that plane (`DescribePipelineExecution` not-found), raises `ValueError`; any other read error is logged. | |

Extras not in the doc: `preview()` (the step graph, built locally), `steps()`,
`execution_status`, `run_status`, `attach(arn)`.

### 2.7 PromptOptimizationResults

Read-only view over `results.json` (2.9) plus the eval part.

| Key | Type | Present | What it does |
|---|---|---|---|
| `optimized_prompt` | `PromptTemplate` | always | The prompt APO produced, with its Prompt Management version ARN and APO scores. |
| `initial_prompt_version_arn` | string | always | The starting prompt's version in Bedrock Prompt Management (D6). |
| `apo_job_arn` | string | always | The APO job (the last attempt). |
| `pipeline_execution_arn`, `run_id` | string | always | |
| `target` | `{kind, identifier, endpoint_name, inference_component, endpoint_kept}` | always (None for a `results.json` written before it) | The candidate's kind and identifier, the endpoint / component APO called. `endpoint_kept`: the name of the endpoint the run deployed and keeps (`cleanup_after_run=False`), for the caller to use and `release()` later; `None` when the run deployed nothing or releases it. Written by `Finalize`. |
| `scores` | `{initial?, optimized?: {...}}` | with evaluation | Held-out scores per prompt. |
| `eval_job_arns` | `{initial?, optimized?: arn}` | with evaluation | |
| `winner_key` | `"initial"` / `"optimized"` / `None` | always | `None` unless both prompts were scored. |
| `winner` | `PromptTemplate` or `None` | always | The better prompt, with held-out `scores` and `delta` vs initial. |
| `document` | dict | always | The raw record. |

Differs from the doc: the doc says "AI Registry"; prompt versions go to Bedrock
Prompt Management (D6, a typo in the doc). `scores`, `eval_job_arns`, `winner`
are extras.

### 2.8 PromptTemplate

| Key | Type | What it does |
|---|---|---|
| `text` | string | Full prompt: system + user. Constructor accepts `template=` or `text=`. |
| `parts` | `{system?, user?}` | The halves; a key is absent when empty. |
| `variables` | list of string | Sorted unique `{{placeholders}}`. |
| `prompt_version_arn` | string or `None` | The Prompt Management version it was published as. |
| `target_model` | string or `None` | The candidate it was optimized for. |
| `apo_train_score`, `apo_initial_score` | number or `None` | APO's own numbers on its optimization rows; shown, never deciding. |

Extras: `template`, `system`, `user`, `tools`, `source`, `segments`, `scores`,
`to_dict()` / `from_dict()`, `render()`, `to_messages(apo_version)`.

### 2.9 Cross-field rules

Checked by `optimize()` before any AWS create call (`contract_rules.py`); the
shared `SageMakerPromptOptimization-<hash>` Lambda is made only after every `build_run` refusal,
including the dataset reads and the Leaderboard lookup. The deploy refusals of
`start()` (context window, 2.2) still run after that Lambda exists; it is reused
by hash. A rule
whose input is not readable from the caller (rows in S3 the caller cannot read,
offline) is skipped there and checked in `Prepare`.

| Rule | Error |
|---|---|
| `max_tokens` int >= 1; warn below 4000. `temperature` in [0, 1]. | `ValueError` / `UserWarning` |
| Exactly one `task.grader`. Omitted with `evaluation`: not built. | `NotImplementedError` / `ValueError` |
| Every placeholder is a column of every task and eval row (a `messages` row fills a one-placeholder template from its user turn). | `ValueError` |
| `task.dataset`: 1-100 rows; no rows are dropped for you. | `ValueError` |
| Code-scorer grader (`lambda_arn`, a `RewardFunction` evaluator, `evaluators`): every task row has a non-empty gold answer (`reference_field`; `messages` rows: `reference_answer`, else the assistant turn). The error names the rows. Skipped for a judge rubric (it may grade the response alone) and for an evaluator ARN (resolved only in `Prepare`). | `ValueError` |
| No row in both datasets ("same value for every placeholder", compared after strip, lowercase and collapsing internal whitespace). The error counts them and shows up to 3 task rows. | `ValueError` |
| String task: the APO file rules in 2.3. | `ValueError` |
| `from_endpoint`: `inference_component` rule in 2.2. | `ValueError` |
| `evaluation.leaderboard_arn` omitted only with `project_id`; `None` skips ingestion. | `ValueError` / `UserWarning` |
| `accept_eula`, `cleanup_after_run`, `compare_with_initial_prompt` are literal bools. | `ValueError` |
| A gated hub model (`HostingEulaUri` in its hub document) needs `accept_eula=True`. | `ValueError` |
| `hosting_config_name` must be one of the model's hosting configs (the error lists them), and `instance_type`, when given, must be one the named config supports (the error lists them). A config that lists no instance types falls back to the model's list; with neither, a warning is logged and the instance is not checked. Read from the JumpStart specs at `optimize()`; unreadable specs are refused (`hosting_config.unreadable`), offline skips there and `start()` checks again before any Model is built. Only `SageMakerPublicHub` models take this key. | `ValueError` |
| The served context window (`OPTION_MAX_MODEL_LEN`, `MAX_TOTAL_TOKENS`, `SM_SGLANG_CONTEXT_LENGTH` or `SM_VLLM_MAX_MODEL_LEN`; the smallest one set) must fit `max_tokens` + 4096. None declared: debug log, deploy. | `ValueError` |
| `evaluation.criteria` must name hub content that exists (`DescribeHubContent` not-found). | `ValueError` |
| With `evaluation`, `project_id` must name a project that exists (`DescribeProject` "does not exist"); its id tags the eval jobs, and `CreateJob` fails a tag naming no project. | `ValueError` |
| `from_endpoint`: the endpoint must exist and serve (`DescribeEndpoint`; InService / Updating / SystemUpdating / UpdateRollbackFailed). | `ValueError` |
| `project_id` absent. | `UserWarning` |
| Unknown keyword on any contract class or constructor. | `ValueError` |

**Reads `optimize()` makes as the caller.** Besides the dataset reads, `optimize()`
calls `sagemaker:DescribeHubContent` (a hub model's EULA document; the evaluation
criteria) and, with an evaluation, `sagemaker:DescribeProject` (plus
`ListProjects` for a `p-...` id). The caller needs those permissions for the checks
to run; when a read is denied it is logged and that check skipped, and only a
"does not exist" answer refuses.

## 3. Pipeline

### 3.1 Graph (D9 names)

| Step | Type | Depends on | Present when |
|---|---|---|---|
| `Model` (+ `Model2`, ... per backup container) | ModelStep | - | hub / package |
| `EndpointConfig` | EndpointConfigStep | `Model*` (by property) | hub / package |
| `Endpoint` | EndpointStep (service waits for InService) | `EndpointConfig` | hub / package |
| `Prepare` | ProcessingStep, group `prep` | `Endpoint` | always |
| `PromptOptimization` | ProcessingStep, group `optimize`, calls Bedrock APO | `Prepare` | always |
| `Finalize` | ProcessingStep, group `finalize` | `PromptOptimization` | always |
| `EvaluateInitial` | JobStep (GenAIEvaluation `CreateJob`) | `Finalize` | evaluation and `compare_with_initial_prompt=True` |
| `EvaluateOptimized` | JobStep | `Finalize` | evaluation |
| `Release` | ProcessingStep, group `delete` | both evals (normal dependency), or `Finalize` with no evaluation | hub / package and `cleanup_after_run=True` |

- `PromptOptimization` is a ProcessingStep that submits the APO job and waits
  (D11). There is no native Bedrock APO step; `optimize_step="native"` raises.
  `"mock"` (`EchoAPOBackend`) is for tests (`_offline`, `apo_mock`).
- `Prepare`: grader Lambda, initial prompt version, APO input file, initial eval
  dataset, pre-flight against the target, the package's inference component.
- `Finalize`: reads the APO output, publishes the optimized prompt version, writes
  the optimized eval dataset (only with an optimized eval), `results.json` and the
  lineage.
- No container argument reads a state value a step may write as `""` (the pipeline
  sends an empty `JsonGet` as null and `CreateProcessingJob` rejects it):
  `Finalize` gets `--in-initial-dataset-s3` only with an initial eval, and
  `Release` gets `--in-grader-lambda-arn` only when the run makes its own grader
  Lambda (never for a caller's Lambda, a judge or a per-hash Lambda).
- Pipeline parameters: `RunId`, `ConfigUri`, `TargetModel`. No `ManifestUri`.
- Pipeline name `apo-<project_id>` (else `apo-prompt-optimization`); one pipeline
  per project, upserted each run. Execution display name `run-<RunId>`.
- The execution starts on the version this run's upsert wrote: the
  `PipelineVersionId` UpdatePipeline returns, else the newest of the last 10
  versions (`ListPipelineVersions`) whose definition is this run's graph (a new
  pipeline's version 1). No match, or the versions cannot be read: `start()`
  raises `RuntimeError` and starts nothing.
- `preview()` prints this graph from the built definition.

### 3.2 Names

| Resource | Name |
|---|---|
| Endpoint, endpoint config, model, package inference component | `po-<run id>` (the run id already starts with `po-`; cut to 63) |
| Step jobs | `apo-prep-...`, `apo-optimize-...`, `apo-finalize-...`, `apo-delete-...` (custom job prefix) |
| Eval jobs | `apo-eval-<run id>-<initial\|optimized>` + service suffix; this is the Leaderboard row name |
| APO job | `apo-<project>-<run id>`: the run id is always whole, the project part is cut so that a resubmit (`-r<12 chars of the replaced job id>`) stays within 63 characters. `stop()` matches only that exact name or its `-r<id>` resubmits. |
| Grader Lambda | `SageMakerPromptOptimization-<16 hex>` per source hash, shared across runs. Created once; a later run (or a concurrent one whose create conflicts) reuses it as is: no code upload (the name is the code's hash), and its role, tags and project tag stay the first creator's. A different requested `lambda_role` logs and raises a `UserWarning`. |

### 3.3 S3 layout

`<s3_base>` = `s3://<session default bucket>[/<default bucket prefix>]`.

| Path | Content |
|---|---|
| `<s3_base>/apo-pipeline/code/<sha256>/` | Step code + bootstrap, content-addressed, shared by runs |
| `<run_prefix>` = `<s3_base>/prompt-optimization/<run id>/` | Everything else of the run |
| `<run_prefix>config/config.json` | The run's config (`ConfigUri`) |
| `<run_prefix>state/<step>/` | `prep.json`, `optimize.json`, `summary.json` (step outputs, read as PropertyFiles) |
| `<run_prefix>apo/input.jsonl`, `<run_prefix>apo/out/` | APO input file and output |
| `<run_prefix>eval/initial.jsonl`, `eval/optimized.jsonl` | Held-out eval datasets |
| `<run_prefix>eval/<key>/` | Eval job outputs |
| `<run_prefix>results.json` | The durable record (written by `Finalize`) |

`results.json` fields: `version` (1), `run_id`, `pipeline_execution_arn`,
`apo_job_arn`, `initial_prompt_version_arn`, `initial_prompt`, `optimized_prompt`
(a `PromptTemplate` dict), `evaluated` (the eval keys). The eval jobs run after
`Finalize`, so `scores`, `eval_job_arns` and `winner` are added from the eval steps
when the run is read. `summary.json` stays for older readers.

### 3.4 Tags

| Tag | On |
|---|---|
| `sagemaker:project-id` | The project's pipeline (its only tag from the run; upsert merges tags, so per-run tags there would pile up past the 50-tag limit), and everything below |
| `sagemaker:project-id` + caller `tags` | Every step job, endpoint, config, model, component, eval jobs (the run's SageMaker resources) |
| `sagemaker:prompt-optimization-managed` = `true`, `sagemaker:prompt-optimization-run-id`, `sagemaker:project-id` | Bedrock prompts, prompt versions and APO jobs. The `AmazonSageMakerAIPromptOptimizationAccess` managed policy requires tags on each create, admits only `sagemaker:prompt-optimization-*` and `sagemaker:project-id` as keys, and pins the `managed` marker on the request and on every later write to the resource; the caller's tags would be denied, so they stay off these resources |
| `sagemaker:leaderboard-arn` | Each eval job and step job (not the pipeline) |
| `sagemaker:prompt-template-arn` | Each eval job: the prompt's Prompt Management version ARN (initial row = initial prompt version; optimized row = optimized prompt version), so the leaderboard's Prompt template column shows and links a prompt. The APO job stays linked through its lineage Action. |
| `sagemaker:augmentation-technique` | Each eval job: `PROMPT_OPTIMIZATION`. The front door forwards it to the leaderboard candidate's `AugmentationTechnique` (unknown values are dropped). A caller tag with the same key wins. |
| `sagemaker:base-model-id` | Each eval job: the hub model id of a hub-model target, or the Bedrock model id. Not sent for an endpoint-only or model-package target; pass it in `tags` then. A caller tag with the same key wins. |
| `apo-skeleton-owned`, `apo-run-id`, `apo-pipeline`, `apo-execution-arn`, `apo-keep-endpoint` | What the run deploys on SageMaker (ownership for release and sweep) |
| `sagemaker:prompt-optimization-managed` = `true`, `sagemaker:prompt-optimization-grader-hash`, `sagemaker:project-id` (+ `sagemaker:prompt-optimization-run-id` on a per-run grader) | Grader Lambda, same policy rules as the Bedrock resources; the `managed` marker is also what `deploy_wrapper` and `delete_owned_grader` test for ownership |

Bedrock and Lambda accept the `sagemaker:` key prefix (verified live), and the policy
makes the tags mandatory, so they are sent as is: a rejected tag fails the create.

### 3.5 Lineage (written by `Finalize`, fail-soft)

```
APO input (Artifact) --ContributedTo--> APO job (Action, SourceUri = job ARN)
APO rows DataSet (the service's Dataset node) --ContributedTo--> APO job
PromptOptimization step job (trial component) --ContributedTo--> APO job
initial prompt (Artifact) --ContributedTo--> APO job --Produced--> optimized prompt (Artifact)
Action and both prompt Artifacts --AssociatedWith--> the project's Context
pipeline run (PipelineExecution Artifact) --ContributedTo--> the project's Context
```

Prompt Artifacts have `SourceUri` = their Prompt Management version ARN. Every
call is idempotent. A lineage error is logged and never fails the run. The
project Context is looked up as `<project_id>-aws-project`, else a `Project`
Context whose source names the project; not found = project edges skipped.

- The DataSet edge needs a registered train DataSet: `task.dataset` as a DataSet
  or DataSet ARN, or inline rows / a path with `task.dataset_arn` naming the
  DataSet version they came from. Its node is looked up (`ListArtifacts`), never
  created; none = no edge.
- The step-job edge reads the `PromptOptimization` step's processing job from
  `ListPipelineExecutionSteps`; the pipeline role needs that permission.
- The pipeline run's Artifact is written by the caller right after `start()`, not
  by a step, so a run that fails early is still listed (the Verse pipelines
  skill's rule). The caller needs `CreateArtifact`, `ListArtifacts`,
  `AddAssociation`, `DescribeContext` and `ListContexts`.

### 3.6 Cleanup (D7)

| Case | What happens to the endpoint |
|---|---|
| Run succeeds, `cleanup_after_run=True` | `Release` deletes component, endpoint, config, models |
| Any step fails (eval failures included) | Nothing deleted, so `retry()` reuses it. It bills until retry, `release()` or the sweep |
| `retry()` then succeeds | `Release` runs |
| `stop()` | Released after the run and its jobs are terminal, unless `cleanup_after_run=False` |
| `cleanup_after_run=False` | Never deleted by the run or the sweep (`apo-keep-endpoint`) |
| Sweep at the next `start()` (deploying runs) | Deletes `po-*` / `verse-apo-*` endpoints tagged `apo-skeleton-owned` from other runs of THIS project's pipeline (same `sagemaker:project-id` tag, the run's execution ARN naming this pipeline) whose execution ended more than 24 h ago. Never another project's or pipeline's endpoint. Kept: active, recently ended or unknown runs, and any endpoint a running or recently ended execution of the pipeline names as `TargetModel` (when those cannot be read, all are kept). Best-effort, never blocks a start |

`Release` also deletes a grader Lambda only when the run made a per-run one
(an earlier SDK version made one per run). Per-hash `SageMakerPromptOptimization-<hash>` Lambdas and caller
Lambdas are never deleted.

### 3.7 Retries and caps

| What | Behavior |
|---|---|
| ProcessingSteps, `Model*`, `EndpointConfig` | Step retry policy: `SERVICE_FAULT`, `THROTTLING`; 30 s, x2, 3 attempts. No job-level policy. |
| `Endpoint` | No retry policy. |
| Eval JobSteps | No retry policy (beta rejects RetryPolicies on Job steps). |
| APO create | Up to 6 attempts with backoff on a target validation timeout or a busy target. |
| APO job resubmit | `clientToken` = `apo_client_token(run_id)`, so a crashed and retried step gets the same job back. On `retry()`, if that job ended `Failed` / `Stopped` / `Expired`, the step resubmits with a new job name and a token salted by the replaced job's id; at most 10 resubmits. |
| Caps | `Prepare`, `Finalize`, `Release`: 30 min. `PromptOptimization`: 6 h; it stops the APO job 20 min before the cap, and on SIGTERM. |

### 3.8 Plane (D10)

No plane key. `optimize()` and `from_arn` take the plane from
`AWS_ENDPOINT_URL_SAGEMAKER` when set, else from the custom endpoint URL of
`sagemaker_session.sagemaker_client` (one that is not the regional
`https://api.sagemaker.<region>.amazonaws.com`), else the regional default. It is
passed to the orchestrator as the private `pipeline_endpoint_url`; the step
containers get it through `AWS_ENDPOINT_URL_SAGEMAKER` in their environment.

The process that calls `optimize()` or a run method builds its boto3 clients from
`sagemaker_session.boto_session` (`aws_clients.client`): the pipeline session, the
code/config upload, the stale-endpoint sweep, the target's hosting-config
resolution, the run-state reads, the APO job lookup in `stop()` and STS. Code
inside the step containers has no caller session and uses the container's role
(the default session). The session is never written to `config.json`.

## 4. Not built / not live-tested

`NotImplementedError` left in the code:

| Where | What |
|---|---|
| `contract_rules.check_grader` | `task.grader` omitted with `evaluation` (use the evaluator `criteria` names) |

Built, no live run has covered it:

| Path | Code |
|---|---|
| `from_model_package`: one inference component, APO `modelId` = component ARN, eval job on the component, release of the component | `candidate.py`, `target_deploy.py`, `phases.py`, `pipeline_graph.py` |
| Bedrock accepting the `sagemaker:` tag prefix (fallback drops it) | `tags.py` |
| Lineage, including the project Context lookup | `lineage.py` |
| Composite grader Lambda (`evaluators` + `weights`) | `grader.py` |
| Raw APO file task (`task="s3://..."`) | `contract_rules.py`, `job_runner.py` |
| `compare_with_initial_prompt=False` and no-evaluation graphs | `pipeline_graph.py` |
| Gated hub model refusal before deploy | not built (2.2) |

Known gap: the held-out eval dataset (`evaluation.render_and_upload`) strips every
`{{variable}}` from the prompt and sends the per-row input only as `query`, so a
template with more than one variable loses the other variables' values there. Fixing
it needs a render path that fills them per row (Decision 7).

## 5. Telemetry

Usage events go to the PySDK telemetry endpoint under feature code 24
(`Feature.PROMPT_OPTIMIZATION`), from the caller's process only. Code is in
`telemetry.py`; the field list is `telemetry.APO_TELEMETRY_PARAMS`.

**Opt out** with the standard SDK defaults setting (it covers every event below):

```yaml
SchemaVersion: '1.0'
SageMaker:
  PythonSDK:
    Modules:
      TelemetryOptOut: true
```

| Event (`x-extra` starts with) | When | Extra fields |
|---|---|---|
| `PromptOptimizer.optimize` | each `optimize()` call | `candidateKind`, `candidateModelId` (public ids only, below), `candidateHasIc`, `candidateCleanup`, `taskType`, `datasetSource`, `rowBucket`, `placeholderCount`, `graderForm`, `graderCount`, `graderHasJudge`, `evalMode`, `evalHasJudge`, `evalHasMlflow`, `hasMaxTokens`, `hasTemperature`, `hasProjectId`, `hasRole`; `resourceArn` = the execution ARN |
| `PromptOptimizationRun.<method>` | `start`, `retry`, `resume`, `wait`, `stop`, `release`, `describe`, `preview`, `attach`, `from_arn` | `pipelineMode`, `executionArn`; `wait` adds `hasTimeout`, `hasReleaseOnFailure` |
| `optimize_prompt` | each direct call of the private builder (none when `PromptOptimizer.build_run` calls it) | `targetKind` (`endpoint`/`hub`/`package`/`bedrock`), `modelId` (public ids only), `hasInferenceComponent`, `cleanupAfterRun`, `hasDeployInstanceType`, `deployFallbackCount`, `graderKind`, `hasEvaluationCriteria`, `hasEvalJudgeModel`, `orchestratorMode`, `optimizeStep`, `apoMock`, `hasApoInputFile`, `customPromptVariable`, `hasMaxTokens`, `hasTemperature`, `hasProjectId`, `hasLeaderboardArn`, `hasMlflowResourceArn`, `hasTags` |
| `<Class>.__init__` / `PromptOptimizationCandidate.from_*` | only when the constructor refuses its input | none |

Every event also carries the standard fields (account, status, SDK and Python
version, OS, Studio app type, latency, error category).

Rules:

- **No customer text.** No prompt, row, rubric, response or score is sent. A failure
  sends a rule id as `x-failureReason` (`rows.overlap`, `rows.too_many`,
  `rows.missing_reference`, `rows.missing_placeholder`, `rows.empty`,
  `eula.not_accepted`, `hosting_config.invalid`, `hosting_config.unreadable`, `criteria.not_found`, `unknown_key`, `run.failed.<Step>`, ...;
  otherwise the check's name or the exception class), never the error message.
- **Model ids:** only a `SageMakerPublicHub` model id or a Bedrock model /
  system inference-profile id. Private hub models, account-scoped Bedrock ARNs,
  endpoints and model packages send `candidateKind` only.
- **One event per user call.** A call made inside another (`wait()` starting the
  run, `stop()` releasing it, `from_arn` attaching, `resume` calling `retry`,
  `optimize()` starting the run, a constructor failing inside `optimize()`) sends
  none of its own. Rendering the eval steps sends no `GenAIEvaluator.evaluate`
  event.
- **Not sent:** from step containers (`job_runner` turns it off: the caller's
  opt-out does not reach a job), from `_offline` objects, or by `status`,
  `results`, `steps()` and other reads, which callers poll.

## 6. Known service issues

| Issue | What the SDK does |
|---|---|
| `StopPipelineExecution` does not stop GenAIEvaluation Job steps, and the run can end `Succeeded`. | `stop()` calls `StopJob` on each running eval job and waits. |
| Job steps reject `RetryPolicies` on beta. | Eval JobSteps carry none. |
| A `Trigger: ANY` dependency is skipped when an upstream step never ran. | `Release` uses a normal dependency on the evals (D7). |
| The optimized Leaderboard row may be on page 2 of `ListCandidates`. | Readers must page through `ListCandidates` before reporting a missing row. |
