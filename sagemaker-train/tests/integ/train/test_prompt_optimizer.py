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
"""Live tests of ``PromptOptimizer`` (one pipeline execution per run).

Tiers, cheapest first:

    1  mock APO step, no evaluation: the pipeline, Prepare / Finalize, the prompt
       versions, ``results``, ``steps()`` and ``from_arn``; on the same run the
       refusals of ``release()`` / ``retry()`` and ``wait(timeout)`` (free), and
       what ``from_arn`` of a missing execution raises. ~10 min. Also on the mock
       step: each ``Grader`` form (a caller's Lambda, one code scorer, a weighted
       composite, a hub evaluator ARN), two runs started back to back in one
       project, an APO input file the test uploads as the task, one held-out eval
       (``compare_with_initial_prompt=False``), and the beta plane.
    2  real APO and both held-out evaluations (``gpu_intensive``); with
       LEADERBOARD_ARN, the eval jobs carry its ingestion tag. 1-2+ hours.
    3  failure paths: an APO step that fails -> ``retry()`` on the same execution;
       ``stop()`` while the APO step runs (and the APO job itself is stopped);
       ``stop()`` while an eval step runs (its eval job is stopped); Prepare failing
       on a missing endpoint and on a bad APO file; a failed eval step's reason; a
       grader Lambda that always raises (``gpu_intensive``).
    4  refusals that read AWS and create nothing: a gated hub model without
       ``accept_eula``, missing criteria, an unreadable project (Leaderboard), and
       a served context window too small for APO.
    5  endpoint targets (an existing endpoint, with the prompt versions' modelId;
       a hub model the run deploys and deletes; a hub model kept with
       ``cleanup_after_run=False`` then ``release()``; a model package; an
       Endpoint step failing on quota). Skipped unless
       SAGEMAKER_INTEG_PO_ALLOW_ENDPOINTS=1, because they bill instance hours.

Inputs come from environment variables (prefix ``SAGEMAKER_INTEG_PO_``); each test
skips on its own when one it needs is unset. No account, role or project is
written here. When unset, ``_po_defaults`` fills ROLE (the caller's role),
PROJECT_ID (the shared ``pysdk-integ-po`` project, found or created and kept),
CRITERIA_ARN (the shared ``pysdk-integ-po-criteria`` JsonDoc in the AI Registry
hub, found or created and kept) and the public hub model ARNs; a default the
account cannot make is logged and left unset. Creating the project needs the
account to allow STANDARD (Verse) projects, and the criteria needs
EvaluationCriteria hub content.

    PROJECT_ID          the SageMaker project the runs belong to (its pipeline is
                        upserted per run; use a project kept for these tests)
    ROLE                the pipeline / job execution role ARN
    TARGET_MODEL        Bedrock target (default us.amazon.nova-micro-v1:0)
    CRITERIA_ARN        hub-content JsonDoc ARN of the held-out criteria (tier 2)
    LEADERBOARD_ARN     optional; default is the project's Leaderboard (tier 2)
    MLFLOW_ARN          optional MLflow app ARN for the eval jobs (tier 2)
    GATED_HUB_MODEL_ARN a hub Model ARN that names a hosting EULA (tier 4)
    HUB_MODEL_ARN       a hub Model ARN whose container declares its context
                        window, and HUB_INSTANCE_TYPE to resolve it on (tiers 4, 5)
    ENDPOINT_NAME       an InService endpoint to target; only called (tier 5)
    ALLOW_ENDPOINTS     "1" to run tier 5
    ZERO_QUOTA_INSTANCE_TYPE  an ml.* type with 0 endpoint quota in the account,
                        e.g. ml.p5.48xlarge; with HUB_MODEL_ARN (tier 5)
    UNDERPRIVILEGED_EVAL_ROLE  a role the eval job can assume but that cannot
                        read the run's S3 prefix, so the eval step fails (tier 3)
    RAISING_LAMBDA_ARN  a grader Lambda whose handler always raises (tier 3)
    GRADER_LAMBDA_ARN   an APO-shaped scorer Lambda the caller deployed (tier 1)
    LAMBDA_ROLE         execution role (named SageMakerForLambda*) for the generated
                        SageMakerPromptOptimization-<hash>
                        Lambdas (tier 1, code and composite graders)
    HUB_EVALUATOR_ARN   a registered evaluator's hub-content ARN (tier 1)
    MODEL_PACKAGE_ARN   a model package to deploy, with MODEL_PACKAGE_INSTANCE_TYPE
                        (default HUB_INSTANCE_TYPE) (tier 5)
    BETA_ENDPOINT_URL   a SageMaker beta-plane endpoint URL, with BETA_PROJECT_ID, a
                        project on that plane (tier 1)

The SageMaker plane follows ``AWS_ENDPOINT_URL_SAGEMAKER`` (D10), so the same
tests run on beta.

Cleanup: every run a test starts is stopped at teardown if it is still running,
so a failed assertion never leaves an APO job, eval job or endpoint billing. The
project's pipeline and the Prompt Management versions stay: they are per project
and reused by later runs. So do the generated SageMakerPromptOptimization-<hash> Lambdas: they are
named by the scorer's source hash, reused by every later run with the same scorer,
never deleted by the SDK (D2), and cost nothing idle. An APO file a test uploads is
deleted when the test ends.
"""

from __future__ import absolute_import

import contextlib
import json
import logging
import os
import time
import uuid
from types import SimpleNamespace

import boto3
import pytest
from botocore.exceptions import ClientError

from sagemaker.core.helper.session_helper import Session
from sagemaker.train.prompt_optimization import (
    Grader,
    PromptOptimizationCandidate,
    PromptOptimizationEvalConfig,
    PromptOptimizationRun,
    PromptOptimizationTask,
    PromptOptimizer,
)
from sagemaker.train.prompt_optimization.dataset_source import rows_to_apo_samples
from sagemaker.train.prompt_optimization.grader import (
    composite_label,
    grader_function_name,
)
from sagemaker.train.prompt_optimization.grader_bridge import (
    GRADER_FUNCTION_PREFIX,
    GraderBridge,
)
from sagemaker.train.prompt_optimization.pipeline_layout import (
    EVAL_INITIAL,
    EVAL_OPTIMIZED,
    EVAL_STEPS,
    FINALIZE,
    OPTIMIZE,
    PREP,
    STATE_FILES,
    TARGET_ENDPOINT,
    is_apo_job_of,
)
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate
from sagemaker.train.prompt_optimization.run import (
    GENAI_JOB_CATEGORY,
    PromptOptimizationFailed,
    apo_job_name_prefix,
)

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.integ

_PREFIX = "SAGEMAKER_INTEG_PO_"
_DEFAULT_TARGET = "us.amazon.nova-micro-v1:0"
_TERMINAL = ("Succeeded", "Failed", "Stopped")

_PROMPT = "Answer the math question. Reply with the number only.\n\nQuestion: {{query}}"
_RUBRIC = "Score 1 if the response is exactly the reference number, else 0."
# Train and held-out rows never overlap (the SDK refuses overlap at optimize()).
_TRAIN = [{"query": "What is %d + %d?" % (i, i + 3), "response": str(2 * i + 3)} for i in range(10)]
_HELDOUT = [{"query": "What is %d times 3?" % i, "response": str(3 * i)} for i in range(20, 26)]

MOCK_TIMEOUT_S = 45 * 60
REAL_TIMEOUT_S = 4 * 3600
STEP_WAIT_S = 30 * 60


def _env(name, default=None):
    return os.environ.get(_PREFIX + name) or default


def _require(*names):
    missing = [_PREFIX + n for n in names if not _env(n)]
    if missing:
        pytest.skip("requires %s" % ", ".join(missing))
    return [_env(n) for n in names]


# --------------------------------------------------------------------------- #
# Shared test resources, found or made under fixed names and kept (like the
# reward-Lambda fixtures in conftest.py): a CI account needs no PO env vars.
# --------------------------------------------------------------------------- #
PO_PROJECT_NAME = "pysdk-integ-po"
PO_CRITERIA_NAME = "pysdk-integ-po-criteria"
PO_CRITERIA_VERSION = "1.0.0"
PO_CRITERIA_DOC = {
    "Name": PO_CRITERIA_NAME,
    "Description": "PromptOptimizer integ tests: judge-scored correctness of a math answer.",
    "Criteria": [{"Name": "correctness", "BuiltInEvaluator": "Builtin.Correctness"}],
}
# Public hub models, read only (tier 4) or deployed only with ALLOW_ENDPOINTS=1.
PO_GATED_HUB_MODEL = "SageMakerPublicHub/Model/meta-textgeneration-llama-3-1-8b-instruct/3.18.0"
PO_HUB_MODEL = "SageMakerPublicHub/Model/huggingface-llm-qwen2-5-7b-instruct/1.44.0"
PO_HUB_INSTANCE_TYPE = "ml.g6e.2xlarge"
PROJECT_WAIT_S = 10 * 60


def _find_or_create_project(client):
    """The ProjectId (``p-...``, what Verse passes and the eval-job tag carries) of the
    shared test project, made once with its own repository and Leaderboard
    (``ProjectConfig={}`` auto-provisions both)."""
    try:
        desc = client.describe_project(ProjectName=PO_PROJECT_NAME)
    except ClientError as exc:
        if "does not exist" not in str(exc):
            raise
        logger.info("creating the shared test project %s", PO_PROJECT_NAME)
        client.create_project(
            ProjectName=PO_PROJECT_NAME,
            ProjectDescription="Shared project for the PromptOptimizer integ tests; kept.",
            ProjectConfig={},
        )
        desc = client.describe_project(ProjectName=PO_PROJECT_NAME)
    deadline = time.monotonic() + PROJECT_WAIT_S
    while desc.get("ProjectStatus") in ("Pending", "CreateInProgress"):
        if time.monotonic() > deadline:
            raise TimeoutError("project %s still %s" % (PO_PROJECT_NAME, desc["ProjectStatus"]))
        time.sleep(15)
        desc = client.describe_project(ProjectName=PO_PROJECT_NAME)
    if desc.get("ProjectStatus") != "CreateCompleted":
        raise RuntimeError("project %s is %s" % (PO_PROJECT_NAME, desc.get("ProjectStatus")))
    return desc["ProjectId"]


def _find_or_create_criteria(sagemaker_session):
    """The ARN of the shared held-out criteria JsonDoc in the AI Registry hub."""
    from sagemaker.ai_registry.air_hub import AIRHub

    client = sagemaker_session.sagemaker_client
    hub = AIRHub.get_hub_name()
    key = dict(HubName=hub, HubContentType="JsonDoc", HubContentName=PO_CRITERIA_NAME)
    try:
        return client.describe_hub_content(HubContentVersion=PO_CRITERIA_VERSION, **key)[
            "HubContentArn"
        ]
    except ClientError as exc:
        if "ResourceNotFound" not in str(exc) and "does not exist" not in str(exc):
            raise
    AIRHub.import_hub_content(
        hub_content_type="JsonDoc",
        hub_content_name=PO_CRITERIA_NAME,
        document_schema_version="2.0.0",
        hub_content_document=json.dumps(
            {"SubType": "AWS/EvaluationCriteria", "JsonContent": json.dumps(PO_CRITERIA_DOC)}
        ),
        hub_content_version=PO_CRITERIA_VERSION,
        session=sagemaker_session,
    )
    return client.describe_hub_content(HubContentVersion=PO_CRITERIA_VERSION, **key)[
        "HubContentArn"
    ]


@pytest.fixture(autouse=True, scope="module")
def _po_defaults(sagemaker_session):
    """Fill the SAGEMAKER_INTEG_PO_* defaults a test account can provide itself.

    An env var already set always wins. ROLE is the caller's role (as the other
    integ tests use); PROJECT_ID and CRITERIA_ARN are the shared resources above;
    the public hub ARNs are pinned. A default that cannot be made (no permission)
    is logged and left unset, so the tests that need it skip.
    """
    region = sagemaker_session.boto_region_name
    makers = {
        "ROLE": lambda: sagemaker_session.get_caller_identity_arn(),
        "PROJECT_ID": lambda: _find_or_create_project(sagemaker_session.sagemaker_client),
        "CRITERIA_ARN": lambda: _find_or_create_criteria(sagemaker_session),
        "GATED_HUB_MODEL_ARN": lambda: "arn:aws:sagemaker:%s:aws:hub-content/%s"
        % (region, PO_GATED_HUB_MODEL),
        "HUB_MODEL_ARN": lambda: "arn:aws:sagemaker:%s:aws:hub-content/%s" % (region, PO_HUB_MODEL),
        "HUB_INSTANCE_TYPE": lambda: PO_HUB_INSTANCE_TYPE,
    }
    added = []
    for name, make in makers.items():
        if _env(name):
            continue
        try:
            os.environ[_PREFIX + name] = make()
            added.append(name)
        except Exception as exc:  # noqa: BLE001 -- the tests that need it skip
            logger.warning("no default for %s%s: %r", _PREFIX, name, exc)
    logger.info("PO integ defaults: %s", {n: _env(n) for n in added})
    yield
    for name in added:
        os.environ.pop(_PREFIX + name, None)


@pytest.fixture
def runs():
    """Runs a test starts; any still running at teardown is stopped (no billing)."""
    started = []
    yield started
    for run in started:
        try:
            if run.arn and run.status not in _TERMINAL:
                logger.warning("teardown: stopping %s (%s)", run.arn, run.status)
                run.stop()
        except Exception as exc:  # noqa: BLE001 -- keep tearing down the others
            logger.warning("teardown: could not stop %s: %r", run.arn, exc)


def _task(grader=None, rows=None):
    return PromptOptimizationTask(
        prompt=_PROMPT,
        dataset=list(rows or _TRAIN),
        grader=grader or Grader(rubric=_RUBRIC),
    )


def _optimizer(sagemaker_session, candidate=None, evaluation=None, **kw):
    project_id, role = _require("PROJECT_ID", "ROLE")
    return PromptOptimizer(
        candidate=candidate
        or PromptOptimizationCandidate.from_bedrock_model(_env("TARGET_MODEL", _DEFAULT_TARGET)),
        task=kw.pop("task", None) or _task(),
        evaluation=evaluation,
        project_id=project_id,
        role=role,
        sagemaker_session=sagemaker_session,
        **kw,
    )


def _start(optimizer, runs, mock_apo):
    """Build and start the run; ``mock_apo`` swaps the APO step for the echo step.

    The mock step is not part of the contract (``PromptOptimizer`` has no switch for
    it), so it is set on the run's orchestrator before ``start()``.
    """
    run = optimizer.build_run()
    if mock_apo:
        run._orchestrator.optimize_step = "mock"
    run.start()
    runs.append(run)
    logger.info("run %s started: %s", run.run_id, run.arn)
    assert run.arn, "start() returned no execution ARN"
    return run


def _wait_for_step(run, step, timeout_s=STEP_WAIT_S, poll_s=20):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = run.status
        if status in _TERMINAL:
            pytest.fail("run %s ended %s before %s started" % (run.arn, status, step))
        if run.current_step == step:
            return
        time.sleep(poll_s)
    pytest.fail("run %s did not reach %s in %ss" % (run.arn, step, timeout_s))


def _assert_steps(run, succeeded, absent=()):
    steps = run.steps()
    for name in succeeded:
        assert steps.get(name, {}).get("status") == "Succeeded", (name, steps.get(name))
    for name in absent:
        assert name not in steps, (name, steps.get(name))


def _poll(fetch, timeout_s, what, poll_s=15, run=None):
    """``fetch()`` until it returns something truthy; fail after ``timeout_s``.

    With ``run``, fail at once if the run ends first (no point waiting it out).
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = fetch()
        if value:
            return value
        if run is not None:
            status = run.status
            if status in _TERMINAL:
                steps = {n: s.get("status") for n, s in run.steps().items()}
                pytest.fail("run %s ended %s before its %s: %s" % (run.arn, status, what, steps))
        time.sleep(poll_s)
    pytest.fail("no %s after %ss" % (what, timeout_s))


def _apo_job(run):
    """The run's APO job (``GetAdvancedPromptOptimizationJob``), or None.

    Found the way ``run.stop()`` finds it (``PromptOptimizationRun._running_apo_jobs``):
    the ARN ``PromptOptimization`` wrote to ``optimize.json``, else the newest job
    named ``apo-<project>-<run id>`` (or a resubmit of it). Unlike stop() it keeps a
    job whatever its status.
    """
    state = run._state()
    bedrock = run._bedrock_client()
    try:
        arn = state.state_file(OPTIMIZE, STATE_FILES[OPTIMIZE]).get("apo_job_arn")
    except Exception:  # noqa: BLE001 -- not written while (or if) the step was stopped
        arn = None
    if not arn:
        prefix = apo_job_name_prefix(run.context.project_name, run.run_id)
        kwargs = {"sortBy": "CreationTime", "sortOrder": "Descending"}
        for _page in range(20):
            resp = bedrock.list_advanced_prompt_optimization_jobs(**kwargs)
            for job in resp.get("jobSummaries", []):
                if is_apo_job_of(job.get("jobName") or "", prefix):
                    arn = job["jobArn"]
                    break
            if arn or not resp.get("nextToken"):
                break
            kwargs["nextToken"] = resp["nextToken"]
    if not arn:
        return None
    return bedrock.get_advanced_prompt_optimization_job(jobIdentifier=arn)


def _gone(describe, **kw):
    """True when ``describe(**kw)`` says the resource does not exist."""
    try:
        describe(**kw)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        message = str(exc.response.get("Error", {}).get("Message", ""))
        return code in ("ValidationException", "ResourceNotFound") and (
            "not find" in message.lower() or "not exist" in message.lower()
        )
    return False


_EXACT_SOURCE = (
    "def score(pred, gold):\n" "    return 1.0 if str(pred).strip() == str(gold).strip() else 0.0\n"
)
_CONTAINS_SOURCE = (
    "def score(pred, gold):\n" "    return 1.0 if str(gold).strip() in str(pred) else 0.0\n"
)


def _code_scorer(name, source):
    """A code scorer as ``Grader`` reads one: ``type`` RewardFunction, inline
    ``source`` (an ai_registry ``Evaluator`` loaded from the Hub has no source)."""
    return SimpleNamespace(name=name, type="RewardFunction", source=source)


def _apo_file_lines(copies=1):
    """A valid APO input document built the way ``Prepare`` builds one (one JSONL line
    per copy; two copies break the one-templateId rule)."""
    prompt = PromptTemplate(_PROMPT)
    doc = {
        "version": "bedrock-2026-05-14",
        "templateId": "po-integ-file-apo",
        "promptTemplate": prompt.to_apo_template("v1"),
        "evaluationSamples": rows_to_apo_samples(_TRAIN, list(prompt.variables)),
    }
    doc.update(GraderBridge().build(Grader(rubric=_RUBRIC).to_grader_spec()).fields)
    return "".join(json.dumps(doc) + "\n" for _ in range(copies))


@contextlib.contextmanager
def _uploaded(sagemaker_session, body):
    """``body`` at ``s3://<default bucket>/pysdk-integ/po/<uuid>/apo.jsonl``; deleted after."""
    bucket = sagemaker_session.default_bucket()
    key = "pysdk-integ/po/%s/apo.jsonl" % uuid.uuid4().hex
    s3 = sagemaker_session.boto_session.client("s3")
    s3.put_object(Bucket=bucket, Key=key, Body=body.encode("utf-8"))
    try:
        yield "s3://%s/%s" % (bucket, key)
    finally:
        try:
            s3.delete_object(Bucket=bucket, Key=key)
        except Exception as exc:  # noqa: BLE001 -- never mask the test's own failure
            logger.warning("could not delete s3://%s/%s: %r", bucket, key, exc)


def _prompt_variant(bedrock_agent, version_arn):
    """The ``templateConfiguration`` variant of a Prompt Management version ARN
    (``arn:aws:bedrock:<region>:<account>:prompt/<id>:<version>``)."""
    prompt_id, _, version = version_arn.split(":prompt/", 1)[1].partition(":")
    prompt = bedrock_agent.get_prompt(promptIdentifier=prompt_id, promptVersion=version)
    for variant in prompt.get("variants") or []:
        if variant.get("templateConfiguration"):
            return variant
    pytest.fail("prompt version %s has no template variant" % version_arn)


def _assert_endpoint_gone(client, name):
    try:
        status = client.describe_endpoint(EndpointName=name)["EndpointStatus"]
    except ClientError:
        status = None  # gone
    assert status in (None, "Deleting"), (name, status)


_POLICY_TAG_PREFIX = "sagemaker:prompt-optimization-"


def _assert_policy_tags(bedrock_client, resource_arn, run_id, project_id=None):
    """A Bedrock resource the run created carries exactly what the
    ``AmazonSageMakerAIPromptOptimizationAccess`` policy requires and admits: the
    pinned marker, the run id, the project id when known, and no other key (a caller
    tag there would have been denied at create). A prompt *version* ARN is read
    through its prompt (versions carry the prompt's tags)."""
    arn = resource_arn
    if ":prompt/" in arn:
        arn = arn.rsplit(":", 1)[0] if arn.count(":") > 5 else arn  # strip ":<version>"
    tags = bedrock_client.list_tags_for_resource(resourceArn=arn).get("tags") or {}
    if isinstance(tags, list):  # the bedrock (control-plane) client's [{key, value}] form
        tags = {t["key"]: t["value"] for t in tags}
    assert tags.get(_POLICY_TAG_PREFIX + "managed") == "true", (arn, tags)
    assert tags.get(_POLICY_TAG_PREFIX + "run-id") == run_id, (arn, tags)
    if project_id:
        assert tags.get("sagemaker:project-id") == project_id, (arn, tags)
    for key in tags:
        assert key.startswith(_POLICY_TAG_PREFIX) or key == "sagemaker:project-id", (arn, key)


# --------------------------------------------------------------------------- #
# Tier 1: mock APO, no evaluation
# --------------------------------------------------------------------------- #
def test_mock_run_publishes_prompts_and_reattaches(sagemaker_session, runs):
    run = _start(_optimizer(sagemaker_session), runs, mock_apo=True)

    # Free refusals while the run is still Executing (R11, R04).
    with pytest.raises(ValueError, match="release\\(\\) needs a finished run"):
        run.release()
    with pytest.raises(TimeoutError, match="still Executing"):
        run.wait(timeout=1)
    assert run.status == "Executing"  # wait() timing out leaves the run running

    results = run.wait(timeout=MOCK_TIMEOUT_S)

    assert run.status == "Succeeded"
    # R07: only a Failed execution is retried; no service call is made.
    with pytest.raises(ValueError, match="retry\\(\\) needs a Failed execution; .* is Succeeded"):
        run.retry()
    _assert_steps(run, [PREP, OPTIMIZE, FINALIZE], absent=list(EVAL_STEPS.values()))
    assert results.run_id == run.run_id
    assert results.pipeline_execution_arn == run.arn
    assert results.initial_prompt_version_arn.startswith("arn:aws:bedrock:")
    assert "{{query}}" in results.optimized_prompt.text
    assert results.target["kind"] == "bedrock"
    assert not results.eval_job_arns
    assert results.winner_key is None
    # The managed policy's tags-on-create contract on the Prompt Management side: both
    # prompts the run published carry the marker and the run id, and nothing else.
    bedrock_agent = sagemaker_session.boto_session.client("bedrock-agent")
    for arn in (results.initial_prompt_version_arn, results.optimized_prompt.prompt_version_arn):
        _assert_policy_tags(bedrock_agent, arn, run.run_id, _env("PROJECT_ID"))

    # A new process sees the same run.
    attached = PromptOptimizationRun.from_arn(run.arn, sagemaker_session=sagemaker_session)
    assert attached.status == "Succeeded"
    assert attached.run_id == run.run_id
    assert attached.results.initial_prompt_version_arn == results.initial_prompt_version_arn

    # R20: a well-formed ARN of an execution that does not exist is refused by
    # from_arn() itself, naming the ARN, instead of a raw botocore error later.
    missing_arn = run.arn.rsplit("/", 1)[0] + "/" + "0" * 12
    with pytest.raises(ValueError, match="no pipeline execution"):
        PromptOptimizationRun.from_arn(missing_arn, sagemaker_session=sagemaker_session)


def _assert_mock_succeeded(run, results):
    assert run.status == "Succeeded"
    _assert_steps(run, [PREP, OPTIMIZE, FINALIZE], absent=list(EVAL_STEPS.values()))
    assert results.initial_prompt_version_arn.startswith("arn:aws:bedrock:")
    assert "{{query}}" in results.optimized_prompt.text


def test_caller_lambda_grader_run_succeeds(sagemaker_session, runs):
    (lambda_arn,) = _require("GRADER_LAMBDA_ARN")
    task = _task(grader=Grader(lambda_arn=lambda_arn))
    run = _start(_optimizer(sagemaker_session, task=task), runs, mock_apo=True)

    results = run.wait(timeout=MOCK_TIMEOUT_S)

    _assert_mock_succeeded(run, results)
    assert run.context.grader_spec.kind == "lambda"
    assert run.context.grader_spec.lambda_arn == lambda_arn  # used as is, nothing deployed


def _assert_grader_lambda(sagemaker_session, spec):
    """``build_run()`` created (or reused) the per-hash grader Lambda ``spec`` names.

    Not deleted here: ``SageMakerPromptOptimization-<hash>`` is shared by every run with this scorer
    source and never deleted by the SDK (D2), like the repo's reward-Lambda fixtures.
    """
    assert spec.kind == "code"
    assert spec.function_name == grader_function_name(spec.source)
    assert spec.lambda_arn and spec.lambda_arn.endswith(":function:" + spec.function_name)
    lam = sagemaker_session.boto_session.client("lambda")
    config = lam.get_function(FunctionName=spec.function_name)["Configuration"]
    assert config["State"] == "Active", config.get("State")
    tags = lam.list_tags(Resource=spec.lambda_arn).get("Tags", {})
    assert (
        tags.get("sagemaker:prompt-optimization-grader-hash")
        == spec.function_name[len(GRADER_FUNCTION_PREFIX) :]
    )
    assert tags.get("sagemaker:prompt-optimization-managed") == "true"


def test_code_scorer_grader_deploys_its_lambda_and_succeeds(sagemaker_session, runs):
    (lambda_role,) = _require("LAMBDA_ROLE")
    grader = Grader(evaluator=_code_scorer("exact-match", _EXACT_SOURCE), lambda_role=lambda_role)
    run = _start(_optimizer(sagemaker_session, task=_task(grader=grader)), runs, mock_apo=True)

    _assert_grader_lambda(sagemaker_session, run.context.grader_spec)
    assert run.context.grader_spec.name == "exact-match"  # the metric label
    results = run.wait(timeout=MOCK_TIMEOUT_S)

    _assert_mock_succeeded(run, results)


def test_weighted_composite_grader_is_one_lambda_and_succeeds(sagemaker_session, runs):
    (lambda_role,) = _require("LAMBDA_ROLE")
    grader = Grader(
        evaluators=[
            _code_scorer("exact-match", _EXACT_SOURCE),
            _code_scorer("contains", _CONTAINS_SOURCE),
        ],
        weights=[0.6, 0.4],
        lambda_role=lambda_role,
    )
    run = _start(_optimizer(sagemaker_session, task=_task(grader=grader)), runs, mock_apo=True)

    spec = run.context.grader_spec
    _assert_grader_lambda(sagemaker_session, spec)  # ONE Lambda for both scorers (D2)
    assert spec.name == composite_label(["exact-match", "contains"], [0.6, 0.4])
    assert spec.name.startswith("weighted-composite-")
    results = run.wait(timeout=MOCK_TIMEOUT_S)

    _assert_mock_succeeded(run, results)


def test_hub_evaluator_arn_grader_run_succeeds(sagemaker_session, runs):
    # The ARN is resolved at build_run() with ai_registry Evaluator.get (one Hub read).
    # A RewardPrompt becomes the judge, its rubric read from the S3 file its
    # reference names; a RewardFunction loaded from the Hub carries no inline
    # source, so Grader refuses it (contract: pass lambda_arn instead).
    (evaluator_arn,) = _require("HUB_EVALUATOR_ARN")
    _require("PROJECT_ID", "ROLE")
    optimizer = _optimizer(sagemaker_session, task=_task(grader=Grader(evaluator=evaluator_arn)))
    try:
        run = optimizer.build_run()
    except ValueError as exc:
        if "without inline source" in str(exc):
            pytest.skip("%s is a code scorer with no inline source: %s" % (evaluator_arn, exc))
        raise
    spec = run.context.grader_spec
    if spec.kind == "judge":
        # The rubric text, not the S3 URI of the file holding it.
        assert spec.rubric.strip() and not spec.rubric.startswith("s3://"), spec.rubric
    run._orchestrator.optimize_step = "mock"  # as _start() does
    run.start()
    runs.append(run)

    results = run.wait(timeout=MOCK_TIMEOUT_S)

    _assert_mock_succeeded(run, results)


def test_two_runs_started_back_to_back_both_succeed(sagemaker_session, runs):
    # Both start() calls upsert the project's one pipeline; the second may hit
    # UpdatePipeline's ConflictException, which start() retries.
    first = _start(_optimizer(sagemaker_session), runs, mock_apo=True)
    second = _start(_optimizer(sagemaker_session), runs, mock_apo=True)

    assert first.run_id != second.run_id
    assert first.arn != second.arn
    for run in (first, second):
        results = run.wait(timeout=MOCK_TIMEOUT_S)
        _assert_mock_succeeded(run, results)
        assert results.run_id == run.run_id


def test_apo_file_task_run_succeeds(sagemaker_session, runs):
    # S15: task="s3://..." is a caller-built APO input file; Prepare copies it as is.
    _require("PROJECT_ID", "ROLE")  # before the upload: nothing is written unless set
    with _uploaded(sagemaker_session, _apo_file_lines()) as uri:
        run = _start(_optimizer(sagemaker_session, task=uri), runs, mock_apo=True)
        assert run.context.grader_spec is None  # the file names its grader

        results = run.wait(timeout=MOCK_TIMEOUT_S)

    _assert_mock_succeeded(run, results)


def test_single_heldout_eval_without_compare_succeeds(sagemaker_session, runs):
    (criteria,) = _require("CRITERIA_ARN")
    evaluation = _eval(criteria, leaderboard_arn=_env("LEADERBOARD_ARN"))
    run = _start(_optimizer(sagemaker_session, evaluation=evaluation), runs, mock_apo=True)

    results = run.wait(timeout=MOCK_TIMEOUT_S)

    assert run.status == "Succeeded"
    _assert_steps(run, [PREP, OPTIMIZE, FINALIZE, EVAL_OPTIMIZED], absent=[EVAL_INITIAL])
    assert set(results.eval_job_arns) == {"optimized"}
    assert results.winner_key is None  # nothing to compare with
    assert results.winner is None


def test_beta_plane_run_is_on_that_plane(sagemaker_session, runs, monkeypatch):
    # D10: AWS_ENDPOINT_URL_SAGEMAKER picks the plane; boto3 also reads it, so a
    # session built after it is set talks to that plane throughout.
    url, project_id, role = _require("BETA_ENDPOINT_URL", "BETA_PROJECT_ID", "ROLE")
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", url)
    region = sagemaker_session.boto_region_name
    beta_session = Session(boto_session=boto3.Session(region_name=region))
    optimizer = PromptOptimizer(
        candidate=PromptOptimizationCandidate.from_bedrock_model(
            _env("TARGET_MODEL", _DEFAULT_TARGET)
        ),
        task=_task(),
        project_id=project_id,
        role=role,
        sagemaker_session=beta_session,
    )
    run = _start(optimizer, runs, mock_apo=True)

    results = run.wait(timeout=MOCK_TIMEOUT_S)

    _assert_mock_succeeded(run, results)
    beta = boto3.Session(region_name=region).client("sagemaker", endpoint_url=url)
    desc = beta.describe_pipeline_execution(PipelineExecutionArn=run.arn)
    assert desc["PipelineExecutionStatus"] == "Succeeded"


# --------------------------------------------------------------------------- #
# Tier 2: real APO and both held-out evaluations
# --------------------------------------------------------------------------- #
@pytest.mark.gpu_intensive
def test_real_run_optimizes_and_scores_both_prompts(sagemaker_session, runs):
    (criteria,) = _require("CRITERIA_ARN")
    eval_kw = dict(dataset=list(_HELDOUT), criteria=criteria, compare_with_initial_prompt=True)
    if _env("LEADERBOARD_ARN"):
        eval_kw["leaderboard_arn"] = _env("LEADERBOARD_ARN")
    if _env("MLFLOW_ARN"):
        eval_kw["mlflow_resource_arn"] = _env("MLFLOW_ARN")
    optimizer = _optimizer(sagemaker_session, evaluation=PromptOptimizationEvalConfig(**eval_kw))
    run = _start(optimizer, runs, mock_apo=False)

    results = run.wait(timeout=REAL_TIMEOUT_S)

    _assert_steps(run, [PREP, OPTIMIZE, FINALIZE] + list(EVAL_STEPS.values()))
    assert results.apo_job_arn
    # The APO job carries the managed policy's tags (the pipeline role's
    # CreateAdvancedPromptOptimizationJob is denied without them).
    _assert_policy_tags(
        sagemaker_session.boto_session.client("bedrock"),
        results.apo_job_arn,
        run.run_id,
        _env("PROJECT_ID"),
    )
    assert set(results.eval_job_arns) == {"initial", "optimized"}
    assert {"initial", "optimized"} <= set(results.scores)
    assert results.winner_key in ("initial", "optimized")
    assert results.winner is not None
    assert "{{query}}" in results.optimized_prompt.text
    if _env("LEADERBOARD_ARN"):
        # Rows cannot be read back (the service has Create/Get/DeleteLeaderboard, no
        # row API); what makes the service ingest a row is the eval job's
        # sagemaker:leaderboard-arn tag (pipeline_graph.eval_tags), so check that.
        sm = run._state().sm
        for key, job_arn in results.eval_job_arns.items():
            tags = {t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=job_arn)["Tags"]}
            assert tags.get("sagemaker:leaderboard-arn") == _env("LEADERBOARD_ARN"), (key, tags)


# --------------------------------------------------------------------------- #
# Tier 3: failure paths
# --------------------------------------------------------------------------- #
_MISSING_BEDROCK_MODEL = "us.amazon.nova-no-such-model-v1:0"


def test_failed_apo_step_retries_on_the_same_execution(sagemaker_session, runs):
    # A Bedrock model id that does not exist passes optimize() (ids are not looked
    # up there) and fails the real APO step, right after Prepare.
    run = _start(
        _optimizer(
            sagemaker_session,
            candidate=PromptOptimizationCandidate.from_bedrock_model(_MISSING_BEDROCK_MODEL),
        ),
        runs,
        mock_apo=False,
    )

    with pytest.raises(PromptOptimizationFailed) as first:
        run.wait(timeout=MOCK_TIMEOUT_S)
    assert run.status == "Failed"
    assert first.value.step == OPTIMIZE, first.value
    # The container's own error reaches the caller (ExitMessage), not just
    # "AlgorithmError: , exit code: 1".
    assert _MISSING_BEDROCK_MODEL in str(first.value.reason), first.value.reason
    _assert_steps(run, [PREP])
    arn = run.arn
    prep_started = run.steps()[PREP].get("metadata")

    run.retry()

    assert run.arn == arn, "retry() must not start a new execution"
    with pytest.raises(PromptOptimizationFailed) as second:
        run.wait(timeout=MOCK_TIMEOUT_S)
    assert second.value.step == OPTIMIZE
    # The step that passed is not run again.
    _assert_steps(run, [PREP])
    assert run.steps()[PREP].get("metadata") == prep_started


@pytest.mark.gpu_intensive  # a real APO job, up to 30 min before stop()
def test_stop_during_the_apo_step_ends_the_run(sagemaker_session, runs):
    run = _start(_optimizer(sagemaker_session), runs, mock_apo=False)
    _wait_for_step(run, OPTIMIZE)
    # The step submits the APO job shortly after it starts; stop() only reaches a
    # job that exists, so wait for it (R16).
    job = _poll(lambda: _apo_job(run), STEP_WAIT_S, "APO job of %s" % run.run_id)
    logger.info("APO job %s is %s before stop()", job.get("jobArn"), job.get("jobStatus"))

    run.stop()

    assert run.status == "Stopped"
    assert run.steps()[OPTIMIZE]["status"] in ("Stopped", "Failed")
    # R16: the APO job itself is stopped, not only the pipeline step (D8).
    job = _apo_job(run)
    assert job is not None
    assert job.get("jobStatus") in ("Stopped", "Stopping"), job
    with pytest.raises(PromptOptimizationFailed):
        run.wait(timeout=60)


def _eval(criteria, **kw):
    """One held-out eval (EvaluateOptimized only), no Leaderboard rows."""
    kw.setdefault("compare_with_initial_prompt", False)
    kw.setdefault("leaderboard_arn", None)
    return PromptOptimizationEvalConfig(dataset=list(_HELDOUT), criteria=criteria, **kw)


def test_stop_during_the_eval_step_stops_the_eval_job(sagemaker_session, runs):
    # R17: StopPipelineExecution does not reach a JobStep's job; stop() calls StopJob.
    (criteria,) = _require("CRITERIA_ARN")
    run = _start(_optimizer(sagemaker_session, evaluation=_eval(criteria)), runs, mock_apo=True)
    _wait_for_step(run, EVAL_OPTIMIZED, timeout_s=MOCK_TIMEOUT_S)
    # The step's Job metadata (the eval job ARN) appears once the job is created;
    # stop() reads it from there (PipelineRunState.eval_job_arns), and so does this.
    arns = _poll(lambda: run._state().eval_job_arns(), 5 * 60, "eval job ARN", run=run)

    run.stop()

    assert run.status == "Stopped"
    name = arns["optimized"].rsplit("/", 1)[-1]
    desc = run._state().sm.describe_job(JobName=name, JobCategory=GENAI_JOB_CATEGORY)
    assert desc.get("JobStatus") in ("Stopped", "Stopping"), desc.get("JobStatus")


def test_missing_endpoint_is_refused_before_launch(sagemaker_session, runs):
    # S05 / C18: ListInferenceComponents returns nothing for a missing endpoint, so
    # optimize() reads it with DescribeEndpoint and refuses before anything starts
    # (without this, Prepare's pre-flight failed it a few minutes later).
    _require("PROJECT_ID", "ROLE")
    endpoint = "po-no-such-endpoint-%s" % uuid.uuid4().hex[:8]
    optimizer = _optimizer(
        sagemaker_session, candidate=PromptOptimizationCandidate.from_endpoint(endpoint)
    )

    with pytest.raises(ValueError, match="endpoint %r does not exist" % endpoint):
        optimizer.build_run()
    assert optimizer.run_id is None  # refused before a run id was minted


def test_bad_apo_file_read_only_by_the_pipeline_fails_prepare(sagemaker_session, runs, monkeypatch):
    # P30 / S06: an APO file the caller cannot read is left to Prepare, which reads
    # it with the pipeline role and fails with the rule text (via ExitMessage). The
    # file is two copies of a valid line (two templateIds).
    _require("PROJECT_ID", "ROLE")  # before the upload: nothing is written unless set
    with _uploaded(sagemaker_session, _apo_file_lines(copies=2)) as bad_file:
        optimizer = _optimizer(sagemaker_session, task=bad_file)
        # Stand in for "unreadable by the caller": build_run() then skips the file rules.
        monkeypatch.setattr(optimizer, "_s3_reader", lambda: None)
        run = _start(optimizer, runs, mock_apo=True)

        with pytest.raises(PromptOptimizationFailed) as failed:
            run.wait(timeout=MOCK_TIMEOUT_S)
    assert failed.value.step == PREP, failed.value
    assert "must hold exactly one line" in str(failed.value.reason), failed.value.reason


def test_failed_eval_step_reports_its_real_reason(sagemaker_session, runs):
    # S24: a role that cannot read the run's S3 prefix fails EvaluateOptimized. The
    # reason must be the eval job's own, not the "Rate exceeded" seen before T4b's fix.
    criteria, eval_role = _require("CRITERIA_ARN", "UNDERPRIVILEGED_EVAL_ROLE")
    run = _start(
        _optimizer(sagemaker_session, evaluation=_eval(criteria, role=eval_role)),
        runs,
        mock_apo=True,
    )

    with pytest.raises(PromptOptimizationFailed) as failed:
        run.wait(timeout=MOCK_TIMEOUT_S)
    assert failed.value.step == EVAL_OPTIMIZED, failed.value
    assert failed.value.reason, "no failure reason"
    assert "Rate exceeded" not in str(failed.value.reason), failed.value.reason
    _assert_steps(run, [PREP, OPTIMIZE, FINALIZE])  # the eval steps run after Finalize


@pytest.mark.gpu_intensive  # a real APO job against nova-micro
def test_grader_lambda_that_always_raises_ends_the_run(sagemaker_session, runs):
    # S19: the contract does not say what a grader that errors at APO time does
    # (fail the job, or score 0). This records APO's answer: the run must end
    # terminal, and a failure must be in PromptOptimization with APO's message.
    (lambda_arn,) = _require("RAISING_LAMBDA_ARN")
    run = _start(
        _optimizer(sagemaker_session, task=_task(grader=Grader(lambda_arn=lambda_arn))),
        runs,
        mock_apo=False,
    )

    try:
        results = run.wait(timeout=REAL_TIMEOUT_S)
    except PromptOptimizationFailed as exc:
        logger.info("S19: APO failed the run at %s: %s", exc.step, exc.reason)
        assert run.status in _TERMINAL
        assert exc.step == OPTIMIZE, exc
        assert exc.reason, "no failure reason"
        return
    logger.info(
        "S19: APO succeeded despite the raising grader; optimized prompt %r",
        results.optimized_prompt.text,
    )
    assert run.status == "Succeeded"


# --------------------------------------------------------------------------- #
# Tier 4: refusals that read AWS and create nothing
# --------------------------------------------------------------------------- #
def test_gated_hub_model_without_accept_eula_is_refused(sagemaker_session, runs):
    (gated,) = _require("GATED_HUB_MODEL_ARN")
    optimizer = _optimizer(
        sagemaker_session,
        candidate=PromptOptimizationCandidate.from_hub_model(gated, accept_eula=False),
    )

    with pytest.raises(ValueError, match="accept_eula"):
        optimizer.build_run()
    assert optimizer.run_id is None  # refused before a run id was minted


def test_missing_eval_criteria_is_refused_before_launch(sagemaker_session, runs):
    # Without this check the eval steps fail much later with "Rate exceeded".
    _require("PROJECT_ID", "ROLE")
    missing = "arn:aws:sagemaker:%s:%s:hub-content/no-such-hub/JsonDoc/no-such/1.0.0" % (
        sagemaker_session.boto_region_name,
        sagemaker_session.account_id(),
    )
    evaluation = PromptOptimizationEvalConfig(
        dataset=list(_HELDOUT), criteria=missing, leaderboard_arn=None
    )
    optimizer = _optimizer(sagemaker_session, evaluation=evaluation)

    with pytest.raises(ValueError, match="evaluation criteria .* does not exist"):
        optimizer.build_run()
    assert optimizer.run_id is None  # refused before a run id was minted


@pytest.mark.parametrize(
    "project_id",
    [
        "p-doesnotexist0",  # E13: a ProjectId missing from ListProjects
        "po-integ-no-such-project",  # E14: an unknown ProjectName; DescribeProject fails
    ],
)
def test_unreadable_project_leaderboard_is_refused(sagemaker_session, runs, project_id):
    # leaderboard_arn omitted -> the project's board; an unreadable project is refused
    # with the fix named. A rubric grader, so no grader Lambda is involved at all.
    role, criteria = _require("ROLE", "CRITERIA_ARN")
    optimizer = PromptOptimizer(
        candidate=PromptOptimizationCandidate.from_bedrock_model(
            _env("TARGET_MODEL", _DEFAULT_TARGET)
        ),
        task=_task(),
        evaluation=PromptOptimizationEvalConfig(dataset=list(_HELDOUT), criteria=criteria),
        project_id=project_id,
        role=role,
        sagemaker_session=sagemaker_session,
    )

    with pytest.raises(ValueError, match="could not read project"):
        optimizer.build_run()
    assert optimizer.run_id is None  # refused before a run id was minted


def test_too_small_context_window_is_refused_before_deploy(sagemaker_session, runs):
    from sagemaker.train.prompt_optimization import target_deploy

    hub_model, instance_type = _require("HUB_MODEL_ARN", "HUB_INSTANCE_TYPE")
    # max_tokens far above any served window, so a declared window is too small.
    optimizer = _optimizer(
        sagemaker_session,
        candidate=PromptOptimizationCandidate.from_hub_model(
            hub_model, accept_eula=True, instance_type=instance_type
        ),
        max_tokens=1000000,
    )
    run = optimizer.build_run()  # not started: nothing is deployed

    # prepare_deploy makes a throwaway Model to read the container, then deletes it.
    try:
        spec = target_deploy.prepare_deploy(run.context)
    except ValueError as exc:
        assert "context window" in str(exc)
        return
    pytest.skip(
        "%s on %s declares no context window (%r); nothing to refuse"
        % (hub_model, instance_type, spec.get("context_window"))
    )


# --------------------------------------------------------------------------- #
# Tier 5: endpoint targets (bill instance hours; opt-in)
# --------------------------------------------------------------------------- #
_endpoints = pytest.mark.skipif(
    _env("ALLOW_ENDPOINTS") != "1",
    reason="endpoint targets bill instance hours; set %sALLOW_ENDPOINTS=1" % _PREFIX,
)


@pytest.mark.gpu_intensive
@_endpoints
def test_existing_endpoint_target_is_called_and_kept(sagemaker_session, runs):
    (endpoint,) = _require("ENDPOINT_NAME")
    run = _start(
        _optimizer(
            sagemaker_session, candidate=PromptOptimizationCandidate.from_endpoint(endpoint)
        ),
        runs,
        mock_apo=True,
    )

    results = run.wait(timeout=MOCK_TIMEOUT_S)

    assert results.target["kind"] == "endpoint"
    assert results.target["endpoint_name"] == endpoint
    status = sagemaker_session.sagemaker_client.describe_endpoint(EndpointName=endpoint)
    assert status["EndpointStatus"] == "InService"  # never modified or deleted

    # Both prompt versions name the SageMaker target as their modelId (and keep it as
    # targetArn metadata): the inference component's ARN when the run targets one,
    # else the endpoint's (phases._publish_target).
    client = sagemaker_session.sagemaker_client
    component = results.target["inference_component"]
    if component:
        expected = client.describe_inference_component(InferenceComponentName=component)[
            "InferenceComponentArn"
        ]
    else:
        expected = status["EndpointArn"]
    bedrock_agent = sagemaker_session.boto_session.client("bedrock-agent")
    for version_arn in (
        results.initial_prompt_version_arn,
        results.optimized_prompt.prompt_version_arn,
    ):
        assert version_arn, results.document
        variant = _prompt_variant(bedrock_agent, version_arn)
        assert variant.get("modelId") == expected, (version_arn, variant.get("modelId"))
        metadata = {m["key"]: m["value"] for m in variant.get("metadata") or []}
        assert metadata.get("targetArn") == expected, (version_arn, metadata)


@pytest.mark.gpu_intensive
@_endpoints
def test_hub_model_target_deploys_and_deletes_its_endpoint(sagemaker_session, runs):
    hub_model, instance_type = _require("HUB_MODEL_ARN", "HUB_INSTANCE_TYPE")
    candidate = PromptOptimizationCandidate.from_hub_model(
        hub_model, accept_eula=True, instance_type=instance_type, cleanup_after_run=True
    )
    run = _start(_optimizer(sagemaker_session, candidate=candidate), runs, mock_apo=True)

    try:
        results = run.wait(timeout=MOCK_TIMEOUT_S + 30 * 60)
    except PromptOptimizationFailed:
        run.release()  # a failed run keeps its endpoint (D7); never leave it billing
        raise

    assert results.target["kind"] == "hub"
    assert results.target["endpoint_kept"] is None  # the name only when kept
    name = results.target["endpoint_name"]
    client = sagemaker_session.sagemaker_client
    try:
        status = client.describe_endpoint(EndpointName=name)["EndpointStatus"]
    except client.exceptions.ClientError:
        status = None  # gone
    assert status in (None, "Deleting"), (name, status)


@pytest.mark.gpu_intensive
@_endpoints
def test_hub_model_kept_endpoint_is_released_by_the_caller(sagemaker_session, runs):
    # cleanup_after_run=False: the run keeps its endpoint for the caller (InService,
    # named in results.target["endpoint_kept"]); release() then deletes it.
    hub_model, instance_type = _require("HUB_MODEL_ARN", "HUB_INSTANCE_TYPE")
    candidate = PromptOptimizationCandidate.from_hub_model(
        hub_model, accept_eula=True, instance_type=instance_type, cleanup_after_run=False
    )
    run = _start(_optimizer(sagemaker_session, candidate=candidate), runs, mock_apo=True)

    try:
        results = run.wait(timeout=MOCK_TIMEOUT_S + 30 * 60)

        assert results.target["kind"] == "hub"
        name = results.target["endpoint_kept"]
        assert name and name == results.target["endpoint_name"], results.target
        client = sagemaker_session.sagemaker_client
        assert client.describe_endpoint(EndpointName=name)["EndpointStatus"] == "InService"
    finally:
        run.release()  # also on a failed assertion: never leave it billing

    _assert_endpoint_gone(sagemaker_session.sagemaker_client, name)


@pytest.mark.gpu_intensive
@_endpoints
def test_model_package_target_deploys_and_deletes_its_endpoint(sagemaker_session, runs):
    # from_model_package: po-<run id> with ONE inference component (not live-tested
    # before this test); the run deletes it at the end (cleanup_after_run=True).
    (package,) = _require("MODEL_PACKAGE_ARN")
    instance_type = _env("MODEL_PACKAGE_INSTANCE_TYPE") or _env("HUB_INSTANCE_TYPE")
    if not instance_type:
        pytest.skip(
            "requires %sMODEL_PACKAGE_INSTANCE_TYPE or %sHUB_INSTANCE_TYPE" % (_PREFIX, _PREFIX)
        )
    candidate = PromptOptimizationCandidate.from_model_package(package, instance_type=instance_type)
    run = _start(_optimizer(sagemaker_session, candidate=candidate), runs, mock_apo=True)

    try:
        results = run.wait(timeout=MOCK_TIMEOUT_S + 30 * 60)
    except PromptOptimizationFailed:
        run.release()  # a failed run keeps its endpoint (D7); never leave it billing
        raise

    assert results.target["kind"] == "package"
    assert results.target["endpoint_kept"] is None
    assert results.target["inference_component"], results.target
    _assert_endpoint_gone(sagemaker_session.sagemaker_client, results.target["endpoint_name"])


@pytest.mark.gpu_intensive  # targets endpoint infra; no instance launches on 0 quota
@_endpoints
def test_endpoint_quota_failure_fails_the_endpoint_step(sagemaker_session, runs):
    # S03: CreateEndpoint on an instance type with 0 quota fails the Endpoint step
    # (no retry policy) with the service's reason; nothing is deleted by the failure
    # (D7), and release() then removes the run's model and endpoint config.
    from sagemaker.train.prompt_optimization.target_deploy import deploy_name

    hub_model, instance_type = _require("HUB_MODEL_ARN", "ZERO_QUOTA_INSTANCE_TYPE")
    candidate = PromptOptimizationCandidate.from_hub_model(
        hub_model, accept_eula=True, instance_type=instance_type
    )
    run = _start(_optimizer(sagemaker_session, candidate=candidate), runs, mock_apo=True)

    try:
        with pytest.raises(PromptOptimizationFailed) as failed:
            run.wait(timeout=MOCK_TIMEOUT_S)
        assert failed.value.step == TARGET_ENDPOINT, failed.value
        reason = str(failed.value.reason)
        assert "ResourceLimitExceeded" in reason or "quota" in reason.lower(), reason
        _assert_steps(run, [], absent=[PREP])
        names = run._state().deployed_names()
    finally:
        run.release()

    client = sagemaker_session.sagemaker_client
    fallback = deploy_name(run.run_id)
    for model in set(names["models"] or [fallback]):
        assert _gone(client.describe_model, ModelName=model), model
    config = names["config"] or fallback
    assert _gone(client.describe_endpoint_config, EndpointConfigName=config), config
    endpoint = names["endpoint"] or fallback
    try:
        status = client.describe_endpoint(EndpointName=endpoint)["EndpointStatus"]
    except ClientError:
        status = None  # gone (or never created)
    assert status in (None, "Deleting"), (endpoint, status)
