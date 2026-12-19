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
"""Integration tests for GenAIEvaluator: every candidate form against every scorer.

The matrix is 4 candidates x 4 scorers:

    candidates: Bedrock model, fine-tuned model package, JumpStart base model,
                already-deployed SageMaker endpoint
    scorers:    LLM-as-judge (built-in criterion + judge model), custom scorer
                (RewardFunction Lambda), mmlu_pro benchmark, gpqa_diamond benchmark

``CreateJob`` is allow-listed per account and every cell needs real assets, so
inputs come from environment variables and each cell skips on its own when its
inputs are absent. Shared:

    SAGEMAKER_INTEG_GENAI_ROLE           execution role ARN the job assumes
    SAGEMAKER_INTEG_GENAI_OUTPUT         s3:// output prefix on an SSE-S3 bucket
    SAGEMAKER_INTEG_GENAI_ENDPOINT_URL   optional endpoint override (e.g. the beta URL)

Candidates:

    SAGEMAKER_INTEG_GENAI_BEDROCK_MODEL        Bedrock model or inference profile id
    SAGEMAKER_INTEG_GENAI_BASE_MODEL           fine-tuned: base model id ...
    SAGEMAKER_INTEG_GENAI_MODEL_PACKAGE_ARN    ... and its model package ARN
    SAGEMAKER_INTEG_GENAI_HUB_MODEL_ARN        JumpStart base: hub-content Model ARN
    SAGEMAKER_INTEG_GENAI_ENDPOINT_ARN         an InService endpoint ARN

Scorers (criteria hub-content ARN + dataset s3:// URI each):

    SAGEMAKER_INTEG_GENAI_LLMAJ_CRITERIA / _LLMAJ_DATASET / _JUDGE_MODEL
    SAGEMAKER_INTEG_GENAI_CUSTOM_CRITERIA / _CUSTOM_DATASET
    SAGEMAKER_INTEG_GENAI_MMLU_PRO_CRITERIA / _MMLU_PRO_DATASET
    SAGEMAKER_INTEG_GENAI_GPQA_CRITERIA / _GPQA_DATASET

A cell passes only if the job reaches Completed, the eval log names the scorer the
criteria selects, its task is in _scores.json, and the runtime criteria verdict
evaluated every row. Neither _scores.json nor _criteria.json is enough on its own:
both are keyed by task name, so a placeholder scorer that marks every row correct
still writes the expected task and a verdict with every row passing.
"""

from __future__ import absolute_import

import io
import json
import os
import struct
import zipfile

import boto3
import pytest

from sagemaker.train.evaluate import GenAIEvaluator

# Reads the Inspect eval log's zstd entries. Skipping the module up front keeps a run
# without it from paying for jobs whose scorer the test then cannot check.
zstandard = pytest.importorskip("zstandard")

_PREFIX = "SAGEMAKER_INTEG_GENAI_"

# Bedrock jobs finish in minutes; SAGEMAKER candidates provision and benchmark an
# endpoint first, which has taken well over an hour.
_BEDROCK_TIMEOUT_SECONDS = 1800
_SAGEMAKER_TIMEOUT_SECONDS = 4 * 3600

_CANDIDATES = {
    "bedrock": (("BEDROCK_MODEL",), lambda e: {"model": e["BEDROCK_MODEL"]}),
    "fine-tuned": (
        ("BASE_MODEL", "MODEL_PACKAGE_ARN"),
        lambda e: {
            "inference_provider": "SAGEMAKER",
            "model": e["BASE_MODEL"],
            "input_model_package_arn": e["MODEL_PACKAGE_ARN"],
        },
    ),
    "jumpstart-base": (
        ("HUB_MODEL_ARN",),
        lambda e: {"inference_provider": "SAGEMAKER", "model": e["HUB_MODEL_ARN"]},
    ),
    "endpoint": (
        ("ENDPOINT_ARN",),
        lambda e: {"inference_provider": "SAGEMAKER", "endpoint_arn": e["ENDPOINT_ARN"]},
    ),
}

# scorer -> (required env, evaluator kwargs, the task the scorer writes to _scores.json)
_SCORERS = {
    "llm-as-judge": (
        ("LLMAJ_CRITERIA", "LLMAJ_DATASET", "JUDGE_MODEL"),
        lambda e: {
            "evaluation_criteria": e["LLMAJ_CRITERIA"],
            "dataset": e["LLMAJ_DATASET"],
            "judge_model": e["JUDGE_MODEL"],
        },
        "correctness",
    ),
    "custom-scorer": (
        ("CUSTOM_CRITERIA", "CUSTOM_DATASET"),
        lambda e: {"evaluation_criteria": e["CUSTOM_CRITERIA"], "dataset": e["CUSTOM_DATASET"]},
        "custom_scorer",
    ),
    "mmlu-pro": (
        ("MMLU_PRO_CRITERIA", "MMLU_PRO_DATASET"),
        lambda e: {"evaluation_criteria": e["MMLU_PRO_CRITERIA"], "dataset": e["MMLU_PRO_DATASET"]},
        "mmlu_pro",
    ),
    "gpqa-diamond": (
        ("GPQA_CRITERIA", "GPQA_DATASET"),
        lambda e: {"evaluation_criteria": e["GPQA_CRITERIA"], "dataset": e["GPQA_DATASET"]},
        "gpqa_diamond",
    ),
}

# Cells the service does not support yet. Non-strict, so a cell starts passing the
# moment the service catches up and the marker can then be dropped.
_JUDGE_ON_LUMEN_GAP = (
    "Lumen score mode does not thread the judge metric or judge model to the replay task, so it "
    "falls back to a placeholder scorer"
)
_LAMBDA_ON_LUMEN_GAP = (
    "Lumen score mode does not route a reward Lambda to the replay task, so it falls back to a "
    "placeholder scorer"
)
# Fine-tuned and JumpStart base both run through Lumen, so they share its gaps.
_KNOWN_GAPS = {}
for _lumen_candidate in ("fine-tuned", "jumpstart-base"):
    _KNOWN_GAPS[(_lumen_candidate, "llm-as-judge")] = _JUDGE_ON_LUMEN_GAP
    _KNOWN_GAPS[(_lumen_candidate, "custom-scorer")] = _LAMBDA_ON_LUMEN_GAP

# The Inspect scorer each criteria type runs, as named in the eval log header. Anything
# else means the job scored with something other than what the criteria selects.
_EXPECTED_SCORER = {
    "llm-as-judge": "correctness",
    "custom-scorer": "lambda_scorer",
    "mmlu-pro": "choice",
    "gpqa-diamond": "gpqa_answer_scorer",
}

# Inspect's .eval log is a zip whose entries are zstd-compressed (method 93), which the
# standard zipfile module cannot inflate.
_ZIP_LOCAL_HEADER_SIZE = 30
_ZIP_METHOD_STORED = 0

_SHARED = ("ROLE", "OUTPUT")

# Verdict diagnostics that note a skipped binding (a scorer field that is not a scalar, or
# that collides with a reserved name) rather than a failure to evaluate the criterion.
_INFORMATIONAL_DIAGNOSTICS = ("excludedBinding", "shadowedBinding")


def _env(names):
    return {name: os.environ.get(_PREFIX + name) for name in names}


def _cells():
    cells = []
    for candidate, (candidate_env, _) in _CANDIDATES.items():
        for scorer, (scorer_env, _, _) in _SCORERS.items():
            required = _SHARED + candidate_env + scorer_env
            missing = [_PREFIX + n for n in required if not os.environ.get(_PREFIX + n)]
            marks = []
            if missing:
                marks.append(pytest.mark.skip(reason="requires %s" % ", ".join(missing)))
            if (candidate, scorer) in _KNOWN_GAPS:
                marks.append(
                    pytest.mark.xfail(reason=_KNOWN_GAPS[(candidate, scorer)], strict=False)
                )
            cells.append(
                pytest.param(candidate, scorer, id="%s-%s" % (candidate, scorer), marks=marks)
            )
    return cells


def _read_newest(s3, s3_prefix, relative_suffix):
    """Read the newest run-*/eval_results/*<suffix> under a job-scoped output prefix."""
    bucket, _, prefix = s3_prefix[len("s3://") :].partition("/")
    matches = [
        obj
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for obj in page.get("Contents", [])
        if "/eval_results/" in obj["Key"] and obj["Key"].endswith(relative_suffix)
    ]
    assert matches, "no %s under %s" % (relative_suffix, s3_prefix)
    newest = max(matches, key=lambda o: o["LastModified"])
    return s3.get_object(Bucket=bucket, Key=newest["Key"])["Body"].read()


def _read_json(s3, s3_prefix, relative_suffix):
    return json.loads(_read_newest(s3, s3_prefix, "/" + relative_suffix))


def _eval_log_scorers(s3, s3_prefix):
    """Return the scorer names recorded in the header of the newest Inspect .eval log."""
    data = _read_newest(s3, s3_prefix, ".eval")
    entry = zipfile.ZipFile(io.BytesIO(data)).getinfo("header.json")
    name_length, extra_length = struct.unpack(
        "<HH",
        data[entry.header_offset + 26 : entry.header_offset + _ZIP_LOCAL_HEADER_SIZE],
    )
    start = entry.header_offset + _ZIP_LOCAL_HEADER_SIZE + name_length + extra_length
    raw = data[start : start + entry.compress_size]
    if entry.compress_type != _ZIP_METHOD_STORED:
        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
    header = json.loads(raw)
    return [score["scorer"] for score in header["results"]["scores"]]


@pytest.mark.parametrize("candidate, scorer", _cells())
def test_genai_evaluator_candidate_by_scorer(candidate, scorer):
    candidate_env, candidate_kwargs = _CANDIDATES[candidate]
    scorer_env, scorer_kwargs, expected_task = _SCORERS[scorer]
    shared = _env(_SHARED)
    region = os.environ.get("AWS_DEFAULT_REGION", "us-west-2")

    evaluator = GenAIEvaluator(
        s3_output_path=shared["OUTPUT"],
        role=shared["ROLE"],
        accept_eula=True,
        sampling_config={"MaxRecords": 3},
        job_name="integ-%s-%s" % (candidate, scorer),
        region=region,
        endpoint_url=os.environ.get(_PREFIX + "ENDPOINT_URL") or None,
        **dict(candidate_kwargs(_env(candidate_env)), **scorer_kwargs(_env(scorer_env))),
    )

    execution = evaluator.evaluate()
    execution.wait(
        poll_seconds=60,
        timeout_seconds=(
            _BEDROCK_TIMEOUT_SECONDS if candidate == "bedrock" else _SAGEMAKER_TIMEOUT_SECONDS
        ),
    )

    # The document the job ran is the one the evaluator built.
    described = execution._sm_client.describe_job(
        JobName=execution.job_name, JobCategory=execution.job_category
    )
    submitted = json.loads(described["JobConfigDocument"])
    built = evaluator.build_config()
    assert submitted["EvaluationCandidate"]["Models"] == built["EvaluationCandidate"]["Models"]
    assert submitted["EvaluationMethod"] == built["EvaluationMethod"]

    # The intended scorer ran. The eval log names it; _scores.json only names the task.
    s3 = boto3.client("s3", region_name=region)
    scorers = _eval_log_scorers(s3, execution.s3_output_path)
    assert scorers == [_EXPECTED_SCORER[scorer]], "scored by %s, not %r" % (
        scorers,
        _EXPECTED_SCORER[scorer],
    )
    scores = _read_json(s3, execution.s3_output_path, "_scores.json")
    assert expected_task in scores, "scorer %r wrote %s, not %r" % (
        scorer,
        list(scores),
        expected_task,
    )
    assert execution.scores(), "scores() returned nothing"

    # The criteria verdict evaluated every row. A wrong scorer still completes the job
    # but leaves the rows unevaluable against the criteria expression.
    verdict = _read_json(s3, execution.s3_output_path, "_criteria.json")
    counts = verdict["rowCounts"]
    assert counts["total"] > 0, verdict
    assert counts["unevaluable"] == 0, verdict
    errors = [
        d for d in verdict.get("diagnostics", []) if d["kind"] not in _INFORMATIONAL_DIAGNOSTICS
    ]
    assert not errors, verdict
