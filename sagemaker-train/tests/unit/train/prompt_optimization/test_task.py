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
"""PromptOptimizationTask (S5): prompt, dataset, reference_field, grader, binding."""

import json
from types import SimpleNamespace

import pytest

from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.dataset_source import (
    PreSplitDatasetSource,
    rows_to_apo_samples,
)
from sagemaker.train.prompt_optimization.grader import Grader
from sagemaker.train.prompt_optimization.job_mode import RunConfig
from sagemaker.train.prompt_optimization.manifest import RunManifest
from sagemaker.train.prompt_optimization.phases import prepare_data
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate
from sagemaker.train.prompt_optimization.task import (
    DatasetRef,
    PromptOptimizationTask,
    read_rows,
    resolve_dataset,
)

DS_ARN = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/hub/DataSet/tickets/1.0.0"
ROWS = [
    {"ticket": "refund please", "label": "billing"},
    {"ticket": "late box", "label": "shipping"},
]


def test_string_prompt_is_wrapped_and_defaults_apply():
    task = PromptOptimizationTask("Classify: {{ticket}}", ROWS, grader=Grader(rubric="r"))
    assert isinstance(task.prompt, PromptTemplate)
    assert task.placeholders == ["ticket"]
    assert task.reference_field == "response"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"prompt": "", "dataset": ROWS}, "must not be empty"),
        ({"prompt": 3, "dataset": ROWS}, "PromptTemplate or a string"),
        ({"prompt": "no placeholder", "dataset": ROWS}, "at least one"),
        ({"prompt": "{{t}}", "dataset": None}, "dataset is required"),
        ({"prompt": "{{t}}", "dataset": ROWS, "reference_field": ""}, "column name"),
        ({"prompt": "{{t}}", "dataset": ROWS, "reference_field": "t"}, "also a prompt"),
        ({"prompt": "{{t}}", "dataset": ROWS, "grader": "exact"}, "must be a Grader"),
    ],
)
def test_task_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PromptOptimizationTask(**kwargs)


def test_single_placeholder_binds_its_own_column_not_query():
    task = PromptOptimizationTask("Classify: {{ticket}}", ROWS, reference_field="label")
    samples = rows_to_apo_samples(
        ROWS, task.placeholders, query_field=task.prompt_variable, reference_field="label"
    )
    assert samples[0] == {
        "inputVariables": [{"ticket": "refund please"}],
        "referenceResponse": "billing",
    }
    # The old optimize_prompt binding (query_field="query") is unchanged.
    old = rows_to_apo_samples([{"query": "q", "response": "r"}], ["ticket"])
    assert old == [{"inputVariables": [{"ticket": "q"}], "referenceResponse": "r"}]


def test_multi_placeholder_binds_by_name():
    task = PromptOptimizationTask("{{a}} and {{b}}", [{"a": 1, "b": 2}])
    assert task.prompt_variable == "query"
    samples = rows_to_apo_samples([{"a": 1, "b": 2}], task.placeholders)
    assert samples[0]["inputVariables"] == [{"a": 1}, {"b": 2}]


def test_prepare_data_uses_the_reference_field_and_placeholder_column(tmp_path):
    task = PromptOptimizationTask("Classify: {{ticket}}", ROWS, reference_field="label")
    ctx = RunContext(
        project_name="p",
        model="m",
        prompt=task.prompt,
        offline=True,
        prompt_variable=task.prompt_variable,
        reference_field=task.reference_field,
        dataset_source=PreSplitDatasetSource(ROWS, [{"ticket": "x", "label": "other"}]),
    )
    prepare_data(ctx, RunManifest(str(tmp_path / "m.json")))
    assert ctx.apo_samples[1] == {
        "inputVariables": [{"ticket": "late box"}],
        "referenceResponse": "shipping",
    }


def test_reference_field_travels_in_run_config():
    ctx = RunContext(project_name="p", model="m", prompt=PromptTemplate("{{t}}"))
    ctx.reference_field = "label"
    config = RunConfig.from_json(RunConfig.from_ctx(ctx).to_json())
    assert config.reference_field == "label"
    legacy = json.loads(RunConfig.from_ctx(ctx).to_json())
    legacy.pop("reference_field")
    assert RunConfig.from_json(json.dumps(legacy)).reference_field == "response"


# --- dataset resolution ----------------------------------------------------------


def test_resolve_dataset_forms(tmp_path):
    assert resolve_dataset(ROWS) == DatasetRef(ROWS)
    assert resolve_dataset("s3://b/k.jsonl") == DatasetRef("s3://b/k.jsonl")
    ds = SimpleNamespace(source="s3://b/ds.jsonl", arn=DS_ARN)
    assert resolve_dataset(ds) == DatasetRef("s3://b/ds.jsonl", version=DS_ARN)
    seen = []
    ref = resolve_dataset(DS_ARN, resolver=lambda arn: seen.append(arn) or ds)
    assert seen == [DS_ARN] and ref.version == DS_ARN
    with pytest.raises(ValueError, match="hub-content ARN"):
        resolve_dataset("arn:aws:s3:::b")
    with pytest.raises(ValueError, match="rows must be dicts"):
        resolve_dataset(["x"])
    with pytest.raises(ValueError, match="must be a DataSet"):
        resolve_dataset(3)


def test_read_rows_reads_inline_local_and_s3_with_a_reader(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    assert read_rows(DatasetRef(ROWS)) == ROWS
    assert read_rows(DatasetRef(str(path))) == ROWS
    assert read_rows(DatasetRef("s3://b/k")) is None
    assert read_rows(DatasetRef("s3://b/k"), s3_reader=lambda uri: path.read_text()) == ROWS
    assert read_rows(DatasetRef(str(tmp_path / "missing.jsonl"))) is None
