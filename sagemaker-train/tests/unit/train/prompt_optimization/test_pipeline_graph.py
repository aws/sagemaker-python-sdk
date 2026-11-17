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
"""Tests for the pipeline-graph foundations: retry, caps, PropertyFiles, paths, staging."""

from __future__ import absolute_import

import pytest

from sagemaker.train.prompt_optimization import pipeline_graph as pg

# --- 2.1 retry policies and caps ------------------------------------------- #


def test_retry_policies_retry_capacity_errors_three_times_with_backoff():
    step, job = pg.retry_policies()
    assert step.to_request() == {
        "BackoffRate": 2.0,
        "IntervalSeconds": 30,
        "MaxAttempts": 3,
        "ExceptionType": ["Step.SERVICE_FAULT", "Step.THROTTLING"],
    }
    assert job.to_request() == {
        "BackoffRate": 2.0,
        "IntervalSeconds": 60,
        "MaxAttempts": 3,
        "ExceptionType": [
            "SageMaker.CAPACITY_ERROR",
            "SageMaker.JOB_INTERNAL_ERROR",
            "SageMaker.RESOURCE_LIMIT",
        ],
    }


def test_processing_steps_get_only_the_step_policy_since_their_failures_delete_the_endpoint():
    # A job retry of prep/optimize/finalize would run against the endpoint they just deleted.
    assert [type(p).__name__ for p in pg.processing_retry()] == ["StepRetryPolicy"]
    assert [type(p).__name__ for p in pg.step_only_retry()] == ["StepRetryPolicy"]


@pytest.mark.parametrize("step", ["Prepare", "PromptOptimization", "Finalize", "Release"])
def test_short_steps_are_capped_at_30_minutes(step):
    assert pg.step_cap(step) == 1800


# --- 2.2 PropertyFile and JsonGet ------------------------------------------ #


def test_property_file_reads_the_state_output():
    pf = pg.property_file("Prepare")
    assert pf.expr == {
        "PropertyFileName": "Prepare-state",
        "OutputName": "state",
        "FilePath": "prep.json",
    }
    assert pg.property_file("Finalize").path == "summary.json"
    assert pg.property_file("PromptOptimization").path == "optimize.json"


def test_state_value_is_a_json_get_on_the_steps_property_file():
    pf = pg.property_file("PromptOptimization")
    assert pg.state_value("PromptOptimization", pf, "apo_job_arn").expr == {
        "Std:JsonGet": {
            "PropertyFile": {
                "Get": "Steps.PromptOptimization.PropertyFiles.PromptOptimization-state"
            },
            "Path": "apo_job_arn",
        }
    }


# --- 2.3 Parameters and S3 layout ------------------------------------------ #


def test_parameters_are_run_id_config_uri_and_target_model_only():
    params = pg.pipeline_parameters()
    assert sorted(params) == ["ConfigUri", "RunId", "TargetModel"]
    assert all(p.parameter_type.value == "String" for p in params.values())
    assert "ManifestUri" not in params


def test_layout_paths_for_a_literal_run_id():
    layout = pg.S3Layout("s3://bucket/proj/")
    assert layout.bucket == "bucket" and layout.prefix == "proj"
    assert layout.code_uri("abc") == "s3://bucket/proj/apo-pipeline/code/abc"
    assert layout.config_uri("r1") == "s3://bucket/proj/prompt-optimization/r1/config"
    assert layout.state_prefix("r1", "Prepare") == (
        "s3://bucket/proj/prompt-optimization/r1/state/Prepare"
    )
    assert layout.apo_paths("r1") == (
        "s3://bucket/proj/prompt-optimization/r1/apo/input.jsonl",
        "s3://bucket/proj/prompt-optimization/r1/apo/out/",
    )
    assert layout.eval_paths("r1") == {
        "initial": "s3://bucket/proj/prompt-optimization/r1/eval/initial",
        "optimized": "s3://bucket/proj/prompt-optimization/r1/eval/optimized",
    }
    assert layout.key("s3://bucket/proj/a/b") == "proj/a/b"


def test_layout_paths_join_the_run_id_parameter():
    run_id = pg.pipeline_parameters()["RunId"]
    layout = pg.S3Layout("s3://bucket")
    assert layout.state_prefix(run_id, "Prepare").expr == {
        "Std:Join": {
            "On": "/",
            "Values": [
                "s3://bucket",
                "prompt-optimization",
                {"Get": "Parameters.RunId"},
                "state",
                "Prepare",
            ],
        }
    }
    _input, out = layout.apo_paths(run_id)
    assert out.expr["Std:Join"]["Values"][-1] == "/"


def test_layout_rejects_a_non_s3_base():
    with pytest.raises(ValueError, match="s3_base"):
        pg.S3Layout("/local/path")


# --- 2.4 content-addressed code staging ------------------------------------ #


class _S3:
    def __init__(self, existing=()):
        self.existing = set(existing)
        self.puts = []

    def head_object(self, Bucket, Key):
        if Key not in self.existing:
            raise Exception("404 Not Found")
        return {}

    def put_object(self, Bucket, Key, Body):
        self.puts.append(Key)
        self.existing.add(Key)


def test_package_tarball_is_byte_stable():
    assert pg.package_tarball() == pg.package_tarball()


def test_stage_code_once_uploads_on_a_miss_and_skips_on_a_hit():
    layout = pg.S3Layout("s3://bucket/proj")
    s3 = _S3()
    uri = pg.stage_code_once(layout, s3)
    sha = pg.code_sha256(pg.package_tarball())
    assert uri == "s3://bucket/proj/apo-pipeline/code/%s" % sha
    assert s3.puts == [
        "proj/apo-pipeline/code/%s/source.tar.gz" % sha,
        "proj/apo-pipeline/code/%s/bootstrap.py" % sha,
    ]
    s3.puts = []
    assert pg.stage_code_once(layout, s3) == uri
    assert s3.puts == []


def test_code_hash_changes_with_the_code(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    first = pg.code_sha256(pg.package_tarball(str(tmp_path)))
    (tmp_path / "a.py").write_text("x = 2\n")
    assert pg.code_sha256(pg.package_tarball(str(tmp_path))) != first


def test_stage_config_writes_config_json_under_the_run():
    layout = pg.S3Layout("s3://bucket/proj")
    s3 = _S3()
    uri = pg.stage_config(layout, s3, "r1", "{}")
    assert uri == "s3://bucket/proj/prompt-optimization/r1/config"
    assert s3.puts == ["proj/prompt-optimization/r1/config/config.json"]


def test_bootstrap_hands_every_argument_to_the_cli():
    assert "job_runner.cli(sys.argv[1:])" in pg.BOOTSTRAP
    compile(pg.BOOTSTRAP, "bootstrap.py", "exec")


def test_layout_module_imports_no_sdk_at_module_level():
    """The step containers have no ``sagemaker`` package; job_runner imports this module."""
    import ast
    import inspect

    from sagemaker.train.prompt_optimization import pipeline_layout

    tree = ast.parse(inspect.getsource(pipeline_layout))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("sagemaker"), node.module
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("sagemaker") for a in node.names)


def test_new_run_id_shape_and_parsing():
    import datetime

    from sagemaker.train.prompt_optimization import pipeline_layout as pl

    now = datetime.datetime(2026, 11, 4, tzinfo=datetime.timezone.utc)
    assert pl.new_run_id(now, "0123abcd") == "po-20261104-0123abcd"
    assert pl.RUN_ID_PATTERN.match(pl.new_run_id())
    assert not pl.RUN_ID_PATTERN.match("verse-apo-po-efd330d1")
    assert not pl.RUN_ID_PATTERN.match("po-2026-x")


def test_one_prefix_per_run():
    rid = "po-20261104-0123abcd"
    layout = pg.S3Layout("s3://bucket/proj")
    root = "s3://bucket/proj/prompt-optimization/%s" % rid
    assert layout.run_prefix(rid) == root + "/"
    for uri in (
        layout.config_uri(rid),
        layout.state_prefix(rid, "Prepare"),
        layout.results_uri(rid),
        *layout.apo_paths(rid),
        *layout.eval_paths(rid).values(),
    ):
        assert uri.startswith(root + "/")
    assert layout.results_uri(rid) == root + "/results.json"


def test_endpoint_name_expr_uses_a_po_run_id_as_is():
    run_id = pg.pipeline_parameters()["RunId"]
    new = pg.endpoint_name_expr(run_id, "po-20261104-0123abcd")
    assert new.expr == {"Std:Join": {"On": "", "Values": [{"Get": "Parameters.RunId"}]}}
    old = pg.endpoint_name_expr(run_id, "abc123")
    assert old.expr["Std:Join"]["Values"][0] == "po-"
    assert pg.endpoint_name_expr("po-20261104-0123abcd") == "po-20261104-0123abcd"
