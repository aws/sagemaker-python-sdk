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
"""Unit tests for operators.auto_labeling.run_round: one labeling round, prepared, submitted and read."""

from __future__ import absolute_import

import decimal
import importlib
import json
import os
import random
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _s3
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import client as J
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import register
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.seed import split as split_state

MODEL_A = "us.anthropic.claude-sonnet-4-6"
MODEL_B = "qwen.qwen3-32b-v1:0"
MODEL_C = "openai.gpt-oss-120b-1:0"
ROLE = "arn:aws:iam::123456789012:role/r"
SPEC = "# Spec\nLabel `a` for topic A, `b` for topic B.\n## Label Set\n- a\n- b\n"


def _arn(name, version="1.0.0"):
    return (
        f"arn:aws:sagemaker:us-west-2:123456789012:hub-content/AIRegistry/DataSet/{name}/{version}"
    )


def _jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


class _Proj:
    """A project: a spec, dev / val / test splits (optionally frozen) and a local corpus."""

    def __init__(self, root, freeze=False):
        self.root = str(root)
        self.spec = os.path.join(self.root, "labeling_spec.md")
        Path(self.spec).write_text(SPEC)
        self.splits = os.path.join(self.root, "splits")
        self.dev = _jsonl(
            os.path.join(self.splits, "dev.jsonl"),
            [
                {"id": f"d{i}", "text": f"dev row {i}", "gt_label": "a" if i % 2 else "b"}
                for i in range(8)
            ],
        )
        self.val = _jsonl(
            os.path.join(self.splits, "val.jsonl"),
            [
                {"id": f"v{i}", "text": f"val row {i}", "gt_label": "a" if i % 2 else "b"}
                for i in range(4)
            ],
        )
        self.test = _jsonl(
            os.path.join(self.splits, "test.jsonl"),
            [
                {"id": f"t{i}", "text": f"test row {i}", "gt_label": "a" if i % 2 else "b"}
                for i in range(6)
            ],
        )
        if freeze:
            res = split_state.freeze(self.splits, ["text"])
            Path(res.state_path).write_text(json.dumps(res.state), encoding="utf-8")
        self.corpus = _jsonl(
            os.path.join(self.root, "corpus", "corpus.jsonl"),
            [{"id": f"c{i}", "text": f"corpus row {i}"} for i in range(10)],
        )

    def dev_kw(self, **kw):
        base = dict(
            spec=self.spec,
            input_data=self.dev,
            out=os.path.join(self.root, "work", "dev_pred.jsonl"),
            project_dir=self.root,
            stage="dev",
            generation_model_id=MODEL_A,
            task="classification",
            dataset_name="support",
            eval_data=self.dev,
            s3_prefix="s3://b/p/",
            role_arn=ROLE,
            run_id="run-1",
        )
        base.update(kw)
        return base

    def corpus_kw(self, **kw):
        base = self.dev_kw(
            input_data=self.corpus,
            out=os.path.join(self.root, "labeled_dataset.json"),
            stage="corpus",
            eval_data=self.test,
            jury_models=f"{MODEL_B},{MODEL_C}",
            target=0.9,
            review_dataset_name="support-review",
        )
        base.update(kw)
        return base


@pytest.fixture
def proj(tmp_path):
    return _Proj(tmp_path)


class _Fake:
    """The job_client seams: records uploads and submissions, writes a job folder on read."""

    def __init__(  # pylint: disable=too-many-arguments
        self, summary=None, job_status="Completed", submit_error=None, existing=(), token_usage=None
    ):
        self.summary = summary
        self.token_usage = token_usage
        self.job_status = job_status
        self.submit_error = submit_error
        self.existing = set(existing)
        self.uploads, self.files, self.submits, self.reads, self.checks = {}, [], [], [], []

    def install(self, monkeypatch):
        monkeypatch.setattr(J, "upload_text", self.upload_text)
        monkeypatch.setattr(_s3, "upload_file", self.upload_file)
        monkeypatch.setattr(J, "submit_labeling_job", self.submit)
        monkeypatch.setattr(J, "read_job_results", self.read)
        monkeypatch.setattr(register, "existing_datasets", self.existing_datasets)
        return self

    def upload_text(self, text, s3_uri, region, *, field, max_bytes=None):
        if max_bytes is not None and len(text.encode()) > max_bytes:
            raise LR.LabelingRequestError(f"{field} is too big")
        self.uploads[field.split(" ")[0]] = (s3_uri, text)
        return s3_uri

    def upload_file(self, path, s3_uri, region):
        self.files.append((path, s3_uri))
        return s3_uri

    def existing_datasets(self, names, region, hub_name=None):
        self.checks.append(list(names))
        return [
            {"name": n, "hub": "AIRegistry", "version": "1.0.0", "arn": _arn(n)}
            for n in names
            if n in self.existing
        ]

    def submit(self, document, **kw):
        self.submits.append(dict(kw, document=document))
        resume = kw.get("resume_job")
        name = resume["job_name"] if resume else f"{kw['base_job_name']}-{len(self.submits)}"
        if not resume and kw.get("before_submit"):
            kw["before_submit"]()
        if not resume and kw.get("on_submit"):
            kw["on_submit"](
                {
                    "job_name": name,
                    "output_s3_uri": document["OutputDataConfig"].get("S3OutputPath")
                    or document["OutputDataConfig"].get("OutputS3Uri"),
                    "dataset_name": document["DatasetName"],
                }
            )
        if self.submit_error is not None:
            raise self.submit_error
        routing = document["GenerationConfig"]["DatasetOptions"]["Config"].get("Routing")
        return {
            "job_name": name,
            "job_arn": f"arn:aws:sagemaker:us-west-2:123456789012:job/{name}",
            "job_status": self.job_status,
            "dataset_arn": _arn(document["DatasetName"]),
            "review_dataset_arn": _arn(routing["ReviewDatasetName"]) if routing else None,
            "output_s3_uri": document["OutputDataConfig"].get("S3OutputPath")
            or document["OutputDataConfig"].get("OutputS3Uri"),
            "reattached": bool(resume),
            "failure_reason": "boom" if self.job_status != "Completed" else None,
        }

    def read(self, *, region, dataset_arn, dest_dir, names=None, review_dataset_arn=None):
        self.reads.append(dict(dataset_arn=dataset_arn, names=names))
        doc = self.submits[-1]["document"]
        cfg = doc["GenerationConfig"]["DatasetOptions"]["Config"]
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        inputs = [
            json.loads(x) for x in self.uploads.get("InputDataS3Uri", ("", ""))[1].splitlines()
        ]
        labels = [dict(r, label="a") for r in inputs]
        summary = self.summary or {
            "Status": "Certified",
            "RowsLabeled": len(labels) or 10,
            "RowsAccepted": 8,
            "RowsMissing": 0,
            "HeldOutAccuracy": 0.9,
            "HeldOutLowerBound95": 0.8,
            "HeldOutRows": 6,
            "JurorModelIds": [
                m["ModelId"]
                for m in doc["GenerationConfig"]["ModelConfig"]["SampleGenerationModelConfigs"]
            ],
            "Warnings": [],
        }
        artifacts = {
            "Labels": ("labels.jsonl", "".join(json.dumps(r) + "\n" for r in labels)),
            "LabelingSummary": ("labeling_summary.json", json.dumps(summary)),
            "Failures": ("failures.jsonl", '{"id": "d1"}\n'),
            "HeldOutReport": ("held_out_report.json", json.dumps({"macro_f1": 0.8})),
        }
        if "Routing" in cfg:
            side = {"id": "c0", "pred_field": "label", "model_output": {"label": None}}
            artifacts["ReviewModelOutput"] = (
                "review_rows.model_output.jsonl",
                json.dumps(side) + "\n",
            )
        if "Optimizer" in cfg:
            artifacts["Spec"] = ("spec.md", "picked spec\n")
        files, uris = {}, {}
        for name, (fname, text) in artifacts.items():
            uris[name] = f"s3://b/out/{fname}"
            if names and name not in names:
                continue
            (dest / fname).write_text(text)
            files[name] = str(dest / fname)
        return {
            "index_uri": "s3://b/out/labeling/index.json",
            "files": files,
            "summary": summary,
            "labeled_dataset_arn": dataset_arn,
            "review_dataset_arn": review_dataset_arn,
            "artifact_uris": uris,
            "token_usage": self.token_usage,
            "token_usage_uri": (
                "s3://b/out/token_usage_report.json" if self.token_usage is not None else None
            ),
        }


def _shim(plan):
    """What a command-line caller does with a plan before submit_round."""
    Path(plan.staging_dir).mkdir(parents=True, exist_ok=True)
    Path(plan.request_path).write_text(plan.request_text)
    record = Path(plan.job_record_path)
    return {"on_submit": record.write_text, "on_refused": lambda: record.unlink(missing_ok=True)}


def _round(kw, fake, **read_kw):
    plan = R.prepare_round(**kw)
    sub = R.submit_round(plan, **_shim(plan))
    return plan, sub, R.read_round(plan, sub.job, **read_kw)


# ---- a refine round -----------------------------------------------------------------------------


def test_dev_round_plans_submits_and_reads(proj, monkeypatch):
    fake = _Fake().install(monkeypatch)
    plan, sub, outs = _round(proj.dev_kw(demos=proj.dev, demos_per_class=1), fake)
    # the plan: nothing uploaded yet, the request built, the paths scoped to the run id
    assert plan.dataset_name == "support-dev-run-1" and plan.models == [MODEL_A]
    assert plan.document["DatasetName"] == "support-dev-run-1"
    assert plan.request_path.endswith(os.path.join("_sdg_work", "run-1", "dev", "request.json"))
    assert json.loads(plan.request_text) == plan.document and plan.events == []
    assert plan.invocation["stage"] == "dev" and plan.invocation["run_id"] == "run-1"
    assert plan.invocation["project_dir"] == os.path.abspath(proj.root)
    # the uploads: the input without the gold, the gold without the demos
    assert set(fake.uploads) == {
        "DatasetSpecification.SpecS3Uri",
        "Demos",
        "EvaluationData",
        "InputDataS3Uri",
    }
    inputs = [json.loads(x) for x in fake.uploads["InputDataS3Uri"][1].splitlines()]
    assert all(set(r) == {"id", "text"} for r in inputs) and len(inputs) == 8
    gold = [json.loads(x) for x in fake.uploads["EvaluationData"][1].splitlines()]
    demo_ids = {json.loads(x)["id"] for x in fake.uploads["Demos"][1].splitlines()}
    assert len(gold) == 6 and not demo_ids & {g["id"] for g in gold}
    assert (
        fake.submits[0]["base_job_name"] == "autolabel-dev" and fake.submits[0]["role_arn"] == ROLE
    )
    # the job record went through on_submit, with the digest and the stage
    rec = json.loads(Path(plan.job_record_path).read_text())
    assert rec["request_sha256"] == plan.request_sha256 and rec["stage"] == "dev"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec["submitted_at"])
    # what the round writes
    out = os.path.join(proj.root, "work", "dev_pred.jsonl")
    assert list(outs.texts) == [
        out,
        os.path.join(proj.root, "work", "dev_pred.summary.json"),
        os.path.join(proj.root, "work", "dev_pred.held_out_report.json"),
    ]
    assert len(outs.texts[out].splitlines()) == 8
    hor = json.loads(outs.texts[os.path.join(proj.root, "work", "dev_pred.held_out_report.json")])
    assert hor["primary_name"] == "accuracy" and hor["macro_f1"] == 0.8
    assert list(outs.copies) == [os.path.join(proj.root, "work", "dev_pred.failures.jsonl")]
    assert outs.removes == [] and outs.run_log_error is None
    # the record: one job entry, one scratch artifact
    (job,) = outs.record.jobs
    assert (
        job["kind"] == "job" and job["status"] == "completed" and job["arn"] == sub.job["job_arn"]
    )
    art = outs.record.artifact
    assert (art["kind"], art["status"], art["step"]) == ("artifact", "scratch", "auto-label")
    assert art["arn"] == _arn("support-dev-run-1") and art["job_arn"] == sub.job["job_arn"]
    s = R.round_summary(outs, run_log_entry="artifact-1")
    assert list(s)[-1] == "run_log_entry" and s["rows"] == 8 and s["scratch"] is True
    assert s["files"]["labels"] == out and s["macro_f1"] == 0.8


def test_reattach_reads_the_job_already_submitted(proj, monkeypatch):
    fake = _Fake().install(monkeypatch)
    _, first, _ = _round(proj.dev_kw(), fake)
    _, second, _ = _round(proj.dev_kw(), fake)
    assert fake.submits[1]["resume_job"]["job_name"] == first.job["job_name"]
    assert second.job["reattached"] is True
    # a different request under the same run id and stage is refused before any upload
    Path(proj.spec).write_text(SPEC + "\nA new rule.\n")
    plan = R.prepare_round(**proj.dev_kw())
    fake.uploads.clear()
    with pytest.raises(DataPreparerOperatorError, match="different spec, demos, gold or input"):
        R.submit_round(plan, **_shim(plan))
    assert fake.uploads == {}
    # an auto run id never re-attaches
    monkeypatch.setattr(R, "default_run_id", lambda: "20250101T000000-abcdef12")
    plan = R.prepare_round(**proj.dev_kw(run_id=None))
    assert plan.run_id == "20250101T000000-abcdef12" and plan.explicit_run_id is False


def test_fire_and_forget_submit_then_collect(proj, monkeypatch):
    # wait=False returns while the job runs; read_round refuses it; a later submit_round
    # under the same run id re-attaches (nothing re-uploaded or resubmitted) and reads.
    fake = _Fake(job_status="InProgress").install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw())
    sub = R.submit_round(plan, wait=False, **_shim(plan))
    assert sub.running and fake.submits[0]["wait"] is False
    assert json.loads(Path(plan.job_record_path).read_text())["job_name"] == sub.job["job_name"]
    with pytest.raises(DataPreparerOperatorError, match="still InProgress; nothing to read yet"):
        R.read_round(plan, sub.job)
    uploads = dict(fake.uploads)
    fake.uploads.clear()
    again = R.submit_round(R.prepare_round(**proj.dev_kw()), wait=False, **_shim(plan))
    assert again.running and again.job["reattached"] and fake.uploads == {}
    assert fake.submits[1]["resume_job"]["job_name"] == sub.job["job_name"]
    fake.job_status = "Completed"
    plan = R.prepare_round(**proj.dev_kw())
    done = R.submit_round(plan, wait=False, **_shim(plan))
    assert not done.running and fake.uploads == {} and len(fake.submits) == 3
    assert set(uploads) >= {"DatasetSpecification.SpecS3Uri", "InputDataS3Uri"}
    fake.uploads.update(uploads)  # the fake's read builds the labels from the first upload
    outs = R.read_round(plan, done.job)
    assert len(outs.texts[os.path.join(proj.root, "work", "dev_pred.jsonl")].splitlines()) == 8


def test_submitted_round_running():
    for status, running in (
        ("InProgress", True),
        ("Stopping", True),
        ("Completed", False),
        ("Failed", False),
        ("Stopped", False),
        (None, False),
    ):
        assert R.SubmittedRound(job={"job_status": status}).running is running


# ---- the corpus run ----------------------------------------------------------------------------


def test_corpus_run_writes_the_deliverable_and_the_side_files(proj, monkeypatch):
    fake = _Fake().install(monkeypatch)
    Path(proj.root, "review.jsonl").write_text("{}\n")
    plan, sub, outs = _round(proj.corpus_kw(), fake, run_log_step="corpus", run_log_iteration=2)
    assert plan.models == [MODEL_A, MODEL_B, MODEL_C] and plan.dataset_name == "support"
    assert fake.files == [(proj.corpus, "s3://b/p/run-run-1/corpus/input/corpus.jsonl")]
    assert fake.checks == [["support", "support-review"]]
    assert fake.reads[0]["names"] == R.CORPUS_ARTIFACTS
    # the gold is the test split, prefixed ids only for rows with none; a corpus run sends a target
    assert plan.document["GenerationConfig"]["DatasetOptions"]["Config"]["Scoring"] == {
        "Target": 0.9
    }
    root = proj.root
    deliverable = json.loads(outs.texts[os.path.join(root, "labeled_dataset.json")])
    assert list(deliverable)[:4] == [
        "dataset_name",
        "dataset_arn",
        "review_dataset_name",
        "review_dataset_arn",
    ]
    assert deliverable["label_field"] == "gt_label" and deliverable["rows"] == 10
    assert os.path.join(root, "labeling_summary.json") in outs.texts
    assert os.path.join(root, "held_out_report.json") in outs.texts
    assert list(outs.copies) == [os.path.join(root, "review.model_output.jsonl")]
    assert outs.removes[-1] == os.path.join(root, "review.jsonl")
    assert any(
        w.startswith("NOTE: no juror check: the job routed no voted rows") for w in outs.warnings
    )
    assert outs.record.artifact["status"] == "labeled"
    assert (outs.record.artifact["step"], outs.record.artifact["iteration"]) == ("corpus", 2)
    s = R.round_summary(outs, run_log_entry="artifact-2")
    keys = list(s)
    assert keys[-3:] == ["jury_check", "note", "deliverable"]
    assert keys.index("run_log_entry") == keys.index("jury_check") - 1
    assert s["failed_rows"] == 1 and "null prediction" in s["note"]


@pytest.mark.parametrize("with_report", [True, False], ids=["token-report", "no-token-report"])
def test_corpus_run_logs_the_jobs_tokens(proj, monkeypatch, with_report):
    usage = {
        "aggregate": {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
        "per_model": [{"region": "us-west-2", "model_id": MODEL_A, "input_tokens": 120}],
    }
    fake = _Fake(token_usage=usage if with_report else None).install(monkeypatch)
    _, _, outs = _round(proj.corpus_kw(), fake)
    assert outs.run_log_error is None and outs.record.artifact["status"] == "labeled"
    (job,) = outs.record.jobs
    got = (job["tokens"], job["per_model"], job["token_usage_report"])
    if with_report:
        assert got == (
            usage["aggregate"],
            usage["per_model"],
            "s3://b/out/token_usage_report.json",
        )
    else:
        assert got == (None, None, None)
    assert "cost_usd" not in job


def test_corpus_run_dataset_names(proj, monkeypatch):
    fake = _Fake(existing={"support"}).install(monkeypatch)
    plan = R.prepare_round(**proj.corpus_kw())
    with pytest.raises(
        DataPreparerOperatorError, match=r"already registered: support \(version 1.0.0"
    ):
        R.submit_round(plan, **_shim(plan))
    assert fake.uploads == {} and fake.submits == []
    plan = R.prepare_round(**proj.corpus_kw(append=True))
    assert R.submit_round(plan, **_shim(plan)).job["job_status"] == "Completed"

    def boom(names, region, hub_name=None):
        raise RuntimeError("denied")

    monkeypatch.setattr(register, "existing_datasets", boom)
    plan = R.prepare_round(**proj.corpus_kw(run_id="run-2"))
    with pytest.raises(
        DataPreparerOperatorError, match=r"could not check .*\(RuntimeError: denied\)"
    ):
        R.submit_round(plan, **_shim(plan))


def test_no_region_resolves_before_the_dataset_name_check(proj, monkeypatch):
    # region=None resolves to the ambient default region at prepare_round; it never reaches
    # existing_datasets or the hub name (AiRegistry-None-<account> names no hub).
    import boto3

    real_existing = register.existing_datasets
    fake = _Fake().install(monkeypatch)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    monkeypatch.delenv("AWS_REGION", raising=False)
    seen = []

    class _SM:
        def describe_hub_content(self, **kw):
            raise RuntimeError("ResourceNotFound")

    class _STS:
        def get_caller_identity(self):
            return {"Account": "123456789012"}

    def hub_name(account_id, region):
        seen.append(("hub", region))
        return "H"

    def existing(names, region, hub_name=None):
        seen.append(("check", region))
        return real_existing(names, region, hub_name)

    monkeypatch.setattr(register, "_sm_client", lambda region: _SM())
    monkeypatch.setattr(boto3, "client", lambda svc, region_name=None: _STS())
    monkeypatch.setattr(register, "ai_registry_hub_name", hub_name)
    monkeypatch.setattr(register, "existing_datasets", existing)
    plan = R.prepare_round(**proj.corpus_kw(region=None))
    assert plan.region == "eu-west-1" and plan.invocation["region"] == "eu-west-1"
    R.submit_round(plan, **_shim(plan))
    assert seen == [("check", "eu-west-1"), ("hub", "eu-west-1")]
    assert fake.submits[0]["region"] == "eu-west-1"
    monkeypatch.delenv("AWS_DEFAULT_REGION")
    monkeypatch.setattr(boto3.session.Session, "region_name", None)
    assert R.prepare_round(**proj.corpus_kw(region=None)).region == "us-west-2"
    assert _s3.resolve_region("ap-south-1") == "ap-south-1"


def test_plan_to_json_leaves_out_the_customer_content(proj, monkeypatch):
    _Fake().install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw(demos=proj.dev, demos_per_class=1))
    js = plan.to_json()
    assert set(R.RoundPlan.CUSTOMER_CONTENT_FIELDS).isdisjoint(js)
    # no row, demo or spec text survives anywhere else in the dict
    text = json.dumps(js)
    assert "dev row" not in text and "topic A" not in text
    assert js["run_id"] == "run-1" and js["request_sha256"] == plan.request_sha256
    # the attributes still carry them for submit_round
    assert plan.spec_text == SPEC and plan.gold_rows and plan.gold_text and plan.demos_text
    assert plan.input_rows_text and plan.request_text


def test_frozen_split_test_reads_are_events(tmp_path, monkeypatch):
    proj = _Proj(tmp_path, freeze=True)
    _Fake().install(monkeypatch)
    plan = R.prepare_round(**proj.corpus_kw())
    (ev,) = plan.events
    assert (ev["kind"], ev["step"], ev["status"], ev["rows"]) == (
        "analysis",
        "certificate",
        "test-read",
        6,
    )
    assert ev["file"] == os.path.abspath(proj.test)
    part = _jsonl(
        tmp_path / "work" / "part.jsonl",
        [json.loads(x) for x in Path(proj.test).read_text().splitlines()[:3]],
    )
    with pytest.raises(DataPreparerOperatorError, match="--eval leaves out 3 row"):
        R.prepare_round(**proj.corpus_kw(eval_data=part))
    bad = _jsonl(
        tmp_path / "work" / "bad.jsonl", [{"id": "t0", "text": "test row 0", "gt_label": "b"}]
    )
    with pytest.raises(
        DataPreparerOperatorError, match=r"^split guard: labeling-dev: .* holds 1 test row"
    ):
        R.prepare_round(**proj.dev_kw(input_data=bad, eval_data=bad))


def test_unfrozen_split_is_noted(proj, monkeypatch):
    plan = R.prepare_round(**proj.dev_kw())
    assert plan.warnings[0].startswith("WARNING: the project's splits/ has no split_state.json")


def test_refusal_after_the_golden_check_carries_its_reads(proj, monkeypatch):
    event = {
        "kind": "analysis",
        "step": "certificate",
        "iteration": 0,
        "status": "test-read",
        "rows": 6,
    }
    monkeypatch.setattr(
        R, "check_golden_review", lambda m, p, rows: ({"golden_rows": 6}, "NOTE: x", [event])
    )
    with pytest.raises(R.RoundRefused) as info:
        R.prepare_round(**proj.corpus_kw(label_set='["x", "y"]'))
    assert info.value.events == [event] and "Respell the gold" in str(info.value)
    assert "NOTE: x" in info.value.warnings
    assert isinstance(info.value, DataPreparerOperatorError)


def _reviewed_copy(proj):
    """A golden-row review of the test split: route, a person relabels t1, apply."""
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.review import golden as G

    routed = _jsonl(
        Path(proj.root, "audit", "routed.jsonl"), [{"id": "t1", "checks": ["keyword_rules"]}]
    )
    out_dir = os.path.join(proj.root, "golden_review")
    res = G.route(proj.test, routed, out_dir, ["text"], project_dir=proj.root)
    os.makedirs(out_dir, exist_ok=True)
    manifest = os.path.join(out_dir, G.MANIFEST_FILE)
    Path(manifest).write_text(G.manifest_text(res.manifest))
    export = _jsonl(
        Path(proj.root, "export.jsonl"),
        [{"record_id": "t1", "corrected_completion": "b", "annotator": "alice"}],
    )
    res = G.apply(
        manifest,
        export,
        export_id_field="record_id",
        export_label_field="corrected_completion",
        project_dir=proj.root,
    )
    Path(res.reviewed_path).write_text(res.reviewed_text)
    Path(manifest).write_text(G.manifest_text(res.manifest))
    return manifest, res.reviewed_path, routed


def test_golden_review_check(tmp_path):
    proj = _Proj(tmp_path, freeze=True)
    manifest, reviewed, routed = _reviewed_copy(proj)
    plan = R.prepare_round(**proj.corpus_kw(golden_review=manifest, eval_data=reviewed))
    assert plan.golden_check == {"golden_rows": 6, "changed": 1, "confirmed": 0, "unresolved": 0}
    assert any(w.startswith("NOTE: golden rows reviewed: 1 row(s)") for w in plan.warnings)
    # the check's read of test.jsonl, then the guard's read of the reviewed copy
    assert [(e["step"], e["file"]) for e in plan.events] == [
        ("certificate", os.path.abspath(proj.test)),
        ("certificate", os.path.abspath(reviewed)),
    ]
    # a check refused after it read the test split hands that read back
    Path(routed).write_text(Path(routed).read_text().replace("keyword_rules", "kw"))
    with pytest.raises(R.RoundRefused, match="routed.jsonl is missing or changed") as info:
        R.prepare_round(**proj.corpus_kw(golden_review=manifest, eval_data=reviewed))
    assert [e["file"] for e in info.value.events] == [os.path.abspath(proj.test)]
    # a reviewed copy without its manifest is refused (in a project with no frozen split, where
    # the split guard's every-test-row check does not come first)
    os.makedirs(tmp_path / "other")
    other = _Proj(tmp_path / "other")
    copy = _jsonl(
        tmp_path / "other" / "copy.jsonl",
        [json.loads(x) for x in Path(reviewed).read_text().splitlines()],
    )
    with pytest.raises(DataPreparerOperatorError, match="is a golden_review.py reviewed copy"):
        R.prepare_round(**other.corpus_kw(eval_data=copy))


def test_notes_before_a_refusal_ride_on_it(proj):
    with pytest.raises(R.RoundRefused) as info:
        R.prepare_round(**proj.dev_kw(eval_data=None, label_set='["a", "b", "zzz"]'))
    assert str(info.value).startswith("no labeled seed") and info.value.events == []
    assert info.value.warnings[0].startswith("WARNING: the project's splits/ has no split_state")
    assert info.value.warnings[-1].startswith("WARNING: label(s) zzz from --label-set")
    with pytest.raises(DataPreparerOperatorError) as plain:
        R.prepare_round(**proj.dev_kw(s3_prefix=None))
    assert type(plain.value) is DataPreparerOperatorError  # nothing noted yet


# ---- refusals before anything is uploaded --------------------------------------------------------


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(s3_prefix=None), "^set --s3-prefix"),
        (dict(s3_prefix="b/p"), "must be an s3://bucket/prefix URI"),
        (dict(stage="!!"), "--stage must contain a letter or digit"),
        (dict(review_dataset_name="r"), "which is the corpus run: pass --stage corpus"),
        (dict(target=0.9), r"--target \(Scoring.Target\) certifies the corpus run"),
        (dict(golden_review="g.json"), "--golden-review checks the corpus run"),
        (dict(text_fields=" , "), "--text-fields names at least one input field"),
        (dict(text_fields="text,title"), "--text-fields title not on the first row"),
        (dict(run_id="a.b"), "must be letters, digits and hyphens"),
        (dict(optimizer="{nope", stage="optimize"), r"--optimizer is not JSON"),
        (dict(recalibration_fit="v.jsonl"), "go together"),
        (dict(spec="/nope/spec.md"), "cannot read --spec"),
        (
            dict(confidence_method="verbalized", text_fields="text,confidence_missing"),
            "writes that row field",
        ),
        (dict(eval_data=None, demos=None), "^no labeled seed"),
        (dict(input_data="x.ref.json"), "cannot read corpus.ref.json pointer"),
        (
            dict(task="summarization", graders=MODEL_B, label_field="gt_label"),
            "labeling request refused before anything",
        ),
    ],
)
def test_prepare_refusals(proj, change, match):
    with pytest.raises(DataPreparerOperatorError, match=match):
        R.prepare_round(**proj.dev_kw(**change))


def test_corpus_refusals(proj):
    with pytest.raises(DataPreparerOperatorError, match="the corpus run downloads no labels"):
        R.prepare_round(**proj.corpus_kw(out=os.path.join(proj.root, "labels.jsonl")))
    with pytest.raises(DataPreparerOperatorError, match="--dataset-name 'bad_name' must be"):
        R.prepare_round(**proj.corpus_kw(dataset_name="bad_name"))
    with pytest.raises(DataPreparerOperatorError, match="--golden-review needs a local --eval"):
        R.prepare_round(**proj.corpus_kw(golden_review="g.json", eval_data="s3://b/g.jsonl"))


def test_no_seed_confirmed_and_remote_gold(proj):
    plan = R.prepare_round(**proj.dev_kw(eval_data=None, confirm_no_seed=True))
    assert plan.seed_evidence is None and any(
        "WARNING: no labeled seed" in w for w in plan.warnings
    )
    plan = R.prepare_round(**proj.dev_kw(eval_data="s3://b/gold.jsonl"))
    assert plan.eval_uri == "s3://b/gold.jsonl" and plan.gold_text is None
    assert any(w.startswith("NOTE: --eval is an s3:// object") for w in plan.warnings)
    plan = R.prepare_round(**proj.dev_kw(eval_data=_arn("gold")))
    assert plan.eval_arn == _arn("gold")


def test_one_mixed_file_is_never_offered_for_download(proj, monkeypatch):
    # --eval naming the --input object itself: the gold is the corpus, so the note says the
    # job picks the rows with a gold value and never suggests downloading it.
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import (
        inputs as inspect_input,
    )

    uri = "s3://b/mixed.jsonl"
    monkeypatch.setattr(
        inspect_input,
        "read_first_row",
        lambda ref, region=None: ({"id": 0, "text": "t", "gt_label": "a"}, 40, 4000, ref),
    )
    plan = R.prepare_round(**proj.corpus_kw(input_data=uri, eval_data=uri, label_field="gt_label"))
    assert plan.eval_uri == uri and plan.input_s3 == uri and plan.gold_text is None
    (note,) = [w for w in plan.warnings if w.startswith("NOTE: --eval is")]
    assert note.startswith("NOTE: --eval is the --input itself")
    assert "DOWNLOAD" not in note and "never downloaded" in note
    plan = R.prepare_round(
        **proj.corpus_kw(input_data=uri, eval_data="s3://b/gold.jsonl", label_field="gt_label")
    )
    assert any("DOWNLOAD = True" in w for w in plan.warnings)


def test_the_row_estimate_warns_over_the_cap_and_near_it(proj, monkeypatch):
    # finding #2: the estimate is size over the mean row length of the first 64 KB; a
    # corpus between half the cap and the cap is said to be near it, since later rows can be shorter.
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import (
        inputs as inspect_input,
    )

    uri = "s3://b/corpus.jsonl"
    cap = LR.MAX_LABELING_ROWS
    for rows, said in (
        (cap + 1, "refuses a larger file at load"),
        (cap // 2 + 1, f"between {cap // 2:,} and the {cap:,}-row cap"),
    ):
        monkeypatch.setattr(
            inspect_input,
            "read_first_row",
            lambda ref, region=None, n=rows: ({"id": 0, "text": "t"}, 10.0, 10 * n, ref),
        )
        plan = R.prepare_round(**proj.corpus_kw(input_data=uri))
        (w,) = [w for w in plan.warnings if "rows by size" in w and "--eval has" not in w]
        assert f"about {rows:,} rows by size" in w and said in w
        assert "mean row length" in w and "first 64 KB" in w
    monkeypatch.setattr(
        inspect_input,
        "read_first_row",
        lambda ref, region=None: ({"id": 0, "text": "t"}, 10.0, 10 * (cap // 2), ref),
    )
    plan = R.prepare_round(**proj.corpus_kw(input_data=uri))
    assert not [w for w in plan.warnings if "rows by size" in w and "--eval has" not in w]


# ---- can the gold certify the target ------------------------------------------------------------


def _gold_file(proj, n):
    return _jsonl(
        os.path.join(proj.root, "gold", f"gold_{n}.jsonl"),
        [
            {"id": f"g{i}", "text": f"gold row {i}", "gt_label": "a" if i % 2 else "b"}
            for i in range(n)
        ],
    )


def _gold_size_notes(plan):
    return [w for w in plan.warnings if "gold rows" in w and w.startswith("WARNING:")]


def test_certify_rows_matches_the_job():
    # The all-right minimums are the container's spot_check_size.
    assert {t: R.certify_rows(t) for t in (0.85, 0.90, 0.95, 0.96, 0.97, 0.98, 0.99)} == {
        0.85: 19,
        0.90: 29,
        0.95: 59,
        0.96: 74,
        0.97: 99,
        0.98: 149,
        0.99: 299,
    }
    job = importlib.import_module("sagemaker.ai_registry.data_preparer.auto_labeling.operators.job")
    assert "certify_rows" in job.__all__ and job.certify_rows is R.certify_rows


def _reference_certify_rows(target, alpha=0.05):
    """The smallest n whose all-right one-sided Clopper-Pearson bound reaches ``target``."""
    n = 1
    while alpha ** (1.0 / n) < target:
        n += 1
    return n


def test_certify_rows_matches_clopper_pearson_on_every_target():
    targets = [i / 10000 for i in range(8500, 9901)]  # 0.85 to 0.99 in steps of 0.0001
    assert len(targets) == 1401
    mismatches = [
        (t, R.certify_rows(t), _reference_certify_rows(t))
        for t in targets
        if R.certify_rows(t) != _reference_certify_rows(t)
    ]
    assert mismatches == []


@pytest.mark.parametrize(
    "target, alpha",
    [
        (0.0, 0.05),
        (1.0, 0.05),
        (-0.1, 0.05),
        (1.5, 0.05),
        (float("nan"), 0.05),
        (float("inf"), 0.05),
        (True, 0.05),
        (False, 0.05),
        ("0.9", 0.05),
        (None, 0.05),
        (0.95, 0.0),
        (0.95, 1.0),
        (0.95, 1.5),
        (0.95, float("nan")),
        (0.95, True),
        (0.95, "0.05"),
    ],
)
def test_certify_rows_refuses_out_of_range(target, alpha):
    with pytest.raises(ValueError, match="must be a number between 0 and 1"):
        R.certify_rows(target, alpha)


def test_gold_too_small_for_the_target_warns_before_upload(proj):
    plan = R.prepare_round(**proj.corpus_kw(eval_data=_gold_file(proj, 58), target=0.95))
    assert _gold_size_notes(plan) == [
        "WARNING: 58 gold rows can't certify target 0.95 even if every row is right (it "
        "needs 59); the job would certify nothing and route every row to review. Add test "
        "rows, lower TARGET, or omit TARGET to route on the 0.85 bar with no promise."
    ]
    # 59 can certify when every row is right: only the wide-bound note is left.
    plan = R.prepare_round(**proj.corpus_kw(eval_data=_gold_file(proj, 59), target=0.95))
    assert _gold_size_notes(plan) == [
        "WARNING: a target of 0.95 with 59 gold rows (under 100) gives a wide bound."
    ]


def test_under_fifty_is_the_floor_at_a_low_target(proj):
    # At 0.90 the bound needs 29, but under 50 the job certifies nothing either way, so 28
    # and 29 get the same under-50 warning and neither names 29.
    under_50 = (
        "WARNING: {} gold rows; under 50 the job certifies nothing (NotCertified, "
        "insufficient_eval_rows) and routes every row to review. Add test rows, or omit "
        "TARGET to route on the 0.85 bar with no promise."
    )
    for n in (28, 29, 49):
        plan = R.prepare_round(**proj.corpus_kw(eval_data=_gold_file(proj, n), target=0.9))
        assert _gold_size_notes(plan) == [under_50.format(n)]
    plan = R.prepare_round(**proj.corpus_kw(eval_data=_gold_file(proj, 50), target=0.9))
    assert _gold_size_notes(plan) == []


def test_under_fifty_at_a_high_target_keeps_the_reason(proj):
    # Under 50 the job reports insufficient_eval_rows whatever the target, so the under-50
    # reason stays first; at 0.95 it adds the rows the bound needs and the wide-bound note.
    for n in (6, 40):
        plan = R.prepare_round(**proj.corpus_kw(eval_data=_gold_file(proj, n), target=0.95))
        assert _gold_size_notes(plan) == [
            f"WARNING: {n} gold rows; under 50 the job certifies nothing (NotCertified, "
            "insufficient_eval_rows) and routes every row to review. Add test rows, or omit "
            "TARGET to route on the 0.85 bar with no promise. Target 0.95 needs 59 gold rows "
            "even if every row is right.",
            f"WARNING: a target of 0.95 with {n} gold rows (under 100) gives a wide bound.",
        ]


def _within(seconds, fn):
    """Run ``fn`` in a thread; fail if it is still running after ``seconds``."""
    box = {}

    def run():
        try:
            box["value"] = fn()
        except Exception as err:  # pylint: disable=broad-except
            box["error"] = err

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"still running after {seconds}s"
    return box


_RANGE = "; a lower target means labels with no accuracy promise (send no --target)"


@pytest.mark.parametrize(
    "target, refusal",
    [
        (1.0, "Scoring.Target must be between 0.85 and 0.99, got 1.0" + _RANGE),
        (1.5, "Scoring.Target must be between 0.85 and 0.99, got 1.5" + _RANGE),
        (True, "Scoring.Target must be a number"),
        ("0.9", "Scoring.Target must be a number"),
    ],
)
@pytest.mark.parametrize("n", [6, 60])
def test_out_of_range_target_is_refused_not_hung(proj, n, target, refusal):
    # The gold-size check skips a target the request check refuses, so the round ends with
    # that refusal (before any upload) instead of searching forever for rows that certify 1.0.
    assert _within(5, lambda: R._gold_size_warnings(n, target)) == {"value": []}
    gold = _gold_file(proj, n)
    box = _within(30, lambda: R.prepare_round(**proj.corpus_kw(eval_data=gold, target=target)))
    assert isinstance(box.get("error"), R.RoundRefused)
    assert str(box["error"]) == f"labeling request refused before anything was uploaded: {refusal}"


def test_no_target_no_gold_size_warning(proj):
    # With no target the job routes on the 0.85 bar and promises nothing.
    for n in (10, 58):
        plan = R.prepare_round(**proj.corpus_kw(eval_data=_gold_file(proj, n), target=None))
        assert _gold_size_notes(plan) == []
        assert not any("certif" in w for w in plan.warnings if w.startswith("WARNING:"))


def test_remote_gold_keeps_its_note(proj):
    plan = R.prepare_round(**proj.corpus_kw(eval_data="s3://b/gold.jsonl", target=0.95))
    assert _gold_size_notes(plan) == []
    assert (
        "NOTE: --eval is an s3:// object, so the gold is not checked here (demos among the "
        "gold rows, fewer than 50 gold rows, rows with no text field or no id, labels "
        "outside the label set). The gold is seed-sized: to check it, download it with the "
        "hub_ops resolve action (REF = <it>, OUT = <proj>/work/gold.jsonl, DOWNLOAD = True) "
        "and pass that file."
    ) in plan.warnings


# ---- the options -------------------------------------------------------------------------------


def test_optimizer_tags_the_gold(tmp_path, monkeypatch):
    proj = _Proj(tmp_path, freeze=True)
    both = _jsonl(
        tmp_path / "work" / "devval.jsonl",
        [json.loads(x) for f in (proj.dev, proj.val) for x in Path(f).read_text().splitlines()],
    )
    fake = _Fake().install(monkeypatch)
    plan, _, outs = _round(
        proj.dev_kw(
            stage="optimize", input_data=both, eval_data=both, optimizer='{"Mode": "protegi"}'
        ),
        fake,
    )
    assert {g["optimizer_split"] for g in plan.gold_rows} == {"dev", "val"}
    assert (
        plan.option_fields == ["Optimizer"]
        and plan.invocation["optimizer"] == '{"Mode": "protegi"}'
    )
    pick = R.round_summary(outs)["optimizer_pick"]
    assert pick["path"].endswith("spec.md") and len(pick["sha256"]) == 64
    assert any(k.endswith("pick.json") for k in outs.texts)
    with pytest.raises(DataPreparerOperatorError, match="pass --stage optimize, not --stage dev"):
        R.prepare_round(**proj.dev_kw(input_data=both, eval_data=both, optimizer="{}"))


def test_recalibration_fit_rows_ride_in_the_gold(tmp_path, monkeypatch):
    proj = _Proj(tmp_path, freeze=True)
    kw = proj.corpus_kw(
        confidence_method="verbalized", confidence_recalibration="platt", recalibration_fit=proj.val
    )
    plan = R.prepare_round(**kw)
    fit = [g for g in plan.gold_rows if g.get("recalibration_fit")]
    assert sorted(g["id"] for g in fit) == ["v0", "v1", "v2", "v3"] and plan.n_fit == 4
    assert plan.models == [MODEL_A]  # verbalized labels with one model
    assert any("--jury-models is ignored" in w for w in plan.warnings)
    # a fit row that is a corpus row stops the run
    _jsonl(proj.corpus, [{"id": "v2", "text": "val row 2"}])
    with pytest.raises(
        DataPreparerOperatorError, match="1 fit row.* are corpus rows .*ids are in --input"
    ):
        R.prepare_round(**kw)
    with pytest.raises(DataPreparerOperatorError, match="runs on the corpus run only"):
        R.prepare_round(**dict(kw, target=None))


def test_fit_rows_in_corpus_people_labeled(tmp_path):
    rows = [{"id": "v1", "provenance": "human_verified"}, {"id": "v2"}]
    hit, why = R.fit_rows_in_corpus("s3://b/c.jsonl", rows, {"v1", "v2"})
    assert hit == {"v1"} and "provenance human_verified/spot_checked" in why
    assert R.fit_rows_in_corpus("s3://b/c.jsonl", [{"id": "v2"}], {"v2"}) == (set(), None)


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(optimizer="{}", input_data="s3://b/x"), "--optimizer needs a local --input"),
        (
            dict(
                stage="corpus",
                routing=True,
                target=0.9,
                recalibration_fit="f",
                confidence_recalibration="platt",
                eval_data="s3://b/g",
            ),
            "--recalibration-fit needs a local --eval",
        ),
    ],
)
def test_check_option_flags(kw, match):
    args = dict(
        stage="optimize",
        routing=False,
        input_data="x",
        eval_data=None,
        optimizer=None,
        recalibration_fit=None,
        confidence_recalibration=None,
        target=None,
    )
    args.update(kw)
    with pytest.raises(DataPreparerOperatorError, match=match):
        R.check_option_flags(**args)


def test_split_reads(proj):
    reads = R.split_reads(
        stage="dev",
        is_corpus=False,
        local_input=True,
        input_data=proj.dev,
        eval_data=proj.dev,
        demos=proj.dev,
    )
    assert reads == [
        (proj.dev, "demos", {"dev"}),
        (proj.dev, "labeling-dev", {"dev"}),
        (proj.dev, "labeling-dev", {"dev"}),
    ]
    reads = R.split_reads(
        stage="corpus",
        is_corpus=True,
        local_input=True,
        input_data=proj.corpus,
        eval_data=proj.test,
        demos=None,
    )
    assert reads == [(proj.test, "certificate", {"test"})]
    reads = R.split_reads(
        stage="ab-val",
        is_corpus=False,
        local_input=False,
        input_data="s3://x",
        eval_data=proj.val,
        demos="missing.jsonl",
    )
    assert reads == [(proj.val, "labeling-ab-val", {"dev", "val"})]


def test_resolve_task(proj, monkeypatch):
    warnings = []
    assert R.resolve_task("ner", proj.spec, None, warnings) == "ner" and warnings == []
    assert R.resolve_task(None, proj.spec, proj.dev, warnings) == "classification"
    assert warnings[0].startswith("[task-detector] task=classification")
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import (
        task as detect_task,
    )

    monkeypatch.setattr(
        detect_task,
        "detect",
        lambda spec, rows: detect_task.TaskDetection(
            task="qa", confidence=0.3, reason="r", signals={}, decision="ask"
        ),
    )
    with pytest.raises(
        DataPreparerOperatorError, match=r"low-confidence \(decision=ask, task='qa'"
    ):
        R.resolve_task(None, None, None, [])


def test_optimizer_config_and_default_run_id():
    assert R.optimizer_config(None) is None and R.optimizer_config('{"Mode": "x"}') == {"Mode": "x"}
    assert re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{8}", R.default_run_id())


# ---- submission outcomes ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error, match, dropped",
    [
        (
            J.OptionRefused("Optimizer bad"),
            "^CreateJob refused the dev request; the service says: Optimizer bad\n",
            True,
        ),
        (J.CreateJobRefused("nope"), "^nope$", True),
        (J.LabelingBackendUnavailable("HALT"), "^HALT$", True),
        (
            J.JobWaitError("could not describe"),
            r"^SDG labeling job \(dev\) did not complete: could not",
            False,
        ),
        (RuntimeError("timeout"), r"^SDG labeling job \(dev\) did not complete: timeout", False),
    ],
)
def test_submit_refusals(proj, monkeypatch, error, match, dropped):
    _Fake(submit_error=error).install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw(confidence_method="stated"))
    with pytest.raises(DataPreparerOperatorError, match=match):
        R.submit_round(plan, **_shim(plan))
    assert Path(plan.job_record_path).exists() is not dropped


def test_submit_other_errors_propagate(proj, monkeypatch):
    _Fake(submit_error=ValueError("AccessDenied")).install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw())
    with pytest.raises(ValueError, match="AccessDenied"):
        R.submit_round(plan)


@pytest.mark.parametrize(
    "reason,expect",
    [
        ("Labeling input error: no Label Set", r"own report gives the reason: Labeling input"),
        (None, r"Read the job's CloudWatch log for the container's message"),
    ],
)
def test_generic_failed_job_reads_the_report(proj, monkeypatch, reason, expect):
    _Fake(job_status="Failed").install(monkeypatch)
    generic = "ClientError: The job failed due to invalid input or configuration."
    plan = R.prepare_round(**proj.dev_kw())
    real = J.submit_labeling_job
    monkeypatch.setattr(
        J, "submit_labeling_job", lambda doc, **kw: dict(real(doc, **kw), failure_reason=generic)
    )
    seen = []
    monkeypatch.setattr(
        J, "container_error_message", lambda uri, region, name=None: seen.append(uri) or reason
    )
    with pytest.raises(DataPreparerOperatorError, match=expect):
        R.submit_round(plan, **_shim(plan))
    assert len(seen) == 1


def test_failed_job_and_oversized_spec(proj, monkeypatch):
    _Fake(job_status="Failed").install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw())
    with pytest.raises(
        DataPreparerOperatorError, match=r"ended Failed: boom\. Read the job's CloudWatch"
    ):
        R.submit_round(plan, **_shim(plan))
    Path(proj.spec).write_text(SPEC + "x" * (LR.MAX_SPEC_BYTES + 1))
    plan = R.prepare_round(**proj.dev_kw(run_id="run-2"))
    with pytest.raises(
        DataPreparerOperatorError, match="DatasetSpecification.SpecS3Uri .* is too big"
    ):
        R.submit_round(plan, **_shim(plan))


# ---- reading the result -------------------------------------------------------------------------


def test_read_errors(proj, monkeypatch):
    fake = _Fake().install(monkeypatch)
    plan = R.prepare_round(**proj.dev_kw())
    job = R.submit_round(plan, **_shim(plan)).job

    def unreadable(**kw):
        raise FileNotFoundError("no index")

    monkeypatch.setattr(J, "read_job_results", unreadable)
    with pytest.raises(
        DataPreparerOperatorError,
        match="completed but its labeling result could not be read: no index",
    ):
        R.read_round(plan, job)

    def no_labels(**kw):
        res = fake.read(**kw)
        res["artifact_uris"].pop("Labels")
        return res

    monkeypatch.setattr(J, "read_job_results", no_labels)
    with pytest.raises(DataPreparerOperatorError, match="names no labels file"):
        R.read_round(plan, job)


def test_record_failure_is_reported_not_raised(proj, monkeypatch):
    fake = _Fake().install(monkeypatch)

    def broken(**kw):
        raise KeyError("x")

    monkeypatch.setattr(R, "build_job_manifest", broken)
    _, _, outs = _round(proj.dev_kw(), fake)
    assert outs.record is None and outs.run_log_error == "KeyError: 'x'"
    assert R.round_summary(outs)["run_log_error"] == "KeyError: 'x'"


def test_job_summary_warnings(proj, monkeypatch):
    summary = {
        "Status": "Partial",
        "RowsMissing": 2,
        "RowsLabeled": 8,
        "Warnings": ["w1"],
        "ConfidenceMethod": "stated",
        "StatedConfidenceMissing": 4,
        "JurorModelIds": [MODEL_A],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(proj.dev_kw(confidence_method="stated"), fake)
    assert outs.warnings[-2].startswith("WARNING: the job is Partial: 2 row(s)")
    assert outs.warnings[-1] == "WARNING (job): w1"
    assert any("STATED CONFIDENCE MISSING on 4/8 rows" in w for w in outs.warnings)
    s = R.round_summary(outs)
    assert s["confidence_method"] == "stated" and s["stated_confidence_missing_rate"] == 0.5


def test_juror_failed_rows_reach_the_summary_and_the_job_card(proj, monkeypatch):
    # [Jury missing votes] the job's RowsJurorFailed / RowsJurorFailedShare were read from
    # a fixed key list that did not name them, so they were dropped.
    summary = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "RowsJurorFailed": 3,
        "RowsJurorFailedShare": 0.3,
        "Warnings": [],
        "JurorModelIds": [MODEL_A],
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(proj.dev_kw(), fake)
    s = R.round_summary(outs)
    assert (s["rows_juror_failed"], s["rows_juror_failed_share"]) == (3, 0.3)
    (card,) = outs.record.jobs
    assert (card["rows_juror_failed"], card["rows_juror_failed_share"]) == (3, 0.3)
    assert outs.record.artifact["job_summary"]["RowsJurorFailed"] == 3


def test_juror_failed_rows_are_none_without_a_vote(proj, monkeypatch):
    fake = _Fake().install(monkeypatch)
    _, _, outs = _round(proj.dev_kw(), fake)
    assert R.round_summary(outs).get("rows_juror_failed") is None
    assert outs.record.jobs[0]["rows_juror_failed"] is None


@pytest.mark.parametrize(
    "count,share",
    # (0, None): the count is an int but no corpus row was labeled, so the share is None.
    # One JurorModelIds entry with an int count: a single-model resample run reports it.
    [(0, 0.0), (0, None), (416, 0.32), (None, None), (1, 1e-06)],
)
def test_juror_failed_values_pass_through_unchanged(proj, monkeypatch, count, share):
    summary = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "Warnings": [],
        "JurorModelIds": [MODEL_A],
        "RowsJurorFailed": count,
        "RowsJurorFailedShare": share,
    }
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(proj.dev_kw(), fake)
    s = R.round_summary(outs)
    card = outs.record.jobs[0]
    assert (s["rows_juror_failed"], s["rows_juror_failed_share"]) == (count, share)
    assert (card["rows_juror_failed"], card["rows_juror_failed_share"]) == (count, share)
    assert type(card["rows_juror_failed"]) is type(count)


def test_juror_failed_keys_absent_on_an_older_job(proj, monkeypatch):
    summary = {"Status": "Certified", "RowsLabeled": 10, "Warnings": [], "JurorModelIds": [MODEL_A]}
    fake = _Fake(summary=summary).install(monkeypatch)
    _, _, outs = _round(proj.dev_kw(), fake)
    assert "RowsJurorFailed" not in outs.record.artifact["job_summary"]
    assert outs.record.jobs[0]["rows_juror_failed"] is None


class _LostBallotFake(_Fake):
    """The corpus run's review side file, with no usable ballot from MODEL_C on any row."""

    def read(self, **kw):
        res = super().read(**kw)
        ballots = [
            {"model": MODEL_A, "label": "a"},
            {"model": MODEL_B, "label": "a"},
            {"model": MODEL_C, "label": None},
        ]
        rows = [
            {
                "id": f"c{i}",
                "pred_field": "label",
                "model_output": {"label": "a", "ballots": ballots},
            }
            for i in range(4)
        ]
        Path(res["files"]["ReviewModelOutput"]).write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        return res


_LOST_BALLOT_WARNING = (
    "4 of 10 rows (40.0%) are missing a juror's ballot (openai.gpt-oss-120b-1:0 on 4); with "
    "one ballot missing, a 3-juror row's agreement is at most 0.6667, under the 0.75 agreement "
    "floor, so these rows cannot be auto-accepted and are routed to review. 4 of the 4 lost "
    "ballots are throttle or capacity errors (ThrottlingException): rerun the job when the "
    "model has more quota, or give it more"
)


def _degraded_round(proj, monkeypatch, **extra):
    summary = {
        "Status": "Certified",
        "RowsLabeled": 10,
        "RowsAccepted": 6,
        "RowsRouted": 4,
        "Warnings": [],
        "JurorModelIds": [MODEL_A, MODEL_B, MODEL_C],
    }
    summary.update(extra)
    fake = _LostBallotFake(summary=summary).install(monkeypatch)
    _, _, outs = _round(proj.corpus_kw(), fake)
    (degraded,) = [w for w in outs.warnings if "JURY DEGRADED" in w]
    assert degraded.startswith(
        f"WARNING: JURY DEGRADED: juror {MODEL_C} cast no usable ballot on 4/4 review rows (100%)"
    )
    return degraded, outs


def test_jury_degraded_keeps_the_old_reason_on_a_job_without_rows_juror_failed(proj, monkeypatch):
    # An older job does not count lost ballots, so the SDK cannot point at a cause.
    degraded, _ = _degraded_round(proj, monkeypatch)
    assert degraded.endswith(
        "The job does not say why a reply was dropped; a model refusal is the usual cause. "
        "Consider another juror."
    )


def test_jury_degraded_points_to_the_jobs_lost_ballot_warning(proj, monkeypatch):
    # The job now counts lost ballots (RowsJurorFailed) and warns with their causes, so
    # the SDK must not say the job gives no reason or guess a refusal.
    degraded, outs = _degraded_round(
        proj,
        monkeypatch,
        RowsJurorFailed=4,
        RowsJurorFailedShare=0.4,
        Warnings=[_LOST_BALLOT_WARNING],
    )
    assert "does not say why" not in degraded and "refusal" not in degraded
    assert "Consider another juror" not in degraded
    assert degraded.endswith(
        "The job's own warning on lost ballots (WARNING (job), below) counts them by cause "
        "(throttle or capacity, access or validation, no span in the input, other) and says "
        "what to do for each."
    )
    assert outs.warnings[-1] == f"WARNING (job): {_LOST_BALLOT_WARNING}"
    assert outs.warnings.index(degraded) < len(outs.warnings) - 1


@pytest.mark.parametrize(
    "count, share, ending",
    [
        # The job counts a reply with no usable answer as a lost ballot too, so 0 means it
        # saw every ballot: the SDK must say the two disagree, not that the job counts 0.
        (
            0,
            0.0,
            "The job counts no row with a lost ballot (rows_juror_failed is 0), so the job and "
            "this check disagree on the ballots, for example a juror's ballots under a model id "
            "other than the one in juror_model_ids; the job log has each juror's replies.",
        ),
        (
            3,
            0.005,
            "The job counts 3 rows with a lost ballot (rows_juror_failed) and its warnings "
            "name no cause; the job log has each lost ballot's error.",
        ),
    ],
    ids=["0", "3"],
)
def test_jury_degraded_names_rows_juror_failed_when_the_job_did_not_warn(
    proj, monkeypatch, count, share, ending
):
    # A job that counts lost ballots but stayed under its warning share (1%): no cause
    # list to point at, and still no claim that the job gives no reason.
    degraded, _ = _degraded_round(
        proj, monkeypatch, RowsJurorFailed=count, RowsJurorFailedShare=share
    )
    assert "does not say why" not in degraded and "refusal" not in degraded
    assert "0 rows with a lost ballot" not in degraded
    assert degraded.endswith(ending)


def test_round_summary_places_the_run_log_entry():
    outs = R.RoundOutputs(summary={"stage": "corpus", "unrefined_spec": True, "deliverable": "d"})
    assert list(R.round_summary(outs, "e1", "E")) == [
        "stage",
        "run_log_entry",
        "run_log_error",
        "unrefined_spec",
        "deliverable",
    ]
    assert list(R.round_summary(R.RoundOutputs(summary={"stage": "dev"}), "e1")) == [
        "stage",
        "run_log_entry",
    ]
    assert R.round_summary(R.RoundOutputs(summary={"stage": "dev"})) == {"stage": "dev"}


class TestRouteRefinementDevFloor:
    """[small dev] route_refinement holds back a refine when the dev evidence is too thin."""

    def _route(self, **kw):
        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as rnd

        base = dict(
            val_accuracy=0.70,
            breakdown={"a": 0.9, "b": 0.5},
            confusion_pairs=[("a", "b", 3)],
            val_counts={"a": 50, "b": 50},
            gate=0.85,
            previous_val_accuracy=None,
            iteration=0,
        )
        base.update(kw)
        return rnd.route_refinement(**base)

    def test_refines_with_enough_dev_rows_or_no_dev_counts(self):
        assert self._route()[0] == "refine"
        assert self._route(dev_counts={"a": 20, "b": 20})[0] == "refine"

    def test_surfaces_when_confused_dev_rows_below_floor(self):
        decision, reason = self._route(dev_counts={"a": 2, "b": 2})
        assert decision == "surface" and "dev rows in the confused classes" in reason

    def test_default_none_matches_no_keyword(self):
        assert self._route() == self._route(dev_counts=None)

    def test_int_class_keys_match_str_confusion_pairs(self):
        decision, _ = self._route(
            breakdown={"0": 0.9, "1": 0.5},
            confusion_pairs=[("0", "1", 3)],
            val_counts={0: 50, 1: 50},
            dev_counts={0: 20, 1: 20},
        )
        assert decision == "refine"

    def test_empty_dev_counts_is_zero_dev_rows(self):
        # Like route_refinement's val_counts, an empty dev_counts means 0 rows.
        decision, reason = self._route(dev_counts={})
        assert decision == "surface" and "only 0 dev rows" in reason

    def test_small_val_confused_rows_still_surface(self):
        # The refactored tail keeps the val confused-rows check after the dev one. With
        # every class at the val floor, it is reached when the confused classes hold no
        # val rows: here c is below the gate in the breakdown but not in val_counts.
        decision, reason = self._route(
            breakdown={"a": 0.9, "b": 0.9, "c": 0.5},
            confusion_pairs=[],
            val_counts={"a": 50, "b": 50},
            dev_counts={"a": 20, "b": 20, "c": 20},
        )
        assert (decision, reason) == (
            "surface",
            "c below gate but only 0 val rows in the confused classes (< 5): too little "
            "signal; label more rows or merge classes",
        )

    def test_a_thin_confused_val_class_surfaces_after_the_dev_check(self):
        # b is below the gate with 2 val rows. With enough dev rows the val check names
        # it; with too few dev rows too, the dev check comes first and its reason wins.
        kw = dict(
            breakdown={"a": 0.9, "b": 0.5, "c": 0.9},
            confusion_pairs=[],
            val_counts={"a": 50, "b": 2, "c": 50},
        )
        assert self._route(**kw, dev_counts={"a": 20, "b": 20, "c": 20}) == (
            "surface",
            "b below gate but only 2 val rows in the confused classes (< 5): too little "
            "signal; label more rows or merge classes",
        )
        decision, reason = self._route(**kw, dev_counts={"a": 20, "b": 2, "c": 20})
        assert decision == "surface" and "only 2 dev rows in the confused classes" in reason


class TestRefinementRoundsDevFloor:
    """[small dev] RefinementRounds passes the dev split's rows per class to route_refinement."""

    # Val is large and a is below the gate, confused with b: with no dev check this refines.
    VAL = dict(accuracy=0.70, breakdown={"a": 0.9, "b": 0.5}, confusion_pairs=[("a", "b", 3)])

    def _first_round(self, tmp_path, monkeypatch, dev_rows, val_rows=None):
        from types import SimpleNamespace

        root = tmp_path / "proj"
        (root / "splits").mkdir(parents=True)
        (root / "labeling_spec.md").write_text(SPEC)
        val = [{"id": f"v{i}", "gt_label": "a" if i % 2 else "b"} for i in range(100)]
        _jsonl(root / "splits" / "val.jsonl", val + list(val_rows or []))
        if dev_rows is not None:
            _jsonl(root / "splits" / "dev.jsonl", dev_rows)

        def fake_round(project_dir, data, *, stage, spec, iteration, **kw):
            scores = self.VAL if stage == "val" else dict(accuracy=0.7)
            return R.RoundResult(
                stage=stage,
                iteration=iteration,
                spec=spec,
                out=os.path.join(project_dir, "work", f"{stage}_pred.jsonl"),
                run_id=f"{stage}-run",
                **scores,
            )

        monkeypatch.setattr(R, "run_labeling_round", fake_round)
        data = SimpleNamespace(task="classification", label_field="gt_label")
        rounds = R.RefinementRounds(
            str(root),
            data,
            spec=str(root / "labeling_spec.md"),
            s3_prefix="s3://b/p/",
            role_arn=ROLE,
            gate=0.85,
        )
        return rounds.run_round()

    @staticmethod
    def _dev(n_a, n_b):
        return [{"id": f"da{i}", "gt_label": "a"} for i in range(n_a)] + [
            {"id": f"db{i}", "gt_label": "b"} for i in range(n_b)
        ]

    def test_holds_a_refine_at_surface_with_too_few_confused_dev_rows(self, tmp_path, monkeypatch):
        # a and b hold 4 dev rows between them, under CONFUSED_VAL_ROWS_TO_REFINE (5).
        assert R.CONFUSED_VAL_ROWS_TO_REFINE == 5
        findings = self._first_round(tmp_path, monkeypatch, self._dev(2, 2))
        assert findings.decision == "surface"
        assert "only 4 dev rows in the confused classes" in findings.decision_reason

    def test_refines_with_enough_dev_rows(self, tmp_path, monkeypatch):
        findings = self._first_round(tmp_path, monkeypatch, self._dev(20, 20))
        assert findings.decision == "refine"
        assert findings.decision_reason == "b below gate; 100 val rows in the confused classes"

    def test_an_empty_dev_split_is_zero_dev_rows(self, tmp_path, monkeypatch):
        findings = self._first_round(tmp_path, monkeypatch, [])
        assert findings.decision == "surface"
        assert "only 0 dev rows" in findings.decision_reason

    def test_a_missing_dev_file_keeps_the_val_only_routing(self, tmp_path, monkeypatch):
        # No splits/dev.jsonl: dev_counts is None, so the routing is the val-only one.
        findings = self._first_round(tmp_path, monkeypatch, None)
        assert findings.decision == "refine"

    def test_holds_a_refine_when_one_confused_class_is_short_on_dev(self, tmp_path, monkeypatch):
        # 23 dev rows in the confused classes pass the sum floor, but a has 3, under
        # MIN_ROWS_PER_CONFUSED_CLASS (5): the per-class floor reaches RefinementRounds.
        findings = self._first_round(tmp_path, monkeypatch, self._dev(3, 20))
        assert findings.decision == "surface"
        assert findings.decision_reason == (
            "b below gate but only 3 dev rows for a (< 5 per confused class): too little dev "
            "evidence to refine from; label more dev rows or merge classes"
        )
        findings = self._first_round(tmp_path / "at_floor", monkeypatch, self._dev(5, 20))
        assert findings.decision == "refine"
        assert R.MIN_ROWS_PER_CONFUSED_CLASS == 5

    def test_a_thin_val_class_outside_the_refinement_still_refines(self, tmp_path, monkeypatch):
        # c takes no part in the a/b refinement, so its 3 val rows do not block it: the
        # per-class val floor covers the confused classes only, and select ranks on the
        # average floor, which 103 rows for 3 classes pass.
        thin = [{"id": f"vc{i}", "gt_label": "c"} for i in range(3)]
        findings = self._first_round(tmp_path, monkeypatch, self._dev(20, 20), thin)
        assert findings.decision == "refine"
        assert findings.decision_reason == "b below gate; 100 val rows in the confused classes"

    def test_val_and_dev_rows_with_no_gold_are_not_a_class(self, tmp_path, monkeypatch):
        # A row with the gold field missing or null counts toward no class, so neither
        # split gains a class None.
        seen = {}
        route = R.route_refinement

        def spy(*args, **kw):
            seen["val"], seen["dev"] = args[3], kw.get("dev_counts")
            return route(*args, **kw)

        monkeypatch.setattr(R, "route_refinement", spy)
        no_gold = [{"id": "vn0", "gt_label": None}, {"id": "vn1"}]
        dev = self._dev(20, 20) + [{"id": "dn0", "gt_label": None}, {"id": "dn1"}]
        findings = self._first_round(tmp_path, monkeypatch, dev, no_gold)
        assert seen == {"val": {"a": 50, "b": 50}, "dev": {"a": 20, "b": 20}}
        assert findings.decision == "refine"


class TestRouteRefinementPerClassDevFloor:
    """[small dev] each confused class needs MIN_ROWS_PER_CONFUSED_CLASS dev rows to refine."""

    # The one-row class: a has 1 dev row, b and c 20 each; a is below the gate and confused
    # with b, so the confused classes hold 21 dev rows between them and the sum floor
    # passes. a has 5 val rows, the val floor, so the val checks pass and the dev floor
    # decides.
    ONE_ROW = dict(
        val_accuracy=0.5,
        breakdown={"a": 0.4, "b": 0.9, "c": 0.9},
        confusion_pairs=[{"gt": "a", "pred": "b", "n": 1}],
        val_counts={"a": 5, "b": 20, "c": 20},
        gate=0.85,
        previous_val_accuracy=None,
        iteration=0,
    )

    def _route(self, **kw):
        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as rnd

        return rnd.route_refinement(**{**self.ONE_ROW, **kw})

    def test_floor_value(self):
        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as rnd

        assert rnd.MIN_ROWS_PER_CONFUSED_CLASS == rnd.VAL_ROWS_PER_CLASS_FLOOR == 5

    def test_one_row_class_is_not_refined(self):
        decision, reason = self._route(dev_counts={"a": 1, "b": 20, "c": 20})
        assert decision == "surface"
        assert reason == (
            "a below gate but only 1 dev row for a (< 5 per confused class): too little dev "
            "evidence to refine from; label more dev rows or merge classes"
        )

    def test_exactly_the_floor_refines(self):
        assert self._route(dev_counts={"a": 5, "b": 20, "c": 20}) == (
            "refine",
            "a below gate; 25 val rows in the confused classes",
        )
        decision, reason = self._route(dev_counts={"a": 4, "b": 20, "c": 20})
        assert decision == "surface" and "only 4 dev rows for a" in reason

    def test_classification_names_every_short_class_fewest_first(self):
        decision, reason = self._route(
            breakdown={"a": 0.4, "b": 0.5, "c": 0.9},
            confusion_pairs=[{"gt": "a", "pred": "b", "n": 1}, {"gt": "b", "pred": "c", "n": 2}],
            dev_counts={"a": 3, "b": 2, "c": 20},
        )
        assert decision == "surface"
        assert "only 2 dev rows for b, 3 dev rows for a (< 5 per confused class)" in reason

    def test_ordinal_int_scores(self):
        # Ordinal counts are keyed by int scores; the job's pairs and breakdown may carry
        # either form, and both name the same class.
        ordinal = dict(
            val_accuracy=0.7,
            breakdown={"1": 0.9, "2": 0.5, "3": 0.9},
            confusion_pairs=[{"gt": 2, "pred": 3, "n": 2}],
            val_counts={1: 20, 2: 20, 3: 20},
        )
        decision, reason = self._route(**ordinal, dev_counts={1: 20, 2: 4, 3: 20})
        assert decision == "surface" and "only 4 dev rows for 2 (< 5 per confused class)" in reason
        assert self._route(**ordinal, dev_counts={1: 20, 2: 5, 3: 20})[0] == "refine"

    def test_a_class_only_in_val_has_zero_dev_rows(self):
        decision, reason = self._route(dev_counts={"b": 20, "c": 20})
        assert decision == "surface" and "only 0 dev rows for a" in reason

    def test_a_prediction_outside_the_label_set_is_not_checked(self):
        decision, _ = self._route(
            confusion_pairs=[{"gt": "a", "pred": "unknown", "n": 1}],
            val_counts={"a": 20, "b": 20, "c": 20},
            dev_counts={"a": 20, "b": 20, "c": 20},
        )
        assert decision == "refine"

    def test_unconfused_small_class_does_not_block(self):
        decision, _ = self._route(
            breakdown={"a": 0.4, "b": 0.9, "c": 0.9},
            val_counts={"a": 20, "b": 20, "c": 20},
            dev_counts={"a": 20, "b": 20, "c": 1},
        )
        assert decision == "refine"

    # route_refinement's output before the per-class floors, for inputs where every
    # class has at least VAL_ROWS_PER_CLASS_FLOOR val rows (or the average check fires):
    # the default (dev_counts=None) must still decide byte for byte the same way.
    @pytest.mark.parametrize(
        "args,expected",
        [
            (
                (0.7, {"a": 0.9, "b": 0.9, "c": 0.5}, [], {"a": 50, "b": 50}, 0.85, None, 0),
                (
                    "surface",
                    "c below gate but only 0 val rows in the confused classes (< 5): "
                    "too little signal; label more rows or merge classes",
                ),
            ),
            (
                (0.9, {"a": 0.9, "b": 0.9}, [], {"a": 10, "b": 10}, 0.85, None, 0),
                ("accept", "val 0.900 >= gate 0.85 and no class below it"),
            ),
            (
                (0.7, {"a": 0.9}, [], {"a": 2, "b": 2}, 0.85, None, 0),
                (
                    "surface",
                    "val has 4 rows for 2 classes (< 5 per class): too noisy to rank "
                    "specs; ship the initial spec, or label more val rows",
                ),
            ),
            (
                (0.7, {"a": 0.5}, [], {"a": 30, "b": 30}, 0.85, 0.75, 2),
                ("stop", "val did not improve (0.750 -> 0.700); ship the best-seen spec"),
            ),
        ],
    )
    def test_no_dev_counts_is_byte_identical_to_before(self, args, expected):
        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as rnd

        assert rnd.route_refinement(*args) == expected
        assert rnd.route_refinement(*args, dev_counts=None) == expected

    # Inputs where one class has fewer than 5 val rows, with the parent commit's output:
    # ("refine", "a below gate; 21 val rows in the confused classes"), ("refine",
    # "2 below gate; 24 val rows in the confused classes"), ("surface", "b below gate
    # but only 2 val rows in the confused classes (< 5): too little signal; ...") and
    # ("refine", "b below gate; 60 val rows in the confused classes"). With or without
    # dev_counts, the first two (a confused class under the val floor) now surface at the
    # per-class val floor, the third keeps the confused-rows reason, and the fourth (the
    # thin class c is not confused) still refines.
    @pytest.mark.parametrize(
        "args,expected",
        [
            (
                (
                    0.5,
                    {"a": 0.4, "b": 0.9, "c": 0.9},
                    [{"gt": "a", "pred": "b", "n": 1}],
                    {"a": 1, "b": 20, "c": 20},
                    0.85,
                    None,
                    0,
                ),
                (
                    "surface",
                    "a below gate but only 1 val row for a (< 5 per confused class): too "
                    "little val evidence to refine from; label more val rows or merge classes",
                ),
            ),
            (
                (
                    0.7,
                    {"1": 0.9, "2": 0.5, "3": 0.9},
                    [{"gt": 2, "pred": 3, "n": 2}],
                    {1: 20, 2: 4, 3: 20},
                    0.85,
                    None,
                    0,
                ),
                (
                    "surface",
                    "2 below gate but only 4 val rows for 2 (< 5 per confused class): too "
                    "little val evidence to refine from; label more val rows or merge classes",
                ),
            ),
            (
                (
                    0.7,
                    {"a": 0.9, "b": 0.5, "c": 0.9},
                    [],
                    {"a": 50, "b": 2, "c": 50},
                    0.85,
                    None,
                    0,
                ),
                (
                    "surface",
                    "b below gate but only 2 val rows in the confused classes (< 5): too "
                    "little signal; label more rows or merge classes",
                ),
            ),
            (
                (
                    0.7,
                    {"a": 0.9, "b": 0.5, "c": 0.9},
                    [{"gt": "b", "pred": "a", "n": 3}],
                    {"a": 30, "b": 30, "c": 3},
                    0.85,
                    None,
                    0,
                ),
                ("refine", "b below gate; 60 val rows in the confused classes"),
            ),
        ],
    )
    def test_a_class_under_the_val_floor_routes_by_whether_it_is_confused(self, args, expected):
        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as rnd

        assert rnd.route_refinement(*args) == expected
        assert rnd.route_refinement(*args, dev_counts=None) == expected


class TestRouteRefinementPerClassValFloor:
    """[small val] each confused class needs VAL_ROWS_PER_CLASS_FLOOR val rows to refine."""

    # TREC-like val and dev counts: ABBR has 3 rows, the five other classes 30 each.
    # DESC is below the gate and confused with ENTY; ABBR plays no part in the refinement.
    CLASSES = ("ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM")
    TREC = dict(
        val_accuracy=0.88,
        breakdown={"ABBR": 1.0, "DESC": 0.70, "ENTY": 0.90, "HUM": 0.95, "LOC": 0.95, "NUM": 0.95},
        confusion_pairs=[{"gt": "DESC", "pred": "ENTY", "n": 6}],
        gate=0.85,
        previous_val_accuracy=None,
        iteration=0,
    )
    REFINE_DESC = ("refine", "DESC below gate; 60 val rows in the confused classes")
    # ABBR itself below the gate and confused with DESC; DESC passes.
    THIN_CONFUSED = dict(
        breakdown={"ABBR": 0.33, "DESC": 0.90, "ENTY": 0.90, "HUM": 0.95, "LOC": 0.95, "NUM": 0.95},
        confusion_pairs=[{"gt": "ABBR", "pred": "DESC", "n": 2}],
    )
    SHORT_ABBR = (
        "ABBR below gate but only 3 val rows for ABBR (< 5 per confused class): too little "
        "val evidence to refine from; label more val rows or merge classes"
    )

    def _counts(self, abbr, other=30):
        return {c: (abbr if c == "ABBR" else other) for c in self.CLASSES}

    def _route(self, abbr, **kw):
        args = {**self.TREC, "val_counts": self._counts(abbr), "dev_counts": self._counts(abbr)}
        return R.route_refinement(**{**args, **kw})

    @staticmethod
    def _select():
        return importlib.import_module(
            "sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec.select"
        )

    def test_a_short_class_outside_the_refinement_refines(self):
        # 153 val rows for 6 classes average 25.5, so the average check passes, and ABBR
        # is neither below the gate nor in a confusion pair.
        assert self._route(3) == self.REFINE_DESC
        assert self._route(3, dev_counts=None) == self.REFINE_DESC

    def test_a_passing_spec_with_an_uninvolved_3_row_class_accepts(self):
        assert self._route(3, val_accuracy=0.95, breakdown={c: 0.95 for c in self.CLASSES}) == (
            "accept",
            "val 0.950 >= gate 0.85 and no class below it",
        )

    def test_the_sequence_refines_accepts_and_ships_refined(self):
        # iter0 refines on DESC, iter1 passes the gate, and select ranks the specs on the
        # same val counts, so the +0.05 val gain ships.
        val, dev = self._counts(3), self._counts(3)
        iter0 = R.route_refinement(
            0.88,
            self.TREC["breakdown"],
            self.TREC["confusion_pairs"],
            val,
            0.85,
            None,
            0,
            dev_counts=dev,
        )
        assert iter0 == self.REFINE_DESC
        iter1 = R.route_refinement(
            0.93, {c: 0.93 for c in self.CLASSES}, [], val, 0.85, 0.88, 1, dev_counts=dev
        )
        assert iter1 == ("accept", "val 0.930 >= gate 0.85 and no class below it")
        doc = {
            "initial": {"spec": "iter_0.md", "val": 0.88},
            "iters": [{"spec": "iter_1.md", "val": 0.93}],
        }
        decision = self._select().select(doc, val_counts=val)
        assert decision.ship == "refined" and decision.spec == "iter_1.md"
        assert decision.gain == pytest.approx(0.05)

    def test_a_thin_class_that_is_itself_confused_surfaces(self):
        assert self._route(3, dev_counts=self._counts(20), **self.THIN_CONFUSED) == (
            "surface",
            self.SHORT_ABBR,
        )
        assert self._route(3, dev_counts=None, **self.THIN_CONFUSED) == ("surface", self.SHORT_ABBR)

    def test_the_dev_reason_wins_when_dev_is_thin_too(self):
        decision, reason = self._route(3, **self.THIN_CONFUSED)
        assert decision == "surface"
        assert "only 3 dev rows for ABBR (< 5 per confused class)" in reason

    def test_boundary_5_refines_4_surfaces(self):
        assert R.VAL_ROWS_PER_CLASS_FLOOR == 5
        assert self._route(5, dev_counts=self._counts(20), **self.THIN_CONFUSED) == (
            "refine",
            "ABBR below gate; 35 val rows in the confused classes",
        )
        decision, reason = self._route(4, dev_counts=self._counts(20), **self.THIN_CONFUSED)
        assert decision == "surface"
        assert "only 4 val rows for ABBR (< 5 per confused class)" in reason

    def test_several_short_confused_classes_are_named_fewest_first(self):
        # 7 val rows in the confused classes pass the sum floor; each is under 5.
        counts = {**self._counts(4), "DESC": 3}
        decision, reason = self._route(4, val_counts=counts, dev_counts=None, **self.THIN_CONFUSED)
        assert decision == "surface"
        assert "only 3 val rows for DESC, 4 val rows for ABBR (< 5 per confused class)" in reason

    def test_ordinal_int_keys(self):
        decision, reason = self._route(
            3,
            breakdown={"1": 0.9, "2": 0.5, "3": 0.9},
            confusion_pairs=[{"gt": 2, "pred": 3, "n": 2}],
            val_counts={1: 20, 2: 20, 3: 2},
            dev_counts=None,
        )
        assert decision == "surface" and "only 2 val rows for 3 (< 5 per confused class)" in reason

    def test_a_confused_class_only_in_dev_has_zero_val_rows(self):
        decision, reason = self._route(
            3,
            confusion_pairs=[{"gt": "DESC", "pred": "OTHER", "n": 2}],
            dev_counts={**self._counts(20), "OTHER": 20},
        )
        assert decision == "surface" and "only 0 val rows for OTHER" in reason

    def test_the_average_reason_comes_first(self):
        decision, reason = self._route(3, val_counts={"a": 1, "b": 1}, dev_counts=None)
        assert decision == "surface" and reason.startswith("val has 2 rows for 2 classes")

    def test_stop_comes_before_the_per_class_val_floor(self):
        decision, _ = self._route(
            3, val_accuracy=0.80, previous_val_accuracy=0.84, iteration=1, **self.THIN_CONFUSED
        )
        assert decision == "stop"

    def test_a_val_row_with_no_gold_is_not_a_class(self, tmp_path):
        # {a: 6, b: 6} plus one row with no gold: counted as a class None, 13 rows for 3
        # classes would fail the average floor in route_refinement and in select.
        path = tmp_path / "val.jsonl"
        rows = [{"gt_label": "a"}] * 6 + [{"gt_label": "b"}] * 6 + [{"gt_label": None}, {}]
        _jsonl(path, rows)
        counts = R._val_rows_per_class(str(path), "gt_label")
        assert counts == {"a": 6, "b": 6}
        assert R.route_refinement(0.9, {"a": 0.9, "b": 0.9}, [], counts, 0.85, None, 0) == (
            "accept",
            "val 0.900 >= gate 0.85 and no class below it",
        )
        doc = {"initial": {"spec": "s0.md", "val": 0.5}, "iters": [{"spec": "s1.md", "val": 0.9}]}
        assert self._select().select(doc, val_counts=counts).ship == "refined"

    def test_select_never_refuses_on_size_when_route_refines(self):
        # A seeded sweep over random val and dev counts, breakdowns, confusion pairs and
        # round state: whenever route_refinement says refine, select ranks on the same val
        # counts; and route surfaces at the average floor exactly when
        # select refuses on size.
        ss = self._select()
        rng = random.Random(20261210)
        doc = {"initial": {"spec": "s0.md", "val": 0.5}, "iters": [{"spec": "s1.md", "val": 0.9}]}
        refines = 0
        for _ in range(6000):
            names = [f"c{i}" for i in range(rng.randint(1, 7))]
            if rng.random() < 0.3:
                names = list(range(1, len(names) + 1))
            val_counts = {c: rng.randint(0, 15) for c in names}
            dev_counts = None if rng.random() < 0.3 else {c: rng.randint(0, 15) for c in names}
            breakdown = {str(c): round(rng.random(), 2) for c in names if rng.random() < 0.8}
            pairs = [
                {"gt": rng.choice(names), "pred": rng.choice(names + ["zz"]), "n": 1}
                for _ in range(rng.randint(0, 3))
            ]
            iteration = rng.randint(0, 3)
            previous = None if iteration == 0 or rng.random() < 0.2 else round(rng.random(), 2)
            decision, reason = R.route_refinement(
                round(rng.uniform(0.3, 1.0), 2),
                breakdown,
                pairs,
                val_counts,
                0.85,
                previous,
                iteration,
                dev_counts=dev_counts,
            )
            refused = ss.select(doc, val_counts=val_counts).reason.startswith("val too small")
            if decision == "refine":
                refines += 1
                assert not refused, (val_counts, dev_counts, breakdown, pairs)
            at_average_floor = decision == "surface" and reason.startswith("val has")
            assert at_average_floor == refused, (val_counts, reason)
        assert refines > 500


# --- Routing.MaxReviewRows through the round -------------------------------------------


def test_no_max_review_rows_is_the_round_without_the_keyword(proj, monkeypatch):
    """max_review_rows=None builds the same request, digest, summary and invocation as before."""
    _Fake().install(monkeypatch)
    before = R.prepare_round(**proj.corpus_kw())
    given = R.prepare_round(**proj.corpus_kw(max_review_rows=None))
    for field in ("request_text", "request_sha256", "request", "invocation"):
        assert getattr(given, field) == getattr(before, field), field
    routing = before.document["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"]
    assert routing == {"ReviewDatasetName": "support-review"}
    assert "MaxReviewRows" not in before.request_text
    assert "max_review_rows" not in before.request and "max_review_rows" not in before.invocation


def test_max_review_rows_reaches_routing_the_summary_and_the_reattach_digest(proj, monkeypatch):
    fake = _Fake().install(monkeypatch)
    uncapped = R.prepare_round(**proj.corpus_kw())
    plan = R.prepare_round(**proj.corpus_kw(max_review_rows=20))
    routing = plan.document["GenerationConfig"]["DatasetOptions"]["Config"]["Routing"]
    assert routing == {"ReviewDatasetName": "support-review", "MaxReviewRows": 20}
    assert plan.request["max_review_rows"] == 20 and plan.invocation["max_review_rows"] == 20
    assert plan.request_sha256 != uncapped.request_sha256
    # the same run id with a different cap is a different request: no re-attach to the old job
    R.submit_round(plan, **_shim(plan))
    Path(plan.job_record_path).write_text(json.dumps({"request_sha256": plan.request_sha256}))
    changed = R.prepare_round(**proj.corpus_kw(max_review_rows=30))
    fake.uploads.clear()
    with pytest.raises(
        DataPreparerOperatorError, match="already names a job submitted with a different request"
    ):
        R.submit_round(changed, **_shim(changed))
    assert fake.uploads == {}


_CAPPED_SUMMARY = {
    "Status": "Certified",
    "RowsLabeled": 30,
    "RowsAccepted": 12,
    "RowsRouted": 18,
    "SpotCheckRows": 2,
    "MaxReviewRows": 8,
    "RowsRoutedNotReviewed": 10,
    "Warnings": [],
    "JurorModelIds": [MODEL_A, MODEL_B, MODEL_C],
}


def test_the_review_cap_counts_reach_the_round_summary_and_the_run_log(proj, monkeypatch):
    # MaxReviewRows and RowsRoutedNotReviewed reached labeling_summary.json but not the
    # round summary or the run log's job_summary, so rows_routed: 18 read as 18 reviewed.
    fake = _Fake(summary=dict(_CAPPED_SUMMARY)).install(monkeypatch)
    _, _, outs = _round(proj.corpus_kw(max_review_rows=8), fake)
    s = R.round_summary(outs)
    assert (s["rows_routed"], s["max_review_rows"], s["rows_routed_not_reviewed"]) == (18, 8, 10)
    js = outs.record.artifact["job_summary"]
    assert (js["MaxReviewRows"], js["RowsRoutedNotReviewed"]) == (8, 10)


def test_the_review_cap_counts_are_none_without_a_cap(proj, monkeypatch):
    uncapped = {
        k: v
        for k, v in _CAPPED_SUMMARY.items()
        if k not in ("MaxReviewRows", "RowsRoutedNotReviewed")
    }
    fake = _Fake(summary=uncapped).install(monkeypatch)
    _, _, outs = _round(proj.corpus_kw(), fake)
    s = R.round_summary(outs)
    assert s["max_review_rows"] is None and s["rows_routed_not_reviewed"] is None
    js = outs.record.artifact["job_summary"]
    assert "MaxReviewRows" not in js and "RowsRoutedNotReviewed" not in js


def test_the_report_counts_capped_review_rows_from_the_run_log_job_summary(proj, monkeypatch):
    # With no labeling_summary.json the report reads the run log's job_summary; it
    # counted all 18 routed rows as review rows because the cap counts were not there.
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _run_log
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render

    fake = _Fake(summary=dict(_CAPPED_SUMMARY)).install(monkeypatch)
    _, _, outs = _round(proj.corpus_kw(max_review_rows=8), fake)
    job_ids = _run_log.append_entries(proj.root, outs.record.jobs)
    _run_log.append_entry(proj.root, outs.record.artifact_entry(job_ids))
    assert not os.path.exists(os.path.join(proj.root, "labeling_summary.json"))
    summary = render._job_summary(proj.root)
    assert summary["RowsRouted"] == 18
    assert render._review_split_counts(proj.root, summary) == (
        {"low_confidence": 8, "spot_check": 2},
        10,
    )


def test_run_labeling_round_keys_its_run_id_on_the_cap_only_when_set(proj, monkeypatch):
    seen = []

    def stop(**kw):
        seen.append(kw)
        raise DataPreparerOperatorError("stop")

    monkeypatch.setattr(R, "prepare_round", stop)
    data = SimpleNamespace(
        task="classification",
        text_fields=["text"],
        labels=["a", "b"],
        label_field="gt_label",
        region="us-west-2",
    )
    kw = dict(
        spec=proj.spec,
        stage="corpus",
        s3_prefix="s3://b/p/",
        role_arn=ROLE,
        input_data=proj.corpus,
        eval_data=proj.test,
        out=os.path.join(proj.root, "labeled.json"),
        dataset_name="support",
        demos_per_class=0,
        review_dataset_name="support-review",
    )
    for cap in (None, 20, 30):
        with pytest.raises(DataPreparerOperatorError, match="stop"):
            R.run_labeling_round(proj.root, data, max_review_rows=cap, **kw)
    assert [s["max_review_rows"] for s in seen] == [None, 20, 30]
    assert all(s["review_dataset_name"] == "support-review" for s in seen)
    ids = [s["run_id"] for s in seen]
    # no cap: the run id from the key without it, as before
    key = _digest.sha256_json(
        [
            _digest.sha256_file(proj.spec),
            R.DEFAULT_LABELING_MODEL,
            0,
            "support",
            proj.corpus,
            proj.test,
        ]
    )
    assert ids[0] == f"corpus-iter0-{key[:8]}"
    assert len(set(ids)) == 3


@pytest.mark.parametrize("value", [0, -1, True, 2.5, "10"])
def test_an_invalid_max_review_rows_is_refused_as_routing_refuses_it(proj, monkeypatch, value):
    _Fake().install(monkeypatch)
    with pytest.raises(ValidationError):
        S.Routing(review_dataset_name="support-review", max_review_rows=value)
    with pytest.raises(LR.LabelingRequestError) as built:
        LR.build_labeling_request(
            task="classification",
            text_fields=["text"],
            spec_s3_uri="s3://b/s.md",
            model_ids=[MODEL_A, MODEL_B, MODEL_C],
            dataset_name="support",
            output_s3_uri="s3://b/o/",
            input_s3_uri="s3://b/i.jsonl",
            review_dataset_name="support-review",
            max_review_rows=value,
        )
    with pytest.raises(DataPreparerOperatorError) as refused:
        R.prepare_round(**proj.corpus_kw(max_review_rows=value))
    assert (
        str(refused.value)
        == f"labeling request refused before anything was uploaded: {built.value}"
    )
    assert "Routing.MaxReviewRows must be an integer of at least 1" in str(refused.value)


def test_max_review_rows_needs_the_corpus_run(proj, monkeypatch):
    _Fake().install(monkeypatch)
    with pytest.raises(DataPreparerOperatorError, match="needs Routing.ReviewDatasetName"):
        R.prepare_round(**proj.dev_kw(max_review_rows=20))


@pytest.mark.parametrize("value", [np.int64(20), decimal.Decimal(5)], ids=repr)
def test_run_labeling_round_refuses_a_cap_json_cannot_encode(proj, monkeypatch, value):
    """The derived run id hashes the cap; a numpy int or a Decimal is refused, not a TypeError."""
    fake = _Fake().install(monkeypatch)
    data = SimpleNamespace(
        task="classification",
        text_fields=["text"],
        labels=["a", "b"],
        label_field="gt_label",
        region="us-west-2",
    )
    with pytest.raises(
        DataPreparerOperatorError, match="Routing.MaxReviewRows must be an integer of at least 1"
    ):
        R.run_labeling_round(
            proj.root,
            data,
            spec=proj.spec,
            stage="corpus",
            s3_prefix="s3://b/p/",
            role_arn=ROLE,
            input_data=proj.corpus,
            eval_data=proj.test,
            out=os.path.join(proj.root, "labeled.json"),
            dataset_name="support",
            demos_per_class=0,
            review_dataset_name="support-review",
            jury_models=f"{MODEL_B},{MODEL_C}",
            target=0.9,
            max_review_rows=value,
        )
    assert fake.uploads == {}


def test_certify_rows_docstring_example_imports():
    import re

    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import certify_rows

    doc = certify_rows.__doc__
    line = re.search(r"^\s*(from \S+ import certify_rows)\s*$", doc, re.M).group(1)
    assert ".auto_labeling.operators.job import" in line
    exec(line, {})  # pylint: disable=exec-used
