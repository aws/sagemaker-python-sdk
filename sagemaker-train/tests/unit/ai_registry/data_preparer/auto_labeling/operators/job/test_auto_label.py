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
"""``auto_label``: the split, the spec, the order of the steps and what is refused."""

from __future__ import absolute_import

import json
import os
from types import SimpleNamespace

import io

import pytest
from PIL import Image

from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as round_mod
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _auto_label as AL

CLASSES = {"cat": "a cat", "dog": "a dog"}
KW = dict(
    project_dir=None,
    s3_prefix="s3://b/p/",
    role_arn="arn:aws:iam::1:role/r",
    region="us-west-2",
)


def _rows(n_gold=20, n_queue=6):
    rows = []
    for i in range(n_gold):
        rows.append(
            {
                "id": f"g{i}",
                "text": f"gold row number {i} about "
                + ("cat" if i % 2 else "dog")
                + f" {i * 7919}",
                "label": "cat" if i % 2 else "dog",
            }
        )
    for i in range(n_queue):
        rows.append({"id": f"q{i}", "text": f"queue row {i} zebra {i * 104729}"})
    return rows


def test_split_is_stratified_seeded_and_disjoint():
    gold = [r for r in _rows() if "label" in r]
    a = AL.split_gold(gold, "label", seed=3)
    b = AL.split_gold(gold, "label", seed=3)
    c = AL.split_gold(gold, "label", seed=4)
    assert a == b and a != c
    ids = [r["id"] for s in a.values() for r in s]
    assert sorted(ids) == sorted(r["id"] for r in gold)
    for part in a.values():
        assert {r["label"] for r in part} == {"cat", "dog"}
    assert (len(a["dev"]), len(a["val"]), len(a["test"])) == (6, 4, 10)


def test_split_refuses_a_class_with_two_rows_and_bad_fractions():
    with pytest.raises(DataPreparerOperatorError, match="at least 3"):
        AL.split_gold([{"id": "1", "lab": "a"}, {"id": "2", "lab": "a"}], "lab")
    with pytest.raises(DataPreparerOperatorError, match="sum to 1"):
        AL.split_gold(_rows(), "label", fractions=(0.5, 0.5, 0.5))


def test_bootstrap_spec_has_the_label_set_the_checks_read():
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import taxonomy

    text = AL.bootstrap_spec(
        CLASSES,
        task_description="Pets.",
        target_accuracy=0.9,
        label_field="label",
        input_field="text",
        image=False,
    )
    assert [n for n, _ in taxonomy.parse_label_set(text)] == ["cat", "dog"]
    assert "90%" in text


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"target_accuracy": 0.5}, "between 0.85"),
        ({"text_field": None}, "exactly one"),
        ({"text_field": "text", "image_field": "img"}, "exactly one"),
        ({"text_field": None, "image_field": "img"}, "image_s3_prefix"),
        ({"classes": ["only"]}, "two distinct"),
        ({"text_field": None, "image_field": "img", "image_s3_prefix": "bucket/p"}, "s3://"),
        (
            {
                "text_field": None,
                "image_field": "img",
                "image_s3_prefix": "s3://b/i/",
                "check_val": True,
            },
            "text rows",
        ),
        ({"split_fractions": (0.5, 0.5)}, "sum to 1"),
    ],
)
def test_arguments_are_refused_before_anything_is_written(tmp_path, kwargs, match):
    args = dict(dataset=_rows(), classes=CLASSES, target_accuracy=0.9, text_field="text")
    args.update(kwargs)
    kw = dict(KW, project_dir=str(tmp_path / "p"))
    with pytest.raises(DataPreparerOperatorError, match=match):
        AL.auto_label(
            args.pop("dataset"), args.pop("classes"), args.pop("target_accuracy"), **args, **kw
        )
    assert not (tmp_path / "p").exists()


def test_reserved_group_column_is_refused_for_images(tmp_path):
    rows = [dict(r, img=r["id"] + ".png", near_copy_group="x") for r in _rows()]
    kw = dict(KW, project_dir=str(tmp_path / "p"))
    with pytest.raises(DataPreparerOperatorError, match="reserved"):
        AL.auto_label(rows, CLASSES, 0.9, image_field="img", image_s3_prefix="s3://b/i/", **kw)


def test_gold_label_outside_classes_and_no_queue_are_refused(tmp_path):
    rows = _rows()
    rows[0]["label"] = "bird"
    kw = dict(KW, project_dir=str(tmp_path / "p"))
    with pytest.raises(DataPreparerOperatorError, match="outside classes"):
        AL.auto_label(rows, CLASSES, 0.9, text_field="text", **kw)
    with pytest.raises(DataPreparerOperatorError, match="no unlabeled"):
        AL.auto_label([r for r in _rows() if "label" in r], CLASSES, 0.9, text_field="text", **kw)


def test_text_flow_orders_the_steps_and_certifies_on_test(tmp_path, monkeypatch):
    calls = []
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec import induce

    def fake_draft(project_dir, data, **kw):
        calls.append("draft")
        assert os.path.isfile(os.path.join(project_dir, "splits", "dev.jsonl"))
        return SimpleNamespace(
            spec="# induced\n" + open(os.path.join(project_dir, "labeling_spec.md")).read()
        )

    def fake_corpus(project_dir, data, **kw):
        calls.append("corpus")
        kw["_data"] = data
        calls.append(kw)
        return SimpleNamespace(
            run_id=kw["run_id"],
            accuracy=0.93,
            lower_bound_95=0.9,
            dataset_arn="arn:d",
            review_dataset_arn="arn:r",
            held_out_report=None,
            summary={"status": "Certified"},
            warnings=[],
        )

    def fake_report(project_dir, **kw):
        calls.append("report")
        return {"paths": []}

    monkeypatch.setattr(induce, "draft_labeling_spec", fake_draft)
    monkeypatch.setattr(round_mod, "label_corpus", fake_corpus)
    monkeypatch.setattr(render, "write_report", fake_report)
    out = AL.auto_label(
        _rows(), CLASSES, 0.9, text_field="text", **dict(KW, project_dir=str(tmp_path / "p"))
    )
    assert calls[0] == "draft" and calls[1] == "corpus" and calls[-1] == "report"
    opts = calls[2]
    assert opts["target"] == 0.9
    assert opts["eval_data"].endswith(os.path.join("splits", "test.jsonl"))
    assert opts["corpus"].endswith("queue.jsonl")
    assert out.certified is True and out.accuracy == 0.93
    assert out.row_counts["gold"] == 20 and out.row_counts["queue"] == 6
    assert out.row_counts["dev"] + out.row_counts["val"] + out.row_counts["test"] == 20
    queue = [json.loads(ln) for ln in open(tmp_path / "p" / "queue.jsonl")]
    assert all("label" not in r for r in queue) and len(queue) == 6
    assert os.path.isfile(tmp_path / "p" / "splits" / "split_state.json")


def _png(color):
    b = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(b, "PNG")
    return b.getvalue()


def test_near_copy_groups_join_copies_and_leave_others_alone():
    rows = [{"id": str(i), "image": f"{i}.png"} for i in range(4)]
    vec = {0: [1.0, 0.0], 1: [1.0, 0.001], 2: [0.0, 1.0], 3: [0.7, 0.7]}
    data = {f"{i}.png": _png((i * 40, 0, 0)) for i in range(4)}

    def read(name):
        return data[name]

    # the embedder returns the vector of the image whose red level it sees
    def embed(jpeg):
        px = Image.open(io.BytesIO(jpeg)).convert("RGB").getpixel((1, 1))
        i = round(px[0] / 40)
        v = vec[i]
        n = (v[0] ** 2 + v[1] ** 2) ** 0.5
        return [v[0] / n, v[1] / n]

    groups = AL.near_copy_groups(
        rows, "image", "s3://b/p/", "us-west-2", read_image=read, embed=embed
    )
    assert groups["0"] == groups["1"]
    assert len({groups["0"], groups["2"], groups["3"]}) == 3


def test_image_flow_passes_the_group_field_and_writes_it_on_gold_and_queue(tmp_path, monkeypatch):
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render

    seen = {}

    def fake_groups(rows, image_field, prefix, region, **kw):
        return {r["id"]: "gA" for r in rows[:2]}

    def fake_corpus(project_dir, data, **kw):
        seen.update(kw)
        return SimpleNamespace(
            run_id=kw["run_id"],
            accuracy=0.9,
            lower_bound_95=0.88,
            dataset_arn=None,
            review_dataset_arn=None,
            held_out_report=None,
            summary={"status": "NotCertified"},
            warnings=[],
        )

    monkeypatch.setattr(AL, "near_copy_groups", fake_groups)
    monkeypatch.setattr(round_mod, "label_corpus", fake_corpus)
    monkeypatch.setattr(render, "write_report", lambda *a, **k: {"paths": []})
    rows = [
        {
            "id": r["id"],
            "image": f"{r['id']}.png",
            **({"label": r["label"]} if "label" in r else {}),
        }
        for r in _rows()
    ]
    out = AL.auto_label(
        rows,
        CLASSES,
        0.9,
        image_field="image",
        image_s3_prefix="s3://b/i/",
        **dict(KW, project_dir=str(tmp_path / "p")),
    )
    assert seen["group_field"] == AL.GROUP_FIELD and seen["image_field"] == "image"
    gold = [json.loads(ln) for ln in open(tmp_path / "p" / "gold.jsonl")]
    queue = [json.loads(ln) for ln in open(tmp_path / "p" / "queue.jsonl")]
    assert sum(r[AL.GROUP_FIELD] == "gA" for r in gold) == 2
    assert all(r[AL.GROUP_FIELD].startswith("u") for r in queue) and all(
        "label" not in r for r in queue
    )
    assert seen["eval_data"].endswith("gold.jsonl")
    assert out.certified is False and out.row_counts["near_copy_groups"] == 19


SHIFT = {
    "Mode": "Withhold",
    "Ran": True,
    "Flag": False,
    "GoldRows": 250,
    "QueueRows": 152,
    "RowsEach": 152,
    "CertificateWithheld": False,
}


def _image_rows():
    return [
        {
            "id": r["id"],
            "image": f"{r['id']}.png",
            **({"label": r["label"]} if "label" in r else {}),
        }
        for r in _rows()
    ]


def _run_image(tmp_path, monkeypatch, job_summary, groups=None, **extra):
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render

    seen = {}
    summary_file = tmp_path / "job.summary.json"
    summary_file.write_text(json.dumps(job_summary), encoding="utf-8")
    summary = {"status": "Certified", "files": {"summary": str(summary_file)}}

    def fake_corpus(project_dir, data, **kw):
        seen.update(kw)
        return SimpleNamespace(
            run_id=kw["run_id"],
            accuracy=0.92,
            lower_bound_95=0.89,
            dataset_arn=None,
            review_dataset_arn=None,
            held_out_report=None,
            summary=summary,
            warnings=[],
        )

    monkeypatch.setattr(AL, "near_copy_groups", groups or (lambda rows, *a, **k: {}))
    monkeypatch.setattr(round_mod, "label_corpus", fake_corpus)
    monkeypatch.setattr(render, "write_report", lambda *a, **k: {"paths": []})
    out = AL.auto_label(
        _image_rows(),
        CLASSES,
        0.9,
        image_field="image",
        image_s3_prefix="s3://b/i/",
        **dict(KW, project_dir=str(tmp_path / "p")),
        **extra,
    )
    return seen, out


def test_image_flow_asks_for_the_shift_check_and_returns_it_with_kept_row_accuracy(
    tmp_path, monkeypatch
):
    summary = {
        "Status": "Certified",
        "ShiftCheck": SHIFT,
        "AcceptedHeldOutAccuracy": 0.964,
        "AcceptedLowerBound95": 0.907,
        "AcceptedHeldOutRows": 223,
    }
    seen, out = _run_image(tmp_path, monkeypatch, summary)
    assert seen["image_shift_check"] == "Withhold"
    assert out.shift_check == SHIFT and out.shift_check_passed is True
    assert (out.kept_accuracy, out.kept_lower_bound_95, out.kept_rows) == (0.964, 0.907, 223)


@pytest.mark.parametrize(
    "change",
    [{"Flag": True}, {"Ran": False}, {"RowsEach": 92}],
    ids=["flagged", "did_not_run", "under_100_rows_a_side"],
)
def test_shift_check_passed_is_false_unless_it_ran_on_enough_rows_and_did_not_flag(
    tmp_path, monkeypatch, change
):
    summary = {"Status": "NotCertified", "ShiftCheck": dict(SHIFT, **change)}
    _, out = _run_image(tmp_path, monkeypatch, summary)
    assert out.shift_check_passed is False


def test_the_caller_can_opt_out_of_the_withhold_default(tmp_path, monkeypatch):
    seen, _ = _run_image(tmp_path, monkeypatch, {}, image_shift_check="Warn")
    assert seen["image_shift_check"] == "Warn"


def test_text_flow_sends_no_shift_check_and_reports_none(tmp_path, monkeypatch):
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec import induce

    seen = {}

    def fake_corpus(project_dir, data, **kw):
        seen.update(kw)
        return SimpleNamespace(
            run_id=kw["run_id"],
            accuracy=0.93,
            lower_bound_95=0.9,
            dataset_arn=None,
            review_dataset_arn=None,
            held_out_report=None,
            summary={"status": "Certified"},
            warnings=[],
        )

    monkeypatch.setattr(
        induce, "draft_labeling_spec", lambda *a, **k: SimpleNamespace(spec="# spec\n")
    )
    monkeypatch.setattr(round_mod, "label_corpus", fake_corpus)
    monkeypatch.setattr(render, "write_report", lambda *a, **k: {"paths": []})
    out = AL.auto_label(
        _rows(), CLASSES, 0.9, text_field="text", **dict(KW, project_dir=str(tmp_path / "p"))
    )
    assert "image_shift_check" not in seen
    assert out.shift_check is None and out.shift_check_passed is None
    assert out.kept_accuracy is None


def test_image_options_make_the_request_prepare_round_makes_for_the_same_options(
    tmp_path, monkeypatch
):
    """What auto_label hands the round is what a direct caller would write for the same options."""
    from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S

    seen, _ = _run_image(tmp_path, monkeypatch, {})
    seen["image_s3_prefix"] = "s3://bkt/images/"  # the fake run's "s3://b/" is not a valid bucket
    rows = [
        {"id": f"d{i}", "image": f"i{i}.png", AL.GROUP_FIELD: f"g{i // 2}", "gt_label": "ab"[i % 2]}
        for i in range(6)
    ]
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    spec = tmp_path / "spec.md"
    spec.write_text("# Spec\nLabel `a` or `b`.\n## Label Set\n- a\n- b\n", encoding="utf-8")
    base = dict(
        spec=str(spec),
        input_data=str(gold),
        out=str(tmp_path / "work" / "labeled_dataset.json"),
        project_dir=str(tmp_path),
        stage="corpus",
        generation_model_id="us.anthropic.claude-sonnet-4-6",
        task="classification",
        text_fields="",
        eval_data=str(gold),
        label_field="gt_label",
        jury_models="us.anthropic.claude-haiku-5-5,us.anthropic.claude-sonnet-4-6",
        review_dataset_name="review",
        target=0.9,
        s3_prefix="s3://bkt/p/",
        region="us-west-2",
        role_arn="arn:aws:iam::123456789012:role/r",
        run_id="run-1",
    )
    options = {
        k: seen[k] for k in ("image_field", "image_s3_prefix", "group_field", "image_shift_check")
    }
    plan = round_mod.prepare_round(**base, **options)
    config = plan.document["GenerationConfig"]["DatasetOptions"]["Config"]
    typed = S.ImageEmbedding(group_field=AL.GROUP_FIELD, shift_check="Withhold")
    assert config["ImageEmbedding"] == {"GroupField": AL.GROUP_FIELD, "ShiftCheck": "Withhold"}
    assert config["ImageEmbedding"] == typed.model_dump(by_alias=True, exclude_none=True)


def test_check_fractions_accepts_three_positive_shares_summing_to_one():
    AL._check_fractions((0.3, 0.2, 0.5))
    for bad in ((0.5, 0.5), (0.5, 0.5, 0.5), (0.6, 0.4, 0.0), (1.2, -0.1, -0.1)):
        with pytest.raises(DataPreparerOperatorError, match="three positive shares"):
            AL._check_fractions(bad)


def test_read_rows_numbers_missing_ids_and_stringifies_the_rest(tmp_path):
    rows = AL._read_rows([{"text": "a"}, {"id": 7, "text": "b"}, {"id": None, "text": "c"}])
    assert [r["id"] for r in rows] == ["0", "7", "2"]
    path = tmp_path / "rows.jsonl"
    path.write_text('{"text": "a"}\n\n{"id": "x", "text": "b"}\n', encoding="utf-8")
    assert [r["id"] for r in AL._read_rows(str(path))] == ["0", "x"]


def test_read_rows_copies_its_input_and_refuses_empty_non_object_and_duplicate_ids():
    src = [{"text": "a"}]
    AL._read_rows(src)
    assert "id" not in src[0]
    for bad in ([], [1, 2]):
        with pytest.raises(DataPreparerOperatorError, match="JSONL path or a list"):
            AL._read_rows(bad)
    with pytest.raises(DataPreparerOperatorError, match="share an id"):
        AL._read_rows([{"id": 1}, {"id": "1"}])


def test_module_docstrings_put_the_summary_on_one_line_then_a_blank_line():
    """pydocstyle D205 and D209, which CI runs, on every function of the module."""
    import inspect

    for name, obj in vars(AL).items():
        if not inspect.isfunction(obj) or obj.__module__ != AL.__name__ or not obj.__doc__:
            continue
        lines = inspect.unwrap(obj).__doc__.split("\n")
        if len(lines) > 1:
            assert lines[1].strip() == "", f"{name}: D205, no blank line after the summary"
            assert lines[-1].strip() == "", f"{name}: D209, closing quotes not on their own line"


def _fake_round_result(kw, summary=None):
    return SimpleNamespace(
        run_id=kw.get("run_id"),
        accuracy=0.93,
        lower_bound_95=0.9,
        dataset_arn=None,
        review_dataset_arn=None,
        held_out_report=None,
        summary=summary or {"status": "Certified"},
        warnings=[],
    )


def test_check_val_round_gets_the_key_and_network_of_the_corpus_round(tmp_path, monkeypatch):
    """The val round uploads and labels gold rows: it runs under the caller's key and VPC."""
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec import induce

    seen = {}

    def fake_val(project_dir, data, **kw):
        seen["val"] = dict(kw, region=data.region)
        return _fake_round_result(kw)

    def fake_corpus(project_dir, data, **kw):
        seen["corpus"] = dict(kw, region=data.region)
        return _fake_round_result(kw)

    monkeypatch.setattr(
        induce, "draft_labeling_spec", lambda *a, **k: SimpleNamespace(spec="# spec\n")
    )
    monkeypatch.setattr(round_mod, "run_labeling_round", fake_val)
    monkeypatch.setattr(round_mod, "label_corpus", fake_corpus)
    monkeypatch.setattr(render, "write_report", lambda *a, **k: {"paths": []})
    vpc = {"Subnets": ["subnet-1"], "SecurityGroupIds": ["sg-1"]}
    AL.auto_label(
        _rows(),
        CLASSES,
        0.9,
        text_field="text",
        check_val=True,
        kms_key_id="alias/k",
        vpc_config=vpc,
        submit_max_wait=5,
        review_split="ConflictFirst",
        **dict(KW, project_dir=str(tmp_path / "p"), region="eu-west-1"),
    )
    for stage in ("val", "corpus"):
        kw = seen[stage]
        assert (kw["kms_key_id"], kw["vpc_config"], kw["region"]) == ("alias/k", vpc, "eu-west-1")
        assert kw["submit_max_wait"] == 5
    assert "review_split" not in seen["val"] and seen["corpus"]["review_split"] == "ConflictFirst"


def _client_error(code):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": "no"}}, "GetObject")


def test_near_copy_groups_stops_at_once_when_the_account_cannot_read_the_images():
    rows = [{"id": str(i), "image": f"{i}.png"} for i in range(50)]
    reads = []

    def read(name):
        reads.append(name)
        raise _client_error("AccessDenied")

    with pytest.raises(DataPreparerOperatorError, match="AccessDenied"):
        AL.near_copy_groups(rows, "image", "s3://b/p/", "us-west-2", read_image=read, embed=None)
    assert len(reads) < 50


def test_near_copy_groups_stops_when_the_account_cannot_call_the_embedding_model():
    rows = [{"id": str(i), "image": f"{i}.png"} for i in range(4)]

    def embed(jpeg):
        raise _client_error("AccessDeniedException")

    with pytest.raises(DataPreparerOperatorError, match="AccessDeniedException"):
        AL.near_copy_groups(
            rows,
            "image",
            "s3://b/p/",
            "us-west-2",
            read_image=lambda n: _png((1, 2, 3)),
            embed=embed,
        )


def test_near_copy_groups_refuses_when_more_images_fail_than_the_job_allows():
    rows = [{"id": str(i), "image": f"{i}.png"} for i in range(10)]

    def read(name):
        if name in ("0.png", "1.png"):
            raise ValueError("not an image")
        return _png((int(name.split(".")[0]) * 20, 0, 0))

    with pytest.raises(DataPreparerOperatorError, match="2 of 10 gold rows"):
        AL.near_copy_groups(
            rows, "image", "s3://b/p/", "us-west-2", read_image=read, embed=lambda j: [1.0, 0.0]
        )


def test_near_copy_groups_refuses_a_region_or_model_the_job_does_not_offer():
    rows = [{"id": "0", "image": "0.png"}]
    with pytest.raises(DataPreparerOperatorError, match="not offered in eu-west-1"):
        AL.near_copy_groups(rows, "image", "s3://b/p/", "eu-west-1", read_image=lambda n: b"")
    with pytest.raises(DataPreparerOperatorError, match="not offered"):
        AL.near_copy_groups(
            rows, "image", "s3://b/p/", "us-west-2", read_image=lambda n: b"", model_id="m.x"
        )


def test_image_flow_groups_with_the_embedding_model_the_job_uses(tmp_path, monkeypatch):
    seen = {}

    def fake_groups(rows, image_field, prefix, region, **kw):
        seen.update(kw)
        return {}

    _run_image(
        tmp_path, monkeypatch, {}, groups=fake_groups, image_embedding_model="cohere.embed-v4:0"
    )
    assert seen.get("model_id") == "cohere.embed-v4:0"


def test_an_unknown_round_option_is_refused_before_any_paid_call(tmp_path, monkeypatch):
    """A misspelled option fails before the grouping reads and embeds the gold images."""
    calls = []
    monkeypatch.setattr(AL, "near_copy_groups", lambda *a, **k: calls.append("groups") or {})
    monkeypatch.setattr(round_mod, "label_corpus", lambda *a, **k: calls.append("corpus"))
    with pytest.raises(DataPreparerOperatorError, match="trained_vot"):
        AL.auto_label(
            _image_rows(),
            CLASSES,
            0.9,
            image_field="image",
            image_s3_prefix="s3://b/i/",
            trained_vot="cascade",
            **dict(KW, project_dir=str(tmp_path / "p")),
        )
    with pytest.raises(DataPreparerOperatorError, match="corpus"):
        AL.auto_label(
            _image_rows(),
            CLASSES,
            0.9,
            image_field="image",
            image_s3_prefix="s3://b/i/",
            corpus="other.jsonl",
            **dict(KW, project_dir=str(tmp_path / "p")),
        )
    assert calls == []


def test_the_docstring_lists_the_paid_calls_it_makes():
    doc = AL.__doc__ + AL.auto_label.__doc__
    assert "adds no service call" not in doc
    for call in ("GetObject", "InvokeModel", "Converse", "labeling job"):
        assert call in doc


def test_a_rerun_with_the_same_inputs_reuses_the_spec_and_the_run_id(tmp_path, monkeypatch):
    """Rule induction is sampled; a rerun after a crash must re-attach, not bill a second job."""
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec import induce

    drafts, ids = [], []

    def fake_draft(project_dir, data, **kw):
        drafts.append(1)
        return SimpleNamespace(spec=f"# induced {len(drafts)}\n")

    def fake_corpus(project_dir, data, **kw):
        ids.append(kw["run_id"])
        return _fake_round_result(kw)

    monkeypatch.setattr(induce, "draft_labeling_spec", fake_draft)
    monkeypatch.setattr(round_mod, "label_corpus", fake_corpus)
    monkeypatch.setattr(render, "write_report", lambda *a, **k: {"paths": []})
    kw = dict(KW, project_dir=str(tmp_path / "p"))
    AL.auto_label(_rows(), CLASSES, 0.9, text_field="text", **kw)
    AL.auto_label(_rows(), CLASSES, 0.9, text_field="text", **kw)
    assert len(drafts) == 1 and ids[0] == ids[1]
    AL.auto_label(
        _rows(n_queue=7),
        CLASSES,
        0.9,
        text_field="text",
        **dict(kw, project_dir=str(tmp_path / "q")),
    )
    assert len(drafts) == 2 and ids[2] != ids[0]


def test_an_image_rerun_reuses_the_near_copy_groups_instead_of_embedding_again(
    tmp_path, monkeypatch
):
    calls = []

    def groups(rows, *a, **k):
        calls.append(1)
        return {r["id"]: "gA" for r in rows[:2]}

    seen1, out1 = _run_image(tmp_path, monkeypatch, {}, groups=groups)
    seen2, out2 = _run_image(tmp_path, monkeypatch, {}, groups=groups)
    assert len(calls) == 1 and seen1["run_id"] == seen2["run_id"]
    assert out2.row_counts["near_copy_groups"] == out1.row_counts["near_copy_groups"] == 19


def test_the_module_is_reachable_beside_the_function_it_exports():
    """The ``auto_label`` function is exported from ``job``; its module has its own name.

    Result classes are not exported (the package exports only exceptions as classes, as
    with ``RoundResult``); ``AutoLabelResult`` is reached through the module.
    """
    import importlib
    import inspect

    from sagemaker.ai_registry.data_preparer.auto_labeling.operators import job

    module = importlib.import_module(job.__name__ + "._auto_label")
    assert inspect.isfunction(job.auto_label) and inspect.ismodule(job._auto_label)
    assert module is AL and job.auto_label is module.auto_label
    assert module.AutoLabelResult.__name__ == "AutoLabelResult" and module.split_gold


def test_report_reader_names_a_malformed_required_line_and_keeps_the_json_error(tmp_path):
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report import render

    p = tmp_path / "labels.jsonl"
    p.write_text('{"id": 1}\n{not json\n')
    assert render._jl(str(p)) == [{"id": 1}]
    with pytest.raises(DataPreparerOperatorError, match="malformed JSON on line 2") as info:
        render._jl(str(p), required=True)
    assert isinstance(info.value.__cause__, ValueError)
