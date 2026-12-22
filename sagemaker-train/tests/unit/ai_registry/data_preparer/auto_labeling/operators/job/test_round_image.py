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
"""``prepare_round`` with image input and ``labeling.detection``: the skill's call shape against the SDK."""

from __future__ import absolute_import

import json

import pytest

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R

PREFIX = "s3://img-bucket/images/"
SPEC = "# Spec\nLabel `a` or `b` from the picture.\n## Label Set\n- a\n- b\n"


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


@pytest.fixture
def kw(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC)
    rows = [{"id": f"d{i}", "image": f"i{i}.png", "gt_label": "ab"[i % 2]} for i in range(6)]
    dev = _write(tmp_path / "dev.jsonl", rows)
    return dict(
        spec=str(spec),
        input_data=dev,
        out=str(tmp_path / "work" / "dev_pred.jsonl"),
        project_dir=str(tmp_path),
        stage="dev",
        generation_model_id="us.anthropic.claude-sonnet-4-6",
        task="classification",
        text_fields="",
        eval_data=dev,
        s3_prefix="s3://b/p/",
        region="us-west-2",
        role_arn="arn:aws:iam::123456789012:role/r",
        run_id="run-1",
    )


def _skill_call(kw, **extra):
    """The call a client script makes when it sets an image field."""
    return R.prepare_round(**kw, **{"image_field": "image", "image_s3_prefix": PREFIX, **extra})


def test_classification_call_shape_builds_an_image_request(kw):
    plan = _skill_call(kw)
    cfg = plan.document["GenerationConfig"]["DatasetOptions"]["Config"]
    assert cfg["ImageField"] == {"Field": "image", "S3Prefix": PREFIX}
    assert cfg["TextFields"] == []
    assert plan.request["image_field"] == cfg["ImageField"]
    assert plan.invocation["image_field"] == "image"
    typed = LR.labeling_options_from_document(plan.document)
    assert isinstance(typed, S.ClassificationLabelingOptions)
    assert typed.to_dataset_options() == plan.document["GenerationConfig"]["DatasetOptions"]
    assert LR.to_dataset_job_config(plan.document).dataset_options == typed


def test_the_image_column_is_gold_context_not_an_unpassed_text_column(kw):
    plan = _skill_call(kw)
    assert "image" not in plan.unpassed_fields
    assert all("image" in g for g in plan.gold_rows)


def test_detection_call_shape_builds_a_detection_request(kw):
    kw["task"] = "detection"
    kw["label_field"] = "gt_objects"
    kw["eval_data"] = None
    kw["confirm_no_seed"] = True
    plan = _skill_call(kw, match_iou=0.7)
    options = plan.document["GenerationConfig"]["DatasetOptions"]
    assert options["Type"] == "labeling.detection"
    assert options["Config"]["Detection"] == {"MatchIoU": 0.7}
    assert plan.pred_field == "objects"
    typed = LR.labeling_options_from_document(plan.document)
    assert isinstance(typed, S.DetectionLabelingOptions)
    assert typed.to_dataset_options() == options
    assert plan.request["detection"] == {"MatchIoU": 0.7}


def test_detection_default_iou_sends_no_detection_key(kw):
    kw.update(task="detection", eval_data=None, confirm_no_seed=True)
    cfg = _skill_call(kw).document["GenerationConfig"]["DatasetOptions"]["Config"]
    assert "Detection" not in cfg


def test_task_none_with_an_image_field_is_classification(kw):
    kw["task"] = None
    assert _skill_call(kw).task == "classification"


_DETECT = {"task": "detection", "eval_data": None, "confirm_no_seed": True}


@pytest.mark.parametrize(
    "change, match",
    [
        ({"image_s3_prefix": None}, "s3_prefix"),
        ({"image_s3_prefix": "s3://b/images"}, "ending in '/'"),
        ({"image_field": "nope"}, r"^image_field 'nope' is not on the first row"),
        ({"text_fields": "image"}, "also a TextFields entry"),
        ({"task": "ner", "label_field": "gt_label"}, "supported for"),
        ({"match_iou": 0.7}, "labeling.detection only"),
        ({**_DETECT, "match_iou": 0.95}, "0.5 to 0.9"),
        ({**_DETECT, "match_iou": True}, "0.5 to 0.9"),
        ({"confidence_method": "verbalized", "confidence_estimator": "judge"}, "Estimator"),
        ({**_DETECT, "confidence_method": "agreement"}, "takes only Confidence.Method stated"),
        ({"label_field": "image"}, "LabelField"),
    ],
)
def test_image_refusals(kw, change, match):
    kw = {"image_field": "image", "image_s3_prefix": PREFIX, **kw, **change}
    with pytest.raises(DataPreparerOperatorError, match=match):
        R.prepare_round(**kw)


def test_the_request_builder_allows_an_optimizer_with_an_image_field():
    # The teacher now reads the images; the service refuses a teacher that cannot.
    doc = LR.build_labeling_request(
        task="classification",
        text_fields=[],
        spec_s3_uri="s3://b/spec.md",
        model_ids=["m"],
        dataset_name="d",
        output_s3_uri="s3://b/o/",
        input_s3_uri="s3://b/i.jsonl",
        image_field="image",
        image_s3_prefix=PREFIX,
        optimizer={"Mode": "protegi"},
    )
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Optimizer"] == {"Mode": "protegi"}


def test_empty_text_fields_without_an_image_field_is_still_refused(kw):
    with pytest.raises(DataPreparerOperatorError, match="at least one input field"):
        R.prepare_round(**kw)


def test_detection_without_an_image_field_is_refused_by_the_request_builder():
    with pytest.raises(LR.LabelingRequestError, match="needs ImageField"):
        LR.build_labeling_request(
            task="detection",
            text_fields=["t"],
            spec_s3_uri="s3://b/spec.md",
            model_ids=["m"],
            dataset_name="d",
            output_s3_uri="s3://b/o/",
            input_s3_uri="s3://b/i.jsonl",
        )


def test_text_only_request_is_unchanged(kw):
    kw.update(text_fields="image")
    plan = R.prepare_round(**kw)
    cfg = plan.document["GenerationConfig"]["DatasetOptions"]["Config"]
    assert set(cfg) == {"TextFields", "EvaluationData"}
    assert "image_field" not in plan.invocation and "match_iou" not in plan.invocation
    assert "image_field" not in plan.request


class TestDetectionOptions:
    def test_serializes_with_the_wire_name(self):
        opts = S.DetectionLabelingOptions(
            image_field=S.ImageField(field="im", s3_prefix=PREFIX),
            detection=S.Detection(match_iou=0.6),
        )
        assert opts.to_dataset_options() == {
            "Type": "labeling.detection",
            "Config": {
                "ImageField": {"Field": "im", "S3Prefix": PREFIX},
                "TextFields": [],
                "Detection": {"MatchIoU": 0.6},
            },
        }

    def test_needs_the_image_and_a_valid_iou(self):
        with pytest.raises(ValueError, match="needs image_field"):
            S.DetectionLabelingOptions(text_fields=["t"])
        for bad in (0.49, 0.91):
            with pytest.raises(ValueError, match="0.5 to 0.9"):
                S.Detection(match_iou=bad)
        assert S.Detection().match_iou is None

    def test_takes_no_confidence_optimizer_or_review(self):
        for key in ("confidence", "optimizer", "review"):
            with pytest.raises(ValueError):
                S.DetectionLabelingOptions(
                    image_field=S.ImageField(field="im", s3_prefix=PREFIX), **{key: {}}
                )

    def test_gold_column_is_not_the_image_column(self):
        with pytest.raises(ValueError, match="label_field"):
            S.DetectionLabelingOptions(
                image_field=S.ImageField(field="im", s3_prefix=PREFIX),
                evaluation_data=S.EvaluationData(label_field="im", s3_uri="s3://b/g.jsonl"),
            )


# --- detection with stated box confidence (one model) --------------------------------------------


def _corpus(kw, **extra):
    kw.update(
        task="detection",
        stage="corpus",
        label_field="gt_objects",
        eval_data=None,
        confirm_no_seed=True,
        out=kw["out"].replace("dev_pred.jsonl", "labeled_dataset.json"),
        review_dataset_name="boxes-review",
    )
    return _skill_call(kw, **extra)


def test_stated_detection_corpus_run_labels_with_one_model(kw):
    plan = _corpus(kw, confidence_method="stated")
    gen = plan.document["GenerationConfig"]
    assert gen["DatasetOptions"]["Config"]["Confidence"] == {"Method": "stated"}
    assert [m["ModelId"] for m in gen["ModelConfig"]["SampleGenerationModelConfigs"]] == [
        "us.anthropic.claude-sonnet-4-6"
    ]
    assert gen.get("SampleGenerationStrategy") != "Jury"
    typed = LR.labeling_options_from_document(plan.document)
    assert isinstance(typed, S.DetectionLabelingOptions)
    assert typed.confidence == S.Confidence(method="stated")
    assert typed.to_dataset_options() == gen["DatasetOptions"]


def test_stated_detection_ignores_a_jury_with_a_note(kw):
    plan = _corpus(
        kw,
        confidence_method="stated",
        jury_models="us.anthropic.claude-haiku-5-5,us.anthropic.claude-sonnet-4-6",
    )
    models = plan.document["GenerationConfig"]["ModelConfig"]["SampleGenerationModelConfigs"]
    assert len(models) == 1
    assert any(
        "labeling.detection with Confidence.Method stated labels with one model" in w
        for w in plan.warnings
    )


def test_detection_corpus_run_without_confidence_still_needs_a_jury(kw):
    with pytest.raises(
        (DataPreparerOperatorError, LR.LabelingRequestError), match="votes a jury of at least"
    ):
        _corpus(kw)


@pytest.mark.parametrize(
    "extra",
    [
        {"confidence_method": "agreement"},
        {"confidence_method": "verbalized"},
        {"confidence_method": "stated", "confidence_floor_bypass": True},
    ],
)
def test_detection_refuses_every_other_confidence_setting(kw, extra):
    with pytest.raises(
        (DataPreparerOperatorError, LR.LabelingRequestError),
        match="takes only Confidence.Method stated",
    ):
        _corpus(kw, **extra)


def test_the_request_builder_refuses_recalibration_on_detection():
    with pytest.raises(LR.LabelingRequestError, match="takes only Confidence.Method stated"):
        LR.build_labeling_request(
            task="detection",
            text_fields=[],
            spec_s3_uri="s3://b/spec.md",
            model_ids=["m1"],
            dataset_name="d",
            output_s3_uri="s3://b/o/",
            input_s3_uri="s3://b/i.jsonl",
            image_field="image",
            image_s3_prefix=PREFIX,
            confidence_method="stated",
            confidence_recalibration="platt",
        )


def test_the_request_builder_refuses_a_stated_detection_jury():
    with pytest.raises(
        LR.LabelingRequestError, match="labels a corpus run \\(Routing\\) with one model"
    ):
        LR.build_labeling_request(
            task="detection",
            text_fields=[],
            spec_s3_uri="s3://b/spec.md",
            model_ids=["m1", "m2"],
            dataset_name="d",
            output_s3_uri="s3://b/o/",
            input_s3_uri="s3://b/i.jsonl",
            image_field="image",
            image_s3_prefix=PREFIX,
            review_dataset_name="r",
            confidence_method="stated",
        )


class TestDetectionStatedConfidence:
    def test_serializes_with_the_wire_name(self):
        opts = S.DetectionLabelingOptions(
            image_field=S.ImageField(field="im", s3_prefix=PREFIX),
            confidence=S.Confidence(method="stated"),
        )
        assert opts.to_dataset_options()["Config"]["Confidence"] == {"Method": "stated"}

    @pytest.mark.parametrize(
        "conf",
        [
            {"method": "agreement"},
            {"method": "verbalized"},
            {"method": "stated", "floor_bypass": True},
            {"method": "stated", "recalibration": "platt"},
            {"method": "agreement", "estimator": "judge"},
        ],
    )
    def test_takes_method_stated_only(self, conf):
        with pytest.raises(ValueError, match="takes only confidence=Confidence"):
            S.DetectionLabelingOptions(
                image_field=S.ImageField(field="im", s3_prefix=PREFIX),
                confidence=S.Confidence(**conf),
            )


# --- trained vote: the gold left after the demos must reach MinGoldRows --------------------------


def _voted_corpus(tmp_path, kw, demos):
    gold = [{"id": f"g{i}", "image": f"g{i}.png", "gt_label": "ab"[i % 2]} for i in range(100)]
    kw.update(
        stage="corpus",
        label_field="gt_label",
        eval_data=_write(tmp_path / "gold.jsonl", gold),
        out=kw["out"].replace("dev_pred.jsonl", "labeled_dataset.json"),
        review_dataset_name="votes-review",
        target=0.9,
        jury_models="us.anthropic.claude-haiku-5-5,us.anthropic.claude-sonnet-4-6",
    )
    if demos:
        kw.update(demos=_write(tmp_path / "demos.jsonl", demos), demos_per_class=1)
    return _skill_call(kw, trained_vote={"Role": "agree", "MinGoldRows": 100})


def test_trained_vote_with_enough_gold_after_the_demos_is_planned(tmp_path, kw):
    plan = _voted_corpus(tmp_path, kw, [])
    config = plan.document["GenerationConfig"]["DatasetOptions"]["Config"]
    assert config["TrainedVote"] == {"Role": "agree", "MinGoldRows": 100}
    assert not [w for w in plan.warnings if "MinGoldRows" in w]


def test_trained_vote_short_of_min_gold_rows_after_the_demos_is_warned(tmp_path, kw):
    # one demo is a gold row's twin (same image): the job would get 99 gold rows and fail at 100
    demos = [
        {"id": "x0", "image": "g0.png", "gt_label": "a"},
        {"id": "x1", "image": "x1.png", "gt_label": "b"},
    ]
    plan = _voted_corpus(tmp_path, kw, demos)
    (w,) = [w for w in plan.warnings if "MinGoldRows" in w]
    assert w.startswith(
        "WARNING: trained_vote needs at least 100 gold rows (MinGoldRows) and 99 are left"
    )


# --- trained vote: a classifier role needs gold in every Label Set class ----------------------


def _class_gold_corpus(tmp_path, kw, labels, trained_vote):
    gold = [{"id": f"g{i}", "image": f"g{i}.png", "gt_label": lb} for i, lb in enumerate(labels)]
    kw.update(
        stage="corpus",
        label_field="gt_label",
        eval_data=_write(tmp_path / "gold.jsonl", gold),
        out=kw["out"].replace("dev_pred.jsonl", "labeled_dataset.json"),
        review_dataset_name="votes-review",
        target=0.9,
        jury_models="us.anthropic.claude-haiku-5-5,us.anthropic.claude-sonnet-4-6",
    )
    plan = _skill_call(kw, trained_vote=trained_vote)
    return [w for w in plan.warnings if "every Label Set class" in w]


def test_trained_vote_cascade_with_a_thin_class_is_warned(tmp_path, kw):
    # 4 gold rows of class b: the job needs 5 in every class for Role cascade
    (w,) = _class_gold_corpus(tmp_path, kw, ["a"] * 146 + ["b"] * 4, {"Role": "cascade"})
    assert w.startswith("WARNING: trained_vote Role cascade needs at least 5 gold rows")
    assert "1 of 2 classes have fewer" in w


def test_trained_vote_cascade_with_five_per_class_is_not_warned(tmp_path, kw):
    assert not _class_gold_corpus(tmp_path, kw, ["a"] * 145 + ["b"] * 5, {"Role": "cascade"})


def test_trained_vote_agree_with_a_thin_class_is_not_warned(tmp_path, kw):
    assert not _class_gold_corpus(tmp_path, kw, ["a"] * 146 + ["b"] * 4, {"Role": "agree"})


def test_trained_vote_agree_jury_on_uncertain_with_a_thin_class_is_warned(tmp_path, kw):
    tv = {"Role": "agree", "JuryOn": "uncertain"}
    (w,) = _class_gold_corpus(tmp_path, kw, ["a"] * 146 + ["b"] * 4, tv)
    assert "1 of 2 classes" in w
