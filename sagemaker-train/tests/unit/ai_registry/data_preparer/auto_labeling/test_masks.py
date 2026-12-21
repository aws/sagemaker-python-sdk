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
"""Unit tests for ``Config.Masks`` (opt-in): the typed ``masks`` field.

Each image classification row may carry a given segmentation mask; the job keeps it,
changes it or sends it to review. The SDK carries the option: the typed shape, the
request builder, ``prepare_round`` (the skill's call shape), the document round trip
and the run-log summary block. Unset, nothing changes.
"""

from __future__ import absolute_import

import json

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

from .operators.job import test_round_image_options as IO

PREFIX = "s3://bkt/images/"
SPEC = "# Spec\nLabel `a` or `b` from the picture.\n## Label Set\n- a\n- b\n"


def _masks(**extra):
    return S.Masks(**{"field": "mask", "format": "png", **extra})


def _options(masks=None, **extra):
    base = dict(
        image_field=S.ImageField(field="image", s3_prefix=PREFIX),
        evaluation_data=S.EvaluationData(label_field="gt_label", s3_uri="s3://b/gold.jsonl"),
        routing=S.Routing(review_dataset_name="review"),
        scoring=S.Scoring(target=0.9),
    )
    return S.ClassificationLabelingOptions(**{**base, "masks": masks, **extra})


# --- the typed shape -----------------------------------------------------------------------


def test_absent_is_off_and_the_config_has_no_masks_key():
    assert "Masks" not in _options().to_dataset_options()["Config"]


def test_it_serializes_with_the_service_key_names():
    masks = _masks(
        gold_field="true_mask",
        iou_threshold=0.85,
        max_pixels=1000,
        max_polygon_points=50,
        judge="none",
        corrector="none",
    )
    assert _options(masks).to_dataset_options()["Config"]["Masks"] == {
        "Field": "mask",
        "Format": "png",
        "GoldField": "true_mask",
        "IoUThreshold": 0.85,
        "MaxPixels": 1000,
        "MaxPolygonPoints": 50,
        "Judge": "none",
        "Corrector": "none",
    }
    assert sorted(S.Masks.model_fields[n].alias for n in S.Masks.model_fields) == sorted(
        S.MASKS_KEYS
    )


def test_unset_keys_are_not_sent_so_the_job_defaults_apply():
    assert _options(_masks(format="rle")).to_dataset_options()["Config"]["Masks"] == {
        "Field": "mask",
        "Format": "rle",
    }


def test_pascal_case_input_is_accepted():
    masks = S.Masks(**{"Field": "mask", "Format": "polygon", "IoUThreshold": 0.5})
    assert (masks.field, masks.format, masks.iou_threshold) == ("mask", "polygon", 0.5)


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"field": " "}, "masks.field must name a row field"),
        ({"field": "x" * (S.MAX_MASK_FIELD_CHARS + 1)}, "at most 128 characters"),
        ({"field": "mask_decision"}, "a name the labeling output writes"),
        ({"gold_field": "mask_output"}, "a name the labeling output writes"),
        ({"gold_field": ""}, "masks.gold_field must name a row field"),
        ({"gold_field": "mask"}, "gold_field must differ from masks.field"),
        ({"format": "PNG"}, "masks.format must be one of png, rle, polygon"),
        ({"iou_threshold": 0.49}, "iou_threshold must be a number from 0.5 to 0.99"),
        ({"iou_threshold": 1.0}, "iou_threshold must be a number from 0.5 to 0.99"),
        ({"iou_threshold": True}, "iou_threshold must be a number"),
        ({"iou_threshold": "0.8"}, "iou_threshold must be a number"),
        ({"max_pixels": 0}, "max_pixels must be a whole number from 1 to 64000000"),
        ({"max_pixels": 8000 * 8000 + 1}, "max_pixels must be a whole number"),
        ({"max_polygon_points": 2}, "max_polygon_points must be a whole number from 3 to 100000"),
        ({"max_polygon_points": 100001}, "max_polygon_points must be a whole number"),
        ({"max_pixels": 1.5}, "max_pixels"),
        ({"judge": "vlm"}, "masks.judge must be one of none"),
        ({"corrector": "sam"}, "masks.corrector must be one of none"),
        ({"Bogus": 1}, "Bogus"),
    ],
)
def test_bad_values_are_refused(extra, match):
    with pytest.raises(ValidationError, match=match):
        _masks(**extra)


def test_format_and_field_are_required():
    with pytest.raises(ValidationError, match="format"):
        S.Masks(field="mask")
    with pytest.raises(ValidationError, match="field"):
        S.Masks(format="png")


def test_the_range_ends_are_kept():
    for value in (S.MIN_MASK_IOU, S.MAX_MASK_IOU):
        assert _masks(iou_threshold=value).iou_threshold == value
    assert _masks(max_pixels=S.MAX_MASK_MAX_PIXELS, max_polygon_points=3).max_pixels == 64000000


def test_it_needs_an_image_field():
    with pytest.raises(ValidationError, match="masks need image_field"):
        S.ClassificationLabelingOptions(text_fields=["text"], masks=_masks())


def test_other_tasks_do_not_take_it():
    with pytest.raises(ValidationError, match="masks"):
        S.DetectionLabelingOptions(
            image_field=S.ImageField(field="image", s3_prefix=PREFIX), masks=_masks()
        )
    with pytest.raises(ValidationError, match="masks"):
        S.NerLabelingOptions(text_fields=["text"], masks=_masks())


@pytest.mark.parametrize("field", ["field", "gold_field"])
@pytest.mark.parametrize("name", ["image", "caption"])
def test_a_mask_column_is_not_the_image_or_a_text_column(field, name):
    with pytest.raises(ValidationError, match=f"masks.{field} is also the image field"):
        _options(_masks(**{field: name}), text_fields=["caption"])


def test_review_and_optimizer_are_refused():
    with pytest.raises(ValidationError, match="masks cannot be combined with optimizer"):
        _options(_masks(), optimizer=S.Optimizer(mode="protegi"))


def test_gold_field_needs_gold_rows_and_its_own_column():
    with pytest.raises(ValidationError, match="gold_field needs evaluation_data"):
        _options(_masks(gold_field="true_mask"), evaluation_data=None, routing=None, scoring=None)
    with pytest.raises(ValidationError, match="must differ from the evaluation data's label_field"):
        _options(_masks(gold_field="gt_label"))
    # Without gold_field, gold rows are not needed (every mask goes to review).
    assert (
        _options(_masks(), evaluation_data=None, routing=None, scoring=None).masks.field == "mask"
    )


def test_the_given_mask_field_may_not_be_the_gold_class_field():
    """The container refuses a Masks.Field that is EvaluationData.LabelField; so does the SDK."""
    message = "masks.field must differ from the evaluation data's label_field"
    with pytest.raises(ValidationError, match=message):
        _options(_masks(field="gt_label"))
    no_gold = _options(_masks(field="gt_label"), evaluation_data=None, routing=None, scoring=None)
    assert no_gold.masks.field == "gt_label"


def test_class_hint_field_is_sent_by_its_service_name_and_must_be_its_own_column():
    opts = _options(_masks(gold_field="true_mask", class_hint_field="supplied_class"))
    assert opts.to_dataset_options()["Config"]["Masks"]["ClassHintField"] == "supplied_class"
    for other, match in (
        ("mask", "class_hint_field must be its own field"),
        ("true_mask", "class_hint_field must be its own field"),
        ("gt_label", "class_hint_field must differ from the evaluation data's label_field"),
        ("image", "is also the image field"),
    ):
        with pytest.raises(ValidationError, match=match):
            _options(_masks(gold_field="true_mask", class_hint_field=other))


# --- the request builder and the document round trip -----------------------------------------


def test_unset_masks_keep_every_pinned_request_digest():
    for args, digest in IO.PINNED.values():
        doc = LR.build_labeling_request(**{**IO._BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest


@pytest.mark.parametrize("given", [{"Field": "mask", "Format": "rle", "GoldField": "true_mask"}])
def test_the_builder_takes_an_object_or_its_json_text(given):
    for value in (given, json.dumps(given)):
        doc = IO._request(masks=value)
        cfg = doc["GenerationConfig"]["DatasetOptions"]["Config"]
        assert cfg["Masks"] == given
        options = LR.labeling_options_from_document(doc)
        assert options.masks.gold_field == "true_mask"
        assert options.to_dataset_options()["Config"]["Masks"] == given
        assert LR.request_summary(doc)["masks"] == given


@pytest.mark.parametrize(
    "value, match",
    [
        ("{not json", "Masks is not valid JSON"),
        ({"Field": "mask"}, "at least Field and Format"),
        (["mask"], "at least Field and Format"),
        ({"Field": "mask", "Format": "png", "Iou": 0.8}, r"unknown keys \['Iou'\]"),
        ({"Field": "mask", "Format": "tiff"}, "format must be one of"),
        ({"Field": "image", "Format": "png"}, "also the image field"),
    ],
)
def test_the_builder_refuses_a_bad_value(value, match):
    with pytest.raises(LR.LabelingRequestError, match=match):
        IO._request(masks=value)


def test_the_builder_refuses_masks_on_detection_and_without_images():
    args, _ = IO.PINNED["detect"]
    with pytest.raises(LR.LabelingRequestError, match="labeling.classification only"):
        LR.build_labeling_request(**{**IO._BASE, **args, "masks": {"Field": "m", "Format": "png"}})
    with pytest.raises(LR.LabelingRequestError, match="need image_field"):
        LR.build_labeling_request(
            **{**IO._BASE, **IO._IMAGE_CORPUS, "text_fields": ["t"], "image_field": None,
               "image_s3_prefix": None, "masks": {"Field": "m", "Format": "png"}}
        )  # fmt: skip


def test_a_document_with_a_stray_masks_key_is_refused_by_name():
    doc = IO._request(masks={"Field": "mask", "Format": "png"})
    doc["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"]["Threshold"] = 0.8
    with pytest.raises(ValidationError, match="Threshold"):
        LR.labeling_options_from_document(doc)


# --- prepare_round, the skill's call shape ------------------------------------------------------


@pytest.fixture
def kw(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC)
    rows = [
        {"id": f"d{i}", "image": f"i{i}.png", "mask": f"m{i}.png", "gt_label": "ab"[i % 2]}
        for i in range(6)
    ]
    dev = tmp_path / "dev.jsonl"
    dev.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return dict(
        spec=str(spec),
        input_data=str(dev),
        out=str(tmp_path / "work" / "dev_pred.jsonl"),
        project_dir=str(tmp_path),
        stage="dev",
        generation_model_id="us.anthropic.claude-sonnet-4-6",
        task="classification",
        text_fields="",
        eval_data=str(dev),
        s3_prefix="s3://b/p/",
        region="us-west-2",
        role_arn="arn:aws:iam::123456789012:role/r",
        run_id="run-1",
        image_field="image",
        image_s3_prefix=PREFIX,
    )


def test_prepare_round_sends_masks_and_records_them(kw):
    given = '{"Field": "mask", "Format": "png"}'
    plan = R.prepare_round(**kw, image_quality="fixed", masks=given)
    request = json.loads(plan.request_text)
    assert request["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"] == {
        "Field": "mask",
        "Format": "png",
    }
    assert plan.invocation["masks"] == given


def test_prepare_round_without_masks_sends_none_and_records_none(kw):
    plan = R.prepare_round(**kw, image_quality="fixed")
    assert (
        "Masks" not in json.loads(plan.request_text)["GenerationConfig"]["DatasetOptions"]["Config"]
    )
    assert "masks" not in plan.invocation


def test_prepare_round_refuses_masks_without_an_image_field(kw):
    kw.update(image_field=None, image_s3_prefix=None, text_fields="text")
    with pytest.raises(DataPreparerOperatorError, match="masks need image_field"):
        R.prepare_round(**kw, masks='{"Field": "mask", "Format": "png"}')


def _with_true_masks(kw):
    rows = [json.loads(line) for line in open(kw["eval_data"], encoding="utf-8")]
    with open(kw["eval_data"], "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(dict(r, true_mask="t" + r["mask"])) + "\n" for r in rows)
    return rows


@pytest.mark.parametrize("as_text", [True, False])
def test_gold_rows_keep_the_mask_fields(kw, as_text):
    # The job reads a gold row's given mask (and its true mask) from the gold file it is sent.
    rows = _with_true_masks(kw)
    given = {"Field": "mask", "Format": "png", "GoldField": "true_mask"}
    plan = R.prepare_round(
        **kw, image_quality="fixed", masks=json.dumps(given) if as_text else given
    )
    sent = [json.loads(line) for line in plan.gold_text.splitlines()]
    assert len(sent) == len(rows)
    for row, gold in zip(rows, sent):
        assert gold["mask"] == row["mask"] and gold["true_mask"] == "t" + row["mask"]


def test_gold_rows_keep_the_supplied_class_field(kw):
    # Masks.ClassHintField: the certificate reads each gold row's supplied class from the gold file it is sent.
    rows = _with_true_masks(kw)
    with open(kw["eval_data"], "w", encoding="utf-8") as fh:
        fh.writelines(
            json.dumps(dict(r, true_mask="t" + r["mask"], supplied="a")) + "\n" for r in rows
        )
    given = {
        "Field": "mask",
        "Format": "png",
        "GoldField": "true_mask",
        "ClassHintField": "supplied",
    }
    plan = R.prepare_round(**kw, image_quality="fixed", masks=given)
    sent = [json.loads(line) for line in plan.gold_text.splitlines()]
    assert len(sent) == len(rows) and all(g["supplied"] == "a" for g in sent)


def test_gold_rows_without_masks_are_unchanged(kw):
    _with_true_masks(kw)
    plan = R.prepare_round(**kw, image_quality="fixed")
    assert plan.gold_rows and all(set(g) == {"id", "gt_label", "image"} for g in plan.gold_rows)


def test_every_uploaded_gold_row_of_a_masks_job_has_the_mask_field(kw, monkeypatch):
    # Round trip: the EvaluationData file submit_round uploads, read back.
    from .operators.job import test_round as TR

    fake = TR._Fake().install(monkeypatch)
    plan = R.prepare_round(**kw, image_quality="fixed", masks='{"Field": "mask", "Format": "rle"}')
    R.submit_round(plan, **TR._shim(plan))
    uri, text = fake.uploads["EvaluationData"]
    uploaded = [json.loads(line) for line in text.splitlines()]
    assert uri == plan.eval_uri and len(uploaded) == 6
    assert all("mask" in g for g in uploaded)
    assert [g["mask"] for g in uploaded] == [f"m{i}.png" for i in range(6)]


# --- the run log ---------------------------------------------------------------------------------


def test_the_run_log_keeps_the_masks_block_and_flag():
    assert "Masks" in _round_parts.IMAGE_SUMMARY_KEYS
    assert "masks" in _round_parts.OPTION_INVOCATION_KEYS


# --- Config.Masks.ClassView: the class check with the given mask drawn ------------------------


def test_class_view_unset_is_not_sent_and_the_scaffold_document_is_unchanged():
    assert "ClassView" not in _options(_masks()).to_dataset_options()["Config"]["Masks"]
    assert _masks().class_view is None  # the job's default, "image"
    assert S.DEFAULT_MASK_CLASS_VIEW == "image" and S.MASK_CLASS_VIEWS == ("image", "overlay")
    doc = IO._request(masks={"Field": "mask", "Format": "png"})
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"] == {
        "Field": "mask",
        "Format": "png",
    }
    options = LR.labeling_options_from_document(doc)
    assert options.to_dataset_options()["Config"]["Masks"] == {"Field": "mask", "Format": "png"}


@pytest.mark.parametrize("view", ["image", "overlay"])
def test_class_view_serializes_as_the_service_key(view):
    masks = _masks(class_view=view)
    assert _options(masks).to_dataset_options()["Config"]["Masks"] == {
        "Field": "mask",
        "Format": "png",
        "ClassView": view,
    }
    assert S.Masks(**{"Field": "m", "Format": "rle", "ClassView": view}).class_view == view


@pytest.mark.parametrize("value", ["Overlay", "crop", "", True, 1, "none"])
def test_class_view_refuses_any_other_value(value):
    with pytest.raises(ValidationError, match="class_view"):
        _masks(class_view=value)


@pytest.mark.parametrize(
    "extra, name",
    [
        ({"optimizer": S.Optimizer(mode="protegi")}, "optimizer"),
        ({"trained_vote": S.TrainedVote(role="cascade")}, "trained_vote"),
        (
            {"demos": S.Demos(image_retrieval=S.ImageRetrieval(per_class=2))},
            "demos.image_retrieval",
        ),
        (
            {
                "confidence": S.Confidence(
                    method="agreement",
                    estimator="judge",
                    models=[S.JudgeModel(model_id="us.anthropic.claude-haiku-4-5")],
                )
            },
            "confidence.estimator",
        ),
    ],
)
def test_overlay_refuses_the_options_whose_calls_send_images_without_the_mask(extra, name):
    with pytest.raises(ValidationError, match=name.replace(".", r"\.")):
        _options(_masks(class_view="overlay"), **extra)
    assert name in S.MASK_OVERLAY_REFUSED


def test_overlay_refuses_trained_vote_and_image_demos_by_its_own_rule():
    """The two the scaffold's rules do not already refuse with masks or with image_field."""
    for extra in (
        {"trained_vote": S.TrainedVote(role="cascade")},
        {"demos": S.Demos(image_retrieval=S.ImageRetrieval(per_class=2))},
    ):
        with pytest.raises(ValidationError, match="class_view 'overlay' cannot be combined"):
            _options(_masks(class_view="overlay"), **extra)
        # The same option with the plain view is the scaffold's behavior: accepted.
        assert _options(_masks(class_view="image"), **extra).masks.class_view == "image"
        assert _options(_masks(), **extra).masks.class_view is None


def test_overlay_needs_an_image_field_and_classification():
    with pytest.raises(ValidationError, match="masks need image_field"):
        S.ClassificationLabelingOptions(text_fields=["text"], masks=_masks(class_view="overlay"))
    with pytest.raises(ValidationError, match="masks"):
        S.DetectionLabelingOptions(
            image_field=S.ImageField(field="image", s3_prefix=PREFIX),
            masks=_masks(class_view="overlay"),
        )


def test_overlay_needs_no_true_masks():
    """The class check reads gold classes only; GoldField stays optional."""
    options = _options(_masks(class_view="overlay"))
    assert options.masks.gold_field is None and options.masks.class_view == "overlay"


@pytest.mark.parametrize("as_text", [False, True])
def test_the_builder_and_round_trip_keep_class_view(as_text):
    given = {"Field": "mask", "Format": "polygon", "ClassView": "overlay", "Judge": "none"}
    doc = IO._request(masks=json.dumps(given) if as_text else given)
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"] == given
    options = LR.labeling_options_from_document(doc)
    assert options.masks.class_view == "overlay"
    assert options.to_dataset_options()["Config"]["Masks"] == given
    assert LR.request_summary(doc)["masks"] == given


@pytest.mark.parametrize(
    "value, match",
    [
        ({"Field": "mask", "Format": "png", "ClassView": "crop"}, "class_view must be one of"),
        (
            {"Field": "mask", "Format": "png", "Classview": "overlay"},
            r"unknown keys \['Classview'\]",
        ),
    ],
)
def test_the_builder_refuses_a_bad_class_view(value, match):
    with pytest.raises(LR.LabelingRequestError, match=match):
        IO._request(masks=value)


def test_the_builder_refuses_overlay_with_image_demos():
    with pytest.raises(LR.LabelingRequestError, match="class_view 'overlay' cannot be combined"):
        IO._request(
            masks={"Field": "mask", "Format": "png", "ClassView": "overlay"},
            image_demos_per_class=2,
        )
    doc = IO._request(masks={"Field": "mask", "Format": "png"}, image_demos_per_class=2)
    assert "ClassView" not in doc["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"]


def test_prepare_round_sends_class_view_and_records_it(kw):
    given = '{"Field": "mask", "Format": "png", "ClassView": "overlay"}'
    plan = R.prepare_round(**kw, image_quality="fixed", masks=given)
    request = json.loads(plan.request_text)
    assert request["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"] == {
        "Field": "mask",
        "Format": "png",
        "ClassView": "overlay",
    }
    assert plan.invocation["masks"] == given


def test_prepare_round_refuses_overlay_with_image_demos(kw):
    with pytest.raises(DataPreparerOperatorError, match="class_view 'overlay' cannot be combined"):
        R.prepare_round(
            **kw,
            image_quality="fixed",
            image_demos_per_class=2,
            masks='{"Field": "mask", "Format": "png", "ClassView": "overlay"}',
        )


@pytest.mark.parametrize("name", S.MASK_OVERLAY_REFUSED)
def test_the_overlay_rule_names_each_refused_option_on_its_own(name):
    """Optimizer and the estimator are also refused by earlier rules (masks, image_field).

    The overlay rule still names each, so lifting an earlier rule keeps overlay refusing it.
    """
    values = {
        "optimizer": S.Optimizer(mode="protegi"),
        "trained_vote": S.TrainedVote(role="cascade"),
        "demos.image_retrieval": S.Demos(image_retrieval=S.ImageRetrieval(per_class=2)),
        "confidence.estimator": S.Confidence(
            method="agreement",
            estimator="panel",
            models=[S.JudgeModel(model_id="us.anthropic.claude-haiku-4-5")],
        ),
    }
    field = name.split(".")[0]
    unset = dict(optimizer=None, trained_vote=None, demos=None, confidence=None)
    options = S.ClassificationLabelingOptions.model_construct(
        masks=_masks(class_view="overlay"), **{**unset, field: values[name]}
    )
    with pytest.raises(ValueError, match=f"cannot be combined with {name.replace('.', '[.]')}:"):
        options._check_mask_overlay()  # pylint: disable=protected-access
    plain = S.ClassificationLabelingOptions.model_construct(
        masks=_masks(class_view="overlay"), **unset
    )
    plain._check_mask_overlay()  # pylint: disable=protected-access


def test_duplicate_review_is_refused_before_anything_is_sent():
    # Neither the service nor the job reads Masks.DuplicateReview; CreateJob refuses it as an unknown key.
    with pytest.raises(ValidationError):
        S.Masks(**{"Field": "mask", "Format": "png", "DuplicateReview": True})
    with pytest.raises(LR.LabelingRequestError, match=r"unknown keys \['DuplicateReview'\]"):
        IO._request(masks={"Field": "mask", "Format": "png", "DuplicateReview": True})


def test_the_builder_sends_class_hint_field():
    given = {"Field": "mask", "Format": "png", "ClassHintField": "supplied_class"}
    doc = IO._request(masks=given)
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"] == given
    assert LR.labeling_options_from_document(doc).masks.class_hint_field == "supplied_class"


# --- typed objects, as the other object options take them ------------------------------------


def test_the_builder_takes_a_typed_masks_object():
    given = {"Field": "mask", "Format": "rle", "GoldField": "true_mask"}
    doc = IO._request(masks=_masks(format="rle", gold_field="true_mask"))
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Masks"] == given


def test_prepare_round_takes_a_typed_masks_object_and_keeps_the_mask_columns(kw):
    rows = _with_true_masks(kw)
    plan = R.prepare_round(**kw, image_quality="fixed", masks=_masks(gold_field="true_mask"))
    sent = [json.loads(line) for line in plan.gold_text.splitlines()]
    for row, gold in zip(rows, sent):
        assert gold["mask"] == row["mask"] and gold["true_mask"] == "t" + row["mask"]
    assert json.loads(json.dumps(plan.invocation))["masks"] == {
        "Field": "mask",
        "Format": "png",
        "GoldField": "true_mask",
    }


def test_the_builder_takes_a_typed_trained_vote_object():
    assert LR._trained_vote_config(S.TrainedVote(role="agree", min_gold_rows=200)) == {
        "Role": "agree",
        "MinGoldRows": 200,
    }
    assert LR._trained_vote_config(S.TrainedVote()) == LR._trained_vote_config({})
