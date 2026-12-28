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
"""Unit tests for four opt-in image labeling keys, each off when unset.

``Config.TrainedVote.JuryOn`` ("all" or "uncertain"), ``Config.ImageEmbedding.KeptSample``
(1 to 500 kept rows), ``Config.Scoring.PerClassCheck`` (true or false) and the
``sam_agreement`` value of ``Config.Masks.Judge``. The container's config parser and the
service's CreateJob validator are the sources of the value sets, ranges and pairings.
A request that sets none of them serializes as it did before they were typed.
"""

from __future__ import absolute_import

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR

PREFIX = "s3://bkt/images/"


def _image(**extra):
    base = dict(
        text_fields=[],
        image_field=S.ImageField(field="image", s3_prefix=PREFIX),
        evaluation_data=S.EvaluationData(label_field="gt_label", s3_uri="s3://b/gold.jsonl"),
        routing=S.Routing(review_dataset_name="review"),
        scoring=S.Scoring(target=0.9),
    )
    base.update(extra)
    return S.ClassificationLabelingOptions(**base)


def _config(options):
    return options.to_dataset_options()["Config"]


# --- the off path: none of the four keys set --------------------------------------------------

_BASE = dict(
    spec_s3_uri="s3://b/spec.md",
    dataset_name="d1",
    output_s3_uri="s3://b/out/",
    input_s3_uri="s3://b/in.jsonl",
    eval_s3_uri="s3://b/gold.jsonl",
    label_field="gt_label",
)
_IMAGE = dict(
    task="classification",
    text_fields=[],
    model_ids=["m1", "m2"],
    review_dataset_name="r1",
    target=0.9,
    image_field="image",
    image_s3_prefix=PREFIX,
)

# Digests of requests built before these four keys existed, by the same arguments: a
# request that sets none of the four keys must serialize byte-identical.
PINNED = {
    "text": (
        dict(task="classification", text_fields=["text"], model_ids=["m1", "m2"],
             review_dataset_name="r1", target=0.9),
        "c29abc810062ace11d84f570fd0110fde7c4272b88ea25a020c7cda9f7163930",
    ),
    "trained_vote": (
        dict(_IMAGE, trained_vote={"Role": "agree", "MinGoldRows": 300}, group_field="site"),
        "6618008da53f771d34b989131e1fe30c7990ef6d6d2d79f1122745f5a99e1fb9",
    ),
    "shift_check": (
        dict(_IMAGE, image_shift_check="Withhold"),
        "71b0badee45369708d96e3aa4314319ba6f12fa5575b55656856bc76097e335c",
    ),
    "masks": (
        dict(_IMAGE, masks={"Field": "mask", "Format": "png", "GoldField": "true_mask", "Judge": "none"}),
        "779c0bb1d9da26305832f9cc09e435bf4fcd50d09d5873d6fcc2f7680172b2a5",
    ),
    "ner": (
        dict(task="ner", text_fields=["text"], model_ids=["m1", "m2"], review_dataset_name="r1",
             target=0.9),
        "ad89253c02e264d82aa3f52dc8b0f642f7668eb6a5be73a73c5e77167a3e409f",
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(PINNED))
def test_a_request_without_the_keys_is_byte_identical_to_the_base(name):
    args, digest = PINNED[name]
    doc = LR.build_labeling_request(**{**_BASE, **args})
    assert _digest.sha256_json(doc, ascii=True) == digest


def test_unset_keys_are_not_sent():
    config = _config(
        _image(
            image_embedding=S.ImageEmbedding(),
            trained_vote=S.TrainedVote(),
            masks=S.Masks(field="mask", format="png"),
        )
    )
    assert config["TrainedVote"] == {"Role": "cascade", "MinGoldRows": 150}
    assert config["ImageEmbedding"] == {}
    assert config["Scoring"] == {"Target": 0.9}
    assert config["Masks"] == {"Field": "mask", "Format": "png"}


# --- TrainedVote.JuryOn -------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["cascade", "agree"])
@pytest.mark.parametrize("jury_on", ["all", "uncertain"])
def test_jury_on_serializes_as_the_service_key(role, jury_on):
    config = _config(_image(trained_vote=S.TrainedVote(role=role, jury_on=jury_on)))
    assert config["TrainedVote"] == {"Role": role, "MinGoldRows": 150, "JuryOn": jury_on}


def test_jury_on_takes_the_pascal_case_key():
    assert S.TrainedVote(**{"Role": "agree", "JuryOn": "uncertain"}).jury_on == "uncertain"


@pytest.mark.parametrize("value", ["some", "Uncertain", "", True, 1])
def test_jury_on_outside_the_value_set_is_refused(value):
    with pytest.raises(ValidationError, match="jury_on"):
        S.TrainedVote(jury_on=value)


def test_jury_on_uncertain_with_role_classifier_is_refused():
    with pytest.raises(ValidationError, match="role classifier asks no jury"):
        S.TrainedVote(role="classifier", jury_on="uncertain")
    assert S.TrainedVote(role="classifier", jury_on="all").jury_on == "all"


def test_jury_on_through_the_plain_request_path():
    doc = LR.build_labeling_request(
        **{**_BASE, **_IMAGE, "trained_vote": {"Role": "agree", "JuryOn": "uncertain"}}
    )
    config = doc["GenerationConfig"]["DatasetOptions"]["Config"]
    assert config["TrainedVote"] == {"Role": "agree", "MinGoldRows": 150, "JuryOn": "uncertain"}
    with pytest.raises(LR.LabelingRequestError, match="JuryOn must be one of"):
        LR.build_labeling_request(**{**_BASE, **_IMAGE, "trained_vote": {"JuryOn": "rows"}})
    with pytest.raises(LR.LabelingRequestError, match="Role classifier asks no jury"):
        LR.build_labeling_request(
            **{**_BASE, **_IMAGE, "trained_vote": {"Role": "classifier", "JuryOn": "uncertain"}}
        )


# --- ImageEmbedding.KeptSample ----------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 29, 500])
def test_kept_sample_serializes_as_the_service_key(rows):
    config = _config(_image(image_embedding=S.ImageEmbedding(kept_sample=rows)))
    assert config["ImageEmbedding"] == {"KeptSample": rows}


def test_kept_sample_with_withhold_and_beside_trained_vote():
    config = _config(
        _image(
            image_embedding=S.ImageEmbedding(shift_check="Withhold", kept_sample=40),
            trained_vote=S.TrainedVote(),
        )
    )
    assert config["ImageEmbedding"] == {"ShiftCheck": "Withhold", "KeptSample": 40}


@pytest.mark.parametrize("rows", [0, -1, 501, True, 2.5, "29"])
def test_kept_sample_outside_the_service_range_is_refused(rows):
    with pytest.raises(ValidationError, match="kept_sample"):
        S.ImageEmbedding(kept_sample=rows)


@pytest.mark.parametrize("mode", ["Warn", "Off"])
def test_kept_sample_needs_a_withhold_shift_check(mode):
    with pytest.raises(ValidationError, match="kept_sample .* needs shift_check Withhold"):
        S.ImageEmbedding(shift_check=mode, kept_sample=29)


@pytest.mark.parametrize("drop", ["routing", "scoring"])
def test_kept_sample_needs_routing_and_a_target(drop):
    with pytest.raises(ValidationError, match="kept_sample .* needs routing and a scoring target"):
        _image(image_embedding=S.ImageEmbedding(kept_sample=29), **{drop: None})


# --- Scoring.PerClassCheck --------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False])
def test_per_class_check_serializes_as_the_service_key(value):
    config = _config(_image(scoring=S.Scoring(target=0.9, per_class_check=value)))
    assert config["Scoring"] == {"Target": 0.9, "PerClassCheck": value}


def test_per_class_check_on_a_text_classification_job():
    options = S.ClassificationLabelingOptions(
        text_fields=["text"],
        evaluation_data=S.EvaluationData(label_field="gt_label", s3_uri="s3://b/gold.jsonl"),
        scoring=S.Scoring(target=0.9, per_class_check=True),
    )
    assert _config(options)["Scoring"]["PerClassCheck"] is True


@pytest.mark.parametrize("value", [1, 0, "true", "yes"])
def test_per_class_check_must_be_a_bool(value):
    with pytest.raises(ValidationError, match="per_class_check"):
        S.Scoring(target=0.9, per_class_check=value)


@pytest.mark.parametrize("cls", [S.NerLabelingOptions, S.QaLabelingOptions])
def test_per_class_check_is_classification_only(cls):
    with pytest.raises(
        ValidationError, match="per_class_check checks each class of a classification job"
    ):
        cls(
            text_fields=["text"],
            evaluation_data=S.EvaluationData(label_field="gt_label", s3_uri="s3://b/gold.jsonl"),
            scoring=S.Scoring(target=0.9, per_class_check=True),
        )
    # False is the job as before, so any scored task takes it.
    cls(text_fields=["text"], scoring=S.Scoring(target=0.9, per_class_check=False))


def test_per_class_check_needs_evaluation_data():
    with pytest.raises(ValidationError, match="per_class_check .* needs evaluation_data"):
        S.ClassificationLabelingOptions(
            text_fields=["text"], scoring=S.Scoring(target=0.9, per_class_check=True)
        )


@pytest.mark.parametrize(
    "extra",
    [
        dict(image_embedding=S.ImageEmbedding(group_field="site"), trained_vote=S.TrainedVote()),
        dict(masks=S.Masks(field="mask", format="png")),
    ],
)
def test_per_class_check_refuses_a_group_aware_certificate(extra):
    with pytest.raises(ValidationError, match="group-aware"):
        _image(scoring=S.Scoring(target=0.9, per_class_check=True), **extra)


def test_per_class_check_round_trips_through_the_request_document():
    options = _image(scoring=S.Scoring(target=0.9, per_class_check=True))
    doc = {"GenerationConfig": {"DatasetOptions": options.to_dataset_options()}}
    assert LR.labeling_options_from_document(doc).scoring.per_class_check is True


# --- Masks.Judge sam_agreement ----------------------------------------------------------------


def test_sam_agreement_is_a_mask_judge_with_gold_masks():
    masks = S.Masks(field="mask", format="png", gold_field="true_mask", judge="sam_agreement")
    assert _config(_image(masks=masks))["Masks"]["Judge"] == "sam_agreement"
    assert S.MASK_JUDGES == ("none", "sam_agreement", "iou_predictor")


def test_iou_predictor_is_a_mask_judge_that_needs_gold_masks():
    masks = S.Masks(field="mask", format="png", gold_field="true_mask", judge="iou_predictor")
    assert _config(_image(masks=masks))["Masks"]["Judge"] == "iou_predictor"
    with pytest.raises(ValidationError, match="iou_predictor.* needs masks.gold_field"):
        S.Masks(field="mask", format="png", judge="iou_predictor")


def test_sam_agreement_needs_gold_masks():
    with pytest.raises(ValidationError, match="sam_agreement.* needs masks.gold_field"):
        S.Masks(field="mask", format="png", judge="sam_agreement")
    # The stub needs no gold masks.
    assert S.Masks(field="mask", format="png", judge="none").judge == "none"


def test_sam_agreement_is_not_a_corrector():
    with pytest.raises(ValidationError, match="masks.corrector must be one of none"):
        S.Masks(field="mask", format="png", gold_field="g", corrector="sam_agreement")


# --- the request document round trip carries all four ----------------------------------------


def test_the_request_document_round_trip_keeps_all_four():
    options = _image(
        image_embedding=S.ImageEmbedding(kept_sample=29),
        trained_vote=S.TrainedVote(role="agree", jury_on="uncertain"),
        scoring=S.Scoring(target=0.9, per_class_check=False),
    )
    doc = {"GenerationConfig": {"DatasetOptions": options.to_dataset_options()}}
    back = LR.labeling_options_from_document(doc)
    assert back.to_dataset_options() == options.to_dataset_options()
    masks = _image(masks=S.Masks(field="m", format="rle", gold_field="g", judge="sam_agreement"))
    doc = {"GenerationConfig": {"DatasetOptions": masks.to_dataset_options()}}
    assert LR.labeling_options_from_document(doc).masks.judge == "sam_agreement"


@pytest.mark.parametrize("corrector", ["edit", "edit_safe"])
def test_edit_corrector_needs_the_iou_predictor_judge_and_a_bitmap_format(corrector):
    assert S.MASK_CORRECTORS == ("none", "edit", "edit_safe")
    masks = S.Masks(
        field="mask",
        format="rle",
        gold_field="true_mask",
        judge="iou_predictor",
        corrector=corrector,
    )
    assert _config(_image(masks=masks))["Masks"]["Corrector"] == corrector
    for bad in ({"judge": "sam_agreement"}, {"judge": None}, {"format": "polygon"}):
        args = {
            "field": "mask",
            "format": "rle",
            "gold_field": "true_mask",
            "judge": "iou_predictor",
            "corrector": corrector,
            **bad,
        }
        with pytest.raises(ValidationError, match=f"corrector '{corrector}' needs"):
            S.Masks(**args)
