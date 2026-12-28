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
"""Image options: quality gate, image embeddings, example retrieval, trained vote.

Typed shapes, the request builder, ``prepare_round`` with the skill's call shape, the
typed round trip, and the request digests of requests that set none of them.
"""

from __future__ import absolute_import

import json

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R

PREFIX = "s3://bkt/images/"
SPEC = "# Spec\nLabel `a` or `b` from the picture.\n## Label Set\n- a\n- b\n"
JURY = "us.anthropic.claude-haiku-5-5,us.anthropic.claude-sonnet-4-6"


def _image():
    return S.ImageField(field="image", s3_prefix=PREFIX)


def _gold():
    return S.EvaluationData(label_field="gt_label", s3_uri="s3://b/gold.jsonl")


def _corpus_options(**extra):
    """A typed image classification corpus run with gold rows and a target."""
    base = dict(
        image_field=_image(),
        evaluation_data=_gold(),
        routing=S.Routing(review_dataset_name="review"),
        scoring=S.Scoring(target=0.9),
    )
    return S.ClassificationLabelingOptions(**{**base, **extra})


def _typed_column(where, name):
    """The typed options that put ``name`` in the column ``where``."""
    if where == "text_fields":
        return {"text_fields": [name]}
    if where == "image_field.field":
        return {"image_field": S.ImageField(field=name, s3_prefix=PREFIX)}
    if where == "evaluation_data.label_field":
        return {"evaluation_data": S.EvaluationData(label_field=name, s3_uri="s3://b/gold.jsonl")}
    return {"image_embedding": S.ImageEmbedding(group_field=name)}


# --- typed shapes ---------------------------------------------------------------------------


class TestShapes:
    def test_all_four_serialize_with_the_wire_names(self):
        opts = _corpus_options(
            image_quality=S.ImageQuality(gate="fixed"),
            image_embedding=S.ImageEmbedding(
                model_id="amazon.titan-embed-image-v1", group_field="patient_id"
            ),
            demos=S.Demos(image_retrieval=S.ImageRetrieval(per_class=3)),
            trained_vote=S.TrainedVote(),
        )
        cfg = opts.to_dataset_options()["Config"]
        assert cfg["ImageQuality"] == {"Gate": "fixed"}
        assert cfg["ImageEmbedding"] == {
            "ModelId": "amazon.titan-embed-image-v1",
            "GroupField": "patient_id",
        }
        assert cfg["Demos"] == {"ImageRetrieval": {"PerClass": 3}}
        assert cfg["TrainedVote"] == {"Role": "cascade", "MinGoldRows": 150}

    def test_unset_parts_are_omitted(self):
        opts = _corpus_options(
            image_embedding=S.ImageEmbedding(),
            demos=S.Demos(image_retrieval=S.ImageRetrieval()),
        )
        cfg = opts.to_dataset_options()["Config"]
        assert cfg["ImageEmbedding"] == {}
        assert cfg["Demos"] == {"ImageRetrieval": {}}

    def test_none_set_leaves_the_config_unchanged(self):
        cfg = _corpus_options().to_dataset_options()["Config"]
        assert not {"ImageQuality", "ImageEmbedding", "TrainedVote", "Demos"} & set(cfg)

    def test_pascal_case_input_is_accepted(self):
        assert S.TrainedVote(Role="agree", MinGoldRows=200).role == "agree"
        assert S.ImageQuality(Gate="learned").gate == "learned"

    @pytest.mark.parametrize(
        "build, match",
        [
            (lambda: S.ImageQuality(gate="strict"), "fixed, learned"),
            (lambda: S.ImageRetrieval(per_class=0), "1 to 4"),
            (lambda: S.ImageRetrieval(per_class=5), "1 to 4"),
            (lambda: S.TrainedVote(role="vote"), "cascade, agree, classifier"),
            (lambda: S.TrainedVote(min_gold_rows=99), "100 to 5000"),
            (lambda: S.TrainedVote(min_gold_rows=5001), "100 to 5000"),
            (lambda: S.ImageEmbedding(model_id=" "), "must not be blank"),
            (lambda: S.ImageEmbedding(group_field=""), "must name a row column"),
            (lambda: S.TrainedVote(stack=True), "Extra inputs"),
            (lambda: S.ImageRetrieval(per_class=True), "valid integer"),
            (lambda: S.TrainedVote(min_gold_rows="150"), "valid integer"),
            (lambda: S.TrainedVote(min_gold_rows=150.0), "valid integer"),
            (lambda: S.ImageQuality(gate=1), "valid string"),
            (lambda: S.Demos(), "exactly one of s3_uri and image_retrieval"),
            (
                lambda: S.Demos(s3_uri="s3://b/d.jsonl", image_retrieval=S.ImageRetrieval()),
                "exactly one of s3_uri and image_retrieval",
            ),
        ],
    )
    def test_value_refusals(self, build, match):
        with pytest.raises(ValidationError, match=match):
            build()

    def test_demos_file_alone_still_works(self):
        assert S.Demos(s3_uri="s3://b/d.jsonl").model_dump(by_alias=True, exclude_none=True) == {
            "S3Uri": "s3://b/d.jsonl"
        }


class TestCombinations:
    @pytest.mark.parametrize(
        "extra",
        [
            {"image_quality": S.ImageQuality(gate="fixed")},
            {"trained_vote": S.TrainedVote()},
            {"demos": S.Demos(image_retrieval=S.ImageRetrieval())},
        ],
    )
    def test_each_needs_image_field(self, extra):
        with pytest.raises(ValidationError, match="need image_field"):
            S.ClassificationLabelingOptions(text_fields=["t"], **extra)

    def test_embedding_alone_is_refused_only_with_the_shift_check_off_and_another_key(self):
        with pytest.raises(ValidationError, match="read only by trained_vote"):
            _corpus_options(image_embedding=S.ImageEmbedding(model_id="m", shift_check="Off"))
        with pytest.raises(ValidationError, match="read only by trained_vote"):
            _corpus_options(image_embedding=S.ImageEmbedding(group_field="g", shift_check="Off"))
        _corpus_options(image_embedding=S.ImageEmbedding())  # the shift check reads it

    def test_shift_check_off_alone_skips_the_default_check(self):
        # The container's opt-out of the default Withhold check: ImageEmbedding {"ShiftCheck": "Off"} alone.
        opts = _corpus_options(image_embedding=S.ImageEmbedding(shift_check="Off"))
        assert opts.to_dataset_options()["Config"]["ImageEmbedding"] == {"ShiftCheck": "Off"}

    @pytest.mark.parametrize(
        "extra",
        [
            {"trained_vote": S.TrainedVote()},
            {"demos": S.Demos(image_retrieval=S.ImageRetrieval())},
        ],
    )
    def test_gold_features_refuse_the_optimizer_and_need_gold(self, extra):
        with pytest.raises(ValidationError, match="cannot be combined with optimizer"):
            S.ClassificationLabelingOptions(
                image_field=_image(), optimizer=S.Optimizer(mode="protegi"), **extra
            )
        with pytest.raises(ValidationError, match="need evaluation_data"):
            S.ClassificationLabelingOptions(image_field=_image(), **extra)

    def test_trained_vote_needs_routing_and_a_target_and_takes_no_confidence(self):
        with pytest.raises(ValidationError, match="needs routing and a scoring target"):
            S.ClassificationLabelingOptions(
                image_field=_image(), evaluation_data=_gold(), trained_vote=S.TrainedVote()
            )
        with pytest.raises(ValidationError, match="takes no confidence option"):
            _corpus_options(
                trained_vote=S.TrainedVote(), confidence=S.Confidence(method="agreement")
            )

    def test_retrieval_allows_confidence_and_a_refine_round(self):
        opts = S.ClassificationLabelingOptions(
            image_field=_image(),
            evaluation_data=_gold(),
            demos=S.Demos(image_retrieval=S.ImageRetrieval(per_class=2)),
            confidence=S.Confidence(method="verbalized", floor_bypass=True),
        )
        assert opts.demos.image_retrieval.per_class == 2

    @pytest.mark.parametrize("group", ["text", "image", "gt_label"])
    def test_group_field_is_not_an_input_or_the_gold_column(self, group):
        with pytest.raises(ValidationError, match="group_field must not be"):
            _corpus_options(
                text_fields=["text"],
                image_embedding=S.ImageEmbedding(group_field=group),
                trained_vote=S.TrainedVote(),
            )

    def test_learned_gate_needs_gold(self):
        with pytest.raises(ValidationError, match="'learned' needs evaluation_data"):
            S.ClassificationLabelingOptions(
                image_field=_image(), image_quality=S.ImageQuality(gate="learned")
            )
        S.ClassificationLabelingOptions(
            image_field=_image(), image_quality=S.ImageQuality(gate="fixed")
        )

    def test_detection_takes_the_quality_gate_only(self):
        opts = S.DetectionLabelingOptions(
            image_field=_image(), image_quality=S.ImageQuality(gate="fixed")
        )
        assert opts.to_dataset_options()["Config"]["ImageQuality"] == {"Gate": "fixed"}
        for extra in (
            {"trained_vote": S.TrainedVote()},
            {"image_embedding": S.ImageEmbedding()},
        ):
            with pytest.raises(ValidationError, match="Extra inputs"):
                S.DetectionLabelingOptions(image_field=_image(), **extra)
        with pytest.raises(ValidationError, match="labeling.classification only"):
            S.DetectionLabelingOptions(
                image_field=_image(), demos=S.Demos(image_retrieval=S.ImageRetrieval())
            )

    def test_text_tasks_refuse_them(self):
        with pytest.raises(ValidationError, match="Extra inputs"):
            S.NerLabelingOptions(text_fields=["t"], image_quality=S.ImageQuality(gate="fixed"))
        with pytest.raises(ValidationError, match="labeling.classification only"):
            S.NerLabelingOptions(
                text_fields=["t"], demos=S.Demos(image_retrieval=S.ImageRetrieval())
            )


# --- the request builder ----------------------------------------------------------------------

_BASE = dict(
    spec_s3_uri="s3://b/spec.md",
    dataset_name="d1",
    output_s3_uri="s3://b/out/",
    input_s3_uri="s3://b/in.jsonl",
    eval_s3_uri="s3://b/gold.jsonl",
    label_field="gt_label",
)
_IMAGE_CORPUS = dict(
    task="classification",
    text_fields=[],
    model_ids=["m1", "m2"],
    review_dataset_name="r1",
    target=0.9,
    image_field="image",
    image_s3_prefix=PREFIX,
)


def _request(**extra):
    return LR.build_labeling_request(**{**_BASE, **_IMAGE_CORPUS, **extra})


# Digests of requests built before these options existed, by the same arguments: a request that
# sets none of the new keys must not change, so a run in flight re-attaches.
PINNED_PREFIX = "s3://bkt/img/"
PINNED = {
    "text": (
        dict(task="classification", text_fields=["text"], model_ids=["m1", "m2"],
             review_dataset_name="r1", target=0.9),
        "c29abc810062ace11d84f570fd0110fde7c4272b88ea25a020c7cda9f7163930",
    ),
    "image": (
        dict(_IMAGE_CORPUS, image_s3_prefix=PINNED_PREFIX, demos_s3_uri="s3://b/demos.jsonl"),
        "4b07c4f66de85ff3e77f9365824fa897e0789571bcf1dca4c5ce74599cac1adc",
    ),
    "detect": (
        dict(task="detection", text_fields=[], model_ids=["m1"], review_dataset_name="r1",
             target=0.9, image_field="image", image_s3_prefix=PINNED_PREFIX, match_iou=0.6,
             confidence_method="stated", label_field="gt_objects"),
        "a718ab57f15631f67913729a79f7e51c35bcb3aa47ff675ed0a68788424bf6ee",
    ),
}  # fmt: skip


class TestRequest:
    @pytest.mark.parametrize("name", sorted(PINNED))
    def test_unset_options_keep_the_request_digest(self, name):
        args, digest = PINNED[name]
        doc = LR.build_labeling_request(**{**_BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest

    def test_all_options_build_and_round_trip(self):
        doc = _request(
            image_quality="learned",
            image_demos_per_class=2,
            image_embedding_model="amazon.titan-embed-image-v1",
            trained_vote={"Role": "agree", "MinGoldRows": 300},
            group_field="patient_id",
        )
        options = doc["GenerationConfig"]["DatasetOptions"]
        cfg = options["Config"]
        assert cfg["ImageQuality"] == {"Gate": "learned"}
        assert cfg["Demos"] == {"ImageRetrieval": {"PerClass": 2}}
        assert cfg["ImageEmbedding"] == {
            "ModelId": "amazon.titan-embed-image-v1",
            "GroupField": "patient_id",
        }
        assert cfg["TrainedVote"] == {"Role": "agree", "MinGoldRows": 300}
        typed = LR.labeling_options_from_document(doc)
        assert typed.to_dataset_options() == options
        assert LR.to_dataset_job_config(doc).dataset_options == typed
        summary = LR.request_summary(doc)
        assert summary["image_quality"] == {"Gate": "learned"}
        assert summary["trained_vote"]["Role"] == "agree"
        assert summary["image_retrieval"] == {"PerClass": 2}
        assert summary["image_embedding"]["GroupField"] == "patient_id"
        assert summary["demos"] is None

    def test_a_role_name_gets_the_default_gold_rows(self):
        assert _request(trained_vote="classifier")["GenerationConfig"]["DatasetOptions"]["Config"][
            "TrainedVote"
        ] == {"Role": "classifier", "MinGoldRows": 150}

    def test_optimizer_with_an_image_field_is_allowed(self):
        doc = LR.build_labeling_request(
            **{
                **_BASE,
                **_IMAGE_CORPUS,
                "model_ids": ["m1"],
                "review_dataset_name": None,
                "target": None,
                "optimizer": {"Mode": "protegi"},
                "image_quality": "fixed",
            }
        )
        cfg = doc["GenerationConfig"]["DatasetOptions"]["Config"]
        assert cfg["Optimizer"] == {"Mode": "protegi"}
        assert cfg["ImageQuality"] == {"Gate": "fixed"}

    @pytest.mark.parametrize(
        "extra, match",
        [
            ({"image_quality": "strict"}, "ImageQuality.Gate must be one of"),
            ({"image_demos_per_class": 5}, 'PerClass must be "auto" or an integer from 1 to 4'),
            ({"image_demos_per_class": True}, 'PerClass must be "auto" or an integer'),
            ({"image_demos_per_class": 2.0}, 'PerClass must be "auto" or an integer'),
            ({"trained_vote": "vote"}, "TrainedVote.Role must be one of"),
            ({"trained_vote": {"Role": "cascade", "MinGoldRows": 50}}, "MinGoldRows must be"),
            ({"trained_vote": {"Stack": True}}, "role name"),
            ({"trained_vote": 3}, "role name"),
            ({"image_embedding_model": " "}, "ModelId must be a non-blank"),
            ({"group_field": 7, "trained_vote": "cascade"}, "GroupField must be a non-blank"),
            (
                {"image_embedding_model": "m", "image_shift_check": "Off"},
                "read only by trained_vote",
            ),
            ({"trained_vote": "cascade", "confidence_method": "agreement"}, "no confidence"),
            ({"trained_vote": "cascade", "target": None}, "needs routing and a scoring"),
            (
                {"image_demos_per_class": 2, "demos_s3_uri": "s3://b/d.jsonl"},
                "Demos takes one source",
            ),
            ({"trained_vote": "cascade", "group_field": "gt_label"}, "group_field must not"),
        ],
    )
    def test_refusals_name_the_field(self, extra, match):
        with pytest.raises(LR.LabelingRequestError, match=match):
            _request(**extra)

    @pytest.mark.parametrize("name", ["vote_share", "fold", "decided_by"])
    @pytest.mark.parametrize(
        "where, extra",
        [
            ("text_fields", lambda n: {"text_fields": [n]}),
            ("image_field.field", lambda n: {"image_field": n}),
            ("evaluation_data.label_field", lambda n: {"label_field": n}),
            ("image_embedding.group_field", lambda n: {"group_field": n}),
        ],
    )
    def test_trained_vote_refuses_its_row_fields_as_input_columns(self, name, where, extra):
        msg = f"{where} {name}: a trained_vote job writes that row field itself"
        with pytest.raises(LR.LabelingRequestError, match=msg):
            _request(trained_vote="cascade", **extra(name))
        # The typed path refuses the same names.
        with pytest.raises(ValidationError, match=msg):
            _corpus_options(trained_vote=S.TrainedVote(), **_typed_column(where, name))
        # Without trained_vote the same column is accepted.
        if where != "image_embedding.group_field":
            _request(**extra(name))

    def test_they_need_an_image_field(self):
        with pytest.raises(LR.LabelingRequestError, match="need image_field"):
            LR.build_labeling_request(
                **{**_BASE, **_IMAGE_CORPUS, "text_fields": ["t"], "image_field": None,
                   "image_s3_prefix": None, "image_quality": "fixed"}
            )  # fmt: skip

    def test_gold_features_need_gold_rows(self):
        with pytest.raises(LR.LabelingRequestError, match="need evaluation_data"):
            LR.build_labeling_request(
                **{**_BASE, **_IMAGE_CORPUS, "eval_s3_uri": None, "label_field": None,
                   "image_demos_per_class": 2}
            )  # fmt: skip

    def test_detection_takes_the_gate(self):
        args, _ = PINNED["detect"]
        doc = LR.build_labeling_request(**{**_BASE, **args, "image_quality": "fixed"})
        cfg = doc["GenerationConfig"]["DatasetOptions"]["Config"]
        assert cfg["ImageQuality"] == {"Gate": "fixed"}
        for extra in ({"trained_vote": "cascade"}, {"image_demos_per_class": 2}):
            with pytest.raises(LR.LabelingRequestError, match="labeling.classification only"):
                LR.build_labeling_request(**{**_BASE, **args, **extra})

    @pytest.mark.parametrize(
        "key, value, match",
        [
            ("Demos", {"ImageRetrieval": {"PerClas": 2}}, "PerClas"),
            ("Demos", {}, "exactly one of s3_uri and image_retrieval"),
            ("ImageQuality", {"Gate": "fixed", "Bogus": 1}, "Bogus"),
            ("ImageEmbedding", {"ModelID": "x"}, "ModelID"),
            ("TrainedVote", {"Role": "cascade", "MinGoldRows": 150.0}, "valid integer"),
        ],
    )
    def test_round_trip_refuses_stray_or_empty_sub_keys(self, key, value, match):
        doc = _request(trained_vote="cascade")
        doc["GenerationConfig"]["DatasetOptions"]["Config"][key] = value
        with pytest.raises(ValidationError, match=match):
            LR.labeling_options_from_document(doc)

    def test_auto_per_class_leaves_it_to_the_job(self):
        cfg = _request(image_demos_per_class="auto")["GenerationConfig"]["DatasetOptions"]["Config"]
        assert cfg["Demos"] == {"ImageRetrieval": {}}

    @pytest.mark.parametrize("value, ok", [(0, False), (1, True), (4, True), (5, False)])
    def test_per_class_bounds(self, value, ok):
        if ok:
            _request(image_demos_per_class=value)
        else:
            with pytest.raises(LR.LabelingRequestError, match="PerClass"):
                _request(image_demos_per_class=value)

    @pytest.mark.parametrize("value, ok", [(99, False), (100, True), (5000, True), (5001, False)])
    def test_min_gold_rows_bounds(self, value, ok):
        vote = {"Role": "cascade", "MinGoldRows": value}
        if ok:
            _request(trained_vote=vote)
        else:
            with pytest.raises(LR.LabelingRequestError, match="MinGoldRows"):
                _request(trained_vote=vote)

    @pytest.mark.parametrize("group", ["  ", " patient", "patient "])
    def test_group_field_spaces_are_refused(self, group):
        with pytest.raises(LR.LabelingRequestError, match="GroupField must be a non-blank"):
            _request(trained_vote="cascade", group_field=group)

    def test_group_field_is_not_a_reserved_name(self):
        with pytest.raises(LR.LabelingRequestError, match="GroupField 'label' is a reserved"):
            _request(trained_vote="cascade", group_field="label")

    def test_a_non_value_error_names_the_field(self):
        with pytest.raises(LR.LabelingRequestError, match="^image_quality: Extra inputs"):
            LR.build_labeling_request(
                **{**_BASE, "task": "ner", "text_fields": ["t"], "model_ids": ["m"],
                   "label_field": "gt_spans", "image_quality": "fixed"}
            )  # fmt: skip

    def test_unknown_config_keys_are_still_refused_by_the_round_trip(self):
        doc = _request(image_quality="fixed")
        doc["GenerationConfig"]["DatasetOptions"]["Config"]["ImageStack"] = {}
        with pytest.raises(LR.LabelingRequestError, match="ImageStack"):
            LR.labeling_options_from_document(doc)


# --- prepare_round: the skill's call shape ------------------------------------------------------


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


@pytest.fixture
def kw(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC)
    rows = [
        {"id": f"d{i}", "image": f"i{i}.png", "patient_id": f"p{i // 2}", "gt_label": "ab"[i % 2]}
        for i in range(6)
    ]
    test = _write(tmp_path / "test.jsonl", rows)
    return dict(
        spec=str(spec),
        input_data=test,
        out=str(tmp_path / "work" / "labeled_dataset.json"),
        project_dir=str(tmp_path),
        stage="corpus",
        generation_model_id="us.anthropic.claude-sonnet-4-6",
        task="classification",
        text_fields="",
        eval_data=test,
        jury_models=JURY,
        review_dataset_name="images-review",
        target=0.9,
        s3_prefix="s3://b/p/",
        region="us-west-2",
        role_arn="arn:aws:iam::123456789012:role/r",
        run_id="run-1",
        image_field="image",
        image_s3_prefix=PREFIX,
    )


def _cfg(plan):
    return plan.document["GenerationConfig"]["DatasetOptions"]["Config"]


class TestPrepareRound:
    def test_skill_call_shape_with_every_option(self, kw):
        plan = R.prepare_round(
            **kw,
            image_quality="fixed",
            image_demos_per_class=2,
            image_embedding_model="amazon.titan-embed-image-v1",
            trained_vote="cascade",
            group_field="patient_id",
        )
        cfg = _cfg(plan)
        assert cfg["ImageQuality"] == {"Gate": "fixed"}
        assert cfg["Demos"] == {"ImageRetrieval": {"PerClass": 2}}
        assert cfg["TrainedVote"] == {"Role": "cascade", "MinGoldRows": 150}
        assert cfg["ImageEmbedding"]["GroupField"] == "patient_id"
        for key, value in (
            ("image_quality", "fixed"),
            ("image_demos_per_class", 2),
            ("trained_vote", "cascade"),
            ("group_field", "patient_id"),
        ):
            assert plan.invocation[key] == value
        assert "patient_id" not in plan.unpassed_fields
        typed = LR.labeling_options_from_document(plan.document)
        assert typed.to_dataset_options() == plan.document["GenerationConfig"]["DatasetOptions"]

    @pytest.mark.parametrize("option", [{"trained_vote": "cascade"}, {"image_demos_per_class": 2}])
    def test_gold_rows_keep_the_group_field(self, kw, option):
        # The job's folds group gold rows by GroupField; a gold file without it fails the job.
        plan = R.prepare_round(**kw, **option, group_field="patient_id")
        assert plan.gold_rows and all(
            g["patient_id"] == f"p{int(g['id'][1:]) // 2}" for g in plan.gold_rows
        )
        assert all(json.loads(line)["patient_id"] for line in plan.gold_text.splitlines())

    def test_gold_rows_without_a_group_field_are_unchanged(self, kw):
        plan = R.prepare_round(**kw, trained_vote="cascade")
        assert all(set(g) == {"id", "gt_label", "image"} for g in plan.gold_rows)

    def test_trained_vote_as_json_text(self, kw):
        plan = R.prepare_round(**kw, trained_vote='{"Role": "agree", "MinGoldRows": 120}')
        assert _cfg(plan)["TrainedVote"] == {"Role": "agree", "MinGoldRows": 120}

    def test_none_set_writes_no_new_key_or_invocation_entry(self, kw):
        plan = R.prepare_round(**kw)
        assert not {"ImageQuality", "ImageEmbedding", "TrainedVote", "Demos"} & set(_cfg(plan))
        for key in (
            "image_quality",
            "image_demos_per_class",
            "image_embedding_model",
            "trained_vote",
            "group_field",
        ):
            assert key not in plan.invocation

    def test_none_set_keeps_the_base_document_and_invocation(self, kw):
        # Recorded before these options existed, with this fixture: the re-attach fingerprint hashes
        # this document with the uploaded files, so an unchanged document keeps it.
        plan = R.prepare_round(**kw)
        assert _digest.sha256_json(plan.document, ascii=True) == (
            "79b941fc84ecc42abfaa7b9d2410b790fef53d1d02348281f413f67e50397876"
        )
        assert len(plan.invocation) == 28 and "trained_vote" not in plan.invocation

    def test_json_trained_vote_is_recorded_parsed(self, kw):
        plan = R.prepare_round(**kw, trained_vote='{"Role": "agree"}')
        assert plan.invocation["trained_vote"] == {"Role": "agree"}

    def test_only_the_options_given_are_named(self, kw):
        kw.update(image_field=None, image_s3_prefix=None, text_fields="image")
        with pytest.raises(DataPreparerOperatorError, match=r"^image_quality need image_field"):
            R.prepare_round(**kw, image_quality="fixed")

    def test_fixed_demos_and_image_examples_are_one_or_the_other(self, kw):
        kw.update(stage="dev", review_dataset_name=None, jury_models=None, target=None)
        with pytest.raises(DataPreparerOperatorError, match="cannot be combined with demos_per"):
            R.prepare_round(
                **kw, demos=kw["input_data"], demos_per_class=1, image_demos_per_class=2
            )

    @pytest.mark.parametrize(
        "change, match",
        [
            ({"image_field": None, "image_s3_prefix": None, "text_fields": "image",
              "image_quality": "fixed"}, "need image_field"),
            ({"trained_vote": "cascade", "group_field": "site"}, "group_field 'site' is not"),
            ({"trained_vote": "{not json"}, "not a valid JSON object"),
            ({"trained_vote": "vote"}, "TrainedVote.Role"),
            ({"image_quality": "fixed", "trained_vote": "cascade",
              "confidence_method": "verbalized"}, "no confidence"),
        ],
    )  # fmt: skip
    def test_refusals(self, kw, change, match):
        with pytest.raises(DataPreparerOperatorError, match=match):
            R.prepare_round(**{**kw, **change})


# --- Config.ImageEmbedding.ShiftCheck --------------------------------------------------------


class TestShiftCheck:
    @pytest.mark.parametrize("mode", S.IMAGE_SHIFT_CHECK_MODES)
    def test_typed_shape_serializes_each_mode(self, mode):
        opts = _corpus_options(
            image_embedding=S.ImageEmbedding(shift_check=mode),
            demos=S.Demos(image_retrieval=S.ImageRetrieval()),
        )
        assert opts.to_dataset_options()["Config"]["ImageEmbedding"] == {"ShiftCheck": mode}
        assert S.ImageEmbedding(ShiftCheck=mode).shift_check == mode

    @pytest.mark.parametrize("value", ["withhold", "", "On"])
    def test_typed_shape_refuses_other_values(self, value):
        with pytest.raises(ValidationError, match="Withhold, Warn, Off"):
            S.ImageEmbedding(shift_check=value)

    def test_request_builder_writes_and_round_trips_it(self):
        doc = _request(trained_vote="cascade", image_shift_check="Warn")
        options = doc["GenerationConfig"]["DatasetOptions"]
        assert options["Config"]["ImageEmbedding"] == {"ShiftCheck": "Warn"}
        assert LR.labeling_options_from_document(doc).to_dataset_options() == options

    @pytest.mark.parametrize(
        "extra, match",
        [
            ({"trained_vote": "cascade", "image_shift_check": "warn"}, "ShiftCheck must be one of"),
            ({"trained_vote": "cascade", "image_shift_check": True}, "ShiftCheck must be one of"),
            ({"image_shift_check": "Off", "group_field": "g"}, "read only by trained_vote"),
        ],
    )
    def test_request_builder_refuses(self, extra, match):
        with pytest.raises(LR.LabelingRequestError, match=match):
            _request(**extra)

    def test_prepare_round_passes_it_through(self, kw):
        plan = R.prepare_round(**kw, trained_vote="cascade", image_shift_check="Off")
        assert _cfg(plan)["ImageEmbedding"] == {"ShiftCheck": "Off"}
        assert plan.invocation["image_shift_check"] == "Off"

    def test_prepare_round_sends_off_alone(self, kw):
        plan = R.prepare_round(**kw, image_shift_check="Off")
        assert _cfg(plan)["ImageEmbedding"] == {"ShiftCheck": "Off"}

    def test_warn_is_an_opt_in_written_out(self, kw):
        # The container's default is Withhold; Warn reaches the job only when the caller writes it.
        plan = R.prepare_round(**kw, trained_vote="cascade", image_shift_check="Warn")
        assert _cfg(plan)["ImageEmbedding"] == {"ShiftCheck": "Warn"}

    def test_unset_writes_nothing(self, kw):
        plan = R.prepare_round(**kw, trained_vote="cascade")
        assert "ImageEmbedding" not in _cfg(plan)
        assert "image_shift_check" not in plan.invocation
