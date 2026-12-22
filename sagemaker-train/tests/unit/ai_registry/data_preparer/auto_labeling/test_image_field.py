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
"""Unit tests for ``image_field`` (``Config.ImageField``): opt-in image input for classification."""

from __future__ import absolute_import

import json

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as R
from sagemaker.ai_registry.data_preparer.auto_labeling.shapes import (
    ClassificationLabelingOptions,
    Confidence,
    EvaluationData,
    ImageField,
    JudgeModel,
    NerLabelingOptions,
    Optimizer,
    Review,
)

PREFIX = "s3://my-bucket/images/"


def _image(**kw):
    return ImageField(field="image", s3_prefix=kw.pop("s3_prefix", PREFIX), **kw)


class TestSerialization:
    def test_image_only_serializes_empty_text_fields(self):
        opts = ClassificationLabelingOptions(image_field=_image())
        assert opts.to_dataset_options() == {
            "Type": "labeling.classification",
            "Config": {"ImageField": {"Field": "image", "S3Prefix": PREFIX}, "TextFields": []},
        }

    def test_image_with_text_and_wire_names(self):
        opts = ClassificationLabelingOptions(
            text_fields=["note"], image_field={"Field": "image", "S3Prefix": PREFIX}
        )
        assert opts.to_dataset_options()["Config"]["TextFields"] == ["note"]
        assert opts.to_dataset_options()["Config"]["ImageField"]["S3Prefix"] == PREFIX

    def test_key_off_text_only_is_unchanged(self):
        out = ClassificationLabelingOptions(text_fields=["body"]).to_dataset_options()
        assert json.dumps(out, sort_keys=True) == (
            '{"Config": {"TextFields": ["body"]}, "Type": "labeling.classification"}'
        )

    def test_request_document_round_trip(self):
        opts = ClassificationLabelingOptions(
            image_field=_image(),
            evaluation_data=EvaluationData(label_field="gt", s3_uri="s3://b/gold.jsonl"),
        )
        doc = {"GenerationConfig": {"DatasetOptions": opts.to_dataset_options()}}
        assert R.labeling_options_from_document(doc).to_dataset_options() == (
            opts.to_dataset_options()
        )

    def test_request_summary_carries_the_image_field(self):
        opts = ClassificationLabelingOptions(image_field=_image())
        doc = {
            "DatasetName": "d",
            "GenerationConfig": {
                "DatasetOptions": opts.to_dataset_options(),
                "ModelConfig": {"SampleGenerationModelConfigs": [{"ModelId": "m"}]},
                "DatasetSpecification": {"SpecS3Uri": "s3://b/s.md"},
            },
            "OutputDataConfig": {"S3OutputPath": "s3://b/o/"},
        }
        assert R.request_summary(doc)["image_field"] == {"Field": "image", "S3Prefix": PREFIX}


class TestResidency:
    def test_residency_serializes_and_round_trips(self):
        opts = ClassificationLabelingOptions(image_field=_image(residency="Regional"))
        assert opts.to_dataset_options()["Config"]["ImageField"] == {
            "Field": "image",
            "S3Prefix": PREFIX,
            "Residency": "Regional",
        }
        doc = {"GenerationConfig": {"DatasetOptions": opts.to_dataset_options()}}
        assert R.labeling_options_from_document(doc).to_dataset_options() == (
            opts.to_dataset_options()
        )

    def test_document_residency_is_not_dropped(self):
        doc = {
            "GenerationConfig": {
                "DatasetOptions": {
                    "Type": "labeling.classification",
                    "Config": {
                        "TextFields": [],
                        "ImageField": {
                            "Field": "image",
                            "S3Prefix": PREFIX,
                            "Residency": "Regional",
                        },
                    },
                }
            }
        }
        typed = R.labeling_options_from_document(doc)
        assert typed.to_dataset_options()["Config"]["ImageField"]["Residency"] == "Regional"

    def test_document_unknown_image_field_key_is_refused(self):
        doc = {
            "GenerationConfig": {
                "DatasetOptions": {
                    "Type": "labeling.classification",
                    "Config": {
                        "TextFields": [],
                        "ImageField": {"Field": "image", "S3Prefix": PREFIX, "Region": "x"},
                    },
                }
            }
        }
        with pytest.raises(ValidationError):
            R.labeling_options_from_document(doc)

    @pytest.mark.parametrize("value", ["regional", "", "Global"])
    def test_unknown_residency_rejected(self, value):
        with pytest.raises(ValidationError, match="residency must be one of"):
            _image(residency=value)


class TestText:
    def test_text_only_still_requires_text_fields(self):
        with pytest.raises(ValidationError) as exc:
            ClassificationLabelingOptions()
        assert [e["loc"] for e in exc.value.errors()] == [("text_fields",)]

    def test_empty_text_fields_without_image_rejected(self):
        with pytest.raises(ValidationError, match="unless image_field is set"):
            ClassificationLabelingOptions(text_fields=[])

    def test_image_column_cannot_be_a_text_field(self):
        with pytest.raises(ValidationError, match="also be a text_fields"):
            ClassificationLabelingOptions(text_fields=["image"], image_field=_image())


class TestPrefix:
    @pytest.mark.parametrize(
        "prefix",
        [
            "",
            "images/",
            "http://b/images/",
            "s3:///images/",
            "s3://my-bucket/images",
            "s3://my-bucket/a/../images/",
            "s3://my-bucket/images/?x=1",
            "s3://my-bucket/im?x=1/",
            "s3://my-bucket/images/#f",
            "s3://my-bucket/im#f/",
            "s3://my-bucket//images/",
            "s3://b/images/",
            # The rest mirror the service (security review L3).
            "s3://my-bucket/",
            "s3://my-bucket/./images/",
            "s3://my-bucket/images/./",
            "s3://my-bucket/im\nages/",
            "s3://my-bucket/im\x7fages/",
            "s3://my-bucket/im\\ages/",
            "s3://B_ucket/images/",
            "s3://ab/images/",
            "s3://a..b/images/",
            "s3://my-bucket/" + "a" * 1024 + "/",
        ],
    )
    def test_bad_prefix_rejected(self, prefix):
        with pytest.raises(ValidationError, match="s3_prefix"):
            ImageField(field="image", s3_prefix=prefix)

    @pytest.mark.parametrize(
        "prefix",
        ["s3://my-bucket/images/", "s3://a.b-c/x/y z/", "s3://my-bucket/" + "a" * 1023 + "/"],
    )
    def test_plain_folder_accepted(self, prefix):
        assert ImageField(field="image", s3_prefix=prefix).s3_prefix == prefix

    def test_field_over_128_characters_rejected(self):
        assert ImageField(field="f" * 128, s3_prefix=PREFIX).field == "f" * 128
        with pytest.raises(ValidationError, match="at most 128 characters"):
            ImageField(field="f" * 129, s3_prefix=PREFIX)

    def test_blank_field_rejected(self):
        with pytest.raises(ValidationError, match="must name a row column"):
            ImageField(field=" ", s3_prefix=PREFIX)


class TestRefusals:
    @pytest.mark.parametrize(
        "extra",
        [
            {"review": Review(label_field="gt")},
            {
                "confidence": Confidence(
                    method="verbalized",
                    estimator="judge",
                    models=[JudgeModel(model_id="m")],
                )
            },
        ],
    )
    def test_options_that_do_not_carry_the_image_are_refused(self, extra):
        with pytest.raises(ValidationError, match="do not carry the image"):
            ClassificationLabelingOptions(image_field=_image(), **extra)

    def test_optimizer_is_allowed_with_images(self):
        # The teacher reads the images now; the service checks it is a vision model.
        opts = ClassificationLabelingOptions(
            image_field=_image(), optimizer=Optimizer(mode="protegi")
        )
        assert opts.to_dataset_options()["Config"]["Optimizer"] == {"Mode": "protegi"}

    def test_agreement_confidence_is_allowed(self):
        ClassificationLabelingOptions(
            image_field=_image(), confidence=Confidence(method="agreement")
        )

    def test_gold_label_column_is_not_the_image_column(self):
        with pytest.raises(ValidationError, match="label_field must not be"):
            ClassificationLabelingOptions(
                image_field=_image(),
                evaluation_data=EvaluationData(label_field="image", s3_uri="s3://b/g.jsonl"),
            )

    def test_other_tasks_refuse_image_field(self):
        with pytest.raises(ValidationError, match="detection only"):
            NerLabelingOptions(text_fields=["t"], image_field=_image())
