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
"""Unit tests for ``Config.Scoring.SubgroupField`` (opt-in): the typed ``subgroup_field``.

The service's CreateJob validator is the source of truth: ``SubgroupField`` is a non-blank
name of at most 256 characters, needs EvaluationData and is not its LabelField. The job
summary's ``Subgroups`` block and the always-on ``ModelVersions`` block reach the run-log
summary.
"""

from __future__ import absolute_import

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.request import (
    labeling_options_from_document,
)


def _options(subgroup_field=None, evaluation_data=True, cls=S.ClassificationLabelingOptions):
    kwargs = dict(
        text_fields=["text"], scoring=S.Scoring(target=0.9, subgroup_field=subgroup_field)
    )
    if evaluation_data:
        kwargs["evaluation_data"] = S.EvaluationData(
            label_field="label", s3_uri="s3://b/gold.jsonl"
        )
    return cls(**kwargs)


def test_absent_is_off_and_the_config_is_unchanged():
    assert _options().to_dataset_options()["Config"]["Scoring"] == {"Target": 0.9}


@pytest.mark.parametrize(
    "cls", [S.ClassificationLabelingOptions, S.NerLabelingOptions, S.QaLabelingOptions]
)
def test_it_serializes_as_the_service_key(cls):
    config = _options("site", cls=cls).to_dataset_options()["Config"]
    assert config["Scoring"] == {"Target": 0.9, "SubgroupField": "site"}


@pytest.mark.parametrize("value", ["", "   ", "x" * (S.MAX_SUBGROUP_FIELD_CHARS + 1), 3, True])
def test_a_bad_name_is_refused(value):
    with pytest.raises(ValidationError, match="subgroup_field"):
        S.Scoring(target=0.9, subgroup_field=value)


def test_the_longest_name_the_service_takes_is_kept():
    name = "x" * S.MAX_SUBGROUP_FIELD_CHARS
    assert S.Scoring(target=0.9, subgroup_field=name).subgroup_field == name


def test_it_needs_evaluation_data():
    with pytest.raises(ValidationError, match="so it needs evaluation_data"):
        _options("site", evaluation_data=False)


def test_it_must_not_be_the_label_field():
    with pytest.raises(ValidationError, match="label_field; name a field of its own"):
        _options("label")


def test_it_must_not_be_a_text_field_or_the_image_field():
    with pytest.raises(ValidationError, match="is a text field or the image field"):
        _options("text")
    with pytest.raises(ValidationError, match="is a text field or the image field"):
        S.ClassificationLabelingOptions(
            image_field=S.ImageField(field="image", s3_prefix="s3://my-bucket/images/"),
            evaluation_data=S.EvaluationData(label_field="label", s3_uri="s3://b/gold.jsonl"),
            scoring=S.Scoring(target=0.9, subgroup_field="image"),
        )


def test_a_document_with_the_key_round_trips():
    document = {
        "GenerationConfig": {
            "DatasetOptions": {
                "Type": "labeling.classification",
                "Config": {
                    "TextFields": ["text"],
                    "EvaluationData": {"LabelField": "label", "S3Uri": "s3://b/gold.jsonl"},
                    "Scoring": {"Target": 0.9, "SubgroupField": "scanner"},
                },
            }
        }
    }
    options = labeling_options_from_document(document)
    assert options.scoring.subgroup_field == "scanner"
    assert options.to_dataset_options()["Config"]["Scoring"] == {
        "Target": 0.9,
        "SubgroupField": "scanner",
    }
    document["GenerationConfig"]["DatasetOptions"]["Config"]["Scoring"] = {"Target": 0.9}
    assert labeling_options_from_document(document).scoring.subgroup_field is None


def test_the_run_log_keeps_the_subgroups_and_model_versions_blocks():
    assert _round_parts.OPTION_SUMMARY_KEYS["Subgroups"] == "subgroups"
    assert _round_parts.OPTION_SUMMARY_KEYS["ModelVersions"] == "model_versions"
    assert {"Subgroups", "ModelVersions"} <= set(_round_parts._JOB_SUMMARY_KEYS)
