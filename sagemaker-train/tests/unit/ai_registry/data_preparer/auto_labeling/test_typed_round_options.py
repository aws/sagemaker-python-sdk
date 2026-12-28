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
"""Every typed key reaches a job through ``prepare_round`` and ``build_labeling_request``.

``ImageField.Residency``, ``ImageEmbedding.KeptSample`` and the ``Scoring`` keys past
``Target`` (``Reruns``, ``SubgroupField``, ``PriorTries``, ``CutoffQuantiles``,
``PerClassCheck``) have no flat parameter: the typed ``S.ImageField``, ``S.ImageEmbedding``
and ``S.Scoring`` objects carry them.
"""

from __future__ import absolute_import

import json

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

from .operators.job import test_round_image_options as IO

PREFIX = "s3://bkt/images/"
SCORING = dict(
    target=0.9,
    subgroup_field="site",
    prior_tries=110,
    cutoff_quantiles=[0.4, 0.5, 0.6],
)
SCORING_CONFIG = {
    "Target": 0.9,
    "SubgroupField": "site",
    "PriorTries": 110,
    "CutoffQuantiles": [0.4, 0.5, 0.6],
}


def _config(doc):
    return doc["GenerationConfig"]["DatasetOptions"]["Config"]


# --- the request builder ----------------------------------------------------------------------


def test_the_builder_takes_an_image_field_object_with_its_residency():
    doc = IO._request(
        image_field=S.ImageField(field="image", s3_prefix=PREFIX, residency="Regional"),
        image_s3_prefix=None,
    )
    assert _config(doc)["ImageField"] == {
        "Field": "image",
        "S3Prefix": PREFIX,
        "Residency": "Regional",
    }


def test_the_builder_refuses_an_image_field_object_beside_a_flat_prefix():
    with pytest.raises(LR.LabelingRequestError, match="image_s3_prefix"):
        IO._request(image_field=S.ImageField(field="image", s3_prefix=PREFIX))


def test_the_builder_takes_an_image_embedding_object_with_its_kept_sample():
    doc = IO._request(image_embedding=S.ImageEmbedding(group_field="g", kept_sample=40))
    assert _config(doc)["ImageEmbedding"] == {"GroupField": "g", "KeptSample": 40}


def test_the_builder_refuses_a_key_given_both_flat_and_in_the_object():
    with pytest.raises(LR.LabelingRequestError, match="GroupField"):
        IO._request(image_embedding=S.ImageEmbedding(group_field="g"), group_field="h")


def test_the_builder_takes_a_scoring_object_with_every_key():
    doc = IO._request(target=None, scoring=S.Scoring(**SCORING))
    assert _config(doc)["Scoring"] == SCORING_CONFIG
    assert LR.labeling_options_from_document(doc).scoring == S.Scoring(**SCORING)


def test_the_builder_takes_the_scoring_reruns():
    doc = IO._request(scoring=S.Scoring(target=0.9, reruns=S.Reruns(max_attempts=3)))
    assert _config(doc)["Scoring"] == {"Target": 0.9, "Reruns": {"MaxAttempts": 3}}


def test_the_builder_refuses_two_different_targets():
    with pytest.raises(LR.LabelingRequestError, match="Target"):
        IO._request(target=0.95, scoring=S.Scoring(**SCORING))


def test_the_builder_without_the_new_objects_keeps_every_pinned_request_digest():
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest

    for args, digest in IO.PINNED.values():
        doc = LR.build_labeling_request(**{**IO._BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest


# --- prepare_round, and its run log ------------------------------------------------------------


@pytest.fixture
def base(tmp_path):
    rows = [
        {"id": f"d{i}", "image": f"i{i}.png", "site": "xy"[i % 2], "gt_label": "ab"[i % 2]}
        for i in range(6)
    ]
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    spec = tmp_path / "spec.md"
    spec.write_text("# Spec\nLabel `a` or `b`.\n## Label Set\n- a\n- b\n", encoding="utf-8")
    return dict(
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
        s3_prefix="s3://bkt/p/",
        region="us-west-2",
        role_arn="arn:aws:iam::123456789012:role/r",
        run_id="run-1",
    )


def _typed():
    return dict(
        image_field=S.ImageField(field="image", s3_prefix=PREFIX, residency="Regional"),
        image_embedding=S.ImageEmbedding(kept_sample=40),
        scoring=S.Scoring(**SCORING),
    )


def test_prepare_round_sends_every_typed_key(base):
    plan = R.prepare_round(**base, **_typed())
    cfg = _config(plan.document)
    assert cfg["ImageField"]["Residency"] == "Regional"
    assert cfg["ImageEmbedding"] == {"KeptSample": 40}
    assert cfg["Scoring"] == SCORING_CONFIG


def test_prepare_round_records_the_objects_so_a_replay_sends_the_same_request(base):
    plan = R.prepare_round(**base, **_typed())
    invocation = json.loads(json.dumps(plan.invocation))
    replay = {k: invocation[k] for k in ("image_field", "image_embedding", "scoring")}
    assert "image_s3_prefix" not in invocation and "target" not in replay
    again = R.prepare_round(**base, **replay)
    assert _config(again.document) == _config(plan.document)


def test_prepare_round_refuses_an_image_embedding_object_without_an_image_field(base):
    with pytest.raises(DataPreparerOperatorError, match="image_embedding need image_field"):
        R.prepare_round(**dict(base, text_fields="image"), image_embedding={"KeptSample": 40})


def test_an_object_key_with_its_own_argument_gets_that_argument_s_checks(base):
    image = dict(image_field="image", image_s3_prefix=PREFIX)
    with pytest.raises(DataPreparerOperatorError, match="group_field 'nope' is not on the first"):
        R.prepare_round(**base, **image, image_embedding={"GroupField": "nope"})
    with pytest.raises(DataPreparerOperatorError, match="given twice"):
        R.prepare_round(**base, **image, group_field="site", image_embedding={"GroupField": "g"})
    plan = R.prepare_round(**base, **image, image_embedding={"GroupField": "site"})
    assert _config(plan.document)["ImageEmbedding"] == {"GroupField": "site"}
    assert plan.invocation["group_field"] == "site" and "image_embedding" not in plan.invocation
