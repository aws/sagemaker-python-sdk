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
"""Unit tests for ``Config.Ner`` (opt-in, ``labeling.ner``): the typed ``ner`` field.

``Offsets`` gives each entity ``start`` and ``end`` (Unicode code points, end excluded),
``AllowOverlap`` (with ``Offsets``) lets spans nest or cross, ``MultiType`` lets one span
ship under several types. Unset, nothing changes: no key is sent and every pinned request
digest stays the same.
"""

from __future__ import absolute_import

import json

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer import Ner as TopLevelNer
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _round_parts
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

from .operators.job import test_round_image_options as IO

SPEC = "# Spec\nMark every `Person` and `Place`.\n## Label Set\n- Person\n- Place\n"
_NER_BASE = dict(IO._BASE, task="ner", text_fields=["text"], model_ids=["m1"],
                 label_field="gt_entities")  # fmt: skip


def _options(ner=None, text_fields=("text",)):
    return S.NerLabelingOptions(text_fields=list(text_fields), ner=ner)


def _request(**extra):
    return LR.build_labeling_request(**{**_NER_BASE, **extra})


# --- the typed shape -----------------------------------------------------------------------


def test_keys_and_defaults_match_the_design():
    assert S.NER_KEYS == ("Offsets", "AllowOverlap", "MultiType")
    assert S.NER_DEFAULT_OFFSETS is False
    assert S.NER_DEFAULT_ALLOW_OVERLAP is True
    assert S.NER_DEFAULT_MULTI_TYPE is False
    assert set(S.Ner.model_fields) == {"offsets", "allow_overlap", "multi_type"}
    assert TopLevelNer is S.Ner


def test_absent_is_off_and_the_config_has_no_ner_key():
    assert "Ner" not in _options().to_dataset_options()["Config"]


def test_it_serializes_with_the_service_key_names():
    ner = S.Ner(offsets=True, allow_overlap=False, multi_type=True)
    assert _options(ner).to_dataset_options()["Config"]["Ner"] == {
        "Offsets": True,
        "AllowOverlap": False,
        "MultiType": True,
    }


def test_unset_switches_are_not_sent_so_the_job_defaults_apply():
    assert _options(S.Ner(offsets=True)).to_dataset_options()["Config"]["Ner"] == {"Offsets": True}
    assert _options(S.Ner()).to_dataset_options()["Config"]["Ner"] == {}


def test_pascal_case_input_is_accepted():
    ner = S.Ner(Offsets=True, AllowOverlap=True, MultiType=False)
    assert (ner.offsets, ner.allow_overlap, ner.multi_type) == (True, True, False)


@pytest.mark.parametrize("value", ["true", 1, 0, "yes", [True]])
@pytest.mark.parametrize("key", ["offsets", "allow_overlap", "multi_type"])
def test_a_switch_that_is_not_a_boolean_is_refused(key, value):
    extra = {} if key == "offsets" else {"offsets": True}
    with pytest.raises(ValidationError, match="valid boolean"):
        S.Ner(**{**extra, key: value})


def test_a_stray_key_is_refused():
    with pytest.raises(ValidationError, match="offset_unit"):
        S.Ner(offsets=True, offset_unit="utf16")


@pytest.mark.parametrize("offsets", [None, False])
@pytest.mark.parametrize("overlap", [True, False])
def test_allow_overlap_needs_offsets_true(offsets, overlap):
    with pytest.raises(ValidationError, match="allow_overlap needs ner.offsets=True"):
        S.Ner(offsets=offsets, allow_overlap=overlap)


def test_multi_type_runs_without_offsets():
    assert _options(S.Ner(multi_type=True)).to_dataset_options()["Config"]["Ner"] == {
        "MultiType": True
    }


def test_offsets_need_exactly_one_text_field():
    with pytest.raises(ValidationError, match="exactly one text_fields entry.*got 2"):
        _options(S.Ner(offsets=True), text_fields=("text", "title"))
    assert _options(S.Ner(offsets=False), text_fields=("text", "title"))
    assert _options(S.Ner(multi_type=True), text_fields=("text", "title"))


@pytest.mark.parametrize(
    "cls", [S.ClassificationLabelingOptions, S.QaLabelingOptions, S.OrdinalLabelingOptions]
)
def test_other_tasks_do_not_take_it(cls):
    with pytest.raises(ValidationError, match="ner"):
        cls(text_fields=["text"], ner=S.Ner(offsets=True))


# --- the request builder and the document round trip ----------------------------------------


def test_unset_ner_keeps_every_pinned_request_digest():
    for args, digest in IO.PINNED.values():
        doc = LR.build_labeling_request(**{**IO._BASE, **args})
        assert _digest.sha256_json(doc, ascii=True) == digest


def test_unset_ner_leaves_a_ner_request_unchanged():
    doc = _request()
    assert "Ner" not in doc["GenerationConfig"]["DatasetOptions"]["Config"]
    assert doc == _request(ner=None)
    assert "ner" not in LR.request_summary(doc)


@pytest.mark.parametrize("as_kind", ["dict", "json", "typed"])
def test_the_builder_takes_an_object_its_json_text_or_the_typed_shape(as_kind):
    given = {"Offsets": True, "AllowOverlap": False, "MultiType": True}
    value = {
        "dict": given,
        "json": json.dumps(given),
        "typed": S.Ner(offsets=True, allow_overlap=False, multi_type=True),
    }[as_kind]
    doc = _request(ner=value)
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Ner"] == given
    assert LR.request_summary(doc)["ner"] == given
    config = LR.to_dataset_job_config(doc).dataset_options.to_dataset_options()["Config"]
    assert config["Ner"] == given


def test_an_empty_ner_is_sent_as_given():
    doc = _request(ner={})
    assert doc["GenerationConfig"]["DatasetOptions"]["Config"]["Ner"] == {}


@pytest.mark.parametrize(
    "value, match",
    [
        ("{not json", "Ner is not valid JSON"),
        ([True], "Ner is an object"),
        ({"Offset": True}, r"unknown keys \['Offset'\]"),
        ({"Offsets": "true"}, "valid boolean"),
        ({"Offsets": 1}, "valid boolean"),
        ({"Offsets": True, "MultiType": None}, "Ner.MultiType must be true or false"),
        ({"AllowOverlap": True}, "allow_overlap needs ner.offsets=True"),
        ({"Offsets": False, "AllowOverlap": False}, "allow_overlap needs ner.offsets=True"),
    ],
)
def test_the_builder_refuses_a_bad_value(value, match):
    with pytest.raises(LR.LabelingRequestError, match=match):
        _request(ner=value)


def test_the_builder_refuses_offsets_with_two_text_fields():
    with pytest.raises(LR.LabelingRequestError, match="exactly one text_fields entry"):
        _request(ner={"Offsets": True}, text_fields=["text", "title"])


@pytest.mark.parametrize("task", ["classification", "qa"])
def test_the_builder_refuses_ner_on_another_task(task):
    with pytest.raises(LR.LabelingRequestError, match=f"not labeling.{task}"):
        _request(task=task, label_field="gt_label", ner={"Offsets": True})


def test_a_document_with_a_stray_ner_key_is_refused_by_name():
    doc = _request(ner={"Offsets": True})
    doc["GenerationConfig"]["DatasetOptions"]["Config"]["Ner"]["Unit"] = "utf16"
    with pytest.raises(ValidationError, match="Unit"):
        LR.labeling_options_from_document(doc)


# --- prepare_round, the skill's call shape ------------------------------------------------------


@pytest.fixture
def kw(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC)
    rows = [
        {
            "id": f"d{i}",
            "text": f"Ann Lee went to Paris {i}.",
            "title": "Trip",
            "gt_entities": [{"type": "Person", "text": "Ann Lee", "start": 0, "end": 7}],
        }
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
        task="ner",
        text_fields="text",
        eval_data=str(dev),
        s3_prefix="s3://b/p/",
        region="us-west-2",
        role_arn="arn:aws:iam::123456789012:role/r",
        run_id="run-1",
    )


def test_prepare_round_sends_ner_and_records_it(kw):
    given = '{"Offsets": true, "AllowOverlap": true}'
    plan = R.prepare_round(**kw, ner=given)
    request = json.loads(plan.request_text)
    assert request["GenerationConfig"]["DatasetOptions"]["Config"]["Ner"] == {
        "Offsets": True,
        "AllowOverlap": True,
    }
    assert plan.invocation["ner"] == given


@pytest.mark.parametrize("kind", ["dict", "typed"])
def test_prepare_round_records_an_object_as_json_text_that_replays(kw, kind):
    given = {"Offsets": True, "MultiType": True}
    value = given if kind == "dict" else S.Ner(offsets=True, multi_type=True)
    plan = R.prepare_round(**kw, ner=value)
    recorded = plan.invocation["ner"]
    assert isinstance(recorded, str) and json.loads(recorded) == given
    replay = R.prepare_round(**kw, ner=recorded)
    assert replay.request_text == plan.request_text


def test_prepare_round_without_ner_sends_none_and_records_none(kw):
    plan = R.prepare_round(**kw)
    assert (
        "Ner" not in json.loads(plan.request_text)["GenerationConfig"]["DatasetOptions"]["Config"]
    )
    assert "ner" not in plan.invocation
    assert plan.request_text == R.prepare_round(**kw, ner=None).request_text


def test_prepare_round_refuses_offsets_with_two_text_fields(kw):
    kw.update(text_fields="text,title")
    with pytest.raises(DataPreparerOperatorError, match="exactly one text_fields entry"):
        R.prepare_round(**kw, ner={"Offsets": True})


def test_the_run_log_keeps_the_ner_block_and_flag():
    assert _round_parts.OPTION_SUMMARY_KEYS["NerSpans"] == "ner_spans"
    assert "ner" in _round_parts.OPTION_INVOCATION_KEYS


def test_the_docs_state_the_offset_unit():
    for doc in (S.Ner.__doc__, LR.build_labeling_request.__doc__, R.prepare_round.__doc__):
        assert "Unicode code points" in doc and "excluded" in doc
