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
"""Golden tests for the APO input writer (task 2.2): split + row decomposition."""

import io
from types import SimpleNamespace
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization.dataset_source import (
    InlineDatasetSource,
    PreSplitDatasetSource,
    RegistryDatasetRegistrar,
    StubDatasetRegistrar,
    _read_jsonl_ref,
    _split,
    dataset_source_from_config,
    rows_to_apo_samples,
)

# --- split -------------------------------------------------------------------


def test_split_is_deterministic_for_a_fixed_seed():
    rows = [{"id": i, "query": "q%d" % i, "response": "r%d" % i} for i in range(50)]
    a = _split(rows, holdout_ratio=0.2, seed=42)
    b = _split(rows, holdout_ratio=0.2, seed=42)
    assert a.train_ids == b.train_ids
    assert a.heldout_ids == b.heldout_ids


def test_split_holds_out_the_ratio():
    rows = [{"id": i} for i in range(100)]
    out = _split(rows, holdout_ratio=0.2, seed=42, max_train=None)
    assert len(out.heldout_rows) == 20
    assert len(out.train_rows) == 80


def test_split_is_stratified_on_category():
    rows = [{"id": i, "category": "A"} for i in range(10)]
    rows += [{"id": 100 + i, "category": "B"} for i in range(10)]
    out = _split(rows, holdout_ratio=0.2, seed=1, max_train=None)
    held_cats = [r["category"] for r in out.heldout_rows]
    assert held_cats.count("A") == 2 and held_cats.count("B") == 2


def test_split_caps_train_without_starving_heldout():
    rows = [{"id": i} for i in range(200)]
    out = _split(rows, holdout_ratio=0.2, seed=7, max_train=5)
    assert len(out.train_rows) == 5
    assert len(out.heldout_rows) == 40  # held-out is taken before the cap


def test_split_records_seed_and_ids():
    rows = [{"id": i} for i in range(10)]
    out = _split(rows, holdout_ratio=0.2, seed=99, max_train=None)
    assert out.seed == 99
    assert len(out.train_ids) == len(out.train_rows)
    assert len(out.heldout_ids) == len(out.heldout_rows)


def test_inline_source_prepare_splits():
    rows = [{"id": i, "query": "q%d" % i, "response": "r%d" % i} for i in range(10)]
    prepared = InlineDatasetSource(rows).prepare(holdout_ratio=0.2)
    assert len(prepared.heldout_rows) == 2
    assert len(prepared.train_rows) == 8


# --- row decomposition -> APO evaluationSamples ------------------------------


def test_oss_query_response_shape():
    rows = [{"query": "2+2?", "response": "4"}]
    samples = rows_to_apo_samples(rows, template_vars=[], query_field="query")
    assert samples == [{"inputVariables": [{"query": "2+2?"}], "referenceResponse": "4"}]


def test_single_variable_binds_to_query_field():
    # A {{ticket}} template reads the row's query column.
    rows = [{"query": "my bill is wrong", "response": "billing"}]
    samples = rows_to_apo_samples(rows, template_vars=["ticket"], query_field="query")
    assert samples[0]["inputVariables"] == [{"ticket": "my bill is wrong"}]
    assert samples[0]["referenceResponse"] == "billing"


def test_multi_variable_binds_each_to_its_column():
    rows = [{"passage": "P", "question": "Q", "response": "A"}]
    samples = rows_to_apo_samples(rows, template_vars=["passage", "question"])
    assert samples[0]["inputVariables"] == [{"passage": "P"}, {"question": "Q"}]
    assert samples[0]["referenceResponse"] == "A"


def test_nova_messages_use_reference_answer():
    rows = [{"messages": [{"role": "user", "content": "Q"}], "reference_answer": "REF"}]
    samples = rows_to_apo_samples(rows, template_vars=[], query_field="query")
    assert samples[0]["inputVariables"] == [{"query": "Q"}]
    assert samples[0]["referenceResponse"] == "REF"


def test_openai_messages_fall_back_to_assistant_turn():
    # OpenAI messages[] carries the reference as the assistant turn, not reference_answer.
    rows = [
        {
            "messages": [
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "Paris"},
            ]
        }
    ]
    samples = rows_to_apo_samples(rows, template_vars=[], query_field="query")
    assert samples[0]["inputVariables"] == [{"query": "What is the capital of France?"}]
    assert samples[0]["referenceResponse"] == "Paris"


def test_reference_answer_wins_over_assistant_turn():
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "assistant-text"},
            ],
            "reference_answer": "explicit-ref",
        }
    ]
    samples = rows_to_apo_samples(rows, template_vars=[])
    assert samples[0]["referenceResponse"] == "explicit-ref"


def test_reference_response_omitted_when_absent():
    rows = [{"query": "Q"}]  # no response / reference
    samples = rows_to_apo_samples(rows, template_vars=[], query_field="query")
    assert "referenceResponse" not in samples[0]


# --- dataset versioning (registrar seam) -------------------------------------


def test_stub_registrar_returns_a_handle_without_aws():
    out = StubDatasetRegistrar().register("heldout", [{"query": "q"}], SimpleNamespace())
    assert out == "stub:dataset/heldout"


def test_registry_registrar_writes_jsonl_and_registers_a_version():
    ctx = SimpleNamespace(
        s3_base="s3://my-bucket/proj",
        region="us-west-2",
        run_id="run123",
        project_name="math-tutor",
    )
    rows = [{"query": "2+2?", "response": "4"}, {"query": "sky?", "response": "blue"}]

    fake_s3 = mock.Mock()
    created = SimpleNamespace(
        arn="arn:aws:sagemaker:us-west-2:111:hub-content/H/DataSet/math-tutor-heldout/3.0.0",
        version="3.0.0",
    )

    import sagemaker.ai_registry.dataset as ds_mod

    with (
        mock.patch("boto3.client", return_value=fake_s3),
        mock.patch.object(ds_mod.DataSet, "create", return_value=created) as create,
    ):
        arn = RegistryDatasetRegistrar(region="us-west-2").register("heldout", rows, ctx)

    # wrote the split to S3 as JSONL under datasets/<run>/<name>.jsonl
    put = fake_s3.put_object.call_args.kwargs
    assert put["Bucket"] == "my-bucket"
    assert put["Key"] == "proj/datasets/run123/heldout.jsonl"
    body = put["Body"].decode()
    assert body.count("\n") == 2 and '"response": "4"' in body
    # registered a DataSet version named <project>-<split> and returned <arn>:<version>
    assert create.call_args.kwargs["name"] == "math-tutor-heldout"
    assert create.call_args.kwargs["source"] == "s3://my-bucket/proj/datasets/run123/heldout.jsonl"
    assert arn == created.arn


def test_registry_registrar_requires_s3_base():
    import pytest

    with pytest.raises(ValueError, match="s3_base"):
        RegistryDatasetRegistrar().register("heldout", [{"q": 1}], SimpleNamespace(s3_base=None))


# --- pre-split source (skill owns the split) ---------------------------------


def test_presplit_returns_pair_without_splitting():
    train = [{"query": "q%d" % i, "response": "r%d" % i} for i in range(5)]
    heldout = [{"query": "h%d" % i, "response": "r%d" % i} for i in range(3)]
    out = PreSplitDatasetSource(train, heldout).prepare()
    assert out.train_rows == train
    assert out.heldout_rows == heldout
    assert out.versions_final is True


def test_presplit_honors_max_train_cap():
    train = [{"query": "q%d" % i} for i in range(250)]
    heldout = [{"query": "h%d" % i} for i in range(40)]
    out = PreSplitDatasetSource(train, heldout).prepare(max_train=100)
    assert len(out.train_rows) == 100  # APO per-template cap enforced
    assert len(out.heldout_rows) == 40  # held-out never capped
    assert len(out.train_ids) == 100


def test_presplit_ignores_split_params():
    train = [{"query": "q%d" % i} for i in range(10)]
    heldout = [{"query": "h%d" % i} for i in range(2)]
    out = PreSplitDatasetSource(train, heldout).prepare(holdout_ratio=0.5, seed=7, max_train=None)
    assert len(out.train_rows) == 10 and len(out.heldout_rows) == 2  # no re-split


def test_presplit_handle_prefers_version_then_s3_then_marker():
    src = PreSplitDatasetSource([], [])
    assert src._handle("s3://b/x", "arn:v1", "train") == "arn:v1"
    assert src._handle("s3://b/x", None, "train") == "s3://b/x"
    assert src._handle([{"q": 1}], None, "heldout") == "inline:presplit:heldout"


def test_presplit_uses_explicit_versions():
    out = PreSplitDatasetSource(
        [{"query": "q"}], [{"query": "h"}], train_version="arn:tr", heldout_version="arn:ho"
    ).prepare()
    assert out.train_version == "arn:tr" and out.heldout_version == "arn:ho"
    assert out.versions_final is True


def test_presplit_empty_sets_raise():
    with pytest.raises(ValueError, match="train set is empty"):
        PreSplitDatasetSource([], [{"query": "h"}]).prepare()
    with pytest.raises(ValueError, match="held-out set is empty"):
        PreSplitDatasetSource([{"query": "q"}], []).prepare()


def test_presplit_ids_are_prefixed_per_split():
    out = PreSplitDatasetSource([{"query": "q"}], [{"query": "h"}]).prepare()
    assert out.train_ids == ["train-row-0"]
    assert out.heldout_ids == ["heldout-row-0"]


def test_presplit_overlap_warns(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        PreSplitDatasetSource([{"query": "dup"}], [{"query": "dup"}]).prepare()
    assert "leakage" in caplog.text


def test_presplit_to_config_emits_refs_not_rows():
    src = PreSplitDatasetSource(
        "s3://b/train.jsonl", "s3://b/test.jsonl", train_version="arn:tr", seed=42
    )
    assert src.to_config() == {
        "kind": "presplit",
        "train": "s3://b/train.jsonl",
        "heldout": "s3://b/test.jsonl",
        "train_version": "arn:tr",
        "heldout_version": None,
        "require_heldout": True,
        "seed": 42,
    }


def test_presplit_round_trips_through_config():
    src = PreSplitDatasetSource([{"query": "q"}], [{"query": "h"}], train_version="arn:tr")
    rebuilt = dataset_source_from_config(src.to_config())
    assert isinstance(rebuilt, PreSplitDatasetSource)
    out = rebuilt.prepare()
    assert out.train_rows == [{"query": "q"}] and out.train_version == "arn:tr"


def test_read_jsonl_ref_list_and_local(tmp_path):
    assert _read_jsonl_ref([{"a": 1}]) == [{"a": 1}]
    p = tmp_path / "d.jsonl"
    p.write_text('{"x": 1}\n\n{"y": 2}\n')
    assert _read_jsonl_ref(str(p)) == [{"x": 1}, {"y": 2}]


def test_read_jsonl_ref_s3():
    fake = mock.Mock()
    fake.get_object.return_value = {"Body": io.BytesIO(b'{"a": 1}\n{"b": 2}\n')}
    with mock.patch("boto3.client", return_value=fake):
        rows = _read_jsonl_ref("s3://bucket/key.jsonl", region="us-west-2")
    assert rows == [{"a": 1}, {"b": 2}]
    assert fake.get_object.call_args.kwargs == {"Bucket": "bucket", "Key": "key.jsonl"}
