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
"""PREPARING_DATA phase: pre-split consumption + prompt-placeholder guard."""

import logging

import pytest

from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.dataset_source import (
    InlineDatasetSource,
    PreSplitDatasetSource,
)
from sagemaker.train.prompt_optimization.manifest import RunManifest
from sagemaker.train.prompt_optimization.phases import prepare_data
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate

TRAIN = [{"query": "q", "response": "r"}]
HELDOUT = [{"query": "h", "response": "r"}]


def _ctx(**over):
    base = dict(
        project_name="p",
        model="m",
        prompt=PromptTemplate("Answer: {{query}}"),
        prompt_variable="query",
        offline=True,
    )
    base.update(over)
    return RunContext(**base)


def _manifest(tmp_path):
    return RunManifest(str(tmp_path / "manifest.json"))


def test_prepare_data_presplit_reuses_handles_and_skips_registrar(tmp_path):
    class _BoomRegistrar:
        def register(self, *a, **k):
            raise AssertionError("registrar must not run for a pre-split source")

    src = PreSplitDatasetSource(TRAIN, HELDOUT, train_version="arn:tr", heldout_version="arn:ho")
    ctx = _ctx(dataset_source=src, dataset_registrar=_BoomRegistrar())
    prepare_data(ctx, _manifest(tmp_path))
    assert ctx.dataset_version == "arn:tr"
    assert ctx.heldout_version == "arn:ho"
    assert len(ctx.apo_samples) == 1
    assert ctx.heldout_rows == HELDOUT


def test_prepare_data_inline_still_registers(tmp_path):
    calls = []

    class _Rec:
        def register(self, name, rows, ctx):
            calls.append(name)
            return "stub:%s" % name

    rows = [{"query": "q%d" % i, "response": "r%d" % i} for i in range(10)]
    ctx = _ctx(dataset_source=InlineDatasetSource(rows), dataset_registrar=_Rec())
    prepare_data(ctx, _manifest(tmp_path))
    assert sorted(calls) == ["heldout", "train"]  # registrar still used for self-split sources
    assert ctx.dataset_version == "stub:train"


def test_prepare_data_rejects_placeholderless_prompt_when_real(tmp_path):
    ctx = _ctx(
        dataset_source=PreSplitDatasetSource(TRAIN, HELDOUT),
        prompt=PromptTemplate("no placeholder here"),
        offline=False,
    )
    with pytest.raises(ValueError, match="placeholder"):
        prepare_data(ctx, _manifest(tmp_path))


def test_prepare_data_warns_placeholderless_prompt_when_offline(tmp_path, caplog):
    ctx = _ctx(
        dataset_source=PreSplitDatasetSource(TRAIN, HELDOUT),
        prompt=PromptTemplate("no placeholder"),
        offline=True,
    )
    with caplog.at_level(logging.WARNING):
        prepare_data(ctx, _manifest(tmp_path))  # must NOT raise when offline
    assert "placeholder" in caplog.text
