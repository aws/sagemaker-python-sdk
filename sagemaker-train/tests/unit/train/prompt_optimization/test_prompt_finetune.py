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
"""Tests for the prompt -> fine-tuning dataset transform (OSS + Nova)."""

import json

import pytest

from sagemaker.train.prompt_optimization.prompt_finetune import (
    NOVA,
    OSS,
    UnsupportedRowError,
    apply_prompt_to_row,
    prompt_config,
    prompt_from_config,
    transform_line_stream,
)
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate

_PROMPT = PromptTemplate(
    "Classify the sentiment: {{review}}",
    system="You are a precise sentiment classifier.",
)


# --- OSS (openai_chat): system is its own message, never concatenated --------------


def test_oss_keeps_system_separate_and_rewrites_user():
    out = apply_prompt_to_row(_PROMPT, {"query": "I loved it!", "response": "positive"}, OSS)
    assert out == {
        "messages": [
            {"role": "system", "content": "You are a precise sentiment classifier."},
            {"role": "user", "content": "Classify the sentiment: I loved it!"},
            {"role": "assistant", "content": "positive"},
        ]
    }
    assert "classifier" not in out["messages"][1]["content"]


def test_oss_from_prompt_completion_row():
    out = apply_prompt_to_row(_PROMPT, {"prompt": "Terrible.", "completion": "negative"}, OSS)
    assert out["messages"][1]["content"] == "Classify the sentiment: Terrible."
    assert out["messages"][2]["content"] == "negative"


# --- Nova (converse): separate top-level system[], content arrays -------------------


def test_nova_writes_separate_top_level_system():
    out = apply_prompt_to_row(_PROMPT, {"query": "Amazing value", "response": "positive"}, NOVA)
    assert out["system"] == [{"text": "You are a precise sentiment classifier."}]
    assert out["messages"] == [
        {"role": "user", "content": [{"text": "Classify the sentiment: Amazing value"}]},
        {"role": "assistant", "content": [{"text": "positive"}]},
    ]


def test_nova_no_system_when_prompt_has_none():
    prompt = PromptTemplate("Classify: {{review}}")
    out = apply_prompt_to_row(prompt, {"query": "x", "response": "y"}, NOVA)
    assert "system" not in out


# --- input parsing ------------------------------------------------------------------


def test_named_variable_used_directly_over_conventional_input():
    out = apply_prompt_to_row(
        _PROMPT, {"query": "ignored", "response": "neg", "review": "Bad."}, OSS
    )
    assert out["messages"][1]["content"] == "Classify the sentiment: Bad."


def test_target_from_messages_row():
    row = {
        "messages": [
            {"role": "user", "content": "Great product"},
            {"role": "assistant", "content": "positive"},
        ]
    }
    out = apply_prompt_to_row(_PROMPT, row, OSS)
    assert out["messages"][1]["content"] == "Classify the sentiment: Great product"
    assert out["messages"][2]["content"] == "positive"


# --- errors -------------------------------------------------------------------------


def test_multi_variable_row_missing_field_errors():
    multi = PromptTemplate("Compare {{a}} and {{b}}")
    with pytest.raises(UnsupportedRowError, match="cannot fill template variables"):
        apply_prompt_to_row(multi, {"query": "x", "response": "y"}, OSS)


def test_missing_target_errors():
    with pytest.raises(UnsupportedRowError, match="no usable target"):
        apply_prompt_to_row(_PROMPT, {"query": "x"}, OSS)


def test_invalid_output_format_errors():
    with pytest.raises(ValueError, match="output_format must be one of"):
        apply_prompt_to_row(_PROMPT, {"query": "x", "response": "y"}, "parquet")


# --- config round-trip (what crosses into the Processing job) ----------------------


def test_prompt_config_round_trip():
    cfg = prompt_config(_PROMPT, NOVA)
    assert cfg == {
        "template": "Classify the sentiment: {{review}}",
        "system": "You are a precise sentiment classifier.",
        "output_format": NOVA,
    }
    rebuilt, fmt = prompt_from_config(cfg)
    assert fmt == NOVA
    assert rebuilt.template == _PROMPT.template
    assert rebuilt.system == _PROMPT.system
    assert rebuilt.variables == ["review"]


# --- transform_line_stream (shared by the job entry point) -------------------------


def test_transform_line_stream_oss():
    cfg = prompt_config(_PROMPT, OSS)
    lines = [
        json.dumps({"query": "good", "response": "positive"}),
        "",  # blank line skipped
        json.dumps({"query": "bad", "response": "negative"}),
    ]
    out = [json.loads(line) for line in transform_line_stream(cfg, iter(lines))]
    assert len(out) == 2
    assert out[0]["messages"][0] == {"role": "system", "content": _PROMPT.system}
    assert out[0]["messages"][1]["content"] == "Classify the sentiment: good"


def test_transform_line_stream_is_lazy():
    import types

    gen = transform_line_stream(prompt_config(_PROMPT, OSS), iter([]))
    assert isinstance(gen, types.GeneratorType)
