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
"""render_and_upload: the held-out eval dataset for one prompt-under-test."""

import json
from types import SimpleNamespace
from unittest import mock

from sagemaker.train.prompt_optimization.evaluation import render_and_upload
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate


def test_render_and_upload_strips_query_placeholder():
    ctx = SimpleNamespace(
        s3_base="s3://bucket/prefix", run_id="run1", prompt_variable="input", region="us-west-2"
    )
    template = PromptTemplate("Solve the problem.\n\n{{input}}")
    rows = [{"input": "2+2?", "response": "4"}]

    captured = {}
    fake = mock.Mock()
    fake.put_object.side_effect = lambda **kw: captured.update(kw)
    with mock.patch("boto3.client", return_value=fake):
        uri = render_and_upload(template, rows, "initial", ctx, reference_field="response")

    rec = json.loads(captured["Body"].decode().splitlines()[0])
    assert "{{" not in rec["system"]  # the literal placeholder must not leak into system
    assert rec["system"] == "Solve the problem."
    assert rec["query"] == "2+2?"
    assert rec["response"] == "4"
    assert uri == "s3://bucket/prefix/prompt-optimization/run1/eval/initial.jsonl"


def _render(template, rows, prompt_variable="query"):
    ctx = SimpleNamespace(
        s3_base="s3://bucket/prefix",
        run_id="run1",
        prompt_variable=prompt_variable,
        region="us-west-2",
    )
    captured = {}
    fake = mock.Mock()
    fake.put_object.side_effect = lambda **kw: captured.update(kw)
    with mock.patch("boto3.client", return_value=fake):
        render_and_upload(template, rows, "optimized", ctx, reference_field="answer")
    return [json.loads(line) for line in captured["Body"].decode().splitlines()]


def test_multi_variable_template_fills_every_variable_per_row():
    template = PromptTemplate("Read this passage:\n{{passage}}\n\nAnswer: {{question}}")
    rows = [
        {"passage": "Tom has 3 apples and gets 2.", "question": "How many?", "answer": "5"},
        {"passage": "Ann has 1 pen.", "question": "How many pens?", "answer": "1"},
    ]

    recs = _render(template, rows)

    assert recs[0] == {
        "query": "Read this passage:\nTom has 3 apples and gets 2.\n\nAnswer: How many?",
        "response": "5",
    }
    assert "Ann has 1 pen." in recs[1]["query"] and "How many pens?" in recs[1]["query"]
    assert all("{{" not in r["query"] for r in recs)


def test_multi_variable_template_keeps_a_static_system_part():
    template = PromptTemplate(system="You are a careful tutor.", user="{{context}}\n\n{{question}}")
    recs = _render(template, [{"context": "2 cats", "question": "How many?", "answer": "2"}])

    assert recs[0] == {
        "system": "You are a careful tutor.",
        "query": "2 cats\n\nHow many?",
        "response": "2",
    }


def test_multi_variable_template_with_a_system_variable_folds_into_query():
    template = PromptTemplate(system="Topic: {{topic}}", user="{{question}}")
    recs = _render(template, [{"topic": "math", "question": "1+1?", "answer": "2"}])

    assert "system" not in recs[0]
    assert recs[0]["query"] == "Topic: math\n\n1+1?"


def test_multi_variable_missing_column_renders_empty_not_literal():
    template = PromptTemplate("{{a}} and {{b}}")
    recs = _render(template, [{"a": "x", "answer": "y"}])

    assert recs[0]["query"] == "x and "


def test_single_variable_path_is_unchanged():
    template = PromptTemplate("Solve it.\n\n{{query}}")
    recs = _render(template, [{"query": "2+2?", "answer": "4"}])

    assert recs[0] == {"system": "Solve it.", "query": "2+2?", "response": "4"}


def test_string_template_is_accepted():
    recs = _render("Solve it. {{query}}", [{"query": "3+3?", "answer": "6"}])

    assert recs[0] == {"system": "Solve it.", "query": "3+3?", "response": "6"}
