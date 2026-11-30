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
"""Bake an optimized prompt into a fine-tuning dataset (``BaseTrainer.from_prompt``).

A fine-tuning trainer is dataset-driven, so to fine-tune *under* an APO-optimized prompt
the prompt is applied to the training data (W4 task 4.4): each row's input is rewritten
with the winning ``PromptTemplate`` and its target preserved.

Per the W4 brief, the optimized prompt's **system** part is written to the trainer's
**separate ``system`` field** from ``PromptTemplate.system`` (W2's decomposition keeps
system and user apart, so there are no fold heuristics). Two output formats are produced,
matching the schemas in :mod:`sagemaker.ai_registry.dataset_format_detector`:

- **OSS** (``openai_chat``): ``{"messages": [{"role": "system"...}, {"role": "user"...},
  {"role": "assistant"...}]}`` -- system as its own message.
- **Nova** (``converse``): ``{"system": [{"text": ...}], "messages": [{"role": "user",
  "content": [{"text": ...}]}, {"role": "assistant", "content": [{"text": ...}]}]}`` --
  system as a separate top-level field.

Row-field -> template-variable mapping: each template ``{{variable}}`` is filled from the
row field of the same name; a single-variable template is filled from the row's existing
input (``query``/``prompt``/last user message); a row that cannot supply a variable, or
whose target cannot be found, is a hard error (no silent drop).
"""

from __future__ import absolute_import

from typing import Any, Dict, List

from .prompt_template import PromptTemplate

Row = Dict[str, Any]

OSS = "oss"  # openai_chat: messages[] with a dedicated system-role message
NOVA = "nova"  # converse: separate top-level system[] + content-array messages
_FORMATS = (OSS, NOVA)


class UnsupportedRowError(ValueError):
    """Raised when a training row cannot be parsed or rewritten."""


def _conventional_input(row: Row) -> str:
    """The row's existing input text, used to fill a single-variable template."""
    if isinstance(row.get("query"), str):
        return row["query"]
    if isinstance(row.get("prompt"), str):
        return row["prompt"]
    if isinstance(row.get("messages"), list):
        for msg in reversed(row["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
    raise UnsupportedRowError(
        "row has no usable input text (expected 'query', a 'prompt' string, or a user "
        "'messages' entry)"
    )


def _variable_values(prompt: PromptTemplate, row: Row) -> Dict[str, str]:
    """Resolve the template's variables from the row (named fields; single-var fallback)."""
    values: Dict[str, str] = {v: str(row[v]) for v in prompt.variables if v in row}
    missing = [v for v in prompt.variables if v not in values]
    if missing:
        if len(prompt.variables) == 1:
            values[prompt.variables[0]] = _conventional_input(row)
        else:
            raise UnsupportedRowError(
                f"row cannot fill template variables {missing}; provide row fields named "
                f"{prompt.variables} or use a single-variable template"
            )
    return values


def _target_text(row: Row) -> str:
    """Extract the row's target (the label the model should learn to produce)."""
    for key in ("completion", "response", "reference_answer"):
        value = row.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, list) and value:  # array of assistant message(s)
            last = value[-1]
            if isinstance(last, dict) and "content" in last:
                return str(last["content"])
    if isinstance(row.get("messages"), list):
        for msg in reversed(row["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return str(msg.get("content", ""))
    raise UnsupportedRowError(
        "row has no usable target (expected 'completion'/'response'/'reference_answer' or "
        "an assistant 'messages' entry)"
    )


def _to_oss_row(system: str, user: str, target: str) -> Row:
    """openai_chat: system as its own message, never folded into the user turn."""
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": target})
    return {"messages": messages}


def _to_nova_row(system: str, user: str, target: str) -> Row:
    """converse: system as a separate top-level field; content is an array of {text}."""
    row: Row = {}
    if system:
        row["system"] = [{"text": system}]
    row["messages"] = [
        {"role": "user", "content": [{"text": user}]},
        {"role": "assistant", "content": [{"text": target}]},
    ]
    return row


def apply_prompt_to_row(prompt: PromptTemplate, row: Row, output_format: str) -> Row:
    """Rewrite one training row's input with the optimized prompt, keeping its target.

    Args:
        prompt: the optimized ``PromptTemplate`` (its ``system`` goes to a separate field).
        row: a raw training row (query/response, prompt/completion, or messages).
        output_format: :data:`OSS` (openai_chat) or :data:`NOVA` (converse).

    Returns:
        A new row in the requested format with ``system`` separate and the target kept.
    """
    if output_format not in _FORMATS:
        raise ValueError(f"output_format must be one of {_FORMATS}, got {output_format!r}")
    user = prompt.render(_variable_values(prompt, row))
    target = _target_text(row)
    if output_format == NOVA:
        return _to_nova_row(prompt.system, user, target)
    return _to_oss_row(prompt.system, user, target)


def apply_prompt_to_rows(prompt: PromptTemplate, rows: List[Row], output_format: str) -> List[Row]:
    """Rewrite every training row's input with the optimized prompt (eager list)."""
    return list(apply_prompt_stream(prompt, rows, output_format))


def apply_prompt_stream(prompt, rows, output_format):
    """Lazily rewrite rows one at a time for constant-memory streaming over large datasets.

    ``rows`` may be any iterable (e.g. a generator reading a JSONL file line by line), so
    the full dataset is never held in memory.
    """
    for row in rows:
        yield apply_prompt_to_row(prompt, row, output_format)


def prompt_config(prompt: PromptTemplate, output_format: str) -> Dict[str, Any]:
    """Serialize the fields the transform job needs to rebuild the prompt (pure/JSON-safe).

    Only the template text, the system part, and the chosen format cross into the job; the
    variables are re-derived from the template by ``PromptTemplate``.
    """
    return {
        "template": prompt.template,
        "system": prompt.system,
        "output_format": output_format,
    }


def prompt_from_config(cfg: Dict[str, Any]) -> "tuple[PromptTemplate, str]":
    """Rebuild ``(PromptTemplate, output_format)`` from :func:`prompt_config` output."""
    prompt = PromptTemplate(cfg["template"], system=cfg.get("system"))
    return prompt, cfg["output_format"]


def transform_line_stream(cfg: Dict[str, Any], lines):
    """Lazily transform raw JSONL lines into rewritten JSONL lines (pure, no I/O).

    Shared by the Processing-job entry point and tests: reads a line iterator, applies the
    prompt per row, and yields output JSON strings. Blank lines are skipped.
    """
    import json

    prompt, output_format = prompt_from_config(cfg)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        yield json.dumps(apply_prompt_to_row(prompt, row, output_format))


__all__ = [
    "Row",
    "OSS",
    "NOVA",
    "UnsupportedRowError",
    "apply_prompt_to_row",
    "apply_prompt_to_rows",
    "apply_prompt_stream",
    "prompt_config",
    "prompt_from_config",
    "transform_line_stream",
]
