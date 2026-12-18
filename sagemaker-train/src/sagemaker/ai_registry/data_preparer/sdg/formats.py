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
"""The output formats a SyntheticDataGeneration job's records can take.

The service runs a format detector over every generated record. A dataset whose
records all match exactly one of :data:`SUPPORTED_OUTPUT_FORMATS` gets that
format; records that match none, or several, make it ``Custom``. ``Custom`` is
valid for hub finalization (the dataset is stored and readable as usual) but a
format-specific fine-tuning pipeline (SFT, DPO, RLVR, ...) cannot take it without
a DataTransformation step first. Tabular jobs (CSV, Parquet or SQLite rows) are
``Custom`` by design.

The formats and the keys each one allows:

- ``Bedrock_Converse``: top-level keys ``messages``, ``schemaVersion``,
  ``system``, ``toolConfig`` only. Each message has ``role`` ``user`` or
  ``assistant`` and ``content``, an array of objects (``{"text": ...}``), at
  least 2 messages. The DPO variant replaces the last assistant ``content`` with
  ``candidates``, each a ``content`` plus ``preferenceLabel`` (``preferred`` /
  ``non-preferred``). For SFT or DPO on Nova and Bedrock models.
- ``Nova_CPT``: exactly one key, ``text``, a string. Continued pre-training.
- ``Nova_PPO``: ``turns`` (each starting ``User:`` or ``Bot:``),
  ``turns_to_mask``, ``reward_category`` (``default``, ``math``, ``coding``,
  ``if``, ``rag``, ``rai``), optional ``meta_data``; no other key.
- ``HF_Prompt_Completion``: ``prompt`` and ``completion`` (strings, or
  ``[{role, content}]`` arrays; SFT sets use strings), no ``chosen`` or
  ``rejected``; extra keys allowed. SFT on open-source models.
- ``HF_Preference``: ``chosen`` and ``rejected``; extra keys allowed. DPO on
  open-source models.
- ``Verl``: ``prompt`` (a message array), no ``completion``, ``chosen`` or
  ``rejected``; extra keys allowed (``extra_info``, ``reward_model``). RLVR or
  RLAIF with Verl.
- ``OpenAI_Messages``: only ``messages``; each has ``role`` ``system``,
  ``user`` or ``assistant`` and string ``content``; at least one assistant
  message.
- ``SageMaker_Eval``: ``query`` and ``response`` (strings), optional
  ``system`` and ``category``; no other key. Evaluation sets.
- ``Nova_RLVR``: ``messages`` (as OpenAI_Messages) and ``reference_answer``, a
  dict; no other key. RLVR on Nova.

Strict-key formats (Bedrock_Converse, Nova_CPT, Nova_PPO, OpenAI_Messages,
SageMaker_Eval, Nova_RLVR) fail on any extra top-level key, so the final record
carries only the keys the format allows; generation-time fields stay out of it.
A record carrying both ``prompt``/``completion`` and ``chosen``/``rejected``
matches two formats and becomes ``Custom``.
"""

from __future__ import absolute_import

#: The 9 output formats the service's format detector recognises, by the name the
#: detector reports. Anything else is ``Custom``.
SUPPORTED_OUTPUT_FORMATS = (
    "Bedrock_Converse",
    "Nova_CPT",
    "Nova_PPO",
    "HF_Prompt_Completion",
    "HF_Preference",
    "Verl",
    "OpenAI_Messages",
    "SageMaker_Eval",
    "Nova_RLVR",
)
