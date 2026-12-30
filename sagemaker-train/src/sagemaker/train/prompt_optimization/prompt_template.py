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
"""PromptTemplate: a template string with ``{{variable}}`` placeholders."""

from __future__ import absolute_import

import re
from typing import Any, Dict, List, Optional

_VAR_RE = re.compile(r"{{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*}}")


def _compute_parts(template: str) -> List[Dict[str, str]]:
    """Break ``template`` into ordered literal-text and variable parts (Decision 8).

    ``"Ticket: {{query}}"`` -> ``[{"type": "text", "value": "Ticket: "},
    {"type": "variable", "name": "query"}]``.
    """
    parts: List[Dict[str, str]] = []
    last = 0
    for match in _VAR_RE.finditer(template):
        start = match.start()
        if start > last:
            parts.append({"type": "text", "value": template[last:start]})
        parts.append({"type": "variable", "name": match.group(1)})
        last = match.end()
    if last < len(template):
        parts.append({"type": "text", "value": template[last:]})
    return parts


# Provenance values for ``source`` (CONTRACTS: PromptTemplate.source). The baseline
# resolution vocabulary is frozen in CR-312825710 / the contracts ledger; these
# mirror those names. NOTE: the ledger is authoritative -- reconcile before freeze.
SOURCE_CANONICAL = "canonical"  # reused the project's spec prompt verbatim
SOURCE_NONE = "none"  # no spec prompt existed


class PromptTemplate:
    """A prompt template with ``{{variable}}`` placeholders (CONTRACTS: PromptTemplate).

    Contract fields: ``text`` (the full prompt), ``parts`` (``{system?, user?}``),
    ``variables``, ``prompt_version_arn``, ``target_model``, ``apo_train_score`` and
    ``apo_initial_score`` (APO's own numbers on its optimization rows). It also keeps
    the raw ``template``, optional ``tools``, the ``source`` provenance (see the
    ``SOURCE_*`` values), the ordered literal/variable ``segments`` and, for a
    winner, its held-out ``scores``.

    ``to_messages(apo_version)`` serializes the system/user parts the way APO expects
    per version (Brief): v1 flattens system+user into one user-role string; v2 writes
    ``system[]`` and ``messages[]``.

    **Experimental** (added in 3.31.0): part of the prompt-optimization API, which may change
    or be removed in a later minor release without a deprecation cycle. The SDK builds this
    object for you, so it does not warn; the classes you build do.
    """

    def __init__(
        self,
        template: Optional[str] = None,
        source: Optional[str] = None,
        parts: Optional[Dict[str, Optional[str]]] = None,
        prompt_version_arn: Optional[str] = None,
        target_model: Optional[str] = None,
        scores: Optional[Dict[str, Any]] = None,
        system: Optional[str] = None,
        user: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        segments: Optional[List[Dict[str, str]]] = None,
        apo_train_score: Optional[float] = None,
        apo_initial_score: Optional[float] = None,
        text: Optional[str] = None,
    ):
        if template is not None and text is not None and template != text:
            raise ValueError("[PySDK Error] pass the prompt as template or text, not both")
        template = template if template is not None else text
        if parts is not None:
            if not isinstance(parts, dict) or set(parts) - {"system", "user"}:
                raise ValueError(
                    "[PySDK Error] parts must be a dict with optional 'system' and 'user' "
                    "keys; got %r" % (parts,)
                )
            if system is not None or user is not None:
                raise ValueError("[PySDK Error] pass parts or system/user, not both")
            system, user = parts.get("system"), parts.get("user")
        if template is None:
            if user is None:
                raise ValueError("[PySDK Error] PromptTemplate needs text (or parts['user'])")
            template = ("%s\n\n%s" % (system, user)) if system else user
        self.template = template
        self.variables: List[str] = sorted(
            set(_VAR_RE.findall(template)) | set(_VAR_RE.findall(system or ""))
        )
        self.source = source
        # Contract "system and user parts": system-role text + the user-role template.
        self.system: Optional[str] = system
        self.user: str = user if user is not None else template
        self.tools: List[Dict[str, Any]] = list(tools) if tools else []
        # Ordered literal-text / variable segments of the template (Decision 8).
        self.segments: List[Dict[str, str]] = (
            segments if segments is not None else _compute_parts(template)
        )
        self.prompt_version_arn: Optional[str] = prompt_version_arn
        self.target_model: Optional[str] = target_model
        self.scores: Dict[str, Any] = dict(scores) if scores else {}
        # APO's own numbers on its optimization rows: shown, never deciding.
        self.apo_train_score: Optional[float] = apo_train_score
        self.apo_initial_score: Optional[float] = apo_initial_score

    @property
    def text(self) -> str:
        """The full prompt text for the contract field ``PromptTemplate.text``: system + user."""
        return self.folded_template()

    @property
    def parts(self) -> Dict[str, str]:
        """The contract's ``{system?, user?}`` halves; a key is absent when empty."""
        out: Dict[str, str] = {}
        if self.system:
            out["system"] = self.system
        if self.user:
            out["user"] = self.user
        return out

    def to_dict(self) -> Dict[str, Any]:
        """The contract's ``PromptTemplate`` as JSON-safe data (``results.json``)."""
        return {
            "text": self.text,
            "parts": self.parts,
            "variables": list(self.variables),
            "prompt_version_arn": self.prompt_version_arn,
            "target_model": self.target_model,
            "apo_train_score": self.apo_train_score,
            "apo_initial_score": self.apo_initial_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], **extra: Any) -> "PromptTemplate":
        """Rebuild a ``PromptTemplate`` from :meth:`to_dict` output."""
        parts = data.get("parts") or None
        return cls(
            text=None if parts else data.get("text"),
            parts=parts,
            prompt_version_arn=data.get("prompt_version_arn"),
            target_model=data.get("target_model"),
            apo_train_score=data.get("apo_train_score"),
            apo_initial_score=data.get("apo_initial_score"),
            **extra,
        )

    def render(self, values: Dict[str, str]) -> str:
        """Substitute ``{{var}}`` placeholders with ``values``."""
        missing = [v for v in self.variables if v not in values]
        if missing:
            raise KeyError("[PySDK Error] missing values for %s" % ", ".join(missing))
        return _VAR_RE.sub(lambda m: str(values[m.group(1)]), self.template)

    def to_messages(self, apo_version: str = "v1") -> Dict[str, Any]:
        """Serialize the system/user parts into APO's per-version body (Brief).

        v1 flattens system + user into one user-role string (as the skill does);
        v2 writes a ``system[]`` block and a ``messages[]`` list.
        """
        if apo_version == "v2":
            out: Dict[str, Any] = {}
            if self.system:
                out["system"] = [{"text": self.system}]
            out["messages"] = [{"role": "user", "content": [{"text": self.user}]}]
            if self.tools:
                out["tools"] = self.tools
            return out
        return {"messages": [{"role": "user", "content": self.folded_template()}]}

    def folded_template(self) -> str:
        """The v1 system-fold: ``system`` + ``user`` as one string.

        v1 has no separate system slot, so the system instruction is prepended to
        the user template (matching the reference skill's ``apo_job.py``). With no
        ``system`` this is just the user template, so a plain prompt is unchanged.
        """
        return ("%s\n\n%s" % (self.system, self.user)) if self.system else self.user

    def to_apo_template(self, apo_version: str = "v1") -> str:
        """The string APO's input-doc ``promptTemplate`` field expects, per version.

        v1 folds system+user into one string; v2 keeps them separate (system travels
        in the structured input line), so the template is just the user part.
        """
        return self.user if apo_version == "v2" else self.folded_template()

    def __repr__(self):
        """A short description: the variables, plus source, version ARN and scores when present."""
        if self.source is None and not self.scores:
            return "PromptTemplate(variables=%s)" % self.variables
        return "PromptTemplate(source=%s, variables=%s, prompt_version_arn=%s, scores=%s)" % (
            self.source,
            self.variables,
            self.prompt_version_arn,
            self.scores,
        )


# Last-resort baseline when no prompt, spec, or shared system exists (2.2 baseline
# order). Deliberately generic: APO rewrites it around the dataset.
_AGENT_DRAFT_DEFAULT = "You are a helpful assistant. Answer the user's request."


def _shared_system(rows: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    """Return the ``system`` value shared by EVERY row, else ``None``.

    The "a system field identical across rows" baseline source (2.2) only counts
    when every row carries a non-empty ``system`` and they all agree.
    """
    systems = [r.get("system") for r in (rows or []) if isinstance(r, dict)]
    if not systems or any(not s for s in systems):
        return None
    first = systems[0]
    return first if all(s == first for s in systems) else None


def resolve_baseline_prompt(
    prompt: Optional[Any] = None,
    rows: Optional[List[Dict[str, Any]]] = None,
    spec_prompt: Optional[str] = None,
) -> "PromptTemplate":
    """Resolve the baseline prompt when ``optimize_prompt(prompt=None)`` (2.2).

    Order (first match wins):
      1. an explicit ``prompt`` (str or ``PromptTemplate``);
      2. the project spec prompt (``specs/system_prompt.json``, passed as
         ``spec_prompt``) -> ``source=canonical``;
      3. a ``system`` field identical across all ``rows`` -> ``source=canonical``;
      4. an agent-drafted default -> ``source=none`` (no spec existed).

    The returned ``PromptTemplate``'s ``source`` records which rung matched, for
    lineage/provenance.
    """
    if prompt is not None:
        return prompt if isinstance(prompt, PromptTemplate) else PromptTemplate(prompt)
    if spec_prompt:
        return PromptTemplate(spec_prompt, source=SOURCE_CANONICAL)
    shared = _shared_system(rows)
    if shared:
        return PromptTemplate(shared, source=SOURCE_CANONICAL)
    return PromptTemplate(_AGENT_DRAFT_DEFAULT, source=SOURCE_NONE)
