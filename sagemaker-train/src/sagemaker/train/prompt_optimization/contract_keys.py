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
"""Unknown keys are a contract check: ``ValueError``, not Python's ``TypeError``.

Each contract class keeps its explicit keyword signature (for IDEs and help) and
catches anything else in ``**unknown``; :func:`reject_unknown` then names the bad
keys and the keys the class allows.
"""

from __future__ import absolute_import

import inspect
from typing import Any, Callable, Dict, List


def allowed_keys(function: Callable) -> List[str]:
    """The keyword names ``function`` declares (no ``self`` / ``cls`` / ``**``)."""
    return [
        name
        for name, param in inspect.signature(function).parameters.items()
        if name not in ("self", "cls")
        and param.kind not in (param.VAR_KEYWORD, param.VAR_POSITIONAL)
    ]


def reject_unknown(owner: str, unknown: Dict[str, Any], function: Callable) -> None:
    """Raise ``ValueError`` when ``unknown`` holds any key ``function`` does not take.

    ``owner`` is how the caller wrote it, e.g. ``"PromptOptimizationTask"`` or
    ``"PromptOptimizationCandidate.from_hub_model"``.
    """
    if not unknown:
        return
    allowed = [k for k in allowed_keys(function) if not k.startswith("_")]
    from .telemetry import fail

    raise fail(
        "unknown_key",
        "[PySDK Error] %s got unknown key%s %s; allowed keys: %s"
        % (
            owner,
            "s" if len(unknown) > 1 else "",
            ", ".join(repr(k) for k in sorted(unknown)),
            ", ".join(allowed),
        ),
    )
