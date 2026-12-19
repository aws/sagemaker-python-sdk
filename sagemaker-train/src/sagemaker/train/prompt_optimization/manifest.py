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
"""RunStatus and RunManifest.

``RunStatus`` names the run's phases (``PipelineRunState`` maps pipeline steps onto
them). ``RunManifest`` is the local record the phase functions write their transitions
to (``record``); a pipeline run keeps its state in the execution, so nothing reads the
manifest back.
"""

from __future__ import absolute_import

import json
import os
import time
from enum import Enum
from typing import Any, Dict, List


class RunStatus(str, Enum):
    """Lifecycle states of a prompt optimization run (see section 8)."""

    CREATED = "CREATED"
    PREPARING_DATA = "PREPARING_DATA"
    PROVISIONING_TARGET = "PROVISIONING_TARGET"
    OPTIMIZING = "OPTIMIZING"
    PUBLISHING = "PUBLISHING"
    EVALUATING = "EVALUATING"
    RECORDING = "RECORDING"
    CLEANING_UP = "CLEANING_UP"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


TERMINAL = {RunStatus.COMPLETED, RunStatus.FAILED}


class RunManifest:
    """Append-only record of state transitions, persisted to a local JSON file.

    An existing file at ``path`` is loaded on construction.
    """

    def __init__(self, path: str):
        self.path = path
        self.status: RunStatus = RunStatus.CREATED
        self.history: List[Dict[str, Any]] = []
        self.data: Dict[str, Any] = {}
        if os.path.exists(self.path):
            self._load()

    def record(self, status: RunStatus, **data: Any) -> None:
        """Record a transition to ``status`` and merge any carried ``data``."""
        self.status = status
        clean = {k: v for k, v in data.items() if v is not None}
        self.data.update(clean)
        self.history.append({"status": status.value, "ts": round(time.time(), 3), "data": clean})
        self._save()

    def _save(self) -> None:
        body = json.dumps(
            {"status": self.status.value, "history": self.history, "data": self.data}, indent=2
        )
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.path, "w") as handle:
            handle.write(body)

    def _load(self) -> None:
        with open(self.path) as handle:
            doc = json.load(handle)
        self.status = RunStatus(doc["status"])
        self.history = doc["history"]
        self.data = doc.get("data", {})
