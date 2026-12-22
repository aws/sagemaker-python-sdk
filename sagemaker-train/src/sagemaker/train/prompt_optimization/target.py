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
"""TargetRef: where the APO target endpoint came from and how to name it.

This is the one place that knows the endpoint's origin (Decision 4 / section 5.4).
APO, the grader bridge, final scoring, the Leaderboard rows and lineage all read
``TargetRef`` and never ask who created the endpoint -- which is what makes the
endpoint sources (the caller's, or one the run deploys) swappable in one function.
"""

from __future__ import absolute_import

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class EndpointSource(Enum):
    """How the target endpoint was obtained."""

    EXISTING = "existing"  # the caller passed endpoint=...
    DEPLOYED = "deployed"  # the run deployed it (Model/EndpointConfig/Endpoint steps)


@dataclass
class TargetRef:
    """Identity and ownership of the endpoint APO will invoke (CONTRACTS: TargetRef)."""

    identifier: str  # endpoint ARN, or inference-component ARN
    endpoint_name: Optional[str] = None
    component_name: Optional[str] = None
    owned: bool = False  # True => run created it => run deletes it
    source: EndpointSource = EndpointSource.EXISTING
    container_image: Optional[str] = None  # serving container image URI (pre-flight)
    instance_type: Optional[str] = None  # endpoint instance type
    capabilities: Dict[str, Any] = field(default_factory=dict)  # system-role, tool-calls, ...

    def to_dict(self) -> Dict[str, Any]:
        """The target as a plain dict (``source`` as its string value)."""
        return {
            "identifier": self.identifier,
            "endpoint_name": self.endpoint_name,
            "component_name": self.component_name,
            "owned": self.owned,
            "source": self.source.value,
            "container_image": self.container_image,
            "instance_type": self.instance_type,
            "capabilities": self.capabilities,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TargetRef":
        """Reconstruct a TargetRef from its ``to_dict`` form (used by resume)."""
        return cls(
            identifier=data["identifier"],
            endpoint_name=data.get("endpoint_name"),
            component_name=data.get("component_name"),
            owned=bool(data.get("owned", False)),
            source=EndpointSource(data.get("source", EndpointSource.EXISTING.value)),
            container_image=data.get("container_image"),
            instance_type=data.get("instance_type"),
            capabilities=data.get("capabilities") or {},
        )
