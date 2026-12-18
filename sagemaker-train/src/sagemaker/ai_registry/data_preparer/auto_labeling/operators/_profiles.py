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
"""Which Bedrock inference-profile id spec induction calls a model by, per region.

Model ids in the labeling service's allowlist and in the operators' defaults name the US
cross-region inference profile (``us.<model>``), which Bedrock calls only from a US region. Outside
the US the one direct call the operators make (spec induction, :mod:`._bedrock`) uses the region's
own geography profile (``eu.<model>`` from eu-west-2, ``jp.<model>`` from ap-northeast-1, ...); in a
US region the id is called exactly as named.

The tables are explicit, from ``aws bedrock list-inference-profiles`` in each region listed, on
the date in ``TABLES_AS_OF``, because the profile list differs inside one geography. They are a
snapshot: Bedrock adds profiles and regions over time. To refresh, run
``tests/unit/ai_registry/data_preparer/auto_labeling/refresh_inference_profiles.py --write``,
copy its changes here, and run ``test_profiles.py``, which checks these tables against
``inference_profiles.json``. A region or model the tables do not name is
refused before any call, never guessed. ``apac.`` holds none of these models, so
ap-northeast-2 and ap-southeast-1 are not mapped; ``anthropic.claude-sonnet-4-5-20250929-v1:0``
(regional calls refused as a legacy model) is left out.
"""

from __future__ import absolute_import

from typing import Dict, FrozenSet, Optional

# The date the tables below were last read from the live API (matches ``as_of`` in the fixture).
TABLES_AS_OF = "2026-12-18"

# The US regions: a ``us.`` id is called unchanged there.
US_REGIONS: FrozenSet[str] = frozenset({"us-east-1", "us-east-2", "us-west-1", "us-west-2"})

# Source region -> the geography prefix of the regional profiles called from it (US regions are not
# listed: they call ``us.`` ids as named). ca-central-1 has 3 ``ca.`` profiles and calls the rest
# through ``us.``; it is left out, so a Canadian job is refused instead of being sent to US regions
# without a choice.
REGION_PROFILE_GEOGRAPHY: Dict[str, str] = {
    "eu-central-1": "eu",
    "eu-north-1": "eu",
    "eu-west-1": "eu",
    "eu-west-2": "eu",
    "eu-west-3": "eu",
    "ap-northeast-1": "jp",
    "ap-northeast-3": "jp",
    "ap-southeast-2": "au",
    "ap-south-1": "in",
}

_EU5: FrozenSet[str] = frozenset(
    {"eu-central-1", "eu-north-1", "eu-west-1", "eu-west-2", "eu-west-3"}
)
_JP: FrozenSet[str] = frozenset({"ap-northeast-1", "ap-northeast-3"})
_AU: FrozenSet[str] = frozenset({"ap-southeast-2"})
_IN: FrozenSet[str] = frozenset({"ap-south-1"})

# Model (the id after ``us.``) -> geography -> the source regions that list ``<geography>.<model>``.
# A ``us.`` model not named here has no regional profile outside the US (for example most GPT
# models, which have ``global.`` ones only).
INFERENCE_PROFILE_SOURCE_REGIONS: Dict[str, Dict[str, FrozenSet[str]]] = {
    "anthropic.claude-haiku-4-5-20251001-v1:0": {"eu": _EU5, "jp": _JP, "au": _AU, "in": _IN},
    "anthropic.claude-haiku-5-5": {"eu": _EU5, "jp": _JP, "au": _AU, "in": _IN},
    "anthropic.claude-sonnet-4-6": {"eu": _EU5, "jp": _JP, "au": _AU},
    "anthropic.claude-sonnet-5": {"eu": _EU5, "au": _AU, "in": _IN},
    "anthropic.claude-opus-4-6-v1": {"eu": _EU5, "au": _AU},
    "anthropic.claude-opus-4-7": {"eu": _EU5, "jp": _JP, "au": _AU},
    "anthropic.claude-opus-4-8": {"eu": _EU5, "jp": _JP, "au": _AU},
    "anthropic.claude-opus-5": {"eu": _EU5, "au": _AU, "in": _IN},
    "anthropic.claude-opus-5-5": {"eu": _EU5, "jp": _JP, "au": _AU},
    "amazon.nova-2-lite-v1:0": {
        "eu": frozenset({"eu-central-1", "eu-north-1", "eu-west-1", "eu-west-3"}),
        "jp": frozenset({"ap-northeast-1"}),
    },
}


class InferenceProfileError(RuntimeError):
    """The region cannot call the named model through a regional inference profile."""


class ModelNotInRegionError(InferenceProfileError):
    """The region is mapped but lists no regional profile for the model.

    Pick another model or a US region.
    """


def regional_model_id(model_id: str, region: Optional[str]) -> str:
    """The id to call *model_id* by from *region*.

    Unchanged when *region* is a US region or unset, and for every id that does not start
    with ``us.`` (``global.`` profiles and on-demand ids are called as named in every region).
    Otherwise the ``us.`` prefix is replaced by the region's geography prefix when that region
    lists the profile; else ModelNotInRegionError (a mapped region) or InferenceProfileError
    (an unmapped one) names the model, the region and what to do.
    """
    if not region or region in US_REGIONS or not model_id.startswith("us."):
        return model_id
    model = model_id[len("us.") :]
    geography = REGION_PROFILE_GEOGRAPHY.get(region)
    if geography is None:
        raise InferenceProfileError(
            f"Model {model_id} is a US inference profile, which Bedrock calls only from US "
            f"regions, and no regional inference profile is mapped for the region {region}. "
            f"Use a region these tables map ({', '.join(sorted(US_REGIONS | set(REGION_PROFILE_GEOGRAPHY)))}), "
            f"or name a global. or on-demand model id"
        )
    if region not in INFERENCE_PROFILE_SOURCE_REGIONS.get(model, {}).get(geography, frozenset()):
        raise ModelNotInRegionError(
            f"Model {model_id} has no {geography}. inference profile in the region {region}, "
            f"and its us. profile can be called only from US regions. Pick a model offered in "
            f"{region}, or use a US region"
        )
    return f"{geography}.{model}"
