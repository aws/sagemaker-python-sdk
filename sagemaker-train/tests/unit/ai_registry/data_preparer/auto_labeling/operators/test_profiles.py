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
"""The inference-profile id the spec-induction call uses, per client region."""

from __future__ import absolute_import

import json
from pathlib import Path

import pytest

from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _bedrock as bedrock
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _profiles as P
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.round import (
    DEFAULT_LABELING_MODEL,
)
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec.induce import DEFAULT_MODEL

SONNET_46 = "us.anthropic.claude-sonnet-4-6"
FIXTURE = Path(__file__).parent.parent / "inference_profiles.json"


class _Meta:
    def __init__(self, region):
        self.region_name = region


class _Client:
    def __init__(self, region):
        self.meta = _Meta(region)
        self.sent = []

    def converse(self, **kw):
        self.sent.append(kw)
        return {"output": {"message": {"content": [{"text": "ok"}]}}}


def test_the_tables_match_the_shared_fixture():
    fixture = json.loads(FIXTURE.read_text())
    assert fixture["as_of"] == P.TABLES_AS_OF
    assert fixture["us_regions"] == sorted(P.US_REGIONS)
    assert fixture["region_profile_geography"] == P.REGION_PROFILE_GEOGRAPHY
    assert fixture["source_regions"] == {
        m: {g: sorted(r) for g, r in gs.items()}
        for m, gs in P.INFERENCE_PROFILE_SOURCE_REGIONS.items()
    }


@pytest.mark.parametrize("region", sorted(P.US_REGIONS) + [None, ""])
def test_a_us_region_or_no_region_calls_the_id_as_named(region):
    for model_id in (
        SONNET_46,
        DEFAULT_MODEL,
        DEFAULT_LABELING_MODEL,
        "us.example.model-without-regional-profile",
    ):
        assert P.regional_model_id(model_id, region) == model_id


@pytest.mark.parametrize(
    ("region", "called"),
    [
        ("us-west-2", SONNET_46),
        ("eu-west-2", "eu.anthropic.claude-sonnet-4-6"),
        ("ap-northeast-1", "jp.anthropic.claude-sonnet-4-6"),
        ("ap-southeast-2", "au.anthropic.claude-sonnet-4-6"),
    ],
)
def test_the_converse_call_uses_the_clients_regional_profile(region, called):
    client = _Client(region)
    assert bedrock.invoke(client, SONNET_46, "p", regional=True) == "ok"
    assert client.sent[0]["modelId"] == called


def test_a_model_the_region_does_not_list_is_refused_before_any_call():
    client = _Client("eu-west-2")
    with pytest.raises(
        P.ModelNotInRegionError,
        match="us.example.model-without-regional-profile has no eu. inference",
    ):
        bedrock.invoke(client, "us.example.model-without-regional-profile", "p", regional=True)
    assert client.sent == []


def test_an_unmapped_region_is_refused_and_global_or_on_demand_ids_pass():
    with pytest.raises(P.InferenceProfileError, match="no regional inference profile is mapped"):
        P.regional_model_id(SONNET_46, "sa-east-1")
    assert P.regional_model_id("global.anthropic.claude-sonnet-5-5", "sa-east-1").startswith(
        "global."
    )
    assert P.regional_model_id("openai.gpt-oss-120b-1:0", "eu-west-2") == "openai.gpt-oss-120b-1:0"


def test_a_client_without_a_string_region_sends_the_id_unchanged():
    client = _Client(None)
    bedrock.invoke(client, SONNET_46, "p", regional=True)
    assert client.sent[0]["modelId"] == SONNET_46


@pytest.mark.parametrize("region", ["ap-southeast-1", "ap-northeast-2"])
def test_apac_regions_are_unmapped(region):
    with pytest.raises(P.InferenceProfileError, match="no regional inference profile is mapped"):
        P.regional_model_id(SONNET_46, region)


def test_sonnet_4_5_is_refused_outside_the_us():
    with pytest.raises(P.ModelNotInRegionError):
        P.regional_model_id("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "eu-west-1")


@pytest.mark.parametrize("region", sorted(P.REGION_PROFILE_GEOGRAPHY))
def test_the_default_models_resolve_in_every_mapped_region(region):
    # Both defaults (Sonnet 4.6) list a regional profile from every mapped region except ap-south-1.
    for model_id in (DEFAULT_MODEL, DEFAULT_LABELING_MODEL):
        if region == "ap-south-1":
            with pytest.raises(P.ModelNotInRegionError):
                P.regional_model_id(model_id, region)
        else:
            assert P.regional_model_id(model_id, region).endswith(model_id[len("us.") :])


@pytest.mark.parametrize("region", ["ca-central-1", "sa-east-1", "eu-west-2", "ap-south-1"])
def test_invoke_without_regional_sends_the_id_as_named_in_any_region(region):
    # The default is the behaviour before the profile tables: no rewrite, no refusal.
    for model_id in (SONNET_46, "us.example.model-without-regional-profile"):
        client = _Client(region)
        assert bedrock.invoke(client, model_id, "p") == "ok"
        assert client.sent[0]["modelId"] == model_id


@pytest.mark.parametrize(
    ("region", "called"),
    [
        ("ca-central-1", SONNET_46),
        ("eu-west-2", "eu.anthropic.claude-sonnet-4-6"),
        ("us-west-2", SONNET_46),
    ],
)
def test_spec_induction_rewrites_only_in_a_mapped_region(monkeypatch, region, called):
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec import induce

    client = _Client(region)
    monkeypatch.setattr(bedrock, "make_client", lambda r, **kw: client)
    induce.invoke_reflection("p", SONNET_46, region)
    assert client.sent[0]["modelId"] == called
