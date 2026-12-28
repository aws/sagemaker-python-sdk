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
"""The offline parts of the fixture refresh script: no AWS call is made here."""

from __future__ import absolute_import

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "refresh_inference_profiles.py"
_spec = importlib.util.spec_from_file_location("refresh_inference_profiles", SCRIPT)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

GEO = {"eu-west-2": "eu", "ap-south-1": "in"}
US = ["us-east-1"]
IDS = {
    "us-east-1": {"us.m1", "us.m2"},
    "eu-west-2": {"eu.m1", "eu.m2", "eu.new-model"},
    "ap-south-1": {"in.m1"},
    "ca-central-1": {"ca.m1", "us.m2", "global.m1"},
}


def test_build_maps_each_model_to_the_regions_that_list_its_regional_profile():
    out = R.build(IDS, US, GEO, {"m1", "m2"}, "2026-01-02")
    assert out["as_of"] == "2026-01-02"
    assert out["source_regions"] == {
        "m1": {"eu": ["eu-west-2"], "in": ["ap-south-1"]},
        "m2": {"eu": ["eu-west-2"]},
    }
    assert out["region_profile_geography"] == GEO
    assert out["us_regions"] == US


def test_notes_flag_missing_us_profiles_unlisted_models_and_extra_regions():
    lines = R.notes(IDS, US, GEO, {"m1", "m2", "m3"}, ["ca-central-1"])
    assert "US region us-east-1 lists no us.m3" in lines
    assert "eu-west-2 lists eu. profiles for models not in the tables: new-model" in lines
    assert "unmapped ca-central-1 lists for table models: ca.m1, us.m2" in lines


def test_diff_ignores_the_date_and_names_each_changed_cell():
    old = R.build(IDS, US, GEO, {"m1", "m2"}, "2026-01-01")
    ids = dict(IDS, **{"ap-south-1": {"in.m1", "in.m2"}})
    new = R.build(ids, US, GEO, {"m1", "m2"}, "2026-01-02")
    assert R.diff(old, old) == []
    assert R.diff(old, new) == ["m2 in: saved [], live ['ap-south-1']"]


def test_the_saved_fixture_is_what_build_writes():
    saved = json.loads(R.FIXTURE.read_text())
    assert set(saved) == {
        "_comment",
        "as_of",
        "us_regions",
        "region_profile_geography",
        "source_regions",
    }
    assert saved["_comment"] == R.COMMENT
