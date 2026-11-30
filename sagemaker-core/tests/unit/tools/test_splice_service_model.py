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
"""Unit tests for sagemaker.core.tools.splice_service_model."""

from __future__ import absolute_import

import json
import re

import pytest

from pathlib import Path

from sagemaker.core.tools.constants import SERVICE_JSON_FILE_PATH
from sagemaker.core.tools.splice_service_model import (
    DOC_OVERRIDES_FILE_PATH,
    entry_lines,
    find_entries,
    splice_model,
)

# A target model in botocore's text layout: two-space indent, no spaces after colons, one key per
# line, entries at four spaces. ``Widget`` is the public family that stays; ``Gadget`` is an older
# splice of the family under test that must be replaced.
TARGET = """{
  "version":"2.0",
  "metadata":{
    "apiVersion":"2017-07-24",
    "protocol":"json"
  },
  "operations":{
    "CreateWidget":{
      "name":"CreateWidget",
      "input":{"shape":"CreateWidgetRequest"},
      "output":{"shape":"CreateWidgetResponse"},
      "errors":[
        {"shape":"ResourceInUse"}
      ]
    },
    "GetGadget":{
      "name":"GetGadget",
      "input":{"shape":"GetGadgetRequest"}
    }
  },
  "shapes":{
    "CreateWidgetRequest":{
      "type":"structure",
      "required":["WidgetName"],
      "members":{
        "WidgetName":{"shape":"String"}
      }
    },
    "CreateWidgetResponse":{
      "type":"structure",
      "members":{
        "WidgetArn":{"shape":"String"}
      }
    },
    "GadgetId":{"type":"string"},
    "GetGadgetRequest":{
      "type":"structure",
      "members":{
        "GadgetId":{"shape":"GadgetId"}
      }
    },
    "ResourceInUse":{
      "type":"structure",
      "members":{
        "Message":{"shape":"String"}
      },
      "exception":true
    },
    "String":{"type":"string"}
  }
}
"""

SOURCE = {
    "operations": {
        "CreateWidget": {"name": "CreateWidget", "input": {"shape": "CreateWidgetRequest"}},
        "CreateGadget": {
            "name": "CreateGadget",
            "internalonly": True,
            "input": {"shape": "CreateGadgetRequest"},
            "output": {"shape": "CreateGadgetResponse"},
            "errors": [{"shape": "ResourceInUse"}],
        },
        "GetGadget": {
            "name": "GetGadget",
            "internalonly": True,
            "input": {"shape": "GetGadgetRequest"},
            "output": {"shape": "GetGadgetResponse"},
        },
    },
    "shapes": {
        "CreateGadgetRequest": {
            "type": "structure",
            "internalonly": True,
            "members": {"GadgetName": {"shape": "String", "internalonly": True}},
        },
        "CreateGadgetResponse": {
            "type": "structure",
            "members": {"GadgetArn": {"shape": "String"}},
        },
        "GetGadgetRequest": {
            "type": "structure",
            "members": {"GadgetNameOrArn": {"shape": "String"}},
        },
        "GetGadgetResponse": {"type": "structure", "members": {"GadgetArn": {"shape": "String"}}},
        # A shared shape whose source definition differs from the target's: the target wins.
        "ResourceInUse": {
            "type": "structure",
            "members": {"Message": {"shape": "String"}, "Code": {"shape": "String"}},
            "exception": True,
        },
        "String": {"type": "string"},
    },
}

GADGET = re.compile(r"Gadget")


def unrelated_entry_text(text):
    """The text of every operations/shapes entry whose name is not part of the Gadget family."""
    lines = text.splitlines()
    return {
        (section, name): entry_lines(lines, start, end)
        for section, entries in find_entries(lines).items()
        for name, start, end in entries
        if not GADGET.search(name)
    }


def test_replaces_the_family_and_keeps_every_other_line():
    """The old family and its exclusive shapes go, the new family comes, nothing else moves."""
    out_text, report = splice_model(TARGET, SOURCE, GADGET)
    result = json.loads(out_text)

    assert sorted(result["operations"]) == ["CreateGadget", "CreateWidget", "GetGadget"]
    assert "GadgetId" not in result["shapes"]  # only the old family reached it
    assert result["shapes"]["GetGadgetRequest"]["members"] == {
        "GadgetNameOrArn": {"shape": "String"}
    }
    assert result["shapes"]["ResourceInUse"] == json.loads(TARGET)["shapes"]["ResourceInUse"]
    assert result["operations"]["CreateWidget"] == json.loads(TARGET)["operations"]["CreateWidget"]
    # Every entry of the target that is not part of the Gadget family is reproduced verbatim.
    assert unrelated_entry_text(out_text) == unrelated_entry_text(TARGET)

    assert report["removed_operations"] == ["GetGadget"]
    assert report["removed_shapes"] == ["GadgetId", "GetGadgetRequest"]
    assert report["added_operations"] == ["CreateGadget", "GetGadget"]
    assert report["added_shapes"] == [
        "CreateGadgetRequest",
        "CreateGadgetResponse",
        "GetGadgetRequest",
        "GetGadgetResponse",
    ]
    assert report["shared_shapes_kept_from_target"] == ["ResourceInUse", "String"]
    assert report["shared_shapes_differing_from_source"] == ["ResourceInUse"]
    assert report["unrelated_operations_identical"] == 1


def test_strips_internalonly_and_renders_in_ascii_order():
    """The C2J annotation is dropped at every depth; new entries land in sorted position."""
    out_text, _ = splice_model(TARGET, SOURCE, GADGET)

    assert "internalonly" not in out_text
    operations = list(json.loads(out_text)["operations"])
    assert operations == sorted(operations)
    shapes = list(json.loads(out_text)["shapes"])
    assert shapes == sorted(shapes)


def test_is_idempotent():
    """Splicing the same source into the result again changes nothing."""
    once, _ = splice_model(TARGET, SOURCE, GADGET)
    twice, report = splice_model(once, SOURCE, GADGET)

    assert twice == once
    assert report["removed_operations"] == report["added_operations"]


def test_documentation_overrides_apply_to_added_entries_only():
    """Overrides rewrite operation, shape and member documentation of what the splice adds."""
    overrides = {
        "operations": {
            "CreateGadget": {"documentation": "<p>Creates a gadget.</p>"},
            "CreateWidget": {"documentation": "<p>not part of this splice</p>"},
        },
        "shapes": {
            "CreateGadgetRequest": {
                "documentation": "<p>The gadget to create.</p>",
                "members": {"GadgetName": {"documentation": "<p>Its name.</p>"}},
            }
        },
    }

    out_text, report = splice_model(TARGET, SOURCE, GADGET, doc_overrides=overrides)
    result = json.loads(out_text)

    assert result["operations"]["CreateGadget"]["documentation"] == "<p>Creates a gadget.</p>"
    assert (
        result["shapes"]["CreateGadgetRequest"]["documentation"] == "<p>The gadget to create.</p>"
    )
    assert (
        result["shapes"]["CreateGadgetRequest"]["members"]["GadgetName"]["documentation"]
        == "<p>Its name.</p>"
    )
    assert "documentation" not in result["operations"]["CreateWidget"]  # untouched entry
    assert report["documentation_overrides_applied"] == [
        "operations/CreateGadget",
        "shapes/CreateGadgetRequest",
        "shapes/CreateGadgetRequest.GadgetName",
    ]
    assert report["documentation_overrides_unused"] == ["operations/CreateWidget"]


def test_documentation_override_for_an_unknown_member_is_refused():
    """A member override that names no member of the entry is a mistake in the overrides file."""
    overrides = {"shapes": {"CreateGadgetRequest": {"members": {"Nope": {"documentation": "x"}}}}}

    with pytest.raises(ValueError, match="unknown member CreateGadgetRequest.Nope"):
        splice_model(TARGET, SOURCE, GADGET, doc_overrides=overrides)


def test_committed_overrides_file_names_only_entries_of_the_sample_model():
    """Every override in the committed file targets an entry (and member) the sample model has."""
    # This guard validates two committed source artifacts (the overrides file and the bundled
    # sample model) agree. The sample model lives outside the package and is only present in a
    # source checkout, so skip when running against an installed package that does not carry it.
    if not Path(SERVICE_JSON_FILE_PATH).exists():
        pytest.skip("sample service model is only present in a source checkout")
    overrides = json.loads(DOC_OVERRIDES_FILE_PATH.read_text(encoding="utf-8"))
    model = json.loads(Path(SERVICE_JSON_FILE_PATH).read_text(encoding="utf-8"))

    for section in ("operations", "shapes"):
        for name, override in overrides.get(section, {}).items():
            assert name in model[section], f"{section}/{name}"
            for member in override.get("members", {}):
                assert member in model[section][name]["members"], f"{section}/{name}.{member}"
            if "documentation" in override:
                assert model[section][name]["documentation"] == override["documentation"], name


def test_refuses_a_pattern_without_source_operations():
    """A pattern that selects nothing in the source is a mistake, not an empty splice."""
    with pytest.raises(ValueError, match="no operation of the source model matches"):
        splice_model(TARGET, SOURCE, re.compile(r"Doohickey"))


def test_refuses_an_entry_that_does_not_round_trip():
    """A target whose text layout the splicer cannot reproduce is left alone."""
    broken = TARGET.replace(
        '    "GadgetId":{"type":"string"},', '    "GadgetId": {"type": "string"},'
    )

    with pytest.raises(ValueError, match="does not round-trip|not an entry start"):
        splice_model(broken, SOURCE, GADGET)
