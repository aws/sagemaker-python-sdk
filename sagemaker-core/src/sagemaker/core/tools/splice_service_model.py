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
"""Splice a family of operations from one service model into the sample service model.

The sample model (``sample/sagemaker/2017-07-24/service-2.json``) is a mirror of the public
botocore model, so an API that is not public yet has to be added by hand and is lost on the next
botocore sync. This tool makes that step repeatable: it copies every operation whose name matches
a pattern, plus the shapes only those operations reach, from a source model (for example an
internal C2J build) into the target model, after removing the target's own entries for the same
pattern. Shapes the family shares with unrelated operations keep the target's definition and are
listed in the report when the two models disagree. The result is spliced into the target's text
entry by entry, so every unrelated line of the file is byte-identical before and after, and the
``internalonly`` C2J annotation (never present in public models) is stripped from what is added,
and the documentation overrides in ``service_model_doc_overrides.json`` (caller-facing text for
entries whose source documentation is written for the service's own engineers) are applied to it.

    python src/sagemaker/core/tools/splice_service_model.py --source <internal>/sagemaker-2017-07-24.normal.json
        --operations '^(Create|Get|Update|Delete|List)ModelMonitor' [--report report.json]

Run from ``sagemaker-core/`` and regenerate afterwards (``python src/sagemaker/core/tools/codegen.py``,
twice when the family adds a config-schema entry). The exit status is non-zero when any invariant
fails; nothing is written then.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from sagemaker.core.tools.constants import SERVICE_JSON_FILE_PATH

DOC_OVERRIDES_FILE_PATH = Path(__file__).with_name("service_model_doc_overrides.json")
ENTRY_START = re.compile(r'^    "([^"]+)":\{$')
ENTRY_ONE_LINE = re.compile(r'^    "([^"]+)":\{.*\},?$')
ENTRY_END = re.compile(r"^    \},?$")
SECTION_START = re.compile(r'^  "(operations|shapes)":\{$')
SECTION_END = re.compile(r"^  \},?$")
DEFAULT_STRIP_KEYS = ("internalonly",)


def reach(model: dict, operations: list[str]) -> set[str]:
    """Return every shape reachable from the operations (input, output, errors, members)."""
    seen: set[str] = set()
    stack: list[str] = []
    for name in operations:
        operation = model["operations"][name]
        stack.extend(operation[key]["shape"] for key in ("input", "output") if key in operation)
        stack.extend(error["shape"] for error in operation.get("errors", []))
    while stack:
        shape_name = stack.pop()
        if shape_name in seen:
            continue
        seen.add(shape_name)
        shape = model["shapes"][shape_name]
        stack.extend(member["shape"] for member in shape.get("members", {}).values())
        stack.extend(shape[key]["shape"] for key in ("member", "key", "value") if key in shape)
    return seen


def strip_keys(definition: dict, keys: tuple[str, ...]) -> dict:
    """Return a deep copy of a model entry without the given keys at any depth."""
    if isinstance(definition, dict):
        return {k: strip_keys(v, keys) for k, v in definition.items() if k not in keys}
    if isinstance(definition, list):
        return [strip_keys(v, keys) for v in definition]
    return definition


def apply_doc_overrides(
    added: dict[str, dict[str, dict]], overrides: dict
) -> tuple[list[str], list[str]]:
    """Replace the documentation of added entries (and their members) with the overrides.

    ``added`` maps the section name to its added entries; ``overrides`` has the same layout with
    ``documentation`` and ``members.<name>.documentation`` values. Returns the overrides applied
    and those that name no added entry (left for a splice of another family), as
    ``section/entry[.member]`` strings.
    """
    applied: list[str] = []
    unused: list[str] = []
    for section in ("operations", "shapes"):
        for name, override in overrides.get(section, {}).items():
            entry = added.get(section, {}).get(name)
            if entry is None:
                unused.append(f"{section}/{name}")
                continue
            if "documentation" in override:
                entry["documentation"] = override["documentation"]
                applied.append(f"{section}/{name}")
            for member, member_override in override.get("members", {}).items():
                if member not in entry.get("members", {}):
                    raise ValueError(f"documentation override for unknown member {name}.{member}")
                entry["members"][member]["documentation"] = member_override["documentation"]
                applied.append(f"{section}/{name}.{member}")
    return applied, unused


def find_entries(lines: list[str]) -> dict[str, list[tuple[str, int, int]]]:
    """Map each top-level section (operations, shapes) to its entries as (name, start, end)."""
    sections: dict[str, list[tuple[str, int, int]]] = {}
    section = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if section is None:
            match = SECTION_START.match(line)
            if match:
                section = match.group(1)
                sections[section] = []
            index += 1
            continue
        if SECTION_END.match(line):
            section = None
            index += 1
            continue
        match = ENTRY_ONE_LINE.match(line)
        if match:  # a one-line entry such as "Boolean":{"type":"boolean"},
            sections[section].append((match.group(1), index, index))
            index += 1
            continue
        match = ENTRY_START.match(line)
        if not match:
            raise ValueError(f"line {index + 1} is not an entry start inside {section!r}: {line!r}")
        start = index
        index += 1
        while not ENTRY_END.match(lines[index]):
            index += 1
        sections[section].append((match.group(1), start, index))
        index += 1
    if set(sections) != {"operations", "shapes"}:
        raise ValueError(f"expected operations and shapes sections, found {sorted(sections)}")
    return sections


def render_entry(name: str, definition: dict) -> list[str]:
    """Render an entry the way botocore's models are formatted (two-space indent, no spaces)."""
    body = json.dumps(definition, indent=2, separators=(",", ":"), ensure_ascii=False).splitlines()
    return [f'    "{name}":' + body[0]] + ["    " + line for line in body[1:]]


def entry_lines(lines: list[str], start: int, end: int) -> list[str]:
    """Return the entry's lines with the trailing comma of its closing line removed."""
    entry = lines[start : end + 1]
    entry[-1] = entry[-1].rstrip(",")
    return entry


def splice_section(
    lines: list[str],
    entries: list[tuple[str, int, int]],
    remove: set[str],
    add: dict[str, dict],
) -> list[str]:
    """Return the section's entries as text, minus ``remove``, plus ``add`` in ASCII order."""
    kept = [
        (name, entry_lines(lines, start, end)) for name, start, end in entries if name not in remove
    ]
    for name in sorted(add):
        position = next((i for i, (existing, _) in enumerate(kept) if existing > name), len(kept))
        kept.insert(position, (name, render_entry(name, add[name])))
    out: list[str] = []
    for index, (_, text) in enumerate(kept):
        text = list(text)
        if index < len(kept) - 1:
            text[-1] += ","
        out.extend(text)
    return out


def splice_model(
    target_text: str,
    source: dict,
    pattern: re.Pattern,
    strip: tuple[str, ...] = DEFAULT_STRIP_KEYS,
    doc_overrides: dict = None,
) -> tuple[str, dict]:
    """Splice the source's matching operation family into the target model text.

    Returns the new text and a report. Raises ValueError when an invariant fails: the target's
    entries do not round-trip through the text splice, an unrelated operation or reachable shape
    changed, a documentation override names an unknown member, or the result does not parse to
    the model computed at the dict level.
    """
    target = json.loads(target_text)
    old_ops = [name for name in target["operations"] if pattern.search(name)]
    new_ops = [name for name in source["operations"] if pattern.search(name)]
    if not new_ops:
        raise ValueError(f"no operation of the source model matches {pattern.pattern!r}")
    keep_ops = [name for name in target["operations"] if name not in old_ops]
    keep_reach = reach(target, keep_ops)
    exclusive_old = reach(target, old_ops) - keep_reach
    new_reach = reach(source, new_ops)
    remaining = set(target["shapes"]) - exclusive_old
    add_shapes = new_reach - remaining
    shared = new_reach & remaining
    added_operations = {name: strip_keys(source["operations"][name], strip) for name in new_ops}
    added_shapes = {name: strip_keys(source["shapes"][name], strip) for name in add_shapes}
    overrides_applied, overrides_unused = apply_doc_overrides(
        {"operations": added_operations, "shapes": added_shapes}, doc_overrides or {}
    )

    expected = json.loads(target_text)
    for name in old_ops:
        del expected["operations"][name]
    for name in exclusive_old:
        del expected["shapes"][name]
    expected["operations"].update(added_operations)
    expected["shapes"].update(added_shapes)

    lines = target_text.split("\n")
    trailing_newline = target_text.endswith("\n")
    if trailing_newline:
        lines = lines[:-1]
    sections = find_entries(lines)
    for section in ("operations", "shapes"):
        for name, start, end in sections[section]:
            parsed = json.loads("{" + "\n".join(entry_lines(lines, start, end)) + "}")
            if parsed != {name: target[section][name]}:
                raise ValueError(f"entry {section}/{name} does not round-trip; refusing to splice")

    new_operations = splice_section(lines, sections["operations"], set(old_ops), added_operations)
    new_shapes = splice_section(lines, sections["shapes"], exclusive_old, added_shapes)
    ops_first, ops_last = sections["operations"][0][1], sections["operations"][-1][2]
    shapes_first, shapes_last = sections["shapes"][0][1], sections["shapes"][-1][2]
    if ops_last >= shapes_first:
        raise ValueError("the operations section must precede the shapes section")
    head = lines[:ops_first]
    middle = lines[ops_last + 1 : shapes_first]
    tail = lines[shapes_last + 1 :]
    out_text = "\n".join(head + new_operations + middle + new_shapes + tail)
    if trailing_newline:
        out_text += "\n"
    result = json.loads(out_text)

    if result != expected:
        raise ValueError("the spliced text does not parse to the expected model")
    for name in keep_ops:
        if result["operations"][name] != target["operations"][name]:
            raise ValueError(f"unrelated operation changed: {name}")
    for name in keep_reach:
        if result["shapes"][name] != target["shapes"][name]:
            raise ValueError(f"unrelated shape changed: {name}")

    report = {
        "removed_operations": sorted(old_ops),
        "removed_shapes": sorted(exclusive_old),
        "added_operations": sorted(new_ops),
        "added_shapes": sorted(add_shapes),
        "shared_shapes_kept_from_target": sorted(shared),
        "shared_shapes_differing_from_source": sorted(
            name
            for name in shared
            if target["shapes"][name] != strip_keys(source["shapes"][name], strip)
        ),
        "documentation_overrides_applied": overrides_applied,
        "documentation_overrides_unused": overrides_unused,
        "unrelated_operations_identical": len(keep_ops),
        "unrelated_reachable_shapes_identical": len(keep_reach),
        "result": {
            "operations": len(result["operations"]),
            "shapes": len(result["shapes"]),
            "sha256": hashlib.sha256(out_text.encode("utf-8")).hexdigest(),
        },
    }
    return out_text, report


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "--target",
        type=Path,
        default=Path(SERVICE_JSON_FILE_PATH),
        help="the model to splice into (default: the sample sagemaker model)",
    )
    parser.add_argument("--source", required=True, type=Path, help="the model that has the family")
    parser.add_argument(
        "--operations", required=True, help="regular expression selecting the operation names"
    )
    parser.add_argument(
        "--keep-key",
        action="append",
        default=[],
        help="do not strip this annotation from the added entries (default strips: internalonly)",
    )
    parser.add_argument(
        "--doc-overrides",
        type=Path,
        default=DOC_OVERRIDES_FILE_PATH,
        help="documentation overrides JSON (default: service_model_doc_overrides.json next to "
        "this tool; pass an empty file to apply none)",
    )
    parser.add_argument("--out", type=Path, help="default: rewrite --target in place")
    parser.add_argument("--report", type=Path, help="write the report as JSON")
    args = parser.parse_args()

    strip = tuple(key for key in DEFAULT_STRIP_KEYS if key not in args.keep_key)
    target_text = args.target.read_text(encoding="utf-8")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    doc_overrides = json.loads(args.doc_overrides.read_text(encoding="utf-8") or "{}")
    try:
        out_text, report = splice_model(
            target_text, source, re.compile(args.operations), strip, doc_overrides
        )
    except ValueError as error:
        print(f"refusing to splice: {error}", file=sys.stderr)
        return 1
    (args.out or args.target).write_text(out_text, encoding="utf-8")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
