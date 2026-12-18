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
"""An upfront taxonomy gate for classification and ner, run before the first run that spends.

It catches an un-labelable label set while fixing it is still free.

No amount of spec refinement can carve a stable rule for two classes that genuinely
overlap, a class the seed barely covers, or a class defined only by absence (``none``,
``other``). Fixing the taxonomy is cheaper than any labeling run, so :func:`gate` runs
before the confirm gate and surfaces the problems there. It never blocks on its own:
the person owns the taxonomy.

Checks, all upfront and free:

1. **Absence-defined classes**: a class named or defined by absence has no positive
   signal, so expect lower recall and more review routing. Flagged, not blocked.
2. **Seed coverage** (with a seed): classes with zero or under ``MIN_PER_CLASS`` rows
   cannot yield a refiner rule; severe imbalance (``min / max`` under
   ``IMBALANCE_RATIO``) skews it; a seed label that matches no class is a typo, a
   casing difference or a retired class.
3. **Overlap**: class pairs whose ``name: definition`` token sets overlap (Jaccard)
   over ``LEX_SIM_THRESHOLD`` are flagged as likely-confusable merge candidates. It
   compares shared surface tokens, not meaning, so it can miss synonyms with no shared
   word ("joy" vs "elation"). Reported as ``separability.method`` ``lexical``.

The overlap check is skipped for ``ordinal``: adjacent tiers are neighbors, not
confusions. ``classification`` and ``ner`` require a readable Label Set, since the
labeling job reads the classes or entity types from it and refuses a spec without one:
a missing or unparseable Label Set is a review-before-spend problem for both. For
``ner`` the gate also checks that the Label Set lists every entity type the seed's gold
uses, compared exactly as the job and the scorer compare them; seed coverage and overlap
do not apply to entity-list gold. A task with no label set (summarization, qa,
llm_judge, a scale-only ordinal spec) is not sent to review for lacking one: with no
Label Set parsed and none required, the gate returns ``skip``.
"""

from __future__ import absolute_import

import json
import re
from collections import Counter
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence

from sagemaker.ai_registry.data_preparer._operator_result import OperatorResult


class TaxonomyReport(OperatorResult):
    """What :func:`gate` found.

    ``verdict`` is ``clear``, ``review`` or ``skipped``; ``decision`` is ``proceed``,
    ``review-before-spend`` or ``skip``. ``issues`` lists ``{type, severity, classes,
    detail, suggestion}`` findings; ``coverage`` and ``separability`` say what was
    checked and how (``separability.method`` is ``lexical``).
    """

    verdict: str
    decision: str
    task: str
    n_classes: int
    absence_classes: List[str]
    coverage: Dict[str, Any]
    separability: Dict[str, Any]
    issues: List[Dict[str, Any]]
    skipped_reason: Optional[str] = None


# Thresholds mirror references/taxonomy-guidance.md.
MIN_PER_CLASS = 10  # < ~10 rows can't build a rule after the val split
IMBALANCE_RATIO = 0.25  # min(count) / max(count) below this is severe
LEX_SIM_THRESHOLD = 0.6  # Jaccard token-overlap threshold
# Tasks whose spec must carry a readable Label Set: the labeling job reads the classes
# (classification) or entity types (ner) from the spec's `### Label Set` table and
# refuses a spec without one ("spec.md has no Label Set"). For ner the gate used to
# return `skip`, which let a spec the job would refuse (or whose stray table it would
# misread as the entity types) through the pre-check.
_LABEL_SET_REQUIRED = {"classification", "ner"}
# A table is a label table when the first word of its first header cell (markdown
# emphasis and code marks stripped, lower-cased, trailing colons dropped) is one of these,
# the same words the labeling job's spec parser uses: "Label",
# "Label name", "Class name", "**Entity type**" and "Label:" are; "Case", "Example",
# "Intent" and "x" are not. A tie-breaker table such as "| Case | Type |" or a demo table
# is then never read as the labels or entity types.
LABEL_HEADER_WORDS = (
    "label",
    "labels",
    "class",
    "classes",
    "category",
    "categories",
    "type",
    "types",
    "entity",
    "entities",
    "tag",
    "tags",
)

_ABSENCE_NAMES = {
    "none",
    "other",
    "others",
    "na",
    "n/a",
    "unknown",
    "neither",
    "nan",
    "null",
    "no_label",
    "nolabel",
    "misc",
    "miscellaneous",
}
# Specific catch-all / absence phrases only. Generic fragments ("otherwise",
# "no clear", "cannot be", ...) were dropped: they occur in legitimate positive
# definitions (e.g. "charges that cannot be reversed", "delivery with no clear
# ETA") and would falsely flag real classes as absence-defined.
_ABSENCE_DEF_MARKERS = (
    "none of the",
    "none of these",
    "none apply",
    "absence of",
    "everything else",
    "anything else",
    "catch-all",
    "catch all",
    "does not fit any",
    "no other category",
    "no matching category",
    "not covered by any category",
    "not covered by any other",
)
# Only the catch-all phrasings ("not covered by any category" / "... any other"):
# "charges not covered by any insurance plan" is a positive class. Likewise only
# "no/not/non <catch-all noun>", since "non-fiction" or "no-show" are real classes.
_ABSENCE_NAME_RE = re.compile(
    r"^(no|not|non)[-_ ](label|labels|match|matches|category|categories|categ|"
    r"class|classes|tag|tags|value|values|answer|answers|entity|entities|fit|"
    r"applicable|other|others|response|responses|intent|intents)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+")


def _strip_md(text):
    """A parsed cell without surrounding ``*`` and backticks; inner text is untouched.

    A bolded table label must match the seed's plain label.
    """
    return (text or "").strip().strip("*`").strip()


def parse_label_set(spec_text):
    """Extract ``[(name, definition)]`` from the spec's Label Set.

    The first of these sources that gives a name, the same order the labeling job uses
    (the labeling job's spec parser). Under a ``Label Set`` heading: (1) the first
    table with a label header (``_is_label_header``), (2) the ``- **name:** definition``
    bullets, (3) the first table whatever its header, (4) the plain list items
    (``- name: definition``, see :func:`_parse_plain_bullets`). Then (5) the bullets under a
    ``Labelling Rules`` heading, then (6) the first table anywhere in the spec with a label
    header. Every table is scanned in order, so a label table after a demo table is still
    found, and a tie-breaker table under the Label Set heading never wins over its bold
    bullets. Plain items come after any table under the heading, so a table there wins
    over its plain items and a note bullet beside a table is never read as the labels.
    Plain items come before the Labelling Rules bullets, which may cover only
    some labels. Names are de-duplicated case-insensitively, first occurrence kept.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling import parse_label_set

        labels = [name for name, definition in parse_label_set(spec_text)]
    """
    s = spec_text or ""
    block = _label_set_block(s)
    rows = (
        _parse_label_table(block)
        or _parse_rule_bullets(block)
        or _parse_pipe_table(block)
        or _parse_plain_bullets(block)
        or _parse_rule_bullets(_rules_block(s))
        or _parse_label_table(s)
    )
    # De-dup on name, keep first definition seen; drop blanks.
    seen, out = set(), []
    for name, defn in rows:
        name = _strip_md(name)
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append((name, _strip_md(defn)))
    return out


def _label_set_under_heading(spec_text):
    """Whether the Label Set is read without the whole-spec table fallback.

    True when the ``Label Set`` section holds a table, rule bullets or plain list items
    (``- name: definition``), or the ``Labelling Rules`` section holds rule bullets: the
    sources (1) to (5) of :func:`parse_label_set`, which both this parser and the labeling
    job read before they fall back to a label-headed table anywhere in the spec. The plain
    items go through :func:`_parse_plain_bullets`, so a note bullet (``- Note: ...``) or a
    list heading (``- Labels:``) is not a label here either.
    """
    s = spec_text or ""
    block = _label_set_block(s)
    return bool(
        _parse_pipe_table(block)
        or _parse_rule_bullets(block)
        or _parse_plain_bullets(block)
        or _parse_rule_bullets(_rules_block(s))
    )


def _seed_entity_types(labeled_rows, gt_field):
    """Return the entity types in an ner seed's gold, trimmed and spelled as given.

    The labeling job keeps a span only when its type is in the Label Set, and the
    scorers compare ``(type, text)`` case-sensitively, so the types are not casefolded.
    A gold value that is a JSON string is parsed, as ``score.scorers.span_multiset``
    does; a string that does not parse (malformed, or nested too deeply to decode) and
    anything that is not an entity list are skipped. An entity with no ``text`` is
    skipped too, since the scorer drops it.
    """
    types: List[str] = []
    for row in labeled_rows or []:
        gold = row.get(gt_field) if isinstance(row, dict) else None
        if isinstance(gold, str):
            try:
                gold = json.loads(gold)
            except (ValueError, RecursionError):
                gold = None
        for ent in gold if isinstance(gold, list) else []:
            if not isinstance(ent, dict):
                continue
            typ, text = ent.get("type"), ent.get("text")
            if not (isinstance(text, str) and text.strip()):
                continue
            if isinstance(typ, str) and typ.strip() and typ.strip() not in types:
                types.append(typ.strip())
    return types


def _label_set_block(spec_text):
    """Text under a ``Label Set`` heading up to the next heading (empty if none)."""
    m = re.search(r"(?im)^#+\s*label\s*set\b(.*?)(?=^#+\s|\Z)", spec_text, re.DOTALL)
    return m.group(1) if m else ""


def _rules_block(spec_text):
    """Text under a ``Label(l)ing Rules`` heading up to the next heading.

    The bullet fallback is scoped to this section so a stray ``- **Note:** ...`` /
    ``- **Warning:** ...`` bullet elsewhere in the spec is not read as a class.
    """
    m = re.search(r"(?im)^#+\s*label(?:l?ing)?\s*rules\b(.*?)(?=^#+\s|\Z)", spec_text, re.DOTALL)
    return m.group(1) if m else ""


def _is_table_separator(line):
    """True for a markdown table separator row like ``|---|:--:|``."""
    core = line.replace("|", "").strip()
    return bool(core) and set(core) <= {"-", ":", " "}


def _table_runs(text):
    """Consecutive lines that start with ``|``, as lists of stripped lines."""
    runs, cur = [], []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if s.startswith("|"):
            cur.append(s)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def _table_body(run):
    """``(header, rows)`` of one table run.

    ``header`` is the first header cell (``None`` when the separator row is the run's
    first line) and ``rows`` the body rows as ``[(col0, col1)]``; ``(None, [])`` when the
    run has no ``|---|`` separator row.
    """
    sep_idx = next((i for i, line in enumerate(run) if _is_table_separator(line)), None)
    if sep_idx is None:
        return None, []
    header = None
    if sep_idx > 0:
        header = run[sep_idx - 1].strip("|").replace("\\|", "\x00").split("|")[0]
        header = header.replace("\x00", "|")
    rows = []
    for line in run[sep_idx + 1 :]:
        if _is_table_separator(line):
            continue
        # Unescape ``\|`` first: an escaped pipe in a definition is not a column.
        fields = line.strip("|").replace("\\|", "\x00").split("|")
        cells = [c.strip().replace("\x00", "|") for c in fields]
        if len(cells) >= 2:
            rows.append((cells[0], cells[1]))
    return header, rows


def _is_label_header(cell):
    """True when a table's first header cell names a label column (``LABEL_HEADER_WORDS``)."""
    words = _strip_md(cell).split()
    return bool(words) and words[0].lower().rstrip(":") in LABEL_HEADER_WORDS


def _parse_label_table(text):
    """Rows of the first table in *text* whose first header cell names a label column.

    ``[]`` when no table does. Every table is scanned, so a label table after a demo
    table is still found, and a tie-breaker table (``| Case | Type |``) or a demo table
    is never read as the classes or entity types.
    """
    for run in _table_runs(text):
        header, rows = _table_body(run)
        if rows and header is not None and _is_label_header(header):
            return rows
    return []


def _parse_pipe_table(text):
    """Body rows ``[(col0, col1)]`` of the first pipe table with a ``|---|`` separator.

    The header (through the separator) is dropped. One table only, so an unrelated
    second table is never read as classes.
    """
    for run in _table_runs(text):
        _, rows = _table_body(run)
        if rows:
            return rows  # first real (separator-bearing) table only
    return []


def _parse_rule_bullets(text):
    """Fallback: ``- **name:** definition`` bullets (e.g. a Labelling Rules list).

    Only bullets whose bolded key has no ``vs`` are taken as class rows, so a
    ``- **a vs b:**`` disambiguation line is not mistaken for a class.
    """
    rows = []
    for m in re.finditer(r"(?m)^\s*[-*]\s*\*\*(.+?):?\*\*\s*:?\s*(.*)$", text or ""):
        name, defn = m.group(1).strip(), m.group(2).strip()
        if " vs " not in name.lower():
            rows.append((name, defn))
    return rows


# A plain list item: "-", "*" or "+", or "1." or "1)", then a space, then its text.
_PLAIN_ITEM_RE = re.compile(r"(?m)^([ \t]*)(?:[-*+]|\d+[.)])[ \t]+(\S.*?)[ \t]*$")
# Where a plain item's name ends: the first colon, or a spaced hyphen, en dash or em dash.
_PLAIN_NAME_END_RE = re.compile(r":|\s[-\u2013\u2014]\s")
# A plain name with more words than this, or ending in ".", "!" or "?", is a sentence.
_PLAIN_NAME_MAX_WORDS = 5
# A plain name that is one of these (case folded) is a note or a list heading, not a
# label: "- Note: pick one", "- Labels: a, b". Matches the service job's stop list.
_PLAIN_NAME_STOP_WORDS = frozenset(
    (
        "note", "notes", "nb", "tip", "tips", "example", "examples", "eg", "see",
        "see also", "reminder", "caveat",
        # the label-column words of the job's table-header rule
        "label", "labels", "class", "classes", "category", "categories", "type",
        "types", "entity", "entities", "tag", "tags",
    )
)  # fmt: skip


def _plain_items(text):
    """``[indent, name, definition, has_separator]`` per plain item, lead-ins dropped.

    A lead-in ends in a colon with nothing after it and has deeper items under it
    (``- Labels:``), or sits among items that are not lead-ins (``- Notes:``). A bold
    item is left to :func:`_parse_rule_bullets`.
    """
    items = []
    for m in _PLAIN_ITEM_RE.finditer(text or ""):
        content = m.group(2)
        if content.startswith("**"):
            continue
        indent = len(m.group(1).expandtabs(4))
        end = _PLAIN_NAME_END_RE.search(content)
        if end is None:
            items.append([indent, content, "", False, False])
        else:
            defn = content[end.end() :].strip()
            lead_in = end.group(0) == ":" and not defn
            items.append([indent, content[: end.start()], defn, True, lead_in])
    kept = []
    for i, item in enumerate(items):
        nxt = items[i + 1] if i + 1 < len(items) else None
        if item[4] and nxt is not None and nxt[0] > item[0]:
            continue
        # A note or list heading is never a label and does not count toward the rules.
        if _strip_md(item[1]).lower() in _PLAIN_NAME_STOP_WORDS:
            continue
        kept.append(item)
    if kept:
        # A "name:" with nothing after it heads what follows ("- Notes:") when any other
        # item at the top depth is not one; a list of only "name:" items keeps them.
        top = min(item[0] for item in kept)
        if any(item[0] == top and not item[4] for item in kept):
            kept = [item for item in kept if not item[4]]
    return [item[:4] for item in kept]


def _parse_plain_bullets(text):
    """Fallback: plain ``- name: definition`` / ``* name - definition`` / ``1. name`` items.

    Mirrors the service job's ``parse_plain_bullets``. The name ends at the first colon
    or spaced dash, else at the end of the line. Skipped: items nested deeper than the
    shallowest (examples under a label), an item with no separator when another item
    has one (a note), an ``a vs b`` name, a name that reads as a sentence, and a note or
    list-heading name such as ``Note`` or ``Labels`` (``_PLAIN_NAME_STOP_WORDS``).
    """
    items = _plain_items(text)
    if not items:
        return []
    top = min(item[0] for item in items)
    separated = any(item[3] for item in items if item[0] == top)
    rows = []
    for indent, name, defn, has_sep in items:
        clean = _strip_md(name)
        if indent != top or (separated and not has_sep) or not clean:
            continue
        if " vs " in clean.lower() or clean[-1] in ".!?":
            continue
        if len(clean.split()) > _PLAIN_NAME_MAX_WORDS:
            continue
        rows.append((clean, defn))
    return rows


def _tokens(text):
    return set(_WORD_RE.findall((text or "").lower()))


def find_absence_classes(label_set):
    """Names whose class is defined by absence (weak positive signal)."""
    out = []
    for name, defn in label_set:
        nl = name.strip().lower()
        d = defn.lower()
        if (
            nl in _ABSENCE_NAMES
            or _ABSENCE_NAME_RE.match(name.strip())
            or any(mark in d for mark in _ABSENCE_DEF_MARKERS)
        ):
            out.append(name)
    return out


def _norm_label(x):
    """Canonical form for matching a seed label to a spec class name."""
    return str(x).strip().casefold()


def seed_coverage(label_set, labeled_rows, gt_field):
    """Seed coverage per class, labels matched case- and whitespace-insensitively.

    Args:
        label_set: ``[(name, definition)]`` from :func:`parse_label_set`.
        labeled_rows: The seed rows.
        gt_field: The seed's gold field.

    Returns:
        ``(counts, under, missing, imbalanced, unknown)``: a Counter keyed by the spec's
        class name, classes with 1 to ``MIN_PER_CLASS - 1`` rows, classes absent from
        the seed, whether ``min / max`` is below ``IMBALANCE_RATIO``, and the sorted
        seed labels that match no class.
    """
    names = [n for n, _ in label_set]
    norm_to_name = {_norm_label(n): n for n in names}

    # A non-hashable gt_label (a list or object) goes to `unknown`, never raises.
    def _hashable(v):
        return v if isinstance(v, (str, int, float, bool)) else str(v)

    raw = Counter(
        _hashable(r.get(gt_field))
        for r in labeled_rows
        if isinstance(r, dict) and r.get(gt_field) is not None
    )
    counts, unknown = Counter(), Counter()
    for val, c in raw.items():
        canon = norm_to_name.get(_norm_label(val))
        if canon is not None:
            counts[canon] += c
        else:
            unknown[val] += c
    present = [counts.get(n, 0) for n in names]
    missing = [n for n in names if counts.get(n, 0) == 0]
    under = [n for n in names if 0 < counts.get(n, 0) < MIN_PER_CLASS]
    nonzero = [c for c in present if c > 0]
    imbalanced = bool(nonzero) and (min(nonzero) / max(nonzero) < IMBALANCE_RATIO)
    # key=str: a seed may mix int and str labels.
    return counts, under, missing, imbalanced, sorted(unknown, key=str)


def check_spec_label_set(
    spec_text: Optional[str],
    task: str = "classification",
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Whether a spec carries the Label Set the labeling job needs for ``task``.

    The labeling job reads the classes (classification) or entity types (ner) from the
    spec's ``### Label Set`` table and refuses a spec it cannot read; a stray table
    elsewhere in the spec can be misread as the label set. Call this before upload, the
    same contract the job enforces at ``CreateJob``, so an un-runnable spec is caught
    while fixing it is free. For a task that needs no label set it is a no-op (``ok``).

    Args:
        spec_text: The labeling spec's Markdown.
        task: The labeling task.
        labels: The requested classes / entity types; when given, the parsed Label Set
            must match them: case-insensitively for classification, exactly for ner
            (the job and the scorer compare entity types exactly).

    Returns:
        ``{"task", "required", "parsed", "ok", "reason", "missing", "unexpected"}``:
        ``parsed`` the Label Set names read back, ``missing`` requested names absent from
        the spec, ``unexpected`` spec names not requested.
    """
    parsed = [n for n, _ in parse_label_set(spec_text)]
    if task not in _LABEL_SET_REQUIRED:
        return {
            "task": task,
            "required": False,
            "parsed": parsed,
            "ok": True,
            "reason": f"{task}: no label set required",
            "missing": [],
            "unexpected": [],
        }
    if not parsed:
        return {
            "task": task,
            "required": True,
            "parsed": [],
            "ok": False,
            "reason": "the spec has no readable Label Set; the labeling job refuses it "
            '("spec.md has no Label Set")',
            "missing": [str(x) for x in (labels or [])],
            "unexpected": [],
        }
    missing: List[str] = []
    unexpected: List[str] = []
    if labels:
        # Entity types are compared exactly: the job keeps a span only when its type is
        # in the Label Set. Class names are matched case-insensitively, as before.
        def key(name):
            return str(name) if task == "ner" else str(name).casefold()

        want = {key(x): str(x) for x in labels}
        got = {key(n) for n in parsed}
        missing = sorted(v for k, v in want.items() if k not in got)
        unexpected = sorted(n for n in parsed if key(n) not in want)
        if missing or unexpected:
            return {
                "task": task,
                "required": True,
                "parsed": parsed,
                "ok": False,
                "reason": "the spec's Label Set does not match the requested "
                f"{'entity types' if task == 'ner' else 'classes'}",
                "missing": missing,
                "unexpected": unexpected,
            }
    return {
        "task": task,
        "required": True,
        "parsed": parsed,
        "ok": True,
        "reason": "label set present and matches the request",
        "missing": [],
        "unexpected": [],
    }


def overlap_pairs(label_set):
    """Likely-confusable class pairs by Jaccard token overlap of ``name: definition``.

    Args:
        label_set: ``[(name, definition)]``.

    Returns:
        ``(pairs, method)``: ``pairs`` is ``[(a, b, score)]`` sorted by score, each over
        ``LEX_SIM_THRESHOLD``; ``method`` is ``lexical`` (``none`` with fewer than two
        classes). It catches reworded near-duplicates but misses synonyms with no shared
        word.
    """
    if len(label_set) < 2:
        return [], "none"
    toks = [_tokens(f"{n}: {d}") for n, d in label_set]
    names = [n for n, _ in label_set]
    pairs = []
    for i, j in combinations(range(len(names)), 2):
        inter, union = toks[i] & toks[j], toks[i] | toks[j]
        score = len(inter) / len(union) if union else 0.0
        if score >= LEX_SIM_THRESHOLD:
            pairs.append((names[i], names[j], round(score, 4)))
    return sorted(pairs, key=lambda p: -p[2]), "lexical"


def gate(  # pylint: disable=too-many-locals,too-many-branches
    spec_text: Optional[str],
    labeled_rows: Optional[Sequence[Any]] = None,
    gt_field: Optional[str] = None,
    task: str = "classification",
    labels: Optional[Sequence[str]] = None,
) -> TaxonomyReport:
    """Check a labeling spec's taxonomy, and its seed coverage, before any run spends.

    Run it on the spec once the task is known and before the person confirms the run.
    Show every issue at that gate: the person merges or restructures classes or brings
    more examples. Do not run it to decide anything on its own, and do not read a
    ``lexical`` separability result as proof that classes are separable.

    Args:
        spec_text: The labeling spec's Markdown.
        labeled_rows: The labeled seed's rows, when there is a seed.
        gt_field: The seed's gold field. ``None`` (the default) is the task's own:
            ``gt_entities`` for ``ner``, ``gt_label`` otherwise.
        task: The labeling task; ``ordinal`` skips the overlap check and a task with no
            label set skips the gate. ``ner`` is checked for a readable Label Set (the
            job refuses a spec without one) but not for seed coverage or overlap.
        labels: The requested classes / entity types; when given, a parsed Label Set
            that does not match them is a review-before-spend problem.

    Returns:
        A :class:`TaxonomyReport`; ``to_json()`` is the gate's report document.

    Example::

        report = gate(spec_text, seed_rows)
        report.decision, [i["type"] for i in report.issues]
        # ('review-before-spend', ['class_undersampled'])
    """
    if gt_field is None:
        # NER gold is an entity list under gt_entities; a gt_label default would read no
        # gold and skip the seed-type check without a word.
        gt_field = "gt_entities" if task == "ner" else "gt_label"
    label_set = parse_label_set(spec_text)
    # A task without a fixed label set has nothing to check: with no parseable Label
    # Set it proceeds (one that has a Label Set is still checked). classification and
    # ner both require one, so they are never skipped here.
    if not label_set and task not in _LABEL_SET_REQUIRED:
        return TaxonomyReport(
            verdict="skipped",
            decision="skip",
            task=task,
            n_classes=0,
            absence_classes=[],
            coverage={"checked": False},
            separability={"checked": False, "skipped_reason": f"{task}: no label set expected"},
            issues=[],
            skipped_reason=(
                f"non-classification task ({task}) has no label set "
                "to gate; proceeding without a taxonomy pre-check"
            ),
        )
    issues = []
    if not label_set:
        # Could not read a taxonomy at all. The gate must not greenlight spend
        # on a spec it could not parse - surface it as review, don't proceed.
        issues.append(
            {
                "type": "label_set_unparsed",
                "severity": "review",
                "classes": [],
                "detail": "could not parse a Label Set from the spec (no '### Label Set' "
                "table, no '- name: definition' bullets and no rule bullets)",
                "suggestion": "add a '### Label Set' section with a | Label | Definition | "
                "table so the gate can check the taxonomy",
            }
        )
    elif task in _LABEL_SET_REQUIRED and not _label_set_under_heading(spec_text):
        # Read only through the whole-spec table fallback: no Label Set heading holds it.
        # The job falls back the same way, so a label-headed table that is not the label
        # set (a "| Type | When |" tie-breaker table) is read as it (for ner, every span
        # then predicts []).
        issues.append(
            {
                "type": "label_set_not_under_heading",
                "severity": "review",
                "classes": [name for name, _ in label_set],
                "detail": "the Label Set was read from a table with a label header outside a "
                "'### Label Set' section; the labeling job would read this table as the "
                f"label set: {[name for name, _ in label_set]}",
                "suggestion": "put the classes / entity types in a '### Label Set' section "
                "with a | Label | Definition | table",
            }
        )
    if label_set and labels:
        # A readable Label Set that does not match the requested classes / entity types:
        # the job would label against the wrong set (or, for ner, drop every span whose
        # type is off-list). Surface it rather than spend on it.
        check = check_spec_label_set(spec_text, task, labels)
        if not check["ok"]:
            issues.append(
                {
                    "type": "label_set_mismatch",
                    "severity": "review",
                    "classes": sorted(set(check["missing"]) | set(check["unexpected"])),
                    "detail": check["reason"]
                    + (f"; missing {check['missing']}" if check["missing"] else "")
                    + (f"; unexpected {check['unexpected']}" if check["unexpected"] else ""),
                    "suggestion": "make the spec's Label Set list exactly the requested "
                    f"{'entity types' if task == 'ner' else 'classes'}",
                }
            )
    seed_types = _seed_entity_types(labeled_rows, gt_field) if task == "ner" else []
    names = [name for name, _ in label_set]
    off_list = sorted(set(seed_types) - set(names))
    if label_set and off_list:
        # The seed's gold names entity types the Label Set lacks: the job would drop every
        # span of those types. Only the seed's types are checked; a type the spec lists
        # but the seed never shows is not an error. The compare is exact, as in the job.
        folded = {n.casefold() for n in names}
        case_only = [t for t in off_list if t.casefold() in folded]
        issues.append(
            {
                "type": "seed_types_missing_from_label_set",
                "severity": "review",
                "classes": off_list,
                "detail": "the seed's gold has entity types the spec's Label Set does not "
                f"list: {off_list} (Label Set: {names})"
                + (
                    f"; {case_only} differ only in case; the job and the scorer compare "
                    "entity types exactly"
                    if case_only
                    else ""
                ),
                "suggestion": "list every entity type the seed uses in the '### Label Set' "
                "table, spelled as the seed spells it",
            }
        )
    absence = find_absence_classes(label_set) if task != "ner" else []
    if absence:
        issues.append(
            {
                "type": "absence_defined_class",
                "severity": "warn",
                "classes": absence,
                "detail": "class(es) defined by absence have no positive signal",
                "suggestion": "expect lower recall; consider a positive definition or "
                "accept more review routing for these",
            }
        )

    # Coverage needs a parsed label set; without one every seed label would read as
    # unknown. ner gold is an entity list keyed on gt_entities, not a class value, so
    # the per-class coverage check does not apply to it.
    coverage = {"checked": bool(labeled_rows) and bool(label_set) and task != "ner"}
    if labeled_rows and label_set and task != "ner":
        counts, under, missing, imbalanced, unknown = seed_coverage(
            label_set, labeled_rows, gt_field
        )
        coverage.update(
            per_class=dict(counts), min_per_class=MIN_PER_CLASS, unknown_seed_labels=unknown
        )
        if unknown:
            issues.append(
                {
                    "type": "unknown_seed_labels",
                    "severity": "review",
                    "classes": unknown,
                    "detail": "seed label(s) map to no class in the spec (typo, casing, "
                    "or a retired class)",
                    "suggestion": "fix the seed label or add the class to the spec; a "
                    "case/space-only mismatch is matched automatically",
                }
            )
        if missing:
            issues.append(
                {
                    "type": "class_missing_from_seed",
                    "severity": "review",
                    "classes": missing,
                    "detail": f"class(es) have 0 rows in the seed (need >= {MIN_PER_CLASS})",
                    "suggestion": "add labeled examples for these or drop the class",
                }
            )
        if under:
            issues.append(
                {
                    "type": "class_undersampled",
                    "severity": "review",
                    "classes": under,
                    "detail": f"class(es) have < {MIN_PER_CLASS} rows; the refiner can't "
                    "build a rule from so few",
                    "suggestion": "add examples or merge into a coarser class",
                }
            )
        if imbalanced:
            issues.append(
                {
                    "type": "severe_imbalance",
                    "severity": "warn",
                    "classes": [],
                    "detail": f"min/max class count < {IMBALANCE_RATIO}",
                    "suggestion": "rebalance the seed or expect the rare classes to suffer",
                }
            )

    separability = {"checked": task not in ("ordinal", "ner") and len(label_set) >= 2}
    if separability["checked"]:
        pairs, method = overlap_pairs(label_set)
        separability.update(method=method, flagged_pairs=pairs)
        if pairs:
            issues.append(
                {
                    "type": "overlapping_classes",
                    "severity": "review",
                    "classes": sorted({n for p in pairs for n in p[:2]}),
                    "detail": f"{len(pairs)} class pair(s) look confusable "
                    f"(similarity via {method})",
                    "suggestion": "merge the overlapping classes or add a disambiguation "
                    "rule; see references/taxonomy-guidance.md",
                }
            )
    elif task == "ordinal":
        separability["skipped_reason"] = "ordinal: adjacent tiers are neighbors, not confusions"
    elif task == "ner":
        separability["skipped_reason"] = "ner: entity types are not a class taxonomy to merge"

    verdict = "review" if issues else "clear"
    decision = "review-before-spend" if issues else "proceed"
    return TaxonomyReport(
        verdict=verdict,
        decision=decision,
        task=task,
        n_classes=len(label_set),
        absence_classes=absence,
        coverage=coverage,
        separability=separability,
        issues=issues,
    )
