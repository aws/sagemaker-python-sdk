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
"""The rules of :func:`~sagemaker.ai_registry.data_preparer.code_lint.lint_job_code`.

Pure functions over parsed modules that return findings as plain dicts
(``rule``, ``line``, ``message``); :mod:`.lint` documents the rules and wraps the
report in its result model. The rules, their names, their messages and the order
findings are reported in are those of the skill's ``lint_job_code.py`` script this
package replaces, so a report is the same JSON whichever of the two produced it.
"""

from __future__ import absolute_import

import ast
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

Finding = Dict[str, Any]

ENTRYPOINTS = ("prepare_batch", "generator", "verify_sample")
SIGNATURES = {
    "prepare_batch": (["batch_size", "generator_llm", "input_data"], ([],)),
    "generator": (["auxiliary_datastore", "generator_llm"], ([], ["item_index"])),
}
BUILTINS = ("eval", "exec", "compile")
BYOC_ENTRYPOINT, BYOC_ARGS = "transform_dataset", ["inputs", "output_dir"]
# The only os functions the BYOC sandbox exposes.
BYOC_OS_ALLOWED = ("path", "listdir")
_TRY = tuple(t for t in (ast.Try, getattr(ast, "TryStar", None)) if t)
_DEF = (ast.FunctionDef, ast.AsyncFunctionDef)
_LOOP = (ast.For, ast.AsyncFor, ast.While)
_WITH = (ast.With, ast.AsyncWith)
_MATCH = getattr(ast, "Match", None)
_NAME_FIELDS = ("id", "name", "arg", "attr", "asname", "module")


def _finding(rule: str, node: Optional[ast.AST], message: str) -> Finding:
    return {"rule": rule, "line": getattr(node, "lineno", None), "message": message}


def _module_level(body: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """Module-level statements, those in a module-level compound statement included.

    A module-level ``if``, ``try``, ``for``, ``while``, ``with`` or ``match`` opens no
    scope of its own, so the statements of its bodies are module level too.
    """
    for stmt in body:
        yield stmt
        if isinstance(stmt, (ast.If,) + _LOOP):
            yield from _module_level(stmt.body + stmt.orelse)
        elif isinstance(stmt, _WITH):
            yield from _module_level(stmt.body)
        elif isinstance(stmt, _TRY):
            yield from _module_level(
                stmt.body
                + [s for h in stmt.handlers for s in h.body]
                + stmt.orelse
                + stmt.finalbody
            )
        elif _MATCH and isinstance(stmt, _MATCH):
            yield from _module_level([s for case in stmt.cases for s in case.body])


def _defs(tree: ast.Module, names: Sequence[str]) -> List[ast.stmt]:
    return [s for s in _module_level(tree.body) if isinstance(s, _DEF) and s.name in names]


def _entrypoint_ok(fn) -> bool:
    a = fn.args
    pos, kw = [x.arg for x in a.args], [x.arg for x in a.kwonlyargs]
    if (
        not isinstance(fn, ast.FunctionDef)
        or getattr(a, "posonlyargs", [])
        or a.vararg
        or a.kwarg
        or any(a.kw_defaults)
    ):
        return False
    if fn.name in SIGNATURES:
        return pos == SIGNATURES[fn.name][0] and kw in SIGNATURES[fn.name][1]
    return len(pos) in (2, 3) and not kw


def _lines(tree: ast.Module) -> Dict[int, Optional[int]]:
    """``{id(node): its line, else the line of its nearest ancestor that has one}``.

    An import alias takes its statement's line, which every Python version gives
    the same way.
    """
    lines: Dict[int, Optional[int]] = {}
    stack: List[Tuple[ast.AST, Optional[int]]] = [(tree, None)]
    while stack:
        node, line = stack.pop()
        line = line if isinstance(node, ast.alias) else getattr(node, "lineno", line)
        lines[id(node)] = line
        stack.extend((child, line) for child in ast.iter_child_nodes(node))
    return lines


def _augassign_item(node: ast.AST) -> List[Finding]:
    if isinstance(node, ast.AugAssign) and isinstance(node.target, (ast.Subscript, ast.Attribute)):
        return [
            _finding(
                "augassign-item",
                node,
                "augmented assignment to an item or attribute, which "
                "RestrictedPython rejects by default; for a counter in the "
                "datastore use `auxiliary_datastore.atomic_increment(key)`",
            )
        ]
    return []


def _underscore_targets(node: ast.AST) -> List[ast.Name]:
    """The names other than ``_`` starting with ``_`` that a loop or ``with`` binds."""
    if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        targets = [node.target]
    elif isinstance(node, _WITH):
        targets = [i.optional_vars for i in node.items if i.optional_vars]
    else:
        targets = []
    return [
        n
        for t in targets
        for n in ast.walk(t)
        if isinstance(n, ast.Name) and n.id.startswith("_") and n.id != "_"
    ]


def _sdg_import(node: ast.AST, allowed, errors: List[Finding], warnings: List[Finding]) -> None:
    stdlib, third_party, submodules = allowed
    modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
    for module in modules:
        top = module.split(".")[0]
        if top == "os":
            warnings.append(
                _finding(
                    "import-os",
                    node,
                    f"`{module}`: `os` imports "
                    "(execution-environment.md § Allowed Modules), "
                    "but agent-code-jobs.md says to avoid it",
                )
            )
        elif not (top in third_party or module in stdlib or module in submodules):
            errors.append(
                _finding(
                    "import",
                    node,
                    f"`{module}` is not an allowed module (observed lists; they may change)",
                )
            )


def lint_sdg_file(
    tree: ast.Module, allowed: Tuple[Set[str], Set[str], Set[str]]
) -> Tuple[List[Finding], List[Finding]]:
    """``(errors, warnings)`` of one code-artifacts file.

    ``allowed`` is ``(stdlib, third_party, submodules)``.
    """
    errors: List[Finding] = []
    warnings: List[Finding] = []
    for node in ast.walk(tree):
        warnings += _augassign_item(node)
        errors += [
            _finding(
                "underscore-target",
                n,
                f"loop or `with` target `{n.id}` starts with `_`, which the sandbox rejects",
            )
            for n in _underscore_targets(node)
        ]
        if isinstance(node, ast.ImportFrom) and node.level:
            errors.append(_finding("import", node, "relative imports are not allowed"))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            _sdg_import(node, allowed, errors, warnings)
        elif isinstance(node, ast.Name) and node.id in BUILTINS:
            errors.append(_finding("builtin", node, f"`{node.id}` is rejected by the sandbox"))
        elif isinstance(node, ast.Nonlocal):
            errors.append(_finding("nonlocal", node, "`nonlocal` is rejected by the sandbox"))
        elif isinstance(node, ast.ClassDef):
            errors.append(
                _finding("class", node, f"class `{node.name}`: job code has no class statement")
            )
    errors += [
        _finding("entrypoint", fn, f"`{fn.name}` does not have an allowed signature")
        for fn in _defs(tree, ENTRYPOINTS)
        if not _entrypoint_ok(fn)
    ]
    return errors, warnings


def _bound_names(tree: ast.Module) -> Dict[str, List[Tuple[int, Any]]]:
    """``{module-level name: [(line, what binds it), ...]}`` in file order.

    ``what`` is ``(module, name)`` for an import, the ``ast.dump`` of any other
    statement, or None for an augmented assignment, which never matches. A plain
    ``import a.b`` binds ``a`` to the package ``a``, the binding of ``import a``.
    """
    names: Dict[str, List[Tuple[int, Any]]] = {}
    for stmt in _module_level(tree.body):
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for a in stmt.names:
                if isinstance(stmt, ast.Import) and not a.asname:
                    what = (None, a.name.split(".")[0])
                else:
                    what = (getattr(stmt, "module", None), a.name)
                names.setdefault(a.asname or a.name.split(".")[0], []).append((stmt.lineno, what))
            continue
        binding = None if isinstance(stmt, ast.AugAssign) else ast.dump(stmt)
        if isinstance(stmt, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            targets = [stmt.target]
        else:
            targets = getattr(stmt, "targets", []) + [
                i.optional_vars for i in getattr(stmt, "items", []) if i.optional_vars
            ]
        bound = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
        if isinstance(stmt, _DEF + (ast.ClassDef,)):
            bound.append(stmt.name)
        for name in bound:
            names.setdefault(name, []).append((stmt.lineno, binding))
    return names


def _first_difference(bindings_a, bindings_b) -> Optional[int]:
    """The index of the first binding of one name that differs between two files.

    An augmented assignment always differs. None when both files bind the name the
    same ways, in the same order.
    """
    whats_a, whats_b = [w for _, w in bindings_a], [w for _, w in bindings_b]
    for i, (what_a, what_b) in enumerate(zip(whats_a, whats_b)):
        if what_a is None or what_b is None or what_a != what_b:
            return i
    return None if len(whats_a) == len(whats_b) else min(len(whats_a), len(whats_b))


def lint_sdg_job(parsed: List[Tuple[str, ast.Module]], complete: bool) -> Dict[str, List[Finding]]:
    """Cross-file findings over the ``(path, tree)`` of each distinct file.

    The missing-entrypoint check runs only when every file parsed (``complete``).
    """
    defined = {fn.name for _, tree in parsed for fn in _defs(tree, ENTRYPOINTS)}
    errors = [
        _finding("entrypoint", None, f"no module-level `{name}` in the job's code")
        for name in ENTRYPOINTS
        if complete and name not in defined
    ]
    bound = [(path, _bound_names(tree)) for path, tree in parsed]
    for i, (path_a, names_a) in enumerate(bound):
        for path_b, names_b in bound[i + 1 :]:
            for name in sorted(set(names_a) & set(names_b)):
                k = _first_difference(names_a[name], names_b[name])
                if k is not None:
                    line_a = names_a[name][min(k, len(names_a[name]) - 1)][0]
                    line_b = names_b[name][min(k, len(names_b[name]) - 1)][0]
                    errors.append(
                        {
                            "rule": "shared-name",
                            "line": line_b,
                            "message": f"`{name}` is bound differently in {path_a}:{line_a} and "
                            f"{path_b}:{line_b}, which share one namespace",
                        }
                    )
    return {"errors": errors, "warnings": []}


def _byoc_entrypoint(tree: ast.Module) -> List[Finding]:
    defs = _defs(tree, (BYOC_ENTRYPOINT,))
    errors = [
        _finding("entrypoint", fn, f"`{BYOC_ENTRYPOINT}` must take exactly (inputs, output_dir)")
        for fn in defs
        if not isinstance(fn, ast.FunctionDef)
        or getattr(fn.args, "posonlyargs", [])
        or fn.args.vararg
        or fn.args.kwonlyargs
        or fn.args.kwarg
        or [x.arg for x in fn.args.args] != BYOC_ARGS
    ]
    if len(defs) != 1:
        errors.append(
            _finding(
                "entrypoint",
                defs[1] if defs else None,
                f"{len(defs)} module-level `{BYOC_ENTRYPOINT}` definitions; exactly one is required",
            )
        )
    return errors


def _byoc_import(node: ast.AST, modules, errors: List[Finding], warnings: List[Finding]) -> None:
    imported, refused = modules
    if isinstance(node, ast.ImportFrom) and node.level:
        warnings.append(
            _finding("import-unlisted", node, "a relative import has no module to load")
        )
        return
    names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
    for module in names:
        top = module.split(".")[0]
        if top in refused:
            errors.append(_finding("import", node, f"`{module}` is refused in custom code"))
        elif top not in imported:
            warnings.append(
                _finding(
                    "import-unlisted",
                    node,
                    f"`{module}` is not among the modules custom code imports "
                    "(observed lists; they may change)",
                )
            )


def lint_byoc_file(
    tree: ast.Module, modules: Tuple[Set[str], Set[str]]
) -> Tuple[List[Finding], List[Finding]]:
    """``(errors, warnings)`` of one custom code module; ``modules`` is ``(imported, refused)``."""
    errors = _byoc_entrypoint(tree)
    lines, warnings = _lines(tree), []
    # The names `os` is bound to: `import os` and `import os.path` bind `os`,
    # `import os as o` binds `o`.
    os_names = {"os"} | {
        a.asname
        for n in ast.walk(tree)
        if isinstance(n, ast.Import)
        for a in n.names
        if a.name == "os" and a.asname
    }
    for node in ast.walk(tree):
        values = [getattr(node, f, None) for f in _NAME_FIELDS]
        values += node.names if isinstance(node, (ast.Global, ast.Nonlocal)) else []
        errors += [
            {
                "rule": "underscore-name",
                "line": lines[id(node)],
                "message": f"`{name}` starts with `_`",
            }
            for v in values
            if isinstance(v, str)
            for name in v.split(".")
            if name.startswith("_") and name != "_"
        ]
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _byoc_import(node, modules, errors, warnings)
        warnings += _augassign_item(node)
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in os_names
            and node.attr not in BYOC_OS_ALLOWED
        ):
            errors.append(
                _finding("os-call", node, f"`os.{node.attr}` is restricted in custom code")
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "os" and not node.level:
            # `not node.level`: a relative `.os` is a local module, not the restricted `os`.
            errors += [
                _finding("os-call", node, f"`os.{a.name}` is restricted in custom code")
                for a in node.names
                if a.name not in BYOC_OS_ALLOWED
            ]
    return errors, warnings


def lint(kind: str, sources: Sequence[Tuple[str, bytes]], allowed) -> Dict[str, Any]:
    """The report for ``sources``, a list of ``(path, bytes)``.

    ``allowed`` is ``(stdlib, third_party, submodules)`` for ``sdg`` and
    ``(imported, refused)`` for ``byoc``.
    """
    files, parsed, seen = [], [], set()
    for path, data in sources:
        try:
            tree = ast.parse(data, filename=path)
        except (SyntaxError, ValueError) as exc:
            files.append(
                {
                    "path": path,
                    "errors": [
                        {
                            "rule": "syntax",
                            "line": getattr(exc, "lineno", None),
                            "message": getattr(exc, "msg", str(exc)),
                        }
                    ],
                    "warnings": [],
                }
            )
            continue
        if kind == "sdg":
            errors, warnings = lint_sdg_file(tree, allowed)
        else:
            errors, warnings = lint_byoc_file(tree, allowed)
        files.append({"path": path, "errors": errors, "warnings": warnings})
        if data not in seen:
            seen.add(data)
            parsed.append((path, tree))
    complete = len(seen) == len({data for _, data in sources})
    if kind == "sdg":
        job = lint_sdg_job(parsed, complete)
    else:
        job = {"errors": [], "warnings": []}
    ok = not job["errors"] and not any(f["errors"] for f in files)
    return {"kind": kind, "ok": ok, "files": files, "job": job}
