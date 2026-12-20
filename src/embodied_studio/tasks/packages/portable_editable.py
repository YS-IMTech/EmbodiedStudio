"""Materialize current editable sources separately from immutable build evidence.

Only retained scene-root Path literals are relocated. Geometry, input files,
runtime code and recorded receipts are never rewritten.
"""

from __future__ import annotations

import ast
from pathlib import PurePosixPath
import re

from embodied_studio.tasks.core import safe_name

SOURCE = "editable/source/authoring"
_PROJECT_SCENE = re.compile(r"^/(?:[^/]+/)*studio/projects/[^/]+/scene(?:/|$)")


def _python_dependencies(sources, entry):
    """Keep the selected script, local imports and literal script references.

    Unresolved dynamic execution conservatively keeps all Python sources. Other
    standalone scripts, such as audit tools, are not silently promoted to rebuild entrypoints.
    """
    available = {name for name in sources if name.endswith(".py")}
    if entry not in available:
        raise ValueError("The selected editable build script is not retained")
    included, pending = set(), [entry]
    while pending:
        name = pending.pop()
        if name in included:
            continue
        included.add(name)
        tree = ast.parse(sources[name].decode("utf-8"), filename=name)
        dependencies = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = (
                    [x.name for x in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or "", *[x.name for x in node.names]]
                )
                for module in modules:
                    relative = module.replace(".", "/")
                    for candidate in (
                        relative + ".py",
                        relative + "/__init__.py",
                        str(PurePosixPath(name).parent / (relative + ".py")),
                    ):
                        if candidate in available:
                            dependencies.add(candidate)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for candidate in (node.value, str(PurePosixPath(name).parent / node.value)):
                    if candidate in available:
                        dependencies.add(candidate)
            if isinstance(node, ast.Call):
                function = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                if function in {"exec", "eval", "run_path", "run_module", "import_module", "__import__"}:
                    strings = [
                        item.value
                        for item in ast.walk(node)
                        if isinstance(item, ast.Constant) and isinstance(item.value, str)
                    ]
                    if not strings:
                        dependencies.update(available)
        pending.extend(sorted(dependencies - included))
    return included


def _relative_source(name, data):
    text = data.decode("utf-8")
    tree = ast.parse(text, filename=name)
    lines = data.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    changes = []
    depth = len(PurePosixPath(safe_name(name)).parts)
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            continue
        function = node.func
        if not (
            (isinstance(function, ast.Name) and function.id == "Path")
            or (isinstance(function, ast.Attribute) and function.attr == "Path")
        ):
            continue
        old = node.args[0].value
        match = _PROJECT_SCENE.match(old)
        if not match:
            if old.startswith("/") and not old.startswith("//"):
                raise ValueError(f"Unresolved absolute filesystem path in editable source {name}:{node.lineno}")
            continue
        suffix = old[match.end() :]
        if suffix:
            safe_name(suffix)
        # __file__ belongs to authoring/<name>; its parent at `depth` is the
        # current scene/build snapshot. No working-directory assumption is made.
        expression = f"{ast.unparse(function)}(__file__).absolute().parents[{depth}]"
        if suffix:
            expression += " / " + repr(suffix)
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        changes.append((start, end, expression))
    result = data
    for start, end, expression in sorted(changes, reverse=True):
        result = result[:start] + expression.encode() + result[end:]
    ast.parse(result.decode("utf-8"), filename=name)
    return result


def materialize(sources: dict[str, bytes], entry: str):
    """Return the deterministic portable bytes of the build script, its Python dependencies and the other files."""
    for name in sources:
        safe_name(name)
    safe_name(entry)
    scripts = _python_dependencies(sources, entry)
    selected = sorted(name for name in sources if not name.endswith(".py") or name in scripts)
    return {name: _relative_source(name, sources[name]) if name.endswith(".py") else sources[name] for name in selected}
