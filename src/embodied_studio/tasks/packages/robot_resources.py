"""Pinned robot resource groups supplement immutable benchmark task archives."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile

from embodied_studio.resources.paths import resource_root
from embodied_studio.tasks.core import safe_path

PREFIXES = {"arx": "Robots/x5/", "r1pro": "Robots/r1pro/"}


def required_groups(task):
    assets = task["shared_assets"]
    return [group for group, prefix in PREFIXES.items() if any(name.startswith(prefix) for name in assets)]


def pinned_files(group):
    manifest = json.loads((resource_root() / "configs/resources.json").read_text())
    return [{key: row[key] for key in ("path", "bytes")} for row in manifest["groups"][group]["files"]]


def _destination(assets, relative):
    path = safe_path(assets, relative)
    parent = path
    while parent != assets.parent:
        if parent.is_symlink():
            raise ValueError("Robot resources must not use symlink paths: " + relative)
        parent = parent.parent
    return path


def install_robot_resources(task, index, get, assets):
    """Reuse present files of the pinned sizes, or fetch the declared group from the same collection."""
    groups = required_groups(task)
    for group in groups:
        rows = pinned_files(group)
        missing = []
        for row in rows:
            path = _destination(assets, row["path"])
            if path.exists():
                if not path.is_file() or path.stat().st_size != row["bytes"]:
                    raise FileExistsError("Existing robot resource differs; choose another root: " + row["path"])
            else:
                missing.append(row)
        if not missing:
            continue
        declared = index.get("resource_groups", {}).get(group, {}).get("files")
        if not isinstance(declared, list):
            raise ValueError(
                f"Missing required robot resource group {group} in collection index; "
                f"first missing file: {missing[0]['path']}"
            )
        if (
            len(declared) != len(rows)
            or any(not isinstance(row, dict) for row in declared)
            or sorted(declared, key=lambda row: str(row.get("path"))) != sorted(rows, key=lambda row: row["path"])
        ):
            raise ValueError("Robot resource group differs from the pinned file inventory: " + group)
        for row in missing:
            relative = "shared-assets/" + row["path"]
            incoming = get(relative)
            if incoming.is_symlink() or not incoming.is_file():
                raise FileNotFoundError("Missing required collection robot resource: " + relative)
            if incoming.stat().st_size != row["bytes"]:
                raise ValueError("Robot resource size mismatch: " + relative)
            destination = _destination(assets, row["path"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".robot-", delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with incoming.open("rb") as source:
                        shutil.copyfileobj(source, stream, length=1024**2)
                    stream.flush()
                    os.fsync(stream.fileno())
                except BaseException:
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                if temporary.stat().st_size != row["bytes"]:
                    raise ValueError("Robot resource changed while copying: " + relative)
                os.link(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
    return groups


def resource_status(entries, assets):
    groups = sorted({group for entry in entries for group in required_groups(entry)})
    missing = {}
    for group in groups:
        invalid = []
        for row in pinned_files(group):
            try:
                path = _destination(assets, row["path"])
                valid = path.is_file() and path.stat().st_size == row["bytes"]
            except (OSError, ValueError):
                valid = False
            if not valid:
                invalid.append(row["path"])
        if invalid:
            missing[group] = invalid
    return groups, missing
