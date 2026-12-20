"""RoboCha-40 release identity and material status shared by CLI and Studio."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from embodied_studio.resources.paths import resource_root

NAME = "RoboCha-40"
TASK_IDS = tuple(f"{group}{number:02d}" for group in "RDPC" for number in range(1, 11))


ARCHIVE_PROFILES = ("input", "runtime", "full")


def archive_path(profile, identity):
    """Collection-relative path of one task archive: ``<profile>/<ID>.zip``."""
    if profile not in ARCHIVE_PROFILES:
        raise ValueError("Unknown collection profile")
    return f"{profile}/{identity}.zip"


def release_source():
    """The configured collection source and revision, or a deployment's override source.

    The configured revision is a tag of the configured source, so an override does not inherit it.
    """
    path = resource_root() / "configs/robocha-40.json"
    value = json.loads(path.read_text())
    override = os.environ.get("EMBODIED_STUDIO_ROBOCHA40_SOURCE", "").strip()
    if override:
        value.pop("revision", None)
    source = override or value["source"]
    url = urlsplit(source)
    if (
        url.scheme not in {"https", "hf"}
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("Configure a public HTTPS or hf:// collection URL without credentials")
    value["source"] = source
    return value


def material_status(root=None):
    from embodied_studio.tasks.catalog.benchmarks import benchmark_root, list_benchmarks

    entries = list_benchmarks(root)
    installed = {item["id"] for item in entries if item["profile"] == "runtime"}
    missing = sorted(set(TASK_IDS) - installed)
    assets_root = benchmark_root(root) / "assets"
    invalid = []
    for item in entries:
        path = Path(item["archive"])
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            invalid.append({"id": item["id"], "profile": item["profile"], "reason": "missing_or_size_changed"})
    assets = sorted({name for item in entries for name in item.get("shared_assets", [])})
    from embodied_studio.tasks.core import safe_path

    missing_assets = [name for name in assets if not safe_path(assets_root, name).is_file()]
    from embodied_studio.tasks.packages.robot_resources import resource_status

    groups, missing_groups = resource_status(entries, assets_root)
    missing_assets = sorted(set(missing_assets) | {name for paths in missing_groups.values() for name in paths})
    return {
        "name": NAME,
        "root": str(benchmark_root(root)),
        "source": release_source(),
        "tasks": entries,
        "expected_runtime_count": len(TASK_IDS),
        "installed_runtime_count": len(installed & set(TASK_IDS)),
        "missing_runtime": missing,
        "assets_root": str(assets_root),
        "missing_assets": missing_assets,
        "resource_groups": groups,
        "missing_resource_groups": missing_groups,
        "complete": not missing and not missing_assets and not any(item["profile"] == "runtime" for item in invalid),
        "invalid": invalid,
        "shared_assets": "Task-required assets are size-checked and installed in assets_root.",
    }
