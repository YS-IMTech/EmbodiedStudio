"""Public task interface and editable-package lifecycle.

Imports are lazy so package management does not require a simulator.
"""

from __future__ import annotations

import fcntl
import filecmp
import json
from pathlib import Path
import shutil
import tempfile

from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import inspect_task, safe_path, save_task

DRAFT_FILE = ".embodied-draft.json"
DRAFT_FORMAT = "embodied-studio.editable-task"
DAMAGED_FULL_PACKAGE = "Invalid or damaged Full task ZIP. Export it again from the source project"


def draft_info(root):
    root = Path(root).absolute()
    marker = root / DRAFT_FILE
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 1024**2:
        raise ValueError("Select a task imported as an editable draft")
    info = json.loads(marker.read_text())
    if info.get("format") != DRAFT_FORMAT:
        raise ValueError("Unsupported editable task format")
    for key in ("task_directory", "assets_directory"):
        safe_path(root, info[key])
    if info.get("editable_directory"):
        safe_path(root, info["editable_directory"])
    return info


def _copy_declared_assets(manifest, root, destination):
    """Copy exactly the declared shared assets into a new draft directory."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in manifest["shared_assets"]:
        source = safe_path(Path(root), name)
        target = safe_path(destination, name)
        if target.exists():
            if not filecmp.cmp(source, target, shallow=False):
                raise ValueError("Draft shared asset differs: " + name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if not filecmp.cmp(source, target, shallow=False):
            raise ValueError("Shared asset changed while importing: " + name)


def import_task(source, destination, *, assets_root=None, cache=None):
    """Import into a new editable directory, preserving the source archive."""
    import zipfile

    from embodied_studio.tasks.packages.package_input import resolve_task_input

    source, destination = Path(source).absolute(), Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a new draft directory; existing drafts are never overwritten")
    if source.is_dir() and destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Import into a separate directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    full = False
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            full = "bundle.json" in archive.namelist()
    editable = entrypoint = None
    if full:
        from embodied_studio.tasks.packages.package_input import external_assets_root
        from embodied_studio.tasks.packages.task_bundle import inspect_bundle, unpack_bundle

        try:
            bundle = inspect_bundle(source)
        except (zipfile.BadZipFile, KeyError) as error:
            raise ValueError(DAMAGED_FULL_PACKAGE) from error
        with zipfile.ZipFile(source) as archive:
            from embodied_studio.tasks.core import validate_manifest

            declared = json.loads(archive.read("task/task.json"))
            validate_manifest(declared)
        external = bool(declared.get("shared_assets")) and not any(
            name.startswith("resources/") for name in bundle["files"]
        )
        if not external and assets_root is not None:
            raise ValueError("Full packages own their bundled resources; omit assets_root")
        with tempfile.TemporaryDirectory(prefix=".draft-", dir=destination.parent) as temporary:
            staging = Path(temporary) / "draft"
            unpack_bundle(source, staging)
            manifest = inspect_task(staging / "task")
            if external:
                # A collection Full package: the draft keeps its own copy of the declared assets.
                _copy_declared_assets(manifest, external_assets_root(manifest, assets_root), staging / "resources")
            staging.rename(destination)
        assets_directory = "resources"
        project = bundle["editable_project"]
        editable, entrypoint = project["root"], project["entrypoint"]
    else:
        resolved = resolve_task_input(str(source), assets_root=assets_root, cache=cache)
        manifest = inspect_task(resolved["package"])
        with tempfile.TemporaryDirectory(prefix=".draft-", dir=destination.parent) as temporary:
            staging = Path(temporary)
            shutil.copytree(resolved["package"], staging / "task")
            # Only the declared assets, also when an installation's shared root supplies them.
            _copy_declared_assets(manifest, resolved.get("assets_root"), staging / "assets")
            destination.mkdir()
            for child in staging.iterdir():
                shutil.move(str(child), destination / child.name)
        assets_directory = "assets"
    info = {
        "format": DRAFT_FORMAT,
        "task_directory": "task",
        "assets_directory": assets_directory,
        "editable_directory": editable,
        "entrypoint": entrypoint,
        "qualification": "Edits are unvalidated; original source evidence is not a qualification of this draft",
    }
    write_json(destination / DRAFT_FILE, info)
    return {
        **info,
        "directory": str(destination),
        "task": str(destination / "task"),
        "assets_root": str(destination / assets_directory),
        "code_executed": False,
    }


def _same_files(first, second):
    """True when two directories hold the same file set and every file is byte-equal."""
    names = {p.relative_to(first) for p in first.rglob("*") if p.is_file()}
    return names == {p.relative_to(second) for p in second.rglob("*") if p.is_file()} and all(
        filecmp.cmp(first / name, second / name, shallow=False) for name in names
    )


def prepare_draft(source, *, cache=None):
    """Automatically snapshot current draft bytes for execution or export.

    No source files or old receipts are rewritten. Each changed snapshot gets the
    next snapshot number; no new runtime qualification is claimed.
    """
    source = Path(source).absolute()
    info = draft_info(source)
    cache = Path(cache or source.parent / ".task-cache").absolute() / "drafts"
    cache.mkdir(parents=True, exist_ok=True)
    task = safe_path(source, info["task_directory"])
    assets = safe_path(source, info["assets_directory"])
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=cache) as temporary:
        staging = Path(temporary)
        manifest = save_task(task, staging / "task", editable=True, shared_root=assets)
        (staging / "assets").mkdir()
        for name in manifest["shared_assets"]:
            target = safe_path(staging / "assets", name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_path(assets, name), target)
            if not filecmp.cmp(safe_path(assets, name), target, shallow=False):
                raise ValueError("Draft asset changed during snapshot: " + name)
        snapshots = cache / manifest["version"] / manifest["id"]
        snapshots.mkdir(parents=True, exist_ok=True)
        with (snapshots.parent / (manifest["id"] + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            latest = max((int(p.name) for p in snapshots.iterdir() if p.name.isdecimal()), default=0)
            destination = snapshots / str(latest)
            if not latest or not _same_files(staging, destination):
                destination = snapshots / str(latest + 1)
                staging.rename(destination)
        from embodied_studio.tasks.packages.package_input import validate_shared_assets

        validate_shared_assets(manifest, destination / "assets")
    return {
        "package": str(destination / "task"),
        "assets_root": str(destination / "assets"),
        "archive": None,
        "id": manifest["id"],
        "version": manifest["version"],
        "registered": False,
        "code_executed": False,
        "verification_scope": "current_editable_snapshot",
        "draft_root": str(source),
    }


def export_task(source, output, *, profile="runtime", assets_root=None, cache=None):
    """Export current draft bytes, or a saved Runtime input, without overwrites."""
    if profile == "runtime":
        from embodied_studio.tasks.packages.package_input import pack_runtime

        return pack_runtime(source, output, assets_root=assets_root, cache=cache)
    if profile == "full":
        from embodied_studio.tasks.packages.task_bundle import export_draft_bundle

        return export_draft_bundle(source, output, cache=cache)
    raise ValueError("Profile must be runtime or full")
