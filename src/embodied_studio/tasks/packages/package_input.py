"""Resolve saved task directories and both archive profiles without running code.

Full authoring archives remain the editable/audit artifact. The runtime profile
contains the unchanged saved task and its declared resources, without copying
author conversations or raw construction evidence.
"""

import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse

from embodied_studio.resources.distribution import bundles_assets, fetch_task, pack_task, verify_payload
from embodied_studio.tasks.core import inspect_task, safe_path, shared_resources


def validate_shared_assets(manifest, root):
    """Check every declared shared dependency before a native worker starts."""
    shared_resources(manifest, root)
    return str(Path(root).absolute()) if root is not None else None


def default_assets_root():
    """The deployment's shared assets root, when the environment selects one."""
    configured = os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT", "").strip()
    return Path(configured) if configured else None


def external_assets_root(manifest, assets_root=None):
    """Select and check the assets root for a package that bundles no shared assets.

    Collection packages (RoboCha-40) name robot files that the collection ships
    once in ``shared-assets/``. Files of the pinned robot groups must match the
    sizes in configs/resources.json.
    """
    root = validate_shared_assets(manifest, Path(assets_root) if assets_root is not None else default_assets_root())
    from embodied_studio.tasks.packages.robot_resources import pinned_files, required_groups

    sizes = {row["path"]: row["bytes"] for group in required_groups(manifest) for row in pinned_files(group)}
    for name in manifest["shared_assets"]:
        if name in sizes and safe_path(Path(root), name).stat().st_size != sizes[name]:
            raise ValueError("Shared robot asset differs from the platform's robot files: " + name)
    return root


def fetched_archive(directory):
    """The archive kept beside a fetched view ``<cache>/<collection>/<version>/<id>/<profile>/task``, or None."""
    directory = Path(directory)
    archive = directory.parent.parent / (directory.parent.name + ".zip")
    return archive if directory.name == "task" and len(directory.parents) > 4 and archive.is_file() else None


def _full_directory(directory):
    """Verify execution dependencies and metadata, not unrelated editable files."""
    from embodied_studio.tasks.packages.task_bundle import validate_portable_bundle

    bundle = json.loads((directory / "bundle.json").read_text())
    if any(path.is_symlink() for path in directory.rglob("*")):
        raise ValueError("Full package must not include links")
    names = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    raw = json.loads((directory / "task/task.json").read_text())
    validate_portable_bundle(bundle, raw, names)


def resolve_task_input(source, *, assets_root=None, cache=None, collection="local"):
    """Return package/assets paths for the shared evaluator, never register/run.

    Archives are cached by collection, version, task id and profile; a cache keeps
    the original archive and only a checked runtime view. Direct saved task
    directories need no cache.
    """
    if not isinstance(source, (str, Path)) or not str(source).strip() or "\x00" in str(source):
        raise ValueError("Task package must be a nonempty path or HTTPS URL")
    parsed = urlparse(str(source))
    remote = bool(parsed.scheme)
    directory = Path(source).absolute() if not remote else None
    if remote or (directory is not None and directory.is_file()):
        cache = Path(cache) if cache is not None else Path.home() / ".cache/embodied-studio/tasks"
        result = fetch_task(source, cache, collection=collection)
        if result["assets_root"] is None:
            result = {**result, "assets_root": external_assets_root(inspect_task(result["package"]), assets_root)}
        elif assets_root is not None and Path(assets_root).resolve() != Path(result["assets_root"]).resolve():
            raise ValueError("Archived tasks use their bundled resources; omit assets_root")
        return {**result, "code_executed": False, "verification_scope": "archive_and_runtime_payload"}
    if directory is None or not directory.is_dir() or directory.is_symlink():
        raise ValueError("Task package path must name a saved task directory or archive")
    from embodied_studio.task_api import DRAFT_FILE, prepare_draft

    if (directory / DRAFT_FILE).is_file():
        if assets_root is not None:
            raise ValueError("Editable drafts own their resources; omit assets_root")
        return prepare_draft(directory, cache=cache)
    archive = fetched_archive(directory)
    if archive is not None:
        # A fetched view is checked again from the archive kept beside it, not trusted as a directory.
        selected_cache = directory.parents[4]
        if cache is not None and Path(cache).resolve() != selected_cache.resolve():
            raise ValueError("Task cache differs from the resolved archive location")
        return resolve_task_input(
            archive, assets_root=assets_root, cache=selected_cache, collection=directory.parents[3].name
        )
    if (directory / "task.json").is_file():
        package = directory
        manifest = inspect_task(package)
        if manifest["shared_assets"]:
            # A saved version carries no robot files: use --assets-root, else the deployment's.
            assets_root = external_assets_root(manifest, assets_root)
    elif (directory / "task/task.json").is_file():
        package = directory / "task"
        if (directory / "bundle.json").is_file():
            manifest = inspect_task(package)
            _full_directory(directory)
            bundled_assets = directory / "resources"
            bundled = bundled_assets.is_dir() and any(path.is_file() for path in bundled_assets.rglob("*"))
        else:
            manifest = verify_payload(directory)
            bundled_assets = directory / "assets"
            bundled = bundles_assets(directory)
        if manifest["shared_assets"] and not bundled:
            assets_root = external_assets_root(manifest, assets_root)
        else:
            if assets_root is not None and Path(assets_root).resolve() != bundled_assets.resolve():
                raise ValueError("Task payload roots use their bundled resources; omit assets_root")
            assets_root = bundled_assets
    else:
        raise ValueError("Task package has no saved task/task.json or task.json")
    return {
        "package": str(package),
        "assets_root": validate_shared_assets(manifest, assets_root),
        "archive": None,
        "id": manifest["id"],
        "version": manifest["version"],
        "registered": False,
        "code_executed": False,
        "verification_scope": "declared_runtime_payload",
    }


def pack_runtime(source, output, *, assets_root=None, cache=None):
    """Export only the unchanged runtime profile of a trusted saved package.

    Every task-manifest file remains, including helper/test-named modules that
    runtime code may import dynamically. Further minimization requires a newly
    authored and qualified manifest; filename filtering is not qualification.
    """
    resolved = resolve_task_input(source, assets_root=assets_root, cache=cache)
    with tempfile.TemporaryDirectory() as temporary:
        from embodied_studio.tasks.packages.public_payload import stage_public_task

        original = Path(resolved["package"])
        payload = Path(temporary) / "task"
        stage_public_task(original, payload)
        result = pack_task(payload, output, assets_root=resolved["assets_root"])
    return {**result, "profile": "runtime", "code_executed": False}
