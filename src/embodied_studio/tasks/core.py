"""Immutable task directories, explicit resource resolution and opt-in registration.

Packages contain executable user task code. Validation checks the declared files and
the task identity; it is not trust or a sandbox. Only load task packages from sources
you trust.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import types
from uuid import uuid4

from embodied_studio.json_files import json_text, write_json

TASK_API_VERSION = 1


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_hash(value) -> str:
    """SHA-256 hex of bytes as given, or of a JSON value's canonical text."""
    data = value if isinstance(value, bytes) else json_text(value, canonical=True).encode()
    return hashlib.sha256(data).hexdigest()


_INSPECTIONS: OrderedDict = OrderedDict()
_INSPECTIONS_LOCK = threading.Lock()
_INSPECTION_BUDGET = 200_000  # Directory entries retained across all reusable inspections.
_SETTLED_NS = 2_000_000_000


def _tree_state(root: str):
    """Path, type, size, inode, modification and change time of every entry below ``root``.

    Rewriting, replacing, adding, removing or relinking an entry changes the state,
    and the change time cannot be set from user space. Returns ``None`` while an
    entry changed within the last two seconds, finer than timestamp granularity.
    """
    top = os.stat(root, follow_symlinks=False)
    if not stat.S_ISDIR(top.st_mode):
        return None
    newest, entries, pending = top.st_ctime_ns, [], [""]
    while pending:
        relative = pending.pop()
        with os.scandir(os.path.join(root, relative)) as listing:
            for entry in listing:
                name = relative + "/" + entry.name if relative else entry.name
                info = entry.stat(follow_symlinks=False)
                entries.append((name, info.st_mode, info.st_size, info.st_ino, info.st_mtime_ns, info.st_ctime_ns))
                newest = max(newest, info.st_mtime_ns, info.st_ctime_ns)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(name)
    if time.time_ns() - newest < _SETTLED_NS:
        return None
    entries.sort()
    return top.st_dev, top.st_ino, top.st_ctime_ns, tuple(entries)


def reuse_inspection(kind: str, directory: str | Path, inspect):
    """Return ``inspect()``, reusing its result while nothing in ``directory`` changed.

    Only for checks that are pure functions of the directory's bytes. Failures and
    trees that change during the check are never reused; callers get a copy.
    """
    try:
        root = os.fspath(Path(directory).resolve())
        before = _tree_state(root)
    except OSError:
        return inspect()
    if before is None:
        return inspect()
    key = (kind, root)
    with _INSPECTIONS_LOCK:
        hit = _INSPECTIONS.get(key)
        if hit is not None and hit[0] == before:
            _INSPECTIONS.move_to_end(key)
            return copy.deepcopy(hit[1])
    result = inspect()
    try:
        unchanged = _tree_state(root) == before
    except OSError:
        unchanged = False
    if unchanged and len(before[3]) <= _INSPECTION_BUDGET:
        with _INSPECTIONS_LOCK:
            _INSPECTIONS[key] = (before, copy.deepcopy(result))
            _INSPECTIONS.move_to_end(key)
            retained = sum(len(state[3]) for state, _ in _INSPECTIONS.values())
            while retained > _INSPECTION_BUDGET:
                _, (state, _) = _INSPECTIONS.popitem(last=False)
                retained -= len(state[3])
    return result


def inventory(directory: Path) -> dict[str, str]:
    return reuse_inspection("inventory", directory, lambda: _inventory(Path(directory)))


def _inventory(directory: Path) -> dict[str, str]:
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Build inputs and artifacts must not contain symlinks")
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = file_hash(path)
        elif not path.is_dir():
            raise ValueError("Build inputs and artifacts must be regular files or directories")
    return result


def safe_name(relative: str) -> str:
    """A normal relative POSIX path that stays inside its root; safe_path checks every name with it."""
    path = PurePosixPath(relative) if isinstance(relative, str) else None
    if (
        path is None
        or not relative
        or str(path) != relative
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in relative
    ):
        raise ValueError(f"Unsafe package path: {relative!r}")
    return relative


def safe_path(root: Path, relative: str) -> Path:
    target = root / safe_name(relative)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes resource root: {relative}")
    return target


def declared_paths(paths, label):
    """Validate a portable list of distinct paths."""
    if not isinstance(paths, list) or any(not isinstance(name, str) for name in paths):
        raise ValueError(f"{label} must be a list of paths")
    if len(paths) != len(set(paths)):
        raise ValueError(f"Duplicate paths in {label}")
    for name in paths:
        safe_path(Path("."), name)
    return paths


def portable_manifest(manifest, files=None):
    """Keep only runtime declarations in a user-facing task manifest."""
    keys = (
        "id",
        "version",
        "task_name",
        "environment",
        "seed",
        "action_types",
        "layouts",
        "compatibility",
        "evaluation_allowed",
    )
    return {
        **{key: manifest[key] for key in keys if key in manifest},
        "files": sorted(manifest["files"] if files is None else files),
        "shared_assets": sorted(manifest["shared_assets"]),
    }


def portable_manifest_bytes(manifest):
    return (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def portable_manifest_view(manifest):
    """Expose validated portable paths to the shared runtime code."""
    if not isinstance(manifest, dict) or set(manifest) - set(
        portable_manifest({**manifest, "files": (), "shared_assets": ()})
    ):
        raise ValueError("Task manifest has fields outside the portable format")
    files = declared_paths(manifest.get("files"), "files")
    shared_assets = declared_paths(manifest.get("shared_assets"), "shared_assets")
    return {**manifest, "files": dict.fromkeys(files), "shared_assets": dict.fromkeys(shared_assets)}


def validate_manifest(manifest: dict):
    if not isinstance(manifest, dict):
        raise ValueError("Task manifest must be an object")
    portable = isinstance(manifest.get("files"), list)
    if portable:
        manifest = portable_manifest_view(manifest)
    if manifest.get("compatibility") != {"task_api": TASK_API_VERSION}:
        raise ValueError("Unsupported task API version; install a compatible platform")
    for field in ("id", "version", "task_name", "environment"):
        if (
            not isinstance(manifest.get(field), str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", manifest[field])
            or manifest[field] in (".", "..")
        ):
            raise ValueError(f"Invalid task {field}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", manifest["task_name"]):
        raise ValueError("task_name must be a Python identifier")
    if type(manifest.get("seed")) is not int or manifest["seed"] < 0:
        raise ValueError("Task seed must be a nonnegative integer")
    if manifest.get("action_types") != ["joint"]:
        raise ValueError("Declare compatible action_types")
    if "evaluation_allowed" in manifest and type(manifest["evaluation_allowed"]) is not bool:
        raise ValueError("evaluation_allowed must be boolean")
    if not portable:
        # The private review form: shared asset names, and the content hash of every file.
        declared_paths(manifest.get("shared_assets"), "shared_assets")
        files = manifest.get("files")
        if not isinstance(files, dict) or any(
            not isinstance(name, str) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            for name, digest in files.items()
        ):
            raise ValueError("files must map paths to content hashes")
        declared_paths(list(files), "files")
    required = {"task.py", "task.yml", "task_index.yml", f"env_cfg/{manifest['environment']}.yml"}
    if not required <= manifest["files"].keys():
        raise ValueError(f"Missing task files: {sorted(required - manifest['files'].keys())}")
    layouts = manifest.get("layouts")
    if not isinstance(layouts, list) or not layouts or len(layouts) != len(set(layouts)):
        raise ValueError("Declare a nonempty list of unique fixed layouts")
    pattern = re.compile(rf"layouts/{re.escape(manifest['task_name'])}_[0-9]+\.json\Z")
    if any(name not in manifest["files"] or not pattern.fullmatch(name) for name in layouts):
        raise ValueError("Fixed layouts must be saved task-named JSON files")
    if len({int(PurePosixPath(name).stem.rsplit("_", 1)[1]) for name in layouts}) != len(layouts):
        raise ValueError("Duplicate numeric layout identities")
    actual_layouts = {name for name in manifest["files"] if name.startswith("layouts/")}
    if actual_layouts != set(layouts):
        raise ValueError("Layout inventory must match the declared layouts")


def save_task(
    source: str | Path, destination: str | Path, *, editable=False, shared_root=None, private_review=False
) -> dict:
    """Snapshot an authored task directory without modifying or registering it."""
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Task version already exists: {destination}")
    if destination.resolve().is_relative_to(source):
        raise ValueError("Saved version must be outside the editable task directory")
    manifest = json.loads((source / "task.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Task manifest must be an object")
    shared = declared_paths(manifest.get("shared_assets", []), "shared_assets")
    # Both forms hold only the task declarations, at this platform's task API version.
    manifest = portable_manifest(
        {**manifest, "compatibility": {"task_api": TASK_API_VERSION}, "files": (), "shared_assets": shared}
    )
    if editable:
        for name in manifest["shared_assets"]:
            if shared_root is None:
                raise ValueError("Provide the draft's shared asset directory")
            asset = safe_path(Path(shared_root), name)
            if asset.is_symlink() or not asset.is_file():
                raise ValueError("Missing draft asset: " + name)
    manifest["files"] = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Task-local symlinks must be resolved before saving: {path}")
        if path.is_file() and path != source / "task.json":
            relative = path.relative_to(source).as_posix()
            if "__pycache__" in path.parts or ".git" in path.parts:
                continue
            manifest["files"][relative] = file_hash(path)
    context_bytes = None
    if not private_review:
        from embodied_studio.tasks.packages.public_payload import WORKSPACE_RECORDS, portable_policy_context

        for name in WORKSPACE_RECORDS:
            manifest["files"].pop(name, None)
        if "policy_context.json" in manifest["files"]:
            from embodied_studio.policies.policy_context import validate_context

            policy_context = json.loads((source / "policy_context.json").read_text())
            validate_context(source, policy_context)
            public_context = portable_policy_context(policy_context)
            if public_context is None:
                manifest["files"].pop("policy_context.json")
            else:
                context_bytes = portable_manifest_bytes(public_context)
    document = manifest if private_review else portable_manifest(manifest)
    validate_manifest(document)
    if private_review:
        manifest["digest"] = content_hash({k: v for k, v in manifest.items() if k != "digest"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".task-", dir=destination.parent))
    try:
        for name, digest in manifest["files"].items():
            target = safe_path(staging, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == "policy_context.json" and context_bytes is not None:
                if file_hash(safe_path(source, name)) != digest:
                    raise ValueError(f"Source changed while saving: {name}")
                target.write_bytes(context_bytes)
            else:
                shutil.copyfile(safe_path(source, name), target)
                if file_hash(target) != digest:
                    raise ValueError(f"Source changed while saving: {name}")
        (staging / "task.json").write_bytes(portable_manifest_bytes(document))
        saved = manifest if private_review else inspect_task(staging)
        # mkdir is an exclusive reservation, including concurrent save attempts.
        destination.mkdir()
        try:
            for path in staging.iterdir():
                shutil.move(str(path), destination / path.name)
        except BaseException:
            shutil.rmtree(destination)
            raise
    finally:
        shutil.rmtree(staging)
    return saved


def inspect_task(directory: str | Path) -> dict:
    """Validate a saved task without requiring a matching platform checkout."""
    return reuse_inspection("task", directory, lambda: _inspect_task(directory))


def _inspect_task(directory: str | Path) -> dict:
    directory = Path(directory).resolve()
    if any(p.is_symlink() for p in directory.rglob("*")):
        raise ValueError("Fixed task packages must not contain symlinks")
    if not (directory / "task.json").is_file():
        raise ValueError(f"Not a saved task package: {directory} has no task.json")
    manifest = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    validate_manifest(manifest)
    portable = isinstance(manifest["files"], list)
    if portable:
        manifest = portable_manifest_view(manifest)
    elif manifest.get("digest") != content_hash({k: v for k, v in manifest.items() if k != "digest"}):
        raise ValueError("Task manifest digest mismatch")
    actual_files = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    expected_files = set(manifest["files"]) | {"task.json"}
    if actual_files != expected_files:
        raise ValueError("Task package contains undeclared or missing files")
    if not portable:
        for name, expected in manifest["files"].items():
            if file_hash(safe_path(directory, name)) != expected:
                raise ValueError(f"Task file changed: {name}")
    from embodied_studio.tasks.runtime_instruction import check_runtime_instruction

    check_runtime_instruction(directory)
    if portable:
        import yaml

        config = yaml.safe_load((directory / "task.yml").read_text())
        if not isinstance(config, dict):
            raise ValueError("Task configuration must be a mapping")
        scene = config.get("scene_asset")
        if scene is not None and (not isinstance(scene, str) or scene not in manifest["files"]):
            raise ValueError("Task configuration names an undeclared scene asset")
        if (directory / "policy_context.json").is_file():
            from embodied_studio.policies.policy_context import validate_context

            context = json.loads((directory / "policy_context.json").read_text())
            if set(context) != {"text", "media"}:
                raise ValueError("Portable policy context includes workspace-only fields")
            validate_context(directory, context)
    return manifest


def runtime_for_task(package, root):
    """Validate an explicit saved task before using the installed runtime."""
    if package is not None:
        inspect_task(package)
    return Path(root).resolve()


def validate_confirmed_task(package, reviewed_package):
    """Check that a saved version holds exactly the reviewed task payload.

    The saved version leaves out the workspace records, and an empty policy context,
    and rewrites the policy context to its portable form; every other file is the
    reviewed file.
    """
    from embodied_studio.tasks.packages.public_payload import WORKSPACE_RECORDS, portable_policy_context

    reviewed, saved = inspect_task(reviewed_package), inspect_task(package)
    names = set(reviewed["files"]) - WORKSPACE_RECORDS
    context = Path(reviewed_package) / "policy_context.json"
    if "policy_context.json" in names and portable_policy_context(json.loads(context.read_text())) is None:
        names.remove("policy_context.json")
    files = inventory(Path(package))
    if portable_manifest(saved) != portable_manifest(reviewed, files=names) or any(
        files[name] != reviewed["files"][name] for name in names - {"policy_context.json"}
    ):
        raise ValueError("Confirmed task differs from its reviewed runtime or payload")


def shared_resources(manifest: dict, root: Path | None) -> dict:
    """The declared shared resources of a task under root, each checked; never an undeclared file."""
    if manifest["shared_assets"] and root is None:
        raise ValueError(
            "This task uses shared resources: pass --assets-root or set EMBODIED_STUDIO_ASSETS_ROOT "
            "(the assets directory of the deployment or of a RoboCha-40 installation)"
        )
    resources = {}
    for name in manifest["shared_assets"]:
        path = safe_path(Path(root).absolute(), name)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing shared resource: " + name)
        resources[name] = path
    return resources


def materialize_assets(directory: Path, shared_root: Path | None, destination: Path, manifest: dict):
    """Make a run-local asset view; never fall back to undeclared shared files."""
    selected = shared_resources(manifest, shared_root)
    for name in manifest["files"]:
        if name.startswith("assets/"):
            relative = name[len("assets/") :]
            if relative in selected:
                raise ValueError(f"Task-local/shared asset collision: {relative}")
            selected[relative] = safe_path(directory, name)
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in selected.items():
        target = safe_path(destination, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def register_task(directory: str | Path, catalog: str | Path) -> dict:
    """Explicit local registration; save/eval never call this function.

    A task inside the catalog's folder is kept relative to that folder, so the folder can move; ``catalog_tasks``
    reads the entries back with full paths.
    """
    directory, catalog = Path(directory).resolve(), Path(catalog).absolute()
    folder = catalog.parent.resolve()
    manifest = inspect_task(directory)
    identity = f"{manifest['id']}@{manifest['version']}"
    path = directory.relative_to(folder).as_posix() if directory.is_relative_to(folder) else str(directory)
    entry = {"path": path, "task_name": manifest["task_name"]}
    catalog.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(catalog) + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(catalog.read_text()) if catalog.exists() else {"schema_version": 1, "tasks": {}}
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("tasks"), dict):
            raise ValueError("Invalid task catalog")
        if identity in data["tasks"] and data["tasks"][identity]["path"] != path:
            raise ValueError("A different task already has this id/version")
        data["tasks"][identity] = entry
        write_json(catalog, data, durable=True, private=True)
    return entry


def catalog_tasks(catalog: str | Path) -> dict:
    """The versions a catalog registers, each with the full path of its task."""
    catalog = Path(catalog).absolute()
    tasks = json.loads(catalog.read_text())["tasks"] if catalog.exists() else {}
    return {identity: {**entry, "path": str(catalog.parent / entry["path"])} for identity, entry in tasks.items()}


def active_task() -> Path | None:
    value = os.environ.get("EMBODIED_STUDIO_TASK_PACKAGE")
    return Path(value).resolve() if value else None


def load_fixed_task_class(directory: Path, task_name: str):
    manifest = inspect_task(directory)
    if manifest["task_name"] != task_name:
        raise ValueError("Selected task does not match the fixed package")
    package_name = "_embodied_task_" + uuid4().hex
    package = types.ModuleType(package_name)
    package.__path__ = [str(directory)]
    sys.modules[package_name] = package
    spec = importlib.util.spec_from_file_location(package_name + ".task", directory / "task.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Keep fixed packages byte-for-byte unchanged, including imported helpers.
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    print(f"[Embodied Studio] Loaded fixed task {manifest['id']}@{manifest['version']}")
    return task_name, getattr(module, task_name)
