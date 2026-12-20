"""Portable reviewed tasks and editable sources; no implicit approval."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile

from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import inspect_task, safe_name, safe_path, validate_manifest
from embodied_studio.tasks.packages.lifecycle.task_setting import inspect_review, seed_runtime

EDITABLE_FORMAT = "embodied-studio.task-full.editable"
# The limits of every task archive, Runtime or Full.
MAX_BYTES = 32 * 1024**3
MAX_FILES = 100000
MAX_METADATA_BYTES = 16 * 1024**2


def archive_entries(archive):
    """The entries of an open task archive: distinct regular files with safe paths, within the limits."""
    items = archive.infolist()
    if len(items) > MAX_FILES or sum(item.file_size for item in items) > MAX_BYTES:
        raise ValueError("Task archive exceeds the declared extraction limit")
    names = set()
    for item in items:
        safe_name(item.filename)
        if item.filename in names or item.is_dir() or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG):
            raise ValueError("Archive contains duplicate paths or non-regular entries")
        names.add(item.filename)
    return items


def _json(archive, name):
    if archive.getinfo(name).file_size > MAX_METADATA_BYTES:
        raise ValueError("Task bundle metadata is too large")
    return json.loads(archive.read(name))


EDITABLE_ROOT = "editable/project"


def portable_bundle(entrypoint, files):
    return {
        "format": EDITABLE_FORMAT,
        "runtime_root": "task",
        "shared_assets_root": "resources",
        "editable_project": {"root": EDITABLE_ROOT, "entrypoint": entrypoint},
        "files": sorted(files),
    }


def validate_portable_bundle(bundle, task, names):
    from embodied_studio.tasks.core import declared_paths

    project = full_project(bundle)
    expected = set(declared_paths(bundle["files"], "Full files"))
    if {**bundle, "files": sorted(expected)} != portable_bundle(project["entrypoint"], expected):
        raise ValueError("Full bundle has fields outside the portable format")
    if names != expected | {"bundle.json"}:
        raise ValueError("Task bundle inventory differs")
    validate_manifest(task)
    if not isinstance(task["files"], list):
        raise ValueError("Full bundle requires a portable task manifest")
    task_files = {"task/" + name for name in task["files"]} | {"task/task.json"}
    assets = {"resources/" + name for name in task["shared_assets"]}
    # Every declared shared asset is bundled, or none (a collection package takes them
    # from the collection's shared assets).
    if (
        task_files != {name for name in expected if name.startswith("task/")}
        or {name for name in expected if name.startswith("resources/")} not in (assets, set())
        or any(not name.startswith(("task/", "resources/", EDITABLE_ROOT + "/")) for name in expected)
    ):
        raise ValueError("Full bundle task or shared-asset inventory differs")
    return project


def full_project(bundle):
    """Check the Full profile and the manifest's editable entrypoint."""
    if bundle.get("format") != EDITABLE_FORMAT:
        raise ValueError("Use an Embodied Studio Full package")
    project = bundle.get("editable_project")
    if (
        bundle.get("runtime_root") != "task"
        or bundle.get("shared_assets_root") != "resources"
        or not isinstance(project, dict)
        or project.get("root") != EDITABLE_ROOT
    ):
        raise ValueError("Full package must declare the editable project layout")
    entrypoint = safe_name(project.get("entrypoint", ""))
    files = bundle.get("files")
    if not isinstance(files, list) or EDITABLE_ROOT + "/" + entrypoint not in files:
        raise ValueError("Full package editable entrypoint is absent")
    return project


def inspect_bundle(path: Path) -> dict:
    """Validate the archive without extracting or executing any task code."""
    with zipfile.ZipFile(path) as archive:
        names = {item.filename for item in archive_entries(archive)}
        bundle = _json(archive, "bundle.json")
        task = _json(archive, "task/task.json")
        validate_portable_bundle(bundle, task, names)
        return {**bundle, "task": {key: task[key] for key in ("id", "version", "environment", "task_name")}}


def _entry(name):
    """A regular-file entry with a fixed time and mode: the same files always give the same archive bytes."""
    item = zipfile.ZipInfo(safe_name(name))
    item.compress_type, item.external_attr = zipfile.ZIP_DEFLATED, 0o100644 << 16
    return item


def _write_portable_bundle(files, entrypoint, output):
    bundle = portable_bundle(entrypoint, files)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(files.items()):
                with archive.open(_entry(name), "w", force_zip64=True) as outgoing, path.open("rb") as incoming:
                    shutil.copyfileobj(incoming, outgoing, 1024**2)
            archive.writestr(_entry("bundle.json"), json.dumps(bundle, indent=2) + "\n")
        details = inspect_bundle(temporary)
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {**details, "path": str(output), "bytes": output.stat().st_size, "profile": "full"}


def reviewed_task_input(review_directory):
    """Read the immutable Task Input retained with an exact review."""
    from embodied_studio.tasks.input_binding import compare_task_input_revision
    from embodied_studio.tasks.task_request import load_task_request

    inputs = review_directory / "editable/inputs"
    selection = json.loads((inputs / "instruction-selection.json").read_text())["selection"]
    source = safe_path(inputs, f"task-requests/{selection['id']}/package")
    review = json.loads((review_directory / "review.json").read_text())
    original = load_task_request(source, _assigned_task_id=review["task"]["id"])
    revision = review.get("task_input_revision")
    if revision is None:
        return original
    captured = safe_path(inputs, f"task-requests/{revision['id']}/package")
    revised = load_task_request(captured, _assigned_task_id=original.resolved_spec["task"]["id"])
    if revised.digest != revision["digest"]:
        raise ValueError("The reviewed Task Input changed")
    compare_task_input_revision(original, revised)
    return revised


def export_task_bundle(
    workspace: SceneWorkspace,
    review_directory: Path,
    package: Path,
    output: Path,
    *,
    shared_root: Path | None = None,
) -> dict:
    """Export a confirmed task and the sources needed to edit and rebuild it."""
    from embodied_studio.authoring.checks.task_qualification import require_qualified_review
    from embodied_studio.authoring.construction.robot_layout import reviewed_plan
    from embodied_studio.tasks.execution_budget import saved_rates
    from embodied_studio.tasks.packages.lifecycle.task_setting import saved_confirmation
    from embodied_studio.tasks.packages.package_input import validate_shared_assets
    from embodied_studio.tasks.packages.portable_editable import SOURCE, materialize
    from embodied_studio.tasks.packages.public_payload import stage_public_task

    SceneWorkspace.open(workspace.root)
    review_directory, package, output = Path(review_directory), Path(package), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Task bundle destination already exists")
    review = inspect_review(review_directory)
    inspect_task(package)
    reviewed = inspect_task(review_directory / "task")
    if (saved_confirmation(package) or {}).get("review_digest") != review["digest"]:
        raise ValueError("Export the saved task confirmed against this exact review")
    require_qualified_review(review)
    validate_shared_assets(reviewed, shared_root)
    build = json.loads((review_directory / "evidence/build.json").read_bytes())
    original = {
        name[len(SOURCE) + 1 :]: safe_path(review_directory, name).read_bytes()
        for name in review["files"]
        if name.startswith(SOURCE + "/")
    }
    entrypoint = build["script"]
    # The reviewed Task Input and the rebuild files are written below; copies that an edit restored into
    # authoring/ are older versions of them.
    generated = {"rebuild/recipe.json", "rebuild/physics.yml", "rebuild/robot-layout.json"}
    portable = {
        name: data
        for name, data in materialize(original, entrypoint).items()
        if not name.startswith("task-input/") and name not in generated
    }
    request = reviewed_task_input(review_directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".full-export-", dir=output.parent) as temporary:
        staging = Path(temporary)
        payload = staging / "task"
        runtime = stage_public_task(package, payload)
        files = {"task/" + name: safe_path(payload, name) for name in ("task.json", *runtime["files"])}
        files.update({"resources/" + name: safe_path(Path(shared_root), name) for name in runtime["shared_assets"]})
        for name, data in portable.items():
            local = safe_path(staging, EDITABLE_ROOT + "/" + name)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
            files[EDITABLE_ROOT + "/" + name] = local
        for name in request.files:
            files[EDITABLE_ROOT + "/task-input/" + name] = safe_path(request.directory, name)
        recipe = {"scene": entrypoint}
        physics = payload / "assets/scene/physics.yml"
        if physics.is_file():
            recipe["physics"] = {
                "operation": review["construction"]["configuration_operation"],
                "config": "rebuild/physics.yml",
            }
            files[EDITABLE_ROOT + "/rebuild/physics.yml"] = physics
        robot_layout = review["construction"].get("robot_layout")
        rebuild = staging / "rebuild"
        rebuild.mkdir()
        if robot_layout is not None:
            layout = rebuild / "robot-layout.json"
            write_json(layout, reviewed_plan(robot_layout))
            files[EDITABLE_ROOT + "/rebuild/robot-layout.json"] = layout
            recipe["robot_layout"] = "rebuild/robot-layout.json"
        recipe["physics_dt_s"] = saved_rates(payload, runtime)[1]
        write_json(rebuild / "recipe.json", recipe)
        files[EDITABLE_ROOT + "/rebuild/recipe.json"] = rebuild / "recipe.json"
        return _write_portable_bundle(files, entrypoint, output)


def export_draft_bundle(source, output, *, cache=None):
    """Export a portable Full draft without inheriting old qualification."""
    from embodied_studio.task_api import draft_info, prepare_draft

    source, output = Path(source).absolute(), Path(output).absolute()
    info = draft_info(source)
    if not info.get("editable_directory") or not info.get("entrypoint"):
        raise ValueError("This draft has no editable build project; import a Full package first")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Task bundle destination already exists")
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Export outside the draft directory")
    resolved = prepare_draft(source, cache=cache)
    task = inspect_task(resolved["package"])
    files = {"task/" + name: safe_path(Path(resolved["package"]), name) for name in ("task.json", *task["files"])}
    files.update(
        {"resources/" + name: safe_path(Path(resolved["assets_root"]), name) for name in task["shared_assets"]}
    )
    editable = safe_path(source, info["editable_directory"])
    for path in editable.rglob("*"):
        if path.is_symlink():
            raise ValueError("Resolve editable source symlinks before exporting")
        if path.is_file() and not {".git", "__pycache__"} & set(path.relative_to(editable).parts):
            files[EDITABLE_ROOT + "/" + path.relative_to(editable).as_posix()] = path
    entrypoint = safe_name(info["entrypoint"])
    if EDITABLE_ROOT + "/" + entrypoint not in files:
        raise ValueError("Editable build entrypoint is absent")
    return _write_portable_bundle(files, entrypoint, output)


def unpack_bundle(archive_path: Path, destination: Path) -> dict:
    """Restore into a new directory only; this neither imports nor runs Python."""
    archive_path, destination = Path(archive_path), Path(destination).absolute()
    before = archive_path.stat()
    bundle = inspect_bundle(archive_path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Restore into a new directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".restore-", dir=destination.parent))
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for name in [*bundle["files"], "bundle.json"]:
                target = safe_path(staging, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024**2)
        after = archive_path.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ValueError("Task archive changed during restore")
        inspect_task(staging / "task")
        destination.mkdir()
        try:
            for child in staging.iterdir():
                shutil.move(str(child), destination / child.name)
        except BaseException:
            shutil.rmtree(destination)
            raise
    finally:
        shutil.rmtree(staging)
    return {"task": str(destination / "task"), "assets_root": str(destination / "resources"), "code_executed": False}


def restore_editable(unpacked: Path, destination: Path, version: str) -> dict:
    """Restore an unpacked bundle's editable project as a new draft version."""
    from embodied_studio.tasks.input_binding import restore_task_input

    workspace = SceneWorkspace.create(destination)
    bundle = json.loads((unpacked / "bundle.json").read_text())
    project = bundle["editable_project"]
    editable = safe_path(unpacked, project["root"])
    shutil.copytree(editable, workspace.root / "authoring", dirs_exist_ok=True)
    seed = seed_runtime(workspace, unpacked / "task")
    draft = workspace.root / "runtime/task.json"
    task = json.loads(draft.read_text())
    task["version"] = version
    write_json(draft, task)
    has_input = restore_task_input(workspace, editable, task["id"])
    return {
        "source_task": {"id": seed["id"], "version": seed["version"]},
        "version": version,
        "portable_task_input": has_input,
        "checks": "required_for_new_draft",
        "scene_ready": False,
        "selection": None,
        "editable_project": {"entrypoint": project["entrypoint"]},
    }
