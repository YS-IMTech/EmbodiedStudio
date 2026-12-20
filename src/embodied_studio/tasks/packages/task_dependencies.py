"""Resolve platform-owned task dependencies before freezing a review.

The author chooses the scene, rules and robot configuration. The host supplies
the selected robot's complete resource family. Existing task assets are never
overwritten.
"""

import filecmp
import json
import os
from pathlib import Path
import shutil
import tempfile

from embodied_studio.simulation.robot_groups import saved_robot_groups
from embodied_studio.tasks.core import TASK_API_VERSION, declared_paths, safe_path

ROBOT_FAMILIES = {"arx_x5": "x5", "r1pro": "r1pro"}
RESOURCE_SUFFIXES = {
    ".usd",
    ".usda",
    ".usdc",
    ".urdf",
    ".yaml",
    ".yml",
    ".json",
    ".obj",
    ".mtl",
    ".stl",
    ".glb",
    ".gltf",
    ".png",
    ".jpg",
    ".jpeg",
    ".exr",
    ".hdr",
    ".npy",
    ".npz",
}


def _assets(manifest):
    return dict.fromkeys(declared_paths(manifest.get("shared_assets", []), "shared_assets"))


def resource_roots(workspace):
    """Imported resources take precedence over the deployment's shared robot assets."""
    values = [workspace.root.parent / "resources"]
    configured = os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT")
    if configured:
        values.append(Path(configured))
    combined = _imported_robot_family(workspace)
    if combined is not None:
        values.insert(0, combined)
    return list(dict.fromkeys(path.resolve() for path in values if path.is_dir()))


def _configured_resources(families):
    """The deployment's shared robot assets, for a probe without imported robot resources."""
    configured = os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT")
    if not configured:
        raise ValueError("Set EMBODIED_STUDIO_ASSETS_ROOT to the deployment's shared robot assets")
    return {
        "selection": "configured_installation",
        "root": str(Path(configured).resolve()),
        "families": families,
        "imported_task_pins": False,
    }


def probe_robot_resources(workspace, plan):
    """Select resources for an already validated robot probe plan.

    Imported task pins apply to the probe as well as the eventual task export.
    Projects without imported robot resources use the deployment's shared robot
    assets; no host-global resource directory is changed.
    """
    presets = [robot["preset"] for robot in plan["robots"]] if plan.get("mode") == "layout_only" else [plan["robot"]]
    families = sorted({ROBOT_FAMILIES[preset] for preset in presets})
    task = workspace.root / "runtime"
    manifest_path = safe_path(workspace.root, "runtime/task.json")
    if not manifest_path.is_file():
        return None, _configured_resources(families)
    before = manifest_path.read_bytes()
    manifest = json.loads(before)
    prefixes = tuple(f"Robots/{family}/" for family in families)
    has_imported = any(name.startswith(prefixes) for name in _assets(manifest)) or any(
        (task / "assets" / prefix).is_dir() for prefix in prefixes
    )
    if not has_imported:
        return None, _configured_resources(families)
    roots = resource_roots(workspace)
    selected = next(
        (root for root in roots if all(_compatible_family(task, manifest, family, root) for family in families)), None
    )
    if selected is None:
        raise ValueError("No resource root matches the probe's pinned robot families: " + ", ".join(families))
    files = sorted(
        path.relative_to(selected).as_posix()
        for family in families
        for path in (selected / "Robots" / family).rglob("*")
        if path.is_file()
    )
    for name in files:
        safe_path(selected, name)  # The selected family never links outside its root.
    if manifest_path.read_bytes() != before:
        raise ValueError("Imported task manifest changed during robot resource selection")
    imported_view = selected.parent == (workspace.root / "scratch").resolve()
    selection = (
        "imported_task_view"
        if imported_view
        else "imported_shared_resources"
        if selected == (workspace.root.parent / "resources").resolve()
        else "configured_installation"
    )
    return selected, {
        "selection": selection,
        "root": str(selected),
        "families": families,
        "imported_task_pins": True,
        "files": files,
    }


def _imported_robot_family(workspace):
    """Reunite declared shared and task-local robot resources after import.

    Only the editable scratch view is written; it is rebuilt whenever its files
    differ from the current sources. Saved resources stay unchanged.
    """
    task = workspace.root / "runtime"
    imported = workspace.root.parent / "resources"
    manifest_path = task / "task.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    sources = {}
    for name in _assets(manifest):
        if not name.startswith("Robots/"):
            continue
        source = safe_path(imported, name)
        if not source.is_file():
            return None  # A normal authoring project may use installation resources.
        sources[name] = source
    # Fully self-contained Full bundles have no shared resources directory.
    # Their task-local robot family is still a valid exact-byte source.
    local = task / "assets"
    for path in (local / "Robots").rglob("*"):
        if not path.is_file():
            continue
        name = path.relative_to(local).as_posix()
        source = safe_path(local, name)
        if name in sources and not filecmp.cmp(sources[name], source, shallow=False):
            raise ValueError("Task-local/shared robot resource conflict: " + name)
        sources[name] = source
    if not sources:
        return None
    scratch = workspace.root / "scratch"
    scratch.mkdir(exist_ok=True)
    destination = scratch / "imported-robot-family"
    if destination.is_dir() and not destination.is_symlink():
        actual = {p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()}
        if actual == set(sources) and all(
            filecmp.cmp(source, safe_path(destination, name), shallow=False) for name, source in sources.items()
        ):
            return destination
    staging = Path(tempfile.mkdtemp(prefix=".robot-family-", dir=scratch))
    try:
        for name, source in sources.items():
            target = safe_path(staging, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if not filecmp.cmp(source, target, shallow=False):
                raise ValueError("Robot resource changed while creating imported view: " + name)
        # Replace a view of other sources; nothing else reads it.
        if destination.is_symlink() or destination.is_file():
            destination.unlink()
        elif destination.exists():
            shutil.rmtree(destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def _compatible_family(draft, manifest, family, root):
    prefix = f"Robots/{family}/"
    declared = [name for name in _assets(manifest) if name.startswith(prefix)]
    local = {
        path.relative_to(draft / "assets").as_posix(): path
        for path in (draft / "assets" / prefix).rglob("*")
        if path.is_file()
    }
    # Never fill holes from a different robot revision with the same name.
    try:
        return (
            (root / prefix).is_dir()
            and all(safe_path(root, name).is_file() for name in declared)
            and all(
                safe_path(root, name).is_file() and filecmp.cmp(path, safe_path(root, name), shallow=False)
                for name, path in local.items()
            )
        )
    except ValueError:
        return False  # A materialized run view may link outside its own root.


def complete_robot_resources(draft, manifest, roots):
    groups = saved_robot_groups(draft, manifest)
    if groups is None:
        return []
    added = []
    for preset in dict.fromkeys(group.preset for group in groups):
        if preset not in ROBOT_FAMILIES:
            raise ValueError(f"Task export has no complete-resource contract for robot preset {preset}")
        family = ROBOT_FAMILIES[preset]
        candidates = [root for root in roots if _compatible_family(draft, manifest, family, root)]
        if not candidates:
            raise ValueError(f"No resource family matches the task's pinned {family} robot")
        imported = [root for root in candidates if root.name == "imported-robot-family"]
        if imported:
            candidates = imported
        resolved = {}
        for root in candidates:
            folder = root / "Robots" / family
            for source in sorted(folder.rglob("*")):
                if not source.is_file() or source.suffix.lower() not in RESOURCE_SUFFIXES:
                    continue
                name = source.relative_to(root).as_posix()
                source = safe_path(root, name)
                if name in resolved and not filecmp.cmp(resolved[name], source, shallow=False):
                    raise ValueError(f"Compatible robot sources disagree on missing dependency: {name}")
                resolved[name] = source
        for name, source in sorted(resolved.items()):
            target = safe_path(draft, "assets/" + name)
            if name in manifest.get("shared_assets", []) or target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            added.append("assets/" + name)
        planner_preset = "Robots/x5/curobo_tmp.yml"
        if preset == "arx_x5" and not (
            planner_preset in manifest.get("shared_assets", []) or (draft / "assets" / planner_preset).is_file()
        ):
            raise ValueError("The selected ARX resource family has no portable planner preset")
    return added


def freeze_dependencies(draft, roots):
    """Modify only a new staging copy; authored input and saved versions stay intact."""
    draft = Path(draft)
    path = draft / "task.json"
    manifest = json.loads(path.read_text())
    roots = [Path(root) for root in roots]
    shared = sorted(_assets(manifest))
    for name in shared:
        if not any(safe_path(root, name).is_file() for root in roots):
            raise ValueError("Missing shared asset for new task review: " + name)
    manifest["shared_assets"] = shared
    added = complete_robot_resources(draft, manifest, roots)
    manifest["compatibility"] = {"task_api": TASK_API_VERSION}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {"added_resources": added}
