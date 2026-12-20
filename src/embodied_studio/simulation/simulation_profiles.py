"""The saved task's own simulation settings; never selected by model identity."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path

from embodied_studio.json_files import write_json

REPORT_ENV = "EMBODIED_STUDIO_SIMULATION_PROFILE_REPORT"
#: The task package's simulation profile declaration.
DECLARATION_FILE = "simulation-profile.json"
#: The native readback report of an applied profile, written beside a run's or check's results.
READBACK_FILE = "simulation-profile.json"
#: The keys of a saved simulation profile declaration.
DECLARATION_FIELDS = {"schema_version", "task_id", "articulation_paths", "sleep_threshold"}


def package_profile(package):
    """The saved task's own simulation-profile.json, or None when the task declares none."""
    if not package:
        return None
    from embodied_studio.tasks.core import inspect_task, safe_path

    manifest = inspect_task(package)
    path = safe_path(Path(package), DECLARATION_FILE)
    if DECLARATION_FILE not in manifest["files"]:
        if path.exists():
            raise ValueError("Simulation profile declaration is not listed in the saved task")
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError("Saved simulation profile declaration is missing")
    declaration = json.loads(path.read_text())
    if (
        not isinstance(declaration, dict)
        or set(declaration) != DECLARATION_FIELDS
        or type(declaration["schema_version"]) is not int
        or declaration["schema_version"] != 1
        or declaration["task_id"] != manifest["id"]
        or not isinstance(declaration["articulation_paths"], list)
        or not declaration["articulation_paths"]
        or any(not isinstance(p, str) for p in declaration["articulation_paths"])
        or len(set(declaration["articulation_paths"])) != len(declaration["articulation_paths"])
        or type(declaration["sleep_threshold"]) not in (int, float)
        or not math.isfinite(declaration["sleep_threshold"])
        or declaration["sleep_threshold"] < 0
    ):
        raise ValueError("Unsupported saved simulation profile declaration")
    return {**declaration, "declaration_file": DECLARATION_FILE}


def apply_profile(stage, spec):
    """Apply only after validating all target roots; never add physics steps."""
    if spec is None:
        return None
    from pxr import PhysxSchema, UsdPhysics

    observed = {str(prim.GetPath()): prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)}
    if set(observed) != set(spec["articulation_paths"]):
        raise ValueError("Simulation profile articulation roots differ from the qualified scene")
    rows = []
    for path in spec["articulation_paths"]:
        api = PhysxSchema.PhysxArticulationAPI.Apply(observed[path])
        previous = api.GetSleepThresholdAttr().Get()
        api.CreateSleepThresholdAttr(spec["sleep_threshold"])
        actual = api.GetSleepThresholdAttr().Get()
        if actual != spec["sleep_threshold"]:
            raise RuntimeError("Articulation sleep threshold readback failed: " + path)
        rows.append({"path": path, "before": previous, "after": actual})
    return {
        "profile": deepcopy(spec),
        "applied": True,
        "articulations": rows,
        "readback_scope": "Effective native USD attributes; not C++ solver introspection",
        "added_physics_steps": 0,
    }


def apply_selected_profile(stage):
    from embodied_studio.tasks.core import active_task

    spec = package_profile(active_task())
    if spec is None:
        return None
    destination = os.environ.get(REPORT_ENV)
    if not destination:
        raise ValueError("A saved simulation profile requires a readback report destination")
    report = apply_profile(stage, spec)
    write_json(destination, report)
    return report


def validate_readback(report, spec):
    if report.get("profile") != spec or report.get("applied") is not True or report.get("added_physics_steps") != 0:
        raise ValueError("Native simulation profile readback does not match the requested profile")
    rows = report.get("articulations", [])
    if (
        len(rows) != len(spec["articulation_paths"])
        or {row.get("path") for row in rows} != set(spec["articulation_paths"])
        or any(row.get("after") != spec["sleep_threshold"] for row in rows)
    ):
        raise ValueError("Native simulation profile has incomplete articulation readback")
    return report
