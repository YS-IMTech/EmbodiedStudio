"""Retrieve bounded robot and evaluation source originals for a review.

Robot and evaluation sources are audited against the sources the review
captured. A robot configuration asset is copied from the installed resources
only when the native receipt's platform_version is this release; otherwise the
gap is disclosed. The result remains supplemental evidence, not new native
qualification.
"""

import json
import os
from pathlib import Path

from embodied_studio import __version__
from embodied_studio.tasks.core import content_hash, safe_path
from embodied_studio.tasks.packages.task_dependencies import ROBOT_FAMILIES

# The review paths of the task-runtime receipt and of the platform runtime sources the review captured.
NATIVE_RECEIPT = "evidence/task-runtime/receipt.json"
PLATFORM_RUNTIME = "evidence/platform-runtime/"
# Evaluation runtime sources a review captures.
EVALUATION_SOURCES = (
    "src/embodied_studio/evaluation/runner/main.py",
    "src/embodied_studio/evaluation/runner/continuation.py",
    "src/embodied_studio/models/session/failure.py",
    "src/embodied_studio/evaluation/evaluation.py",
    "src/embodied_studio/evaluation/records/evaluation_results.py",
    "src/embodied_studio/evaluation/records/evaluation_records.py",
    "src/embodied_studio/json_files.py",
)


def robot_sources(report):
    presets = {row.get("preset") for row in report.get("result", {}).get("control_roster", [])}
    # A preset (arx_x5) or a robot name (x5) selects its resource family.
    selected = {ROBOT_FAMILIES.get(preset, preset) for preset in presets} & set(ROBOT_FAMILIES.values())
    if not selected:
        return ()
    return tuple(
        sorted(
            {
                "src/embodied_studio/simulation/robot_groups.py",
                "src/embodied_studio/simulation/environment/robot_manager/robot_manager.py",
                "src/embodied_studio/simulation/environment/robot_manager/control_manager.py",
                "src/embodied_studio/simulation/environment/camera_manager/camera_manager.py",
                "src/embodied_studio/simulation/environment/observation_manager/obs_manager.py",
                "src/embodied_studio/simulation/environment/env_config.py",
                *(
                    f"src/embodied_studio/simulation/environment/robot_manager/{folder}/{module}.py"
                    for module in selected
                    for folder in ("robot_config", "robot_class")
                ),
            }
        )
    )


def supplemental_robot_sources(directory, review, output):
    """Audit captured sources and copy installed robot configurations, never changing the reviewed snapshot."""
    directory, output = Path(directory), Path(output)
    audit = {
        "scope": "Exact robot and evaluation source; not a new executed check",
        "captured": [],
        "unavailable": {},
        "already_present": [],
    }
    if NATIVE_RECEIPT not in review["files"]:
        return [], audit
    data = safe_path(directory, NATIVE_RECEIPT).read_bytes()
    if content_hash(data) != review["files"][NATIVE_RECEIPT]:
        raise ValueError("Native binding receipt changed before source retrieval")
    report = json.loads(data)
    for name in (*robot_sources(report), *EVALUATION_SOURCES):
        if PLATFORM_RUNTIME + name in review["files"]:
            audit["already_present"].append(name)
        else:
            audit["unavailable"][name] = "not_captured_in_review"
    names = []
    manifest_name = "task/task.json"
    if manifest_name in review["files"]:
        manifest = safe_path(directory, manifest_name).read_bytes()
        if content_hash(manifest) != review["files"][manifest_name]:
            raise ValueError("Task asset binding changed before source retrieval")
        # Configuration originals only; never indiscriminately copy robot meshes.
        names = [name for name in json.loads(manifest).get("shared_assets", []) if name == "Robots/x5/robot_config.yml"]
    if not names:
        return [], audit
    if report.get("platform_version") != __version__:
        for name in names:
            audit["unavailable"][name] = "platform_version_changed"
        return [], audit
    rows = []
    roots = [directory.parent.parent / "resources"]
    configured = os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT")
    if configured:
        roots.append(Path(configured))
    for name in names:
        source = next((path for path in (safe_path(root, name) for root in roots) if path.is_file()), None)
        if source is None:
            audit["unavailable"][name] = "asset_unavailable"
            continue
        data = source.read_bytes()
        target = safe_path(output / "robot-assets", name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
        rows.append(
            {
                "source_id": "additional/qualified-robot-config/" + name,
                "path": str(target.absolute()),
                "sha256": content_hash(data),
                "role": "qualified_robot_configuration",
                "domains": ["physical_capabilities", "control_and_budget", "observations", "input_fidelity"],
                "provenance": {
                    "source": name,
                    "qualification": "Installed shared resource of this release; no new check",
                },
            }
        )
        audit["captured"].append(name)
    return rows, audit
