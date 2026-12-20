"""Retained, cancellable IsaacLab operations shared by CLI and Scene Agent.

Workers run on the simulation host, against snapshots of a selected build.
Rendering, configuration and passive observation are distinct evidence scopes;
none grants task acceptance or benchmark admission.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4

from embodied_studio.authoring.construction.blender.blender import inspect_build
from embodied_studio.authoring.tools.process import start_process, stop_process
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.evaluation.evaluation import ROOT, source_environment
from embodied_studio.json_files import write_json
from embodied_studio.resources.runtime.isolation import kit_arguments
from embodied_studio.simulation.physics.articulation.actuated_liquid import (
    validate_actuated_liquid,
    validate_actuation_plan,
)
from embodied_studio.simulation.physics.articulation.contact import validate_contact, validate_contact_plan
from embodied_studio.simulation.physics.articulation.mechanism import validate_mechanism, validate_probe_plan
from embodied_studio.simulation.physics.articulation.slender import validate_slender
from embodied_studio.simulation.physics.deformable.surface import validate_surface
from embodied_studio.simulation.physics.deformable.volume import validate_volume
from embodied_studio.simulation.physics.particles.liquid import validate_liquid, validate_regions
from embodied_studio.simulation.physics.physics import parse_physics_config, positive, validate_physics
from embodied_studio.simulation.physics.rigid.passive_planar import validate_planar
from embodied_studio.simulation.physics.simulation_settings import scene_ccd_required
from embodied_studio.tasks.core import content_hash, file_hash, inventory, safe_path

WORKERS = "src/embodied_studio/authoring/checks/workers/"


@dataclass(frozen=True)
class Operation:
    worker: str  # under WORKERS; copied into each operation
    success: str  # the worker's report status on success
    fields: tuple[str, ...]  # arguments, in tool order
    images: tuple[str, ...] = ()  # camera images returned to the author
    outputs: tuple[str, ...] = ()  # other output files a successful run must retain
    validator: Callable | None = None  # a configure operation's physics validator
    configured_by: str | None = None  # the configure operation whose candidate a probe observes


STEP_FIELDS = ("candidate_id", "steps", "dt", "eye", "target")
PLAN_FIELDS = ("candidate_id", "plan", "dt", "eye", "target")
PROBE_IMAGES = ("initial.png", "final.png")
CONFIGURE = Operation("physics_worker.py", "configured", ("build_id", "config"), outputs=("scene.usdc", "physics.yml"))
SAMPLES, NODES, PARTICLES = ("samples.jsonl",), ("samples.jsonl", "nodes.npz"), ("samples.jsonl", "particles.npz")
OPERATIONS = {
    "probe-reset": Operation(
        "qualification/reset_probe.py",
        "reset_checked",
        STEP_FIELDS,
        ("initial.png", "before-reset.png", "after-reset.png", "final.png"),
        outputs=("samples.jsonl", "initial-state/manifest.json"),
    ),
    "probe-robot": Operation(
        "robot_probe.py", "observed", PLAN_FIELDS, PROBE_IMAGES, outputs=("samples.jsonl", "collision-initial.json")
    ),
    "inspect-collisions": Operation(
        "physics/collision_worker.py",
        "inspected",
        ("candidate_id", "robot_pose", "frame_bias"),
        outputs=("collision-world.json",),
    ),
    "configure-actuated-liquid": replace(CONFIGURE, validator=validate_actuated_liquid),
    # The liquid probe with --actuated runs finite-force joint phases.
    "probe-actuated-liquid": Operation(
        "physics/liquid_probe.py",
        "observed",
        PLAN_FIELDS,
        PROBE_IMAGES,
        outputs=PARTICLES,
        configured_by="configure-actuated-liquid",
    ),
    "configure-contact": replace(CONFIGURE, validator=validate_contact),
    "probe-contact": Operation(
        "physics/contact_probe.py",
        "observed",
        PLAN_FIELDS,
        PROBE_IMAGES,
        outputs=NODES,
        configured_by="configure-contact",
    ),
    "preview": Operation("native_preview.py", "loaded_and_rendered", ("build_id", "eye", "target"), ("preview.png",)),
    "configure": replace(CONFIGURE, validator=validate_physics),
    "configure-planar": replace(CONFIGURE, validator=validate_planar),
    "probe": Operation(
        "physics/physics_probe.py",
        "observed",
        ("candidate_id", "steps", "dt"),
        outputs=("samples.jsonl", "contacts.jsonl"),
        configured_by="configure",
    ),
    "configure-surface": replace(CONFIGURE, validator=validate_surface),
    "probe-surface": Operation(
        "physics/deformable_probe.py",
        "observed",
        STEP_FIELDS,
        PROBE_IMAGES,
        outputs=NODES,
        configured_by="configure-surface",
    ),
    "configure-mechanism": replace(CONFIGURE, validator=validate_mechanism),
    "probe-mechanism": Operation(
        "physics/mechanism_probe.py",
        "observed",
        PLAN_FIELDS,
        PROBE_IMAGES,
        outputs=SAMPLES,
        configured_by="configure-mechanism",
    ),
    "configure-slender": replace(CONFIGURE, validator=validate_slender),
    "probe-slender": Operation(
        "physics/slender_probe.py",
        "observed",
        STEP_FIELDS,
        PROBE_IMAGES,
        outputs=SAMPLES,
        configured_by="configure-slender",
    ),
    "configure-volume": replace(CONFIGURE, validator=validate_volume),
    "probe-volume": Operation(
        "physics/deformable_probe.py",
        "observed",
        STEP_FIELDS,
        PROBE_IMAGES,
        outputs=NODES,
        configured_by="configure-volume",
    ),
    "configure-liquid": replace(CONFIGURE, validator=validate_liquid),
    "probe-liquid": Operation(
        "physics/liquid_probe.py",
        "observed",
        ("candidate_id", "plan", "steps", "dt", "eye", "target"),
        PROBE_IMAGES,
        outputs=PARTICLES,
        configured_by="configure-liquid",
    ),
}
CAMERA_OPERATIONS = frozenset(name for name, operation in OPERATIONS.items() if "eye" in operation.fields)
# Probes that execute a phase plan instead of a fixed step count.
PLAN_PROBES = frozenset(
    name for name, operation in OPERATIONS.items() if "plan" in operation.fields and "steps" not in operation.fields
)
# Configure operations and their validators; probes and the configure operation they observe.
CONFIGURERS = {name: operation.validator for name, operation in OPERATIONS.items() if operation.validator}
PROBERS = {name: operation.configured_by for name, operation in OPERATIONS.items() if operation.configured_by}
# Observations of any configured candidate.
CANDIDATE_CHECKS = frozenset({"inspect-collisions", "probe-robot", "probe-reset"})


def identity(value, error="Select a retained operation or Blender build ID"):
    """A retained run, operation or build ID is 32 lowercase hex digits; otherwise raise ``error``."""
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError(error)
    return value


def physics_device(snapshot: Path) -> str:
    """CPU PhysX for a configured candidate that needs sweep CCD and has no deformable or liquid bodies, else the GPU.

    Isaac Sim 5.1 ignores sweep CCD requests with CUDA tensors. Evaluation keeps GPU dynamics for rigid contact
    tasks and reads them through CPU tensors, where CCD applies. Deformable bodies and liquids need the GPU.
    A Blender build carries no physics yet.
    """
    configs = [
        parse_physics_config(path.read_text())
        for path in (snapshot / "scene/physics.yml", snapshot / "fixture/physics.yml")
        if path.is_file()
    ]
    if any(config.get("surface_bodies") or config.get("volume_bodies") or "liquid" in config for config in configs):
        return "cuda:0"
    return "cpu" if any(scene_ccd_required(config) for config in configs) else "cuda:0"


@dataclass(frozen=True)
class NativeSettings:
    python: Path
    timeout: float
    gpu: str

    def __post_init__(self):
        # Preserve venv interpreter paths instead of resolving their symlinks.
        executable = Path(self.python).absolute()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError("Select an executable IsaacLab Python")
        positive(self.timeout, "Native worker timeout")
        if not isinstance(self.gpu, str) or not re.fullmatch(r"[0-9]+", self.gpu):
            raise ValueError("Select one GPU index on the simulation host")
        object.__setattr__(self, "python", executable)


def inspect_native(workspace: SceneWorkspace, operation_id: str) -> dict:
    """Check retained receipts and files, not physical functionality."""
    identity(operation_id)
    report = json.loads(safe_path(workspace.root / "evidence", f"native-{operation_id}.json").read_text())
    if report.get("id") != operation_id or report.get("operation") not in OPERATIONS:
        raise ValueError("Invalid native operation receipt")
    if report.get("status") != OPERATIONS[report["operation"]].success:
        raise ValueError("Native operation has no successful output")
    directory = safe_path(workspace.root / "scratch/native", operation_id)
    if inventory(directory / "input") != report["inputs"] or inventory(directory / "output") != report["artifacts"]:
        raise ValueError("Native inputs or outputs changed")
    if fixture := report.get("diagnostic_fixture"):
        parent = inspect_native(workspace, fixture["candidate_id"])
        if parent["operation"] != "configure-mechanism" or not copied_from(report, parent, "fixture"):
            raise ValueError("Diagnostic fixture lineage changed")
    return report


def copied_from(child, parent, part="scene") -> bool:
    """Whether the child's retained input part is an exact copy of the parent's output."""
    prefix = part + "/"
    return {n[len(prefix) :]: d for n, d in child["inputs"].items() if n.startswith(prefix)} == parent["artifacts"]


def inspect_native_failure(workspace: SceneWorkspace, operation_id: str) -> dict:
    """Read integrity-checked partial evidence without granting successful output."""
    identity(operation_id)
    report = json.loads(safe_path(workspace.root / "evidence", f"native-{operation_id}.json").read_text())
    if (
        report.get("id") != operation_id
        or report.get("operation") not in OPERATIONS
        or report.get("status") != "failed"
    ):
        raise ValueError("Select a retained failed native operation")
    directory = safe_path(workspace.root / "scratch/native", operation_id)
    if report.get("directory") != str(directory.relative_to(workspace.root)):
        raise ValueError("Native failure directory changed")
    if not report.get("failure_artifacts") or inventory(directory / "output") != report["failure_artifacts"]:
        raise ValueError("Native failure outputs are missing or changed")
    if inventory(directory / "input") != report["inputs"]:
        raise ValueError("Native failure inputs changed")
    return report


def probe_outputs(workspace: SceneWorkspace, probe_id: str, operation: str):
    """A retained probe's receipt, verified output directory and the bytes of its report and samples."""
    receipt = inspect_native(workspace, probe_id)
    if receipt["operation"] != operation:
        raise ValueError(f"Select a retained {operation} operation")
    output = workspace.root / "scratch/native" / probe_id / "output"
    contents = {name: (output / name).read_bytes() for name in ("report.json", "samples.jsonl")}
    if any(content_hash(data) != receipt["artifacts"].get(name) for name, data in contents.items()):
        raise ValueError("Native observations changed during reading")
    if json.loads(contents["report.json"]) != receipt["result"]:
        raise ValueError("Native report and receipt differ")
    return receipt, output, contents


def evidence_name(kind, check_id):
    """The evidence file of one check: its kind with dashes, then its ID."""
    return f"{kind.replace('_', '-')}-{check_id}.json"


def changed_scene(workspace, previous, candidate_id):
    """Bind an explicit scene edit to a changed, checked scene before task review."""
    before = inspect_native(workspace, identity(previous["candidate_id"]))
    after = inspect_native(workspace, identity(candidate_id))
    if candidate_id == previous["candidate_id"] or (
        before["artifacts"]["scene.usdc"] == after["artifacts"]["scene.usdc"]
        and before["artifacts"]["physics.yml"] == after["artifacts"]["physics.yml"]
    ):
        raise ValueError(
            "The requested scene change has not been applied. Submit the changed scene and its "
            "matching native checks; checking the previously selected scene cannot complete this edit."
        )
    return {"previous_candidate_id": previous["candidate_id"], "candidate_id": candidate_id}


class NativeRunner:
    def __init__(self, settings: NativeSettings, *, inherited_fds: tuple[int, ...] = (), on_record=None):
        self.settings = settings
        self.inherited_fds = inherited_fds
        self.on_record = on_record

    async def run(self, workspace: SceneWorkspace, operation: str, **arguments) -> dict:
        workspace = SceneWorkspace.open(workspace.root)
        if operation not in OPERATIONS:
            raise ValueError("Unknown native operation")
        fields = OPERATIONS[operation].fields
        if set(arguments) != set(fields):
            raise ValueError(f"{operation} requires exactly {sorted(fields)}")
        if operation == "inspect-collisions":
            from embodied_studio.simulation.geometry.collision_world import planner_vertices

            planner_vertices([[0, 0, 0]], arguments["robot_pose"], arguments["frame_bias"])
        if operation in CAMERA_OPERATIONS:
            for name in ("eye", "target"):
                values = arguments[name]
                if (
                    not isinstance(values, list)
                    or len(values) != 3
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                ):
                    raise ValueError("Camera eye and target must each have three finite metre coordinates")
            if arguments["eye"] == arguments["target"]:
                raise ValueError("Camera eye must differ from its target")
        if "dt" in fields:
            positive(arguments["dt"], "Physics timestep")
        if "steps" in fields and (type(arguments["steps"]) is not int or arguments["steps"] < 1):
            raise ValueError("Physics steps must be a positive integer")
        lock_path = workspace.root / "scratch/.native.lock"
        with os.fdopen(os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another native operation owns this project") from exc
            return await self._run(workspace, operation, arguments)

    async def _run(self, workspace, operation, arguments):
        # Resolve a complete immutable input before starting any native process.
        fixture_parent = None
        if operation in {"probe-mechanism", "probe-contact"}:
            from embodied_studio.simulation.physics.diagnostic_fixture import PLAN_KEY

            selected_plan = json.loads(safe_path(workspace.root / "authoring", arguments["plan"]).read_text())
            if PLAN_KEY in selected_plan:
                fixture_parent = inspect_native(workspace, identity(selected_plan[PLAN_KEY]))
                if fixture_parent["operation"] != "configure-mechanism":
                    raise ValueError("Select retained rigid articulation equipment as the diagnostic fixture")
        if operation in PROBERS or operation in CANDIDATE_CHECKS:
            parent = inspect_native(workspace, identity(arguments["candidate_id"]))
            allowed = (
                set(CONFIGURERS)
                if fixture_parent is not None or operation in CANDIDATE_CHECKS
                else {PROBERS[operation]}
            )
            if operation == "probe":
                allowed.add("configure-planar")
            if parent["operation"] not in allowed:
                raise ValueError("Probe requires a configured physics candidate")
            source = workspace.root / "scratch/native" / parent["id"] / "output"
        else:
            parent = inspect_build(workspace, identity(arguments["build_id"]))
            source = workspace.root / "scratch/builds" / parent["build_id"] / "output"
        config_path = None
        if operation in CONFIGURERS:
            config_path = safe_path(workspace.root / "authoring", arguments["config"])
            CONFIGURERS[operation](parse_physics_config(config_path.read_text()))
        plan_bytes = None
        if operation == "probe-robot":
            from embodied_studio.authoring.checks.workers.robot_probe import validate_robot_plan

            plan_bytes = safe_path(workspace.root / "authoring", arguments["plan"]).read_bytes()
            validate_robot_plan(json.loads(plan_bytes), arguments["dt"])
        elif operation == "probe-actuated-liquid":
            plan_bytes = safe_path(workspace.root / "authoring", arguments["plan"]).read_bytes()
            config = validate_actuated_liquid(parse_physics_config((source / "physics.yml").read_text()))
            validate_actuation_plan(json.loads(plan_bytes), config, arguments["dt"])
        elif operation in {"probe-contact", "probe-mechanism"}:
            plan_bytes = safe_path(workspace.root / "authoring", arguments["plan"]).read_bytes()
            config = parse_physics_config((source / "physics.yml").read_text())
            plan = json.loads(plan_bytes)
            if fixture_parent is not None:
                from embodied_studio.simulation.physics.diagnostic_fixture import PLAN_KEY, compose_config

                fixture_source = workspace.root / fixture_parent["directory"] / "output"
                config = compose_config(
                    config, parse_physics_config((fixture_source / "physics.yml").read_text()), operation
                )
                plan = {key: value for key, value in plan.items() if key != PLAN_KEY}
            validator, plan_validator = (
                (validate_contact, validate_contact_plan)
                if operation == "probe-contact"
                else (validate_mechanism, validate_probe_plan)
            )
            plan_validator(plan, validator(config), arguments["dt"])
        elif operation == "probe-liquid":
            plan_bytes = safe_path(workspace.root / "authoring", arguments["plan"]).read_bytes()
            validate_regions(json.loads(plan_bytes))
        operation_id = uuid4().hex
        directory = workspace.root / "scratch/native" / operation_id
        directory.mkdir(parents=True)
        evidence = workspace.root / "evidence" / f"native-{operation_id}.json"
        report = {
            "schema_version": 1,
            "id": operation_id,
            "operation": operation,
            "arguments": arguments,
            "status": "preparing",
            "task_acceptance": False,
            "benchmark_admission": "not_requested",
            "directory": directory.relative_to(workspace.root).as_posix(),
            "timeout_seconds": self.settings.timeout,
            "gpu": self.settings.gpu,
            "started_at": time.time(),
        }
        started = time.monotonic()
        process = None
        try:
            before = inventory(source)
            snapshot = directory / "input"
            shutil.copytree(source, snapshot / "scene")
            if inventory(snapshot / "scene") != before or inventory(source) != before:
                raise ValueError("Selected native source changed during snapshot")
            if config_path is not None:
                config_hash = file_hash(config_path)
                shutil.copyfile(config_path, snapshot / "physics.yml")
                if file_hash(snapshot / "physics.yml") != config_hash or file_hash(config_path) != config_hash:
                    raise ValueError("Physics config changed during snapshot")
            if plan_bytes is not None:
                (snapshot / "plan.json").write_bytes(plan_bytes)
            if fixture_parent is not None:
                fixture_before = inventory(fixture_source)
                shutil.copytree(fixture_source, snapshot / "fixture")
                if inventory(snapshot / "fixture") != fixture_before or inventory(fixture_source) != fixture_before:
                    raise ValueError("Diagnostic fixture changed during snapshot")
                report["diagnostic_fixture"] = {
                    "candidate_id": fixture_parent["id"],
                    "scope": "Additive test equipment only; never part of the delivered candidate",
                }
            report["inputs"] = inventory(snapshot)
            from embodied_studio.resources.paths import source_path

            success = OPERATIONS[operation].success
            shutil.copyfile(source_path(WORKERS + OPERATIONS[operation].worker), directory / "worker.py")
            command = [
                str(self.settings.python),
                str(directory / "worker.py"),
                "--asset",
                str(snapshot / "scene/scene.usdc"),
                "--output",
                str(directory / "output"),
                "--device",
                physics_device(snapshot),
                "--headless",
            ]
            kit = kit_arguments()
            if kit:
                command += ["--kit_args", " ".join(kit)]
            if operation == "inspect-collisions":
                command += [
                    "--robot-pose",
                    *map(str, arguments["robot_pose"]),
                    "--frame-bias",
                    *map(str, arguments["frame_bias"]),
                ]
            elif operation in CONFIGURERS:
                command += ["--config", str(snapshot / "physics.yml")]
                if operation != "configure":
                    command += ["--adapter", operation.removeprefix("configure-")]
            elif operation in PLAN_PROBES:
                command += ["--plan", str(snapshot / "plan.json"), "--dt", str(arguments["dt"])]
                if fixture_parent is not None:
                    command += ["--fixture", str(snapshot / "fixture/scene.usdc")]
                if operation == "probe-actuated-liquid":
                    command.append("--actuated")
            elif "steps" in arguments:
                command += ["--steps", str(arguments["steps"]), "--dt", str(arguments["dt"])]
                if operation == "probe-volume":
                    command.append("--volume")
                if "plan" in arguments:
                    command += ["--plan", str(snapshot / "plan.json")]
            if operation in CAMERA_OPERATIONS:
                command += [
                    "--enable_cameras",
                    "--eye",
                    *map(str, arguments["eye"]),
                    "--target",
                    *map(str, arguments["target"]),
                ]
            environment = {**os.environ, **source_environment(ROOT, self.settings.gpu), "PYTHONDONTWRITEBYTECODE": "1"}
            if operation == "probe-robot":
                from embodied_studio.tasks.packages.task_dependencies import probe_robot_resources

                assets_root, report["robot_resources"] = probe_robot_resources(workspace, json.loads(plan_bytes))
                if assets_root is not None:
                    environment["EMBODIED_STUDIO_ASSETS_ROOT"] = str(assets_root)
            report.update(command=command, status="running")
            write_json(evidence, report)
            with (directory / "native.log").open("wb") as log:
                process = await start_process(command, cwd=ROOT, env=environment, log=log, pass_fds=self.inherited_fds)
                try:
                    report["returncode"] = await asyncio.wait_for(process.wait(), self.settings.timeout)
                except TimeoutError:
                    report["status"] = "timed_out"
                    return report
            output = directory / "output"
            if (output / "report.json").is_file():
                report["result"] = json.loads((output / "report.json").read_text())
            if report["returncode"] != 0 or report.get("result", {}).get("status") != success:
                reason = report.get("result", {}).get("error")
                if isinstance(reason, str) and reason:
                    raise ValueError("Native worker failed: " + reason[:2000])
                raise ValueError("Native worker failed or did not return the expected evidence")
            result = report["result"]
            if result.get("task_acceptance") is not False:
                raise ValueError("This tool cannot grant task acceptance")
            artifacts = inventory(output)
            required = {*OPERATIONS[operation].outputs, *OPERATIONS[operation].images}
            if operation == "probe-robot" and json.loads(plan_bytes).get("mode") == "layout_only":
                from embodied_studio.authoring.construction.robot_layout import verify_layout_result

                verify_layout_result(result)
                required = set(OPERATIONS[operation].images)
            if not required <= artifacts.keys() or any((output / p).stat().st_size == 0 for p in required):
                raise ValueError("Native worker omitted required output")
            if inventory(snapshot) != report["inputs"]:
                raise ValueError("Native worker modified its retained input")
            report.update(status=success, artifacts=artifacts)
            return report
        except asyncio.CancelledError:
            report["status"] = "cancelled"
            raise
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            return report
        finally:
            if process is not None:
                await stop_process(process)
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            if report["status"] == "failed" and (directory / "output").is_dir():
                try:
                    report["failure_artifacts"] = inventory(directory / "output")
                except (OSError, ValueError) as exc:
                    report["failure_artifact_error"] = str(exc)
            log = directory / "native.log"
            if report["status"] not in {item.success for item in OPERATIONS.values()} and log.exists():
                report["log_tail"] = log.read_text(errors="replace")[-10000:]
            write_json(evidence, report)
            if self.on_record is not None:
                self.on_record(report)
