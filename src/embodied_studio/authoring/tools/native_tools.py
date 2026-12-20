"""Native authoring callbacks; execution and evidence stay in shared host code."""

import base64
from contextlib import nullcontext
from functools import partial

from embodied_studio.authoring.checks.checkers import CHECKERS
from embodied_studio.authoring.checks.rule_checks import verify_rules
from embodied_studio.authoring.tools.native import (
    OPERATIONS,
    NativeRunner,
    NativeSettings,
    evidence_name,
    inspect_native,
    inspect_native_failure,
)
from embodied_studio.authoring.tools.process import blocking_checkpoint
from embodied_studio.models.agents.tools import Tool, ToolResult
from embodied_studio.tasks.core import file_hash
from embodied_studio.tasks.input_binding import validated_task_input_revision

TEXT = {"type": "string", "minLength": 1}
POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
# The one schema of each operation argument.
FIELDS = {
    "candidate_id": TEXT,
    "build_id": TEXT,
    "config": TEXT,
    "plan": TEXT,
    "steps": {"type": "integer", "minimum": 1},
    "dt": {"type": "number", "exclusiveMinimum": 0},
    "eye": POINT,
    "target": POINT,
    "frame_bias": POINT,
    "robot_pose": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
}
# (operation, tool name, description), in tool order.
OPERATION_TOOLS = (
    (
        "probe-reset",
        "studio_probe_reset",
        "Independently reload a configured scene, archive and reload its native initial state, advance "
        "an explicit short episode, restore initial state and replay. Covers configured rigid, articulated, "
        "segmented, surface, volume and baked-liquid state through their real runtime interfaces. "
        "Returns measured reset errors and native before/after images. Inspect those images for liquid "
        "surface and other render-state correctness. This is reset evidence, not robot or task acceptance. "
        "Read construction_library/guides/physics/frozen-scene-reset.md before using the runtime bridge.",
    ),
    (
        "probe-robot",
        "studio_probe_robot",
        "Load a configured scene with real "
        "robot presets. Read construction_library/guides/robots/robot-authoring.md. "
        "For layout_only give each robot its preset and embodiment_id, at most two ARX/R1 Pro "
        "embodiments; render controllers, geometry and mounting without advancing physics. "
        "The separate ARX motion plan tests explicit flange approaches with actual drives and "
        "CuRobo scene geometry. No grasp assistance, task scoring or automatic reach acceptance. "
        "The plan is a JSON file relative to authoring/.",
    ),
    (
        "inspect-collisions",
        "studio_inspect_collisions",
        "Inspect exact configured collision geometry in a proposed robot's planner frame. "
        "Read construction_library/guides/robots/planning-collisions.md. "
        "robot_pose is xyz+wxyz in world metres; frame_bias is the "
        "selected robot planner's arm-base bias. Native cooked hulls preserve physical convex geometry. "
        "Returns per-object unsupported or topology issues; no fallback table, physics steps, robot "
        "reach/contact qualification or task acceptance. Initial poses only.",
    ),
    (
        "preview",
        "studio_preview_native",
        "Load a retained Blender build in IsaacLab and return its actual "
        "camera image plus mesh paths. Geometry preview only; no physics or robot acceptance.",
    ),
    (
        "configure",
        "studio_configure_physics",
        "Apply explicit rigid physics JSON relative to authoring/ "
        "to an exact retained Blender build. Returns a new portable candidate "
        "and effective configuration; parameters written does not mean behavior validated.",
    ),
    (
        "probe",
        "studio_probe_physics",
        "Independently reload a configured candidate, reset once, and "
        "observe passive physics. Returns actual mass, initial/final states and position bounds, retaining "
        "all samples. State order: xyz, quaternion wxyz, linear velocity, angular velocity. No pose writes "
        "after reset, robot actions or task acceptance. Review against the intended behavior; finite states "
        "alone do not prove support, openings or other interactions.",
    ),
    (
        "configure-planar",
        "studio_configure_planar",
        "Configure explicit passive world-XY "
        "rigid joints. Read construction_library/guides/physics/passive-planar-authoring.md. "
        "World XY free, Z and all rotation locked; an optional joint vertical_limits_m [low, high] "
        "(metres, low < 0 < high) bounds Z between hard limits relative to anchor_m instead of locking it. "
        "No drives, centering, pose writes or task acceptance. "
        "Identity mount only. Native push/stop/reset and robot contact validation remain required.",
    ),
    (
        "configure-surface",
        "studio_configure_surface",
        "Configure an explicitly experimental surface-deformable Beta candidate from retained Blender "
        "triangle meshes and physics JSON relative to authoring/. Include adapter: surface_deformable_beta, "
        "experimental: true and all explicit "
        "parameters. Read construction_library/guides/deformables/fabric-authoring.md for "
        "bending_rigidity_n_m and optional render_surface. "
        "No production cloth or interaction acceptance.",
    ),
    (
        "probe-surface",
        "studio_probe_surface",
        "Independently reload an experimental surface candidate, observe passive native motion and "
        "return node measurements plus actual initial/final images. No node writes, attachments, "
        "gripper actions or task qualification. eye/target are metre coordinates. "
        "Parameters remain provisional.",
    ),
    (
        "configure-mechanism",
        "studio_configure_mechanism",
        "Configure an experimental rigid tree articulation from retained Blender geometry and explicit "
        "jointed_rigid physics JSON relative to authoring/. Joint positions use metres/radians, gains SI and "
        "finite force/torque limits. No automatic attachments or task acceptance.",
    ),
    (
        "probe-mechanism",
        "studio_probe_mechanism",
        "Independently reload a configured mechanism and execute an explicit JSON phase plan relative "
        "to authoring/. Finite-force drives track interpolated joint targets; all states and phase images "
        "are retained. No pose writes. This fixture probe is not a robot action or task result.",
    ),
    (
        "configure-volume",
        "studio_configure_volume",
        "Configure an experimental Beta volume body from closed Blender triangle meshes and explicit physics JSON. "
        "Read construction_library/guides/deformables/volume-authoring.md. "
        "Native cooking creates separate simulation and collision meshes. "
        "No calibrated material or production/interaction acceptance.",
    ),
    (
        "probe-volume",
        "studio_probe_volume",
        "Reload an experimental volume candidate. Return native views, per-step deformation, "
        "collision bounds and tet inversion witnesses. No node writes, attachments or task acceptance.",
    ),
    (
        "configure-liquid",
        "studio_configure_liquid",
        "Configure experimental GPU PBD liquid from a closed Blender fill mesh and explicit physics JSON. "
        "Read construction_library/guides/deformables/liquid-authoring.md. "
        "Bake fixed particles, preserve appearance and hide the fill mesh.",
    ),
    (
        "probe-liquid",
        "studio_probe_liquid",
        "Independently reload a liquid candidate with explicit particle readback. Supply named world-space "
        "measurement boxes in JSON plan relative to authoring/. Retain all particles including spills; "
        "return actual views, every-step counts, positions/velocity summaries and witnesses. "
        "No pouring qualification.",
    ),
    (
        "configure-slender",
        "studio_configure_slender",
        "Configure experimental segmented_flexible physics JSON on retained Blender meshes. "
        "Read construction_library/guides/deformables/slender-authoring.md. "
        "Finite D6 springs, unanchored open chains, no production rope or manipulation qualification.",
    ),
    (
        "probe-slender",
        "studio_probe_slender",
        "Reload a strand candidate and observe passive motion, connection gaps, bending and actual views. "
        "No pose writes or attachments; no knot or robot interaction qualification.",
    ),
    (
        "configure-contact",
        "studio_configure_contact",
        "Configure experimental finite-force joints and one deformable family together from Blender. "
        "Read construction_library/guides/physics/contact-authoring.md; "
        "no attachments or robot/task acceptance.",
    ),
    (
        "probe-contact",
        "studio_probe_contact",
        "Independently reload a contact candidate and execute explicit finite-force joint phases. "
        "Retain persistent node selections, actual joint movement, geometry checks and phase views. "
        "No node/joint-state/pose writes; not a robot action or task acceptance.",
    ),
    (
        "configure-actuated-liquid",
        "studio_configure_actuated_liquid",
        "Configure experimental finite-force joints and PBD liquid together from Blender. "
        "Read construction_library/guides/deformables/actuated-liquid-authoring.md; "
        "no attachments or robot/task acceptance.",
    ),
    (
        "probe-actuated-liquid",
        "studio_probe_actuated_liquid",
        "Independently reload a liquid/rigid candidate and execute explicit finite-force joint phases. "
        "Retain all particles including spills, region counts, actual joint movement and phase views. "
        "No particle/joint-state/pose writes; not a robot action or task acceptance.",
    ),
)
# Check tool descriptions, in tool order.
CHECK_DESCRIPTIONS = {
    "rigid_interaction": (
        "Check a mechanism probe with free-body/contact observations. "
        "Read construction_library/guides/physics/rigid-interactions.md. "
        "Combine joint behavior, disconnected payload collision extents/motion and pair normal "
        "forces. No attachments, pose writes or task qualification. Criteria JSON is relative to authoring/."
    ),
    "robot": (
        "Check a retained ARX approach probe against explicit JSON criteria relative to authoring/. "
        "Recomputes endpoint errors and net contact peaks from actual samples. No grasp or collision-free "
        "certificate. Use checker robot in the construction plan to bind these checks to delivery."
    ),
    "motion": (
        "Check a retained rigid probe against explicit JSON criteria relative to authoring/. "
        "Returns measured failures for local repair without rerunning physics. Criteria remain "
        "authoring proposals; a pass does not qualify contacts, robots, scenes or benchmark tasks. "
        "Do not relax requirements to conceal failed checks."
    ),
    "surface": (
        "Check retained surface samples against explicit JSON criteria relative to authoring/. "
        "Return measured node/shape/settling issues for local repair. A tool-level success can contain "
        "failed checks. Proposed criteria never grant task acceptance; do not weaken requirements."
    ),
    "mechanism": (
        "Check retained joint observations against explicit phase-end position/velocity/duration criteria "
        "in JSON relative to authoring/. Return joint/time/state witnesses for repair. Criteria are proposals; "
        "do not weaken requirements. No contact holding, robot or task acceptance."
    ),
    "contact": (
        "Check retained joint/deformable "
        "contact observations. Read construction_library/guides/physics/contact-authoring.md. "
        "Joint movement and persistent node groups must meet criteria together. No robot qualification. "
        "Criteria remain proposals, never task acceptance."
    ),
    "actuated_liquid": (
        "Check retained joint/liquid transfer "
        "observations. Read construction_library/guides/deformables/actuated-liquid-authoring.md. "
        "Joint movement and particle-region fractions must meet criteria together. No robot qualification. "
        "Criteria remain proposals, never task acceptance."
    ),
    "slender": (
        "Check retained native strand observations. "
        "Read construction_library/guides/deformables/slender-authoring.md. "
        "Measure connection gaps, frame bending, bounds and settling. No continuum material qualification. "
        "Criteria remain proposals, never task acceptance."
    ),
    "volume": (
        "Check retained native volume observations. "
        "Read construction_library/guides/deformables/volume-authoring.md. "
        "Separate collision-plane clearance, simulation shape/settling and tet quality; any inversion fails. "
        "Criteria remain proposals, never task acceptance."
    ),
    "liquid": (
        "Check retained native liquid observations. "
        "Read construction_library/guides/deformables/liquid-authoring.md. "
        "Measure retained particle region fractions, displacement and spill bounds. "
        "Criteria remain proposals, never task acceptance."
    ),
}
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"probe_id": TEXT, "criteria": TEXT},
    "required": ["probe_id", "criteria"],
    "additionalProperties": False,
}


class NativeTools:
    def __init__(self, workspace, settings: NativeSettings, *, inherited_fds=(), task_input_revision=None):
        self.workspace = workspace
        self.task_input_revision = task_input_revision
        self.runner = NativeRunner(settings, inherited_fds=inherited_fds, on_record=self._record)
        self.operations = []
        self.results = {kind: [] for kind in CHECKERS}
        self.rule_checks = []
        self.tools = [
            Tool(
                name,
                description,
                {
                    "type": "object",
                    "properties": {field: FIELDS[field] for field in OPERATIONS[operation].fields},
                    "required": list(OPERATIONS[operation].fields),
                    "additionalProperties": False,
                },
                partial(self.run, operation),
            )
            for operation, name, description in OPERATION_TOOLS
        ]
        self.tools += [
            Tool("studio_check_" + kind, description, CHECK_SCHEMA, partial(self.check, kind))
            for kind, description in CHECK_DESCRIPTIONS.items()
        ]
        self.tools.append(
            Tool(
                "studio_verify_task_rules",
                "Run declared unittest files against a retained runtime/ draft snapshot. Exercise user-defined "
                "scoring, ordering, violation and "
                "termination rules. Read construction_library/guides/tasks/task-setting.md. This executes authored "
                "Python in the configured interpreter without launching simulation; not native detector qualification "
                "or user confirmation. Empty, skipped or expected-failure suites cannot pass.",
                {
                    "type": "object",
                    "properties": {
                        "test_files": {"type": "array", "minItems": 1, "items": TEXT},
                        "timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
                    },
                    "required": ["test_files", "timeout_seconds"],
                    "additionalProperties": False,
                },
                self.verify_task_rules,
            )
        )

    async def verify_task_rules(self, arguments):
        try:
            if not isinstance(arguments, dict) or set(arguments) != {"test_files", "timeout_seconds"}:
                raise ValueError("Provide test_files and timeout_seconds")
            revision = (
                validated_task_input_revision(self.workspace, self.task_input_revision)
                if self.task_input_revision
                else nullcontext()
            )
            with revision as request:
                report = await verify_rules(
                    self.workspace,
                    self.runner.settings.python,
                    arguments["test_files"],
                    timeout=arguments["timeout_seconds"],
                    input_request=request,
                )
            receipt = self.workspace.root / "evidence" / f"rule-check-{report['id']}.json"
            self.rule_checks.append({"id": report["id"], "status": report["status"], "sha256": file_hash(receipt)})
            return ToolResult.text(report, success=report["status"] == "passed")
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            return ToolResult.text({"error": str(exc), "task_acceptance": False}, success=False)

    async def check(self, kind, arguments):
        try:
            if not isinstance(arguments, dict) or set(arguments) != {"probe_id", "criteria"}:
                raise ValueError("Provide exactly probe_id and criteria")
            if any(not isinstance(value, str) or not value.strip() for value in arguments.values()):
                raise ValueError("Probe ID and criteria path must be nonempty strings")
            report = await blocking_checkpoint(
                CHECKERS[kind].check, self.workspace, arguments["probe_id"], arguments["criteria"]
            )
            self.results[kind].append(
                {
                    "id": report["id"],
                    "probe_id": report["probe_id"],
                    "status": report["status"],
                    "sha256": file_hash(self.workspace.root / "evidence" / evidence_name(kind, report["id"])),
                }
            )
            # A measured failure is a successfully executed diagnostic, not a tool crash.
            return ToolResult.text(report)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
            return ToolResult.text({"error": str(exc), "task_acceptance": False}, success=False)

    def _record(self, report):
        item = {key: report[key] for key in ("id", "operation", "status")}
        self.operations[:] = [op for op in self.operations if op["id"] != report["id"]]
        self.operations.append(item)

    async def run(self, operation, arguments):
        try:
            if not isinstance(arguments, dict):
                raise ValueError("Provide tool arguments as an object")
            report = await self.runner.run(self.workspace, operation, **arguments)
            succeeded = report["status"] == OPERATIONS[operation].success
            result = ToolResult.text(report, success=succeeded)
            if not succeeded and report.get("failure_artifacts"):
                receipt = inspect_native_failure(self.workspace, report["id"])
                if "failure.png" in receipt["failure_artifacts"]:
                    path = self.workspace.root / receipt["directory"] / "output/failure.png"
                    result.content.append(
                        {
                            "type": "image",
                            "url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode(),
                        }
                    )
            if succeeded:
                inspect_native(self.workspace, report["id"])
                for name in OPERATIONS[operation].images:
                    path = self.workspace.root / report["directory"] / "output" / name
                    result.content.append(
                        {
                            "type": "image",
                            "url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode(),
                        }
                    )
            return result
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            return ToolResult.text({"error": str(exc), "task_acceptance": False}, success=False)
