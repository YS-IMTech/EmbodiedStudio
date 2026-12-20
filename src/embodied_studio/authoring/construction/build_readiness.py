"""Verify a construction delivery against its plan."""

import json
import math

from embodied_studio.authoring.checks.checkers import CHECKERS
from embodied_studio.authoring.construction.blender.blender import inspect_build
from embodied_studio.authoring.construction.readiness import (
    assess_measurements,
    runtime_obligations,
    text,
    verification_items,
)
from embodied_studio.authoring.construction.reference_structure import verify_objects
from embodied_studio.authoring.tools.native import (
    CAMERA_OPERATIONS,
    CONFIGURERS,
    PLAN_PROBES,
    copied_from,
    identity,
    inspect_native,
    probe_outputs,
)
from embodied_studio.simulation.physics.physics import duration_steps, parse_physics_config, require_fields
from embodied_studio.tasks.core import file_hash, safe_path

MINIMUM_TEXTILE_OBSERVATION_SECONDS = 3.0


def validate_bindings(bindings):
    if not isinstance(bindings, list) or not bindings:
        raise ValueError("Bind required mechanisms to actual physics configuration entries")
    for binding in bindings:
        require_fields(binding, "path", "configuration binding", optional=("expected",))
        path = binding["path"]
        if not isinstance(path, list) or not path or any(not isinstance(key, str) or not key for key in path):
            raise ValueError("A binding path is a nonempty list of exact configuration keys")
        if path[0] not in {
            "bodies",
            "colliders",
            "implicit_spheres",
            "runtime_constraints",
            "joints",
            "articulations",
            "surface_bodies",
            "volume_bodies",
            "flexible_chains",
            "liquid",
        }:
            raise ValueError("Bind physical bodies, collisions, joints or flexible/liquid structures")


def check_bindings(config, bindings):
    validate_bindings(bindings)
    result = []
    for binding in bindings:
        value = config
        for key in binding["path"]:
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"Required physical configuration is absent: {binding['path']}")
            value = value[key]
        if value is None or value == {} or value == []:
            raise ValueError(f"Required physical configuration is empty: {binding['path']}")
        if "expected" in binding and value != binding["expected"]:
            raise ValueError(f"Physical configuration differs from its declaration: {binding['path']}")
        result.append({"path": binding["path"], "value": value})
    return result


def verify_basic_evidence(workspace, candidate, probe, requirement, review):
    """A real configuration/load/reset probe is enough for basic readiness, not success."""
    if (
        probe["operation"] != "probe-reset"
        or probe["arguments"]["candidate_id"] != candidate["id"]
        or not copied_from(probe, candidate)
    ):
        raise ValueError("Basic readiness needs a matching independent native reset probe")
    output = workspace.root / probe["directory"] / "output"
    observed = json.loads((output / "report.json").read_text())
    config_path = workspace.root / candidate["directory"] / "output/physics.yml"
    if (
        observed != probe["result"]
        or observed.get("status") != "reset_checked"
        or observed.get("archive_reloaded") is not True
        or observed.get("explicit_physics_steps", 0) < 2
        or not observed.get("initial")
        or not observed.get("after_replay")
    ):
        raise ValueError("Basic readiness needs actual configuration-bound native short-run evidence")
    require_fields(review, "status observation images", "basic readiness observation")
    if review["status"] != "configured_and_loaded":
        raise ValueError("Use configured_and_loaded; basic evidence does not qualify combined interactions")
    if not isinstance(review["observation"], str) or not review["observation"].strip():
        raise ValueError("Describe the initial and final native views and any actual initial-state defect")
    if (
        not isinstance(review["images"], list)
        or not review["images"]
        or any(name not in probe["artifacts"] or not name.endswith(".png") for name in review["images"])
    ):
        raise ValueError("Basic readiness needs retained native images")
    bindings = check_bindings(parse_physics_config(config_path.read_text()), requirement["bindings"])
    return {
        "status": "configured_and_loaded",
        "bindings": bindings,
        "functional_review": review,
        "native_operation_id": probe["id"],
        "interaction_qualification": "not_established_by_basic_check",
        "scope": "Actual configured mechanisms, native short run, state archive "
        "and reload; no complete operation claim",
    }


def verify_delivery(workspace, plan, delivery):
    require_fields(
        delivery,
        "candidate_id physical_evidence appearance_review functional_review reload_evidence",
        "construction delivery",
    )
    candidate_id = identity(delivery["candidate_id"])
    candidate = inspect_native(workspace, candidate_id)
    if candidate["operation"] not in CONFIGURERS:
        raise ValueError("Deliver a configured native candidate")
    build_id = identity(candidate["arguments"]["build_id"])
    build = inspect_build(workspace, build_id)
    if "reference_structure" in plan:
        verify_objects(workspace, plan["reference_structure"], build)
    # Any original file may drive geometry (including YAML/JSON). Additional
    # physics/check files may be authored later, but do not exempt changed inputs
    # by extension: replaying the retained editable sources must reproduce this
    # build. Rebuild when an existing input changes.
    for name, digest in build["sources"].items():
        if file_hash(safe_path(workspace.root, name)) != digest:
            raise ValueError(f"Editable build input changed since Blender execution: {name}")
    output = workspace.root / candidate["directory"] / "output"
    if not (output / "scene.usdc").is_file() or not (output / "physics.yml").is_file():
        raise ValueError("Deliver both configured USD and explicit physics")
    if "scene.blend" not in build["artifacts"]:
        raise ValueError("Retain editable Blender source")
    config_file = safe_path(workspace.root / "authoring", candidate["arguments"]["config"])
    if file_hash(config_file) != candidate["inputs"].get("physics.yml"):
        raise ValueError("Editable physics configuration changed after native configuration")
    requirements = {r["id"]: r for r in verification_items(plan, "scene")}
    physical = {name for name, r in requirements.items() if r["kind"] in {"physical", "configuration"}}
    appearance = {name for name, r in requirements.items() if r["kind"] == "appearance"}
    for field, expected in (("physical_evidence", physical), ("appearance_review", appearance)):
        if not isinstance(delivery[field], dict) or set(delivery[field]) != expected:
            raise ValueError(f"{field} must cover exactly all retained requirements")
    measurements = {}
    decisions = {}
    if not isinstance(delivery["functional_review"], dict) or set(delivery["functional_review"]) != physical:
        raise ValueError("functional_review must cover exactly all retained physical requirements")
    for name in sorted(physical):
        probe_id = identity(delivery["physical_evidence"][name])
        if requirements[name]["kind"] == "configuration":
            probe = inspect_native(workspace, probe_id)
            decisions[name] = verify_basic_evidence(
                workspace, candidate, probe, requirements[name], delivery["functional_review"][name]
            )
            measurements[name] = {"status": "basic_readiness_checked", "scope": decisions[name]["scope"]}
            continue
        checker = CHECKERS[requirements[name]["checker"]]
        operation = checker.operation
        probe, probe_output, contents = probe_outputs(workspace, probe_id, operation)
        if probe["arguments"]["candidate_id"] != candidate_id:
            raise ValueError("Physical evidence is for another candidate or behavior checker")
        if operation in PLAN_PROBES:
            authored_plan = safe_path(workspace.root / "authoring", probe["arguments"]["plan"])
            if file_hash(authored_plan) != probe["inputs"].get("plan.json"):
                raise ValueError("Mechanism action plan changed after the observed execution")
        result = checker.measure(probe, probe_output, contents, requirements[name]["criteria"])
        decision = assess_measurements(requirements[name], result)
        review = delivery["functional_review"][name]
        require_fields(review, "status observation images", "functional observation")
        text(review["observation"], "actual required behavior and action-stage observation")
        if review["status"] not in {"satisfied", "unmet", "insufficient_evidence"}:
            raise ValueError("Use satisfied, unmet or insufficient_evidence for functional observations")
        if (
            not isinstance(review["images"], list)
            or not review["images"]
            or any(
                not isinstance(image, str) or not image.endswith(".png") or image not in probe["artifacts"]
                for image in review["images"]
            )
        ):
            raise ValueError("Functional observations need retained native images of this probe")
        if decision["status"] != "satisfied" or review["status"] != "satisfied":
            raise ValueError(f"Unmet requirement {name}: {json.dumps({'measurement': decision, 'review': review})}")
        decisions[name] = {
            **decision,
            "functional_review": review,
            "judgment_origin": "author_observation_and_host_measurements",
        }
        measurements[name] = result
    views = {}
    for name in sorted(appearance):
        item = delivery["appearance_review"][name]
        require_fields(item, "operation_id image observation", "appearance review")
        text(item["observation"], "actual appearance observation against the requirement")
        view = inspect_native(workspace, identity(item["operation_id"]))
        if view["operation"] == "preview":
            same = view["arguments"]["build_id"] == build_id
        else:
            same = view["operation"] in CAMERA_OPERATIONS and view["arguments"]["candidate_id"] == candidate_id
        image = item["image"]
        if not same or not isinstance(image, str) or not image.endswith(".png") or image not in view["artifacts"]:
            raise ValueError("Appearance review must refer to a retained native image of this build/candidate")
        views[name] = {**item, "image_sha256": view["artifacts"][image], "judgment_origin": "author_review"}
    reload_review = delivery["reload_evidence"]
    require_fields(reload_review, "operation_id observation", "reload evidence")
    text(reload_review["observation"], "comparison of initial/after-reset/final native images")
    reset = inspect_native(workspace, identity(reload_review["operation_id"]))
    if (
        reset["operation"] != "probe-reset"
        or reset["arguments"]["candidate_id"] != candidate_id
        or reset["status"] != "reset_checked"
        or reset["result"].get("archive_reloaded") is not True
    ):
        raise ValueError("Independent reload and reset evidence must match the current candidate")
    reset_output = workspace.root / reset["directory"] / "output"
    if (
        json.loads((reset_output / "report.json").read_text()) != reset["result"]
        or not {"initial.png", "after-reset.png", "final.png"} <= reset["artifacts"].keys()
    ):
        raise ValueError("Reload evidence needs matching native report and before/after images")
    # A failed reset that started with or after the delivered one is not hidden by it.
    for path in (workspace.root / "evidence").glob("native-*.json"):
        later = json.loads(path.read_text())
        if (
            later.get("operation") == "probe-reset"
            and later.get("arguments", {}).get("candidate_id") == candidate_id
            and later["started_at"] >= reset["started_at"]
            and later.get("status") != "reset_checked"
        ):
            raise ValueError("A later reset failure is unresolved; retain and correct that evidence")
    return {
        "candidate_id": candidate_id,
        "build_id": build_id,
        "measurements": measurements,
        "appearance_review": views,
        "task_acceptance": False,
        "scope": "Proposed checks recomputed; visual/requirement coverage still require review",
        "requirement_decisions": decisions,
        "reload_evidence": reload_review,
        "readiness": {
            "scene_runtime": "observed",
            "required_interactions": "see_separate_validation_scope",
            "main_appearance": "author_reviewed_pending_independent_critic",
            "independent_reload": "checked",
            "robot_controller_cameras": "pending_task_setting_runtime_check",
        },
        "pending_runtime_obligations": runtime_obligations(plan),
        "interaction_validation": [
            {**item, "status": "not_run_in_build", "required_for_task": True}
            for item in verification_items(plan, "task_evaluation")
        ],
    }


def episode_duration(report):
    """Count time per episode, never add a reset replay to the first episode."""
    steps, dt = report.get("steps_per_episode"), report.get("dt")
    if type(steps) is not int or steps < 1 or type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Native textile observation needs a positive timestep and episode step count")
    duration = steps * dt
    if not math.isfinite(duration):
        raise ValueError("Native textile observation duration must be finite")
    return duration


def surface_observation(workspace, delivery):
    """Elapsed native time and evolved textile images of the delivered candidate's independent reset.

    Read already integrity-checked candidate/reset receipts; do not edit them.
    """
    candidate = inspect_native(workspace, delivery["candidate_id"])
    if candidate["operation"] not in {"configure-surface", "configure-contact"}:
        return None
    config_path = workspace.root / candidate["directory"] / "output/physics.yml"
    config = parse_physics_config(config_path.read_text())
    if not config.get("surface_bodies"):
        return None
    reset = inspect_native(workspace, delivery["reload_evidence"]["operation_id"])
    if (
        reset["operation"] != "probe-reset"
        or reset["status"] != "reset_checked"
        or reset["arguments"]["candidate_id"] != candidate["id"]
    ):
        raise ValueError("Textile observation must use the delivered candidate's independent reset")
    duration = episode_duration(reset["result"])
    return {
        "receipt": reset,
        "simulated_seconds_per_episode": duration,
        "images": ["before-reset.png", "final.png"],
    }


def require_surface_observation(workspace, delivery):
    """Require a minimum native observation window for textile constructions.

    The minimum is an engineering observation window, not a settling criterion
    or proof of manipulation.
    """
    observation = surface_observation(workspace, delivery)
    if observation is None:
        return
    duration = observation["simulated_seconds_per_episode"]
    if duration + 1e-9 < MINIMUM_TEXTILE_OBSERVATION_SECONDS:
        dt = observation["receipt"]["result"]["dt"]
        steps = duration_steps(MINIMUM_TEXTILE_OBSERVATION_SECONDS, dt)
        raise ValueError(
            f"Textile construction needs at least {MINIMUM_TEXTILE_OBSERVATION_SECONDS:g} "
            f"simulation seconds per independent reset/replay episode; observed {duration:g}s. "
            f"At dt={dt:g}, use at least {steps} steps and inspect the evolved native images. "
            "This checks the initial scene over time; it does not require all nodes to stop, "
            "flat cloth, a complete task sequence, or robot success."
        )
