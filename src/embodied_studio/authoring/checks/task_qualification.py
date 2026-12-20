"""The same qualification contract is enforced by save, export and admission."""

import math

from embodied_studio.authoring.checks.qualification.camera_checks import CAMERA_QUALIFICATION_VERSION
from embodied_studio.authoring.checks.qualification.policy_control_check import (
    ACTION_PATH_PASSED,
    UNSAFE_CONTROL,
    control_reports_safe,
    required_phases,
)
from embodied_studio.authoring.checks.qualification.qualification_segments import (
    RESET_TOLERANCE,
    validate_reset_evidence,
    validate_segments,
)
from embodied_studio.simulation.physics.rigid.static_collision_surfaces import SURFACE_REPORT_VERSION

QUALIFICATION_VERSION = 1


def require_control_qualification(result):
    if result.get("qualification_version") != QUALIFICATION_VERSION:
        raise ValueError("Run the current complete task qualification before saving")
    if "qualification_segments" in result:
        validate_segments(result)
    surfaces = result.get("static_collision_surfaces", {})
    if (
        surfaces.get("status") != "installed"
        or surfaces.get("version") != SURFACE_REPORT_VERSION
        or surfaces.get("source_asset_unchanged") is not True
    ):
        raise ValueError("Native static collision surfaces have not been qualified")
    if result.get("robot_operation_validation") != ACTION_PATH_PASSED:
        raise ValueError("Robot planning and measured native motion have not passed")
    checks = result.get("control_checks", [])
    if not checks or any(check.get("passed") is not True for check in checks):
        raise ValueError("The task has incomplete or failed native control checks")
    roster = result.get("control_roster", [])
    required = set()
    for group in roster:
        sides = group.get("active_sides", [])
        if not sides or set(sides) - {"left", "right"}:
            raise ValueError("Control qualification lacks the active arm roster")
        required.update((phase, group["id"]) for phase in required_phases([group]))
    measured = set()
    for check in checks:
        for group, metric in check.get("metrics", {}).items():
            if metric.get("passed") is not True:
                raise ValueError("A robot control measurement failed")
            measured.add((check["phase"], group))
    if not required or not required <= measured:
        raise ValueError("Native control qualification omitted a required robot or component")
    if any(not control_reports_safe(check, stream_names=[g["id"] for g in roster]) for check in checks):
        raise ValueError(UNSAFE_CONTROL)
    cameras = result.get("camera_qualification", {})
    if (
        cameras.get("version") != CAMERA_QUALIFICATION_VERSION
        or cameras.get("status") != "passed"
        or not cameras.get("checks")
        or any(check.get("passed") is not True for check in cameras["checks"])
    ):
        raise ValueError("Camera observations have not passed qualification")
    motion = cameras.get("motion_checks", [])
    if not motion or any(check.get("passed") is not True for check in motion):
        raise ValueError("Post-render cameras have not been qualified through native motion and reset")
    if not result.get("reset_errors") or any(
        type(error) not in (int, float) or not math.isfinite(error) or not 0 <= error <= RESET_TOLERANCE
        for error in result["reset_errors"].values()
    ):
        raise ValueError("Native reset has not passed qualification")
    if result.get("scoring_reset_passed") is not True:
        raise ValueError("Reward and score reset have not passed qualification")
    if "qualification_segments" not in result:
        validate_reset_evidence(result.get("reset_validation", {}), result.get("initial_scoring"))


def require_qualified_review(review):
    """Accept only a passed, current qualification of this exact task."""
    native = review.get("runtime_verification", {}).get("report", {})
    result = native.get("result", {})
    if (
        native.get("status") != "passed"
        or result.get("status") != "passed"
        or native.get("task_digest") != review["task"]["digest"]
    ):
        raise ValueError("This exact task must pass native qualification before review/save")
    require_control_qualification(result)
    if review.get("behavior_verification", {}).get("report", {}).get("status") != "passed":
        raise ValueError("Success, failure, violation and scoring behavior checks must pass before saving")
    from embodied_studio.authoring.checks.basic_delivery import require_basic_contract

    require_basic_contract(review)
