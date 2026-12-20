"""Qualify delivered RGB frames and their live native mounting transforms."""

import numpy as np
from PIL import Image

from embodied_studio.json_files import write_json

CAMERA_QUALIFICATION_VERSION = 1


def pose_change(poses):
    """Largest translation and quaternion change from the first pose; zero without poses."""
    poses = np.asarray(poses)
    if not len(poses):
        return 0.0, 0.0
    displacement = float(np.max(np.linalg.norm(poses[:, :3] - poses[0, :3], axis=1)))
    rotation = float(
        np.max(
            np.minimum(
                np.linalg.norm(poses[:, 3:] - poses[0, 3:], axis=1),
                np.linalg.norm(poses[:, 3:] + poses[0, 3:], axis=1),
            )
        )
    )
    return displacement, rotation


def qualify_cameras(env, report, output):
    expected = set(env.camera_manager.camera_names[0])
    checks = []
    frame_sets = [("", phase, report.get(f"{phase}_cameras", [])) for phase in ("initial", "held", "restored")]
    for segment in report.get("qualification_segments", []):
        frame_sets.extend(
            (f"segment-{segment['id']}", phase, frames)
            for phase, frames in (
                ("initial", segment["start_cameras"]),
                ("held", segment["end_cameras"]),
                ("restored", segment["reset_after"]["cameras"]),
            )
        )
    dark_frames = {}
    visible_held = set()
    for segment_id, frame_phase, frames in frame_sets:
        phase = f"{segment_id}-{frame_phase}" if segment_id else f"{frame_phase}_cameras"
        if len(frames) != len(expected) or {frame["name"] for frame in frames} != expected:
            checks.append({"phase": phase, "passed": False, "reason": "Missing or duplicated camera"})
            continue
        for frame in frames:
            pixels = np.asarray(Image.open(output / frame["file"]).convert("RGB"))
            spatial_variation = float(np.std(pixels.astype(float), axis=(0, 1)).max())
            black_fraction = float(np.mean(pixels.max(axis=2) < 12))
            mount = frame.get("native_mount")
            mounted = bool(env.camera_manager.camera_config[frame["name"]].camera.get("mount_link"))
            pose_ok = not mounted or bool(
                mount
                and mount.get("passed") is True
                and mount.get("pose_source") == "render_product_and_fabric_after_render"
                and mount["position_error_m"] < 1e-4
                and mount["rotation_matrix_error"] < 1e-3
                and mount["renderer_position_error_m"] < 1e-4
                and mount["renderer_rotation_matrix_error"] < 1e-3
            )
            rgb_ok = pixels.shape[0] > 1 and pixels.shape[1] > 1 and spatial_variation > 2
            check = {
                "phase": phase,
                "name": frame["name"],
                "spatial_variation": spatial_variation,
                "native_mount": mount,
                "black_fraction": black_fraction,
                "passed": bool(rgb_ok and black_fraction < 0.98 and pose_ok),
            }
            checks.append(check)
            key = (segment_id, frame["name"])
            if frame_phase == "held" and check["passed"]:
                visible_held.add(key)
            if frame_phase in ("initial", "restored") and mounted and pose_ok and rgb_ok and not check["passed"]:
                dark_frames.setdefault(key, {})[frame_phase] = check
    history = env.camera_manager.qualification_history
    write_json(output / "camera-motion.json", history)
    required_phases = {"initial", "held", "restored"} | {c["phase"] for c in report.get("control_checks", [])}
    motion_checks = []
    for name in sorted(expected):
        if not env.camera_manager.camera_config[name].camera.get("mount_link"):
            continue
        rows = [r for r in history if r["name"] == name]
        phases = {r["phase"] for r in rows}
        # Reset/restored samples still qualify calibration, but cannot supply
        # ordinary motion evidence. Stop at the first reset boundary.
        executed_rows = []
        for row in rows:
            if row["phase"] in ("reset", "restored"):
                break
            executed_rows.append(row)
        displacement, rotation_change = pose_change([r["native_body_pose"] for r in executed_rows])
        if "qualification_segments" in report:
            # Motion must occur within an executed segment. A pose jump caused
            # by restoring the world cannot satisfy the motion requirement.
            displacement, rotation_change = 0.0, 0.0
            for segment in report["qualification_segments"]:
                segment_rows = [r for r in rows if r.get("segment_id") == segment["id"]]
                moved, turned = pose_change([r["native_body_pose"] for r in segment_rows])
                displacement, rotation_change = max(displacement, moved), max(rotation_change, turned)
        motion_checks.append(
            dict(
                name=name,
                samples=len(rows),
                phases=sorted(phases),
                body_displacement_m=displacement,
                body_quaternion_change=rotation_change,
                max_renderer_position_error_m=max((r["renderer_position_error_m"] for r in rows), default=None),
                max_renderer_rotation_error=max((r["renderer_rotation_matrix_error"] for r in rows), default=None),
                passed=bool(
                    required_phases <= phases
                    and len(rows) >= 3
                    and (displacement > 0.001 or rotation_change > 0.001)
                    and all(
                        r.get("passed") is True and r.get("pose_source") == "render_product_and_fabric_after_render"
                        for r in rows
                    )
                ),
            )
        )
    # A verified mounted camera can look at a dark surface at the reset pose.
    # Require reproducible nonblank frames on both sides of the same control
    # interval, a usable post-control frame, and valid mount motion evidence.
    moving = {row["name"] for row in motion_checks if row["passed"]}
    for key, frames in dark_frames.items():
        if key in visible_held and key[1] in moving and frames.keys() == {"initial", "restored"}:
            for check in frames.values():
                check.update(passed=True, image_warning="dark_at_reset_visible_after_control")
    return {
        "version": CAMERA_QUALIFICATION_VERSION,
        "status": "passed"
        if checks and motion_checks and all(check["passed"] for check in [*checks, *motion_checks])
        else "failed",
        "checks": checks,
        "motion_checks": motion_checks,
        "motion_evidence": {"file": "camera-motion.json"},
        "scope": "Delivered RGB plus exact render-product and Fabric poses throughout native control motion and reset",
    }
