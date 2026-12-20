"""Bounded engineering episodes, separate from formal task evaluation.

No task flags, scorer state, targets or physics are overwritten here. Only the
normal env.reset() begins a new episode, after trace/video finalization.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

from embodied_studio.authoring.checks.qualification.camera_checks import qualify_cameras
from embodied_studio.authoring.checks.qualification.policy_control_check import (
    ACTION_PATH_PASSED,
    PHASES,
    TERMINAL_SOURCES,
    UNSAFE_CONTROL,
    control_reports_safe,
    group_roster,
    lawful_terminal,
    qualify_policy_controls,
    required_phases,
)
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import safe_path

MAX_SEGMENTS = 1 + len(PHASES)
# Largest native float error accepted between an initial and a restored state.
RESET_TOLERANCE = 1e-6


def plain(value):
    return json.loads(json.dumps(value, default=lambda x: x.tolist(), allow_nan=False))


def state_error(expected, actual):
    """Compare full named state, not summary bounds; tolerate native float error."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError("Reset changed state identity")
        return max((state_error(expected[k], actual[k]) for k in expected), default=0.0)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError("Reset changed state shape")
        return max((state_error(a, b) for a, b in zip(expected, actual)), default=0.0)
    if type(expected) in (int, float):
        if type(actual) not in (int, float) or not math.isfinite(actual):
            raise ValueError("Nonfinite reset state")
        return abs(actual - expected)
    if actual != expected:
        raise ValueError("Reset changed state metadata")
    return 0.0


def retryable_row(row):
    """Only an explicitly interrupted unfinished stream can be tried afresh."""
    execution = row.get("execution", {})
    robots = execution.get("robots", {})
    requested = row["requested"]
    metrics = row.get("metrics", {})
    return bool(
        not row.get("error")
        and not execution.get("execution_feedback")
        and robots
        and requested
        and set(requested) <= set(robots)
        and any(robots[name].get("status") == "interrupted" for name in requested)
        and all(v.get("status") in ("completed", "interrupted") for v in robots.values())
        and all(
            metrics.get(name, {}).get("passed") is True
            for name in requested
            if robots[name].get("status") == "completed"
        )
    )


def reset_phase_clock_matches(native, observed_step, phase):
    """Only the shared recorded zero-action phase can explain a later reset clock."""
    start = native.get("after_step_index")
    if phase is None:
        return start == observed_step
    if not isinstance(phase, dict):
        return False
    steps, stride = phase.get("physics_steps"), phase.get("frame_stride_native_steps")
    dt = phase.get("physics_dt")
    streams = phase.get("streams")
    if not (
        type(start) is int
        and type(observed_step) is int
        and type(steps) is int
        and steps > 0
        and type(stride) is int
        and stride > 0
        and steps % stride == 0
        and type(dt) in (int, float)
        and math.isfinite(dt)
        and dt > 0
        and phase.get("native_step_before") == start
        and phase.get("native_step_after") == observed_step == start + steps
        and phase.get("action_before") == phase.get("action_after") == [0]
        and phase.get("release_callback_completed") is True
        and isinstance(streams, list)
        and streams
        and isinstance(phase.get("artifact_directory"), str)
        and isinstance(phase.get("artifact_files"), dict)
        and phase.get("physics_dt") == phase.get("native_physics_dt")
        and isinstance(phase.get("expected_cameras"), list)
        and sorted(s.get("camera", "") for s in streams if isinstance(s, dict)) == phase["expected_cameras"]
    ):
        return False
    names = [s.get("camera") for s in streams if isinstance(s, dict)]
    if (
        len(names) != len(streams)
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        return False
    return all(
        type(s.get("frame_count")) is int
        and s["frame_count"] == steps // stride
        and type(s.get("duration_s")) in (int, float)
        and math.isfinite(s["duration_s"])
        and math.isclose(s["duration_s"], steps * dt, rel_tol=0, abs_tol=1e-8)
        and type(s.get("fps")) in (int, float)
        and math.isfinite(s["fps"])
        and math.isclose(s["fps"] * stride * dt, 1.0, rel_tol=0, abs_tol=1e-8)
        and type(s.get("bytes")) is int
        and s["bytes"] > 0
        and s.get("file") == s["camera"] + ".mp4"
        and s.get("fps") == phase.get("expected_fps")
        for s in streams
    )


def retain_reset_phase(output, state_path, phase, *, native_dt, camera_names, fps):
    """Copy the shared producer's exact closed recordings into qualification evidence."""
    if phase is None:
        return None
    phase = deepcopy(phase)
    source = Path(phase.pop("artifact_root")).resolve(strict=True)
    target = Path(state_path).parent / "recorded-reset-phase"
    target.mkdir(exist_ok=False)
    if json.loads((source / "phase-clock.json").read_text()) != phase:
        raise ValueError("Recorded reset phase clock changed")
    for name in ["phase-clock.json", "observation.json", *[r["file"] for r in phase["streams"]]]:
        path = safe_path(source, name)
        if path.is_symlink():
            raise ValueError("Recorded reset phase path escapes producer output")
        shutil.copyfile(path, target / name)
    phase.update(
        artifact_directory=str(target.relative_to(output)),
        artifact_files={p.name: p.stat().st_size for p in target.iterdir()},
        native_physics_dt=native_dt,
        expected_cameras=sorted(camera_names),
        expected_fps=fps,
    )
    verify_reset_phase_artifacts(output, phase)
    return phase


def verify_reset_phase_artifacts(output, phase):
    """Verify actual RGB files/timing in ordinary and segmented native evidence."""
    if phase is None:
        return
    from embodied_studio.policies.observations.recorded_observation import RecordedObservation

    output = Path(output).resolve()
    directory = safe_path(output, phase["artifact_directory"])
    root = directory.resolve(strict=True)
    if directory.is_symlink():
        raise ValueError("Recorded reset phase directory escapes evidence")
    rows = phase["streams"]
    expected_files = {"observation.json", "phase-clock.json", *[r["file"] for r in rows]}
    if set(phase["artifact_files"]) != expected_files or {p.name for p in root.iterdir()} != expected_files:
        raise ValueError("Recorded reset phase files omitted or added")
    for name, expected in phase["artifact_files"].items():
        path = root / name
        if Path(name).name != name or path.is_symlink() or not path.is_file() or path.stat().st_size != expected:
            raise ValueError("Recorded reset phase artifact changed")
    receipt_keys = (
        "schema_version",
        "native_step_before",
        "native_step_after",
        "physics_dt",
        "physics_steps",
        "action_before",
        "action_after",
        "frame_stride_native_steps",
        "streams",
        "release_callback_completed",
    )
    if json.loads((root / "phase-clock.json").read_text()) != {k: phase[k] for k in receipt_keys}:
        raise ValueError("Recorded reset phase clock differs from retained files")
    manifest = {"schema_version": 1, "streams": rows}
    if json.loads((root / "observation.json").read_text()) != manifest:
        raise ValueError("Recorded reset phase observation manifest differs")
    if (
        phase["physics_dt"] != phase["native_physics_dt"]
        or sorted(r["camera"] for r in rows) != phase["expected_cameras"]
        or any(r["fps"] != phase["expected_fps"] for r in rows)
    ):
        raise ValueError("Recorded reset phase disagrees with native timestep/camera contract")
    # The recorded-observation decoder verifies every frame timestamp and each file size, not metadata alone.
    RecordedObservation(root, manifest)


def verify_initial_boundary(output, report, *, require_trace=True):
    """Bind the first traced state to the actual reset and retained phase."""
    boundary = report.get("initial_boundary")
    if not isinstance(boundary, dict):
        raise ValueError("Missing initial reset boundary")
    native = boundary.get("native_reset", {})
    step = boundary.get("native_step")
    if (
        type(step) is not int
        or boundary.get("action_index") != 0
        or boundary.get("end_flag") is not False
        or native.get("robot_and_camera_physics_steps") != 0
        or native.get("settling_control_actions") != 0
        or report.get("initial_trace_native_step") != step
        or not reset_phase_clock_matches(native, step, boundary.get("environment_phase"))
    ):
        raise ValueError("Initial reset/phase/trace clock differs")
    verify_reset_phase_artifacts(output, boundary.get("environment_phase"))
    if require_trace:
        rows = report.get("qualification_segments")
        trace = rows[0]["execution_trace"] if rows else report.get("execution_trace", {})
        retained = safe_path(Path(output).resolve(), trace.get("file", ""))
        path = retained.resolve(strict=True)
        if not path.is_file() or retained.is_symlink() or path.stat().st_size != trace.get("bytes"):
            raise ValueError("Initial trace artifact missing or changed")
        with path.open() as stream:
            first = json.loads(stream.readline())
        if first.get("event") != "initial" or first.get("state", {}).get("native_step") != step:
            raise ValueError("Retained initial trace origin differs from reset phase")


def validate_reset_evidence(reset, initial_score, *, before_native_step=None):
    """Shared ordinary/segmented acceptance of a measured reset boundary."""
    native = reset.get("native_reset", {})
    errors, joints = reset.get("errors", {}), reset.get("reset_errors", {})
    if (
        reset.get("passed") is not True
        or set(errors) != {"scene", "robot"}
        or not joints
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= RESET_TOLERANCE
            for v in [*errors.values(), *joints.values()]
        )
        or reset.get("scoring") != initial_score
        or type(reset.get("action_index")) is not int
        or reset["action_index"] != 0
        or reset.get("end_flag") is not False
        or "initial_task_reason" not in reset
        or "task_reason" not in reset
        or reset["task_reason"] != reset["initial_task_reason"]
        or reset.get("policy_termination_reason")
        or native.get("robot_and_camera_physics_steps") != 0
        or native.get("settling_control_actions") != 0
        or type(reset.get("before_native_step")) is not int
        or type(reset.get("after_native_step")) is not int
        or native.get("before_step_index") != reset["before_native_step"]
        or not reset_phase_clock_matches(native, reset["after_native_step"], reset.get("environment_phase"))
        or (before_native_step is not None and reset["before_native_step"] != before_native_step)
    ):
        raise ValueError("Qualification reset did not restore exact initial state/scoring")


class Segments:
    def __init__(self, env, output, seed, report, joints, frames, *, reset_readback=None):
        from embodied_studio.evaluation.records.execution_trace import native_robot_state

        self.env, self.output, self.seed, self.report = env, Path(output), seed, report
        self.joints, self.frames, self.robot_state = joints, frames, native_robot_state
        self.reset_readback = reset_readback
        self.initial_scene = self.scene()
        self.initial_robot = self.robot_reset_state()
        self.initial_joints = deepcopy(report["initial_robots"])
        self.initial_score = deepcopy(report["initial_scoring"])
        self.initial_reason = self.task_reason()
        self.initial_step = int(env.sim.sim.current_time_step_index)
        if self.initial_step != report["initial_boundary"]["native_step"]:
            raise ValueError("Physics advanced after initial reset boundary")
        self.initial_cameras = report["initial_cameras"]
        self.history_start = 0
        self.rows = []
        self.active = True
        self.start_step = self.initial_step
        self.start_cameras = self.initial_cameras
        self.root = self.output / "segments"

    def scene(self):
        # Contact caches are transient observations, not the reset state.
        return plain({k: v for k, v in self.env.read_task_state().items() if k != "contacts"})

    def task_reason(self):
        hook = getattr(self.env, "episode_termination_reason", None)
        return hook(0) if callable(hook) else None

    def robot_reset_state(self):
        roots, seen = {}, set()
        for index, asset in enumerate(self.env.robot_manager.robot_key):
            if id(asset) not in seen:
                seen.add(id(asset))
                # Root pose AND linear/angular velocities, including mobile bases.
                roots[str(index)] = plain(asset.data.root_state_w[0])
        return dict(links=plain(self.robot_state(self.env, 0)["robots"]), roots=roots)

    def archive_initial_state(self, path):
        write_json(
            path,
            dict(
                scene=self.initial_scene,
                robot=self.initial_robot,
                joints=self.initial_joints,
                scoring=self.initial_score,
            ),
        )
        return dict(file=str(path.relative_to(self.output)), bytes=path.stat().st_size)

    def close(self, phases):
        from embodied_studio.resources.runtime.runtime_config import task_reward_values

        env = self.env
        if not self.active or len(self.rows) >= MAX_SEGMENTS:
            raise ValueError("Invalid or unbounded qualification segment")
        index = len(self.rows)
        path = self.root / f"{index:02d}"
        path.mkdir(parents=True, exist_ok=False)
        if index == 0:
            initial_path = self.root / "initial-state.json"
            self.report["segment_initial_state"] = self.archive_initial_state(initial_path)
        row = dict(
            id=index,
            phases=list(phases),
            start_native_step=self.start_step,
            start_action_index=0,
            start_cameras=self.start_cameras,
        )
        self.rows.append(row)
        # Retain failed/incomplete segments too, even if later validation raises.
        self.report["qualification_segments"] = self.rows
        env.camera_manager.qualification_phase = "held"
        row["end_cameras"] = self.frames(f"segment-{index:02d}-end")
        row["scoring"] = task_reward_values(env)
        row["end_action_index"] = int(env.take_action_cnt[0])
        row["end_native_step"] = int(env.sim.sim.current_time_step_index)
        row["native_steps"] = row["end_native_step"] - row["start_native_step"]
        row["executed_actions"] = row["end_action_index"]
        row["physics_dt"] = float(env.sim.sim.get_physics_dt())
        row["control_frequency_hz"] = float(env.obs_manager.collect_freq)
        row["elapsed_simulation_seconds"] = row["native_steps"] * row["physics_dt"]
        row["terminal"] = None
        row["ended"] = bool(env.end_flag[0])
        trace = env._execution_trace.finish(0, row["executed_actions"], self.robot_state(env, 0))
        shutil.copyfile(Path(env.save_dir) / trace["file"], path / "actions.jsonl")
        trace["file"] = str((path / "actions.jsonl").relative_to(self.output))
        row["execution_trace"] = trace
        row["recordings"] = env.save_video(0, str(path / "camera.mp4"), "qualification")
        for recording in row["recordings"]:
            recording["file"] = str((path / recording["file"]).relative_to(self.output))
        history = env.camera_manager.qualification_history
        for item in history[self.history_start :]:
            item["segment_id"] = index
        row["camera_history"] = {"file": str((path / "camera-motion.json").relative_to(self.output))}
        write_json(path / "camera-motion.json", history[self.history_start :])
        row["camera_history"]["bytes"] = (path / "camera-motion.json").stat().st_size
        self.active = False
        write_json(path / "segment.json", row)
        if row["ended"]:
            row["terminal"] = lawful_terminal(env, row["scoring"])
        if row["executed_actions"] <= 0 or row["native_steps"] <= 0:
            raise ValueError("Empty qualification segment")
        write_json(path / "segment.json", row)
        return row

    def checked_reset(self, before_step, state_path, evidence, checkpoint, label):
        """Archive and check the same full reset state for either report mode.

        The caller has already finalized trace/media. Native clock origins may
        change at a world restart; record both readbacks without subtraction.
        """
        from embodied_studio.resources.runtime.runtime_config import prepare_task_scoring, task_reward_values

        env = self.env
        history = env.camera_manager.qualification_history
        evidence.update(before_native_step=before_step, passed=False)
        checkpoint()
        env.camera_manager.qualification_phase = "reset"
        env.reset(seed=[self.seed])
        if self.reset_readback is not None:
            measured = self.reset_readback()
            evidence["simulation_profile"] = measured
            self.report.setdefault("simulation_profile_reset_readbacks", []).append(measured)
            self.report["simulation_profile_after_reset"] = measured
        prepare_task_scoring(env)
        native = env.sim.sim
        current = int(native.current_time_step_index)
        reset = deepcopy(env.last_reset_report)
        evidence.update(
            after_native_step=current,
            action_index=int(env.take_action_cnt[0]),
            end_flag=bool(env.end_flag[0]),
            task_reason=self.task_reason(),
            initial_task_reason=self.initial_reason,
            policy_termination_reason=getattr(env, "policy_termination_reason", None),
            scoring=task_reward_values(env),
            native_reset=reset,
            cameras=[],
            environment_phase=retain_reset_phase(
                self.output,
                state_path,
                getattr(env, "last_recorded_environment_phase", None),
                native_dt=float(native.get_physics_dt()),
                camera_names=[f["name"] for f in self.initial_cameras],
                fps=float(env.obs_manager.collect_freq),
            ),
        )
        checkpoint()
        actual_scene, actual_robot = self.scene(), self.robot_reset_state()
        restored_joints = self.joints()
        write_json(
            state_path,
            dict(scene=actual_scene, robot=actual_robot, joints=restored_joints, scoring=evidence["scoring"]),
        )
        evidence["state"] = dict(file=str(state_path.relative_to(self.output)), bytes=state_path.stat().st_size)
        checkpoint()
        evidence["errors"] = dict(
            scene=state_error(self.initial_scene, actual_scene), robot=state_error(self.initial_robot, actual_robot)
        )
        if self.initial_joints.keys() != restored_joints.keys():
            raise ValueError("Robot identity changed during reset")
        # Per-joint reset errors, in the shape the shared validators read.
        joint_errors = {
            name: state_error(self.initial_joints[name]["positions"], restored_joints[name]["positions"])
            for name in self.initial_joints
        }
        evidence["reset_errors"] = joint_errors
        checkpoint()
        validate_reset_evidence({**evidence, "passed": True}, self.initial_score, before_native_step=before_step)
        env.camera_manager.qualification_history = history
        env.camera_manager.qualification_phase = "restored"
        cameras = self.frames(label)
        if int(native.current_time_step_index) != current:
            raise ValueError("Reset observation advanced physics")
        evidence.update(cameras=cameras, passed=True)
        checkpoint()
        self.report.update(
            restored_scoring=evidence["scoring"],
            scoring_reset_passed=True,
            reset_errors=joint_errors,
            final_reset=reset,
            restored_robots=restored_joints,
            restored_cameras=cameras,
        )
        from embodied_studio.simulation.tasks.task_state import state_summary

        self.report["restored_scene_state"] = state_summary(env.read_task_state())
        return current

    def reset_ordinary(self):
        """Final reset after the ordinary worker has retained trace and video."""
        self.report["reset_initial_state"] = self.archive_initial_state(self.output / "initial-reset-state.json")
        self.report["reset_validation"] = {}
        self.checked_reset(
            int(self.env.sim.sim.current_time_step_index),
            self.output / "reset-state.json",
            self.report["reset_validation"],
            lambda: write_json(self.output / "report.json", self.report),
            "restored",
        )

    def reset(self, *, restart):
        env = self.env
        if self.active or not self.rows:
            raise ValueError("Archive trace/media before reset")
        previous = self.rows[-1]
        history = env.camera_manager.qualification_history
        offset = len(history)
        previous["reset_after"] = {}
        current = self.checked_reset(
            previous["end_native_step"],
            self.root / f"{previous['id']:02d}" / "reset-state.json",
            previous["reset_after"],
            lambda: write_json(self.root / f"{previous['id']:02d}" / "segment.json", previous),
            f"segment-{previous['id']:02d}-restored",
        )
        for item in history[offset:]:
            item["reset_after_segment"] = previous["id"]
        if restart:
            if len(self.rows) >= MAX_SEGMENTS:
                raise ValueError("Qualification segment bound exhausted")
            self.start_step = current
            self.history_start = len(history)
            env._execution_trace.start(0, self.seed, self.robot_state(env, 0))
            env.camera_manager.qualification_phase = "initial"
            self.start_cameras = self.frames(f"segment-{len(self.rows):02d}-initial")
            self.active = True


def finish_segmented(context, controls=None):
    """Enter only after a real native terminal; at most one fresh try per phase."""
    # task_qualification imports this module.
    from embodied_studio.authoring.checks.task_qualification import (
        QUALIFICATION_VERSION,
        require_control_qualification,
    )
    from embodied_studio.simulation.tasks.task_state import state_summary

    env, report, output = context.env, context.report, context.output
    checks = list((controls or {}).get("control_checks", []))
    first = context.close(["hold"] + [c["phase"] for c in checks])
    report["qualification_version"] = QUALIFICATION_VERSION
    report["qualification_mode"] = "reset_segmented"
    report["control_attempts"] = [{**deepcopy(check), "segment_id": 0} for check in checks]
    if not first["terminal"]:
        raise ValueError("Segmented fallback requires an accounted terminal")
    if report["explicit_hold"]["executed_control_actions"] < report["explicit_hold"]["requested_control_actions"]:
        report["explicit_hold"]["termination"] = first["terminal"]
        report["explicit_hold"]["completion"] = "task_terminated"
    passed = []
    for check in checks:
        if check.get("passed"):
            if not control_reports_safe(check):
                raise ValueError(UNSAFE_CONTROL)
            passed.append({**check, "segment_id": 0})
        elif (
            check is not checks[-1]
            or not retryable_row(check)
            or not control_reports_safe(check, require_completed=False)
        ):
            raise ValueError("Control failure cannot be excused by task termination")
    roster = group_roster(env)
    report["control_roster"] = roster
    report["control_checks"] = passed
    completed = {row["phase"] for row in passed}
    for phase in required_phases(roster):
        if phase in completed:
            continue
        context.reset(restart=True)
        result = qualify_policy_controls(
            env, output / f"policy-control-segment-{len(context.rows):02d}", phases=(phase,)
        )
        attempts = result["control_checks"]
        segment = context.close([phase])
        tagged = [{**row, "segment_id": segment["id"]} for row in attempts]
        report["control_attempts"].extend(tagged)
        if (
            len(tagged) != 1
            or tagged[0]["phase"] != phase
            or not tagged[0].get("passed")
            or not control_reports_safe(tagged[0])
        ):
            raise ValueError("Fresh control phase failed or ended before measured completion: " + phase)
        passed.extend(tagged)
    report["held_robots"] = context.joints()
    report["held_scoring"] = context.rows[-1]["scoring"]
    report["held_scene_state"] = state_summary(env.read_task_state())
    report["held_cameras"] = context.rows[-1]["end_cameras"]
    context.reset(restart=False)
    report["executed_actions"] = sum(s["executed_actions"] for s in context.rows)
    report["segment_totals"] = dict(
        executed_actions=report["executed_actions"],
        native_steps=sum(s["native_steps"] for s in context.rows),
        elapsed_simulation_seconds=sum(s["elapsed_simulation_seconds"] for s in context.rows),
        count=len(context.rows),
        contiguous=False,
        reset_initialization_steps_included=False,
    )
    # No top-level execution_trace or recordings pretending to span resets.
    report["robot_operation_validation"] = ACTION_PATH_PASSED
    report["camera_qualification"] = qualify_cameras(env, report, output)
    if report["camera_qualification"]["status"] != "passed":
        raise ValueError("Segmented cameras failed qualification")
    validate_segments(report)
    verify_segment_artifacts(output, report)
    require_control_qualification(report)
    report["status"] = "passed"
    env._abort_video_writers()


def validate_segments(report):
    rows = report.get("qualification_segments", [])
    if not 1 <= len(rows) <= MAX_SEGMENTS or report.get("execution_trace") or report.get("recordings"):
        raise ValueError("Invalid segmented evidence envelope")
    expected_cameras = {r["name"] for r in report["initial_cameras"]}
    for index, row in enumerate(rows):
        count = row.get("executed_actions")
        if (
            row.get("id") != index
            or type(count) is not int
            or count <= 0
            or row.get("start_action_index") != 0
            or row.get("end_action_index") != count
            or row["native_steps"] != row["end_native_step"] - row["start_native_step"]
            or row["native_steps"] <= 0
        ):
            raise ValueError("Invalid local segment counters")
        trace = row["execution_trace"]
        if (
            not math.isfinite(row["physics_dt"])
            or row["physics_dt"] <= 0
            or not math.isfinite(row["control_frequency_hz"])
            or row["control_frequency_hz"] <= 0
            or row["elapsed_simulation_seconds"] != row["native_steps"] * row["physics_dt"]
        ):
            raise ValueError("Invalid segment simulation time")
        if (
            trace["executed_actions"] != count
            or trace["native_steps"] != row["native_steps"]
            or trace.get("no_uncommanded_steps_between_actions") is not True
        ):
            raise ValueError("Segment trace accounting differs")
        reset = row.get("reset_after", {})
        validate_reset_evidence(reset, report["initial_scoring"], before_native_step=row["end_native_step"])
        if index + 1 < len(rows) and reset["after_native_step"] != rows[index + 1]["start_native_step"]:
            raise ValueError("Reset/segment step origins disagree")
        terminal = row.get("terminal")
        if bool(row["ended"]) != bool(terminal) or (
            terminal
            and (
                terminal.get("source") not in TERMINAL_SOURCES
                or not terminal.get("reason")
                or terminal.get("end_flag") is not True
                or terminal.get("action_index") != count
                or terminal.get("scoring") != row["scoring"]
            )
        ):
            raise ValueError("Unaccounted segment stop")
        for frames in (row["start_cameras"], row["end_cameras"], reset.get("cameras", [])):
            if len(frames) != len(expected_cameras) or {f["name"] for f in frames} != expected_cameras:
                raise ValueError("Missing segment camera snapshots")
        recordings = row["recordings"]
        if len(recordings) != len(expected_cameras) or {r["camera"] for r in recordings} != expected_cameras:
            raise ValueError("Missing segment camera video")
        for recording in recordings:
            if (
                type(recording.get("frames")) is not int
                or recording["frames"] < 2
                or recording["frames"] > row["native_steps"] + 1
                or not math.isfinite(recording["fps"])
                or recording["fps"] != row["control_frequency_hz"]
            ):
                raise ValueError("Invalid segment video accounting")
    totals = report["segment_totals"]
    if (
        totals
        != dict(
            executed_actions=sum(s["executed_actions"] for s in rows),
            native_steps=sum(s["native_steps"] for s in rows),
            count=len(rows),
            elapsed_simulation_seconds=sum(s["elapsed_simulation_seconds"] for s in rows),
            contiguous=False,
            reset_initialization_steps_included=False,
        )
        or report["executed_actions"] != totals["executed_actions"]
    ):
        raise ValueError("Segment totals include reset counters or omit actions")
    hold = report["explicit_hold"]
    requested, executed = hold["requested_control_actions"], hold["executed_control_actions"]
    if not 0 < executed <= requested or executed > rows[0]["executed_actions"]:
        raise ValueError("Invalid hold accounting")
    if executed < requested and (
        hold.get("completion") != "task_terminated" or hold.get("termination") != rows[0]["terminal"]
    ):
        raise ValueError("Unexplained shortened hold")
    for check in report["control_checks"]:
        sid = check.get("segment_id")
        if type(sid) is not int or not 0 <= sid < len(rows) or check["phase"] not in rows[sid]["phases"]:
            raise ValueError("Control check lacks segment provenance")
        if not control_reports_safe(check, stream_names=[g["id"] for g in report["control_roster"]]) or (
            check.get("terminal") and check["terminal"] != rows[sid]["terminal"]
        ):
            raise ValueError(UNSAFE_CONTROL)


def verify_segment_artifacts(output, report):
    output = Path(output).resolve()
    seen = set()

    def artifact(item):
        path = safe_path(output, item["file"]).resolve()
        if str(path) in seen or not path.is_file():
            raise ValueError("Missing, duplicate or escaping segment artifact")
        seen.add(str(path))
        if path.stat().st_size != item["bytes"]:
            raise ValueError("Segment artifact size mismatch")
        return path

    initial = json.loads(artifact(report["segment_initial_state"]).read_text())
    for segment in report["qualification_segments"]:
        verify_reset_phase_artifacts(output, segment["reset_after"].get("environment_phase"))
        restored = json.loads(artifact(segment["reset_after"]["state"]).read_text())
        if restored["scoring"] != initial["scoring"] or any(
            state_error(initial[key], restored[key]) > RESET_TOLERANCE for key in ("scene", "robot", "joints")
        ):
            raise ValueError("Archived reset state differs from initial state")
        path = artifact(segment["execution_trace"])
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        if (
            len(lines) != segment["executed_actions"] + 2
            or lines[0]["event"] != "initial"
            or lines[-1]["event"] != "terminal"
        ):
            raise ValueError("Segment trace event count differs")
        previous = lines[0]["state"]["native_step"]
        if previous != segment["start_native_step"]:
            raise ValueError("Segment trace initial origin differs")
        for i, event in enumerate(lines[1:-1], 1):
            if (
                event["event"] != "executed_action"
                or event["action_index"] != i
                or event["native_step_before"] != previous
                or event["native_steps"] <= 0
                or event["after"]["native_step"] != previous + event["native_steps"]
                or (event["episode_ended"] and i != segment["executed_actions"])
            ):
                raise ValueError("Unaccounted action or action after task end")
            previous = event["after"]["native_step"]
        if (
            previous != segment["end_native_step"]
            or lines[-1]["state"]["native_step"] != previous
            or lines[-1]["executed_actions"] != segment["executed_actions"]
            or bool(lines[-2]["episode_ended"]) != segment["ended"]
        ):
            raise ValueError("Segment trace terminal differs")
        artifact(segment["camera_history"])
        for recording in segment["recordings"]:
            artifact(recording)
        for frames in (segment["start_cameras"], segment["end_cameras"], segment["reset_after"]["cameras"]):
            for frame in frames:
                if not safe_path(output, frame["file"]).is_file():
                    raise ValueError("Missing segment RGB artifact")
