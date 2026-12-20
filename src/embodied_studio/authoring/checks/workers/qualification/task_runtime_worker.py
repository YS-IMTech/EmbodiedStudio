"""Qualify a review through native loading and the production policy action path.

No model inference, task-success claim or user confirmation is performed.
"""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import traceback

from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.physics.physics import positive


def expected_hold_native_steps(actions, *, physics_dt, control_frequency_hz):
    """Check measured progress against declared cadence, independently of batching."""
    if type(actions) is not int or actions < 0:
        raise ValueError("Executed actions must be a nonnegative integer")
    positive(physics_dt, "Hold physics timestep")
    positive(control_frequency_hz, "Hold control frequency")
    steps_per_action = 1.0 / (physics_dt * control_frequency_hz)
    nearest = round(steps_per_action)
    if nearest < 1 or not math.isclose(steps_per_action, nearest, rel_tol=1e-9):
        raise ValueError("Control actions must span a whole number of physics steps")
    return actions * nearest


def profile_reset_readback(env, spec):
    """Measure current attributes after reset without writing or stepping physics."""
    from pxr import PhysxSchema, UsdPhysics

    native = env.sim.sim
    before = int(native.current_time_step_index)
    stage = env.authored_scene.stage
    readback = {
        str(prim.GetPath()): PhysxSchema.PhysxArticulationAPI(prim).GetSleepThresholdAttr().Get()
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    }
    if set(readback) != set(spec["articulation_paths"]) or any(
        value != spec["sleep_threshold"] for value in readback.values()
    ):
        raise ValueError("Saved simulation profile did not survive reset")
    if int(native.current_time_step_index) != before:
        raise ValueError("Simulation profile readback advanced physics")
    return {
        "sleep_thresholds": readback,
        "added_physics_steps": 0,
        "native_step": before,
        "scope": "Read-only effective native USD attributes after reset",
    }


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.enable_cameras or args.steps < 1:
        raise ValueError("Enable cameras and select a positive explicit hold duration")
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "task_acceptance": False,
        "robot_operation_validation": "not_run",
        "scope": "Independent package loading, native policy controls, calibrated cameras, recording and reset",
    }
    from embodied_studio.simulation.environment.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    env = None
    try:
        import numpy as np
        from omegaconf import OmegaConf
        from PIL import Image
        import torch

        from embodied_studio.resources.runtime.runtime_config import (
            assemble_environment,
            prepare_task_scoring,
            task_reward_values,
        )
        from embodied_studio.simulation.environment.env_config import process_config
        from embodied_studio.simulation.environment.io.load_file import load_yaml
        from embodied_studio.simulation.tasks.frozen_task import FrozenPhysicsTask
        from embodied_studio.tasks.core import active_task, inspect_task, load_fixed_task_class

        package = active_task()
        manifest = inspect_task(package)
        from embodied_studio.simulation.simulation_profiles import (
            READBACK_FILE,
            REPORT_ENV,
            package_profile,
            validate_readback,
        )

        saved_profile = package_profile(package)
        if saved_profile is not None:
            os.environ[REPORT_ENV] = str(output / READBACK_FILE)
        eval_cfg = load_yaml(str(package / "env_cfg" / (manifest["environment"] + ".yml")))
        eval_cfg.update(
            task_name=manifest["task_name"],
            num_envs=1,
            seed=manifest["seed"],
            config_name=manifest["environment"],
        )
        config = assemble_environment(eval_cfg, device=args.device)
        config.sim.scene.num_envs = 1
        config.sim.seed = [manifest["seed"]]
        config, _ = process_config(config, manifest["task_name"])
        OmegaConf.update(
            config, "camera.default_frequency", eval_cfg.get("observation", {}).get("collect_freq", 0), force_add=True
        )
        _, cls = load_fixed_task_class(package, manifest["task_name"])
        if not issubclass(cls, FrozenPhysicsTask):
            raise ValueError("Authored tasks must use the shared FrozenPhysicsTask bridge")
        from embodied_studio.evaluation.records.execution_trace import native_robot_state
        from embodied_studio.evaluation.runner.eval_env import create_eval_env
        from embodied_studio.simulation.tasks.task_state import state_summary

        env = create_eval_env(config, app, runtime_check=True)
        env.reset(seed=[manifest["seed"]])
        if saved_profile is not None:
            report["simulation_profile"] = validate_readback(
                json.loads((output / READBACK_FILE).read_text()), saved_profile
            )
            report["simulation_profile_initial_reset"] = profile_reset_readback(env, saved_profile)
        report["visual_materials"] = env.visual_material_report
        report["static_collision_surfaces"] = env.static_collision_report
        prepare_task_scoring(env)
        report["initial_scoring"] = task_reward_values(env)
        from embodied_studio.authoring.checks.qualification.qualification_segments import (
            retain_reset_phase,
            verify_initial_boundary,
        )

        native = env.sim.sim
        initial_dir = output / "initial-reset"
        initial_dir.mkdir()
        report["initial_boundary"] = dict(
            native_reset=deepcopy(env.last_reset_report),
            native_step=int(native.current_time_step_index),
            action_index=int(env.take_action_cnt[0]),
            end_flag=bool(env.end_flag[0]),
            environment_phase=retain_reset_phase(
                output,
                initial_dir / "state.json",
                getattr(env, "last_recorded_environment_phase", None),
                native_dt=float(native.get_physics_dt()),
                camera_names=list(env.camera_manager.camera_names[0]),
                fps=float(env.obs_manager.collect_freq),
            ),
        )
        from embodied_studio.simulation.scene_view import export_static

        report["scene_view"] = export_static(
            env.authored_scene.stage,
            output / "_scene3d",
            robots=env.robot_manager.robot_key,
            authored=env.authored_scene,
        )
        report["initial_scene_state"] = state_summary(env.read_task_state())
        report["resolved_config"] = OmegaConf.to_container(config, resolve=True)
        if not env.robot_manager.robot_key or not env.camera_manager.camera_names:
            raise ValueError("The task must actually load its robot and cameras")

        def joints():
            result = {}
            seen = set()
            for arm_index, (robot, entity) in enumerate(zip(env.robot_manager.robot_list, env.robot_manager.robot_key)):
                if id(entity) in seen:
                    continue
                seen.add(id(entity))
                values = entity.data.joint_pos.detach().cpu().numpy()
                if values.size == 0 or not np.isfinite(values).all():
                    raise ValueError("Robot joint state is absent or nonfinite")
                if not entity.actuators:
                    raise ValueError("Robot actuators were not initialized")
                result[robot.arm_name] = {
                    "joint_names": entity.joint_names,
                    "positions": values.tolist(),
                    "root_pose": entity.data.root_state_w[0, :7].detach().cpu().tolist(),
                    "actuators": sorted(entity.actuators),
                    "embodiment_id": env.robot_manager.group_for_arm[arm_index].identity,
                }
            return result

        def frames(label):
            before = native.current_time_step_index
            data = env.get_obs()
            files = []
            if not data.get("state") or not data.get("instruction"):
                raise ValueError("Evaluation observation must include robot state and instruction")
            for index, (name, camera) in enumerate(data["vision"].items()):
                pixels = np.asarray(camera["color"])
                if pixels.ndim != 3 or pixels.shape[-1] < 3 or not np.isfinite(pixels).all():
                    raise ValueError(f"Invalid native RGB frame for camera {name}")
                pixels = pixels[..., :3]
                if np.issubdtype(pixels.dtype, np.floating):
                    pixels = np.clip(pixels * 255, 0, 255)
                filename = f"{label}-camera-{index}.png"
                Image.fromarray(pixels.astype(np.uint8), "RGB").save(output / filename)
                files.append(
                    {
                        "name": name,
                        "file": filename,
                        "shape": list(pixels.shape),
                        "range": [float(pixels.min()), float(pixels.max())],
                        "native_mount": next(
                            (item for item in env.camera_manager.last_native_sync[0] if item["name"] == name), None
                        ),
                    }
                )
            if not files or native.current_time_step_index != before:
                raise ValueError("Camera reads must produce frames without advancing physics")
            return files

        initial = joints()
        report["initial_robots"] = initial
        from embodied_studio.authoring.construction.robot_layout import verify_loaded_layout

        construction = json.loads((package / "construction.json").read_text())
        report["reviewed_robot_layout"] = verify_loaded_layout(construction.get("robot_layout"), initial)
        trace = env._execution_trace
        initial_trace_state = native_robot_state(env, 0)
        report["initial_trace_native_step"] = initial_trace_state["native_step"]
        verify_initial_boundary(output, report, require_trace=False)
        trace.start(0, int(manifest["seed"]), initial_trace_state)
        env.camera_manager.qualification_history = []
        env.camera_manager.qualification_phase = "initial"
        report["initial_cameras"] = frames("initial")
        from embodied_studio.authoring.checks.qualification.qualification_segments import Segments, finish_segmented

        segments = Segments(
            env,
            output,
            int(manifest["seed"]),
            report,
            joints,
            frames,
            reset_readback=(lambda: profile_reset_readback(env, saved_profile)) if saved_profile is not None else None,
        )
        env.camera_manager.qualification_phase = "hold"
        before = native.current_time_step_index
        action = {}
        for robot in env.robot_manager.robot_list:
            if robot.type != "target":
                continue
            action[env.robot_manager.process_name(robot.arm_name)] = env.robot_manager.get_joint(
                robot, env_idx_list=[0]
            )[0]
            values = env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0]
            if robot.ee_type == "gripper":
                lo, hi = robot.gripper_scale
                opening = (float(values[0]) - lo) / (hi - lo)
                if robot.gripper_move["sign"] != 1:
                    opening = 1 - opening
                values = [opening]
            action[env.robot_manager.process_name(robot.gripper_name)] = values
        groups = env.robot_manager.embodiment_groups
        native_execution = len(groups) > 1 or any(group.preset == "r1pro" for group in groups)
        for _ in range(args.steps):
            if native_execution:
                for entity in {id(entity): entity for entity in env.robot_manager.robot_key}.values():
                    entity.set_joint_velocity_target(torch.zeros_like(entity.data.joint_vel_target))
                env.step_native_targets({"tool": "wait", "scope": "runtime_load_check"})
            else:
                env.take_action(action)
            env.get_obs()
            if env.end_flag[0]:
                break
        native_steps = native.current_time_step_index - before
        executed = env.take_action_cnt[0]
        expected = expected_hold_native_steps(
            executed, physics_dt=config.sim.dt, control_frequency_hz=env.obs_manager.collect_freq
        )
        report["explicit_hold"] = {
            "requested_control_actions": args.steps,
            "executed_control_actions": executed,
            "native_steps": native_steps,
            "elapsed_simulation_seconds": native_steps * native.get_physics_dt(),
            "physics_dt": native.get_physics_dt(),
            "decimation": config.sim.decimation,
            "execution_path": "EvalEnv.step_native_targets" if native_execution else "EvalEnv.take_action",
        }
        if native_steps != expected:
            raise ValueError("Explicit hold did not advance the expected native steps")
        if env.end_flag[0]:
            finish_segmented(segments)
            return
        if executed != args.steps:
            raise ValueError("Explicit hold stopped without a native terminal")
        from embodied_studio.authoring.checks.qualification.policy_control_check import (
            ACTION_PATH_PASSED,
            qualify_policy_controls,
        )
        from embodied_studio.authoring.checks.task_qualification import QUALIFICATION_VERSION

        controls = qualify_policy_controls(env, output / "policy-control")
        if env.end_flag[0]:
            finish_segmented(segments, controls)
            return
        report["control_checks"] = controls["control_checks"]
        report["control_roster"] = controls["group_roster"]
        controls_passed = bool(controls["control_checks"]) and all(
            item["passed"] for item in controls["control_checks"]
        )
        report["robot_operation_validation"] = (
            ACTION_PATH_PASSED if controls_passed else "model_free_policy_action_path_failed"
        )
        report["qualification_version"] = QUALIFICATION_VERSION
        executed = int(env.take_action_cnt[0])
        report["executed_actions"] = executed
        report["held_robots"] = joints()
        report["held_scoring"] = task_reward_values(env)
        report["held_scene_state"] = state_summary(env.read_task_state())
        env.camera_manager.qualification_phase = "held"
        report["held_cameras"] = frames("held")
        recording_dir = output / "recordings"
        recording_dir.mkdir()
        report["recordings"] = env.save_video(0, str(recording_dir / "runtime-hold.mp4"), "check")
        for item in report["recordings"]:
            item["file"] = "recordings/" + item["file"]
        report["execution_trace"] = trace.finish(0, executed, native_robot_state(env, 0))
        source_trace = Path(env.save_dir) / report["execution_trace"]["file"]
        shutil.copyfile(source_trace, output / "actions.jsonl")
        report["execution_trace"]["file"] = "actions.jsonl"
        if not report["recordings"] or any(not (output / item["file"]).is_file() for item in report["recordings"]):
            raise ValueError("Evaluation recording path did not produce video artifacts")
        segments.reset_ordinary()
        from embodied_studio.authoring.checks.qualification.camera_checks import qualify_cameras

        report["camera_qualification"] = qualify_cameras(env, report, output)
        from embodied_studio.authoring.checks.task_qualification import require_control_qualification

        require_control_qualification(report)
        report["status"] = "passed"
        env._abort_video_writers()
    except BaseException as error:
        # Policy infrastructure failures deliberately inherit BaseException.
        # Retain their diagnosis instead of leaving a misleading "starting"
        # receipt when a dependency or the host launch environment is absent.
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        if hasattr(env, "camera_manager"):
            report["camera_failure_evidence"] = {
                "last_native_sync": env.camera_manager.last_native_sync,
                "last_capture_retries": getattr(env.camera_manager, "last_capture_retries", []),
            }
        from embodied_studio.authoring.construction.robot_layout import LAYOUT_REVIEW_RECOVERY, LayoutReviewRequired

        if isinstance(error, LayoutReviewRequired):
            report["recovery"] = dict(LAYOUT_REVIEW_RECOVERY)
        traceback.print_exc()
    finally:
        finish_worker(app, output, report, "passed")


if __name__ == "__main__":
    main()
