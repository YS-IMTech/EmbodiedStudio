"""ARX approach/reach diagnostic against configured native scene collisions.

No grasp exemptions, teleportation, scores or policy actions. Targets are explicit
world flange poses. A successful plan must still be executed and measured.
"""

import argparse
import json
import math
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import CAMERA_RIGS, camera_rig, save_frame
from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.json_files import write_json
from embodied_studio.simulation.environment.robot_manager.robot_config.x5 import FINGER_LINKS, GRIPPER_JOINTS
from embodied_studio.simulation.geometry.collision_world import pose_matrix, wxyz_pose
from embodied_studio.simulation.physics.physics import (
    duration_steps,
    parse_physics_config,
    require_fields,
    require_number,
    require_prim,
)
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config

# The ARX X5 arm: joint1-6 and link1-6, link6 is the flange; GRIPPER_JOINTS and FINGER_LINKS are the fingers.
ARX_ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
ARX_ARM_LINKS = tuple(f"link{i}" for i in range(1, 7))


def validate_robot_plan(plan, dt):
    if isinstance(plan, dict) and "mode" in plan:
        from embodied_studio.authoring.construction.robot_layout import validate_layout_plan

        return validate_layout_plan(plan, dt)
    require_fields(
        plan,
        "schema_version robot base_pose initial_joints settle_steps max_motion_steps motions"
        + (" payload" if "payload" in plan else "")
        + (" scene_observation" if "scene_observation" in plan else ""),
        "robot plan",
    )
    if "payload" in plan:
        require_prim(plan["payload"])
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1 or plan["robot"] != "arx_x5":
        raise ValueError("This robot probe supports the ARX X5 only")
    pose_matrix(plan["base_pose"])
    require_number(dt, "dt", minimum=1e-6)
    from embodied_studio.authoring.construction.robot_layout import require_arx_initial_joints

    require_arx_initial_joints(plan["initial_joints"])
    for field in ("settle_steps", "max_motion_steps"):
        if type(plan[field]) is not int or plan[field] < 1:
            raise ValueError(f"{field} must be positive")
    if not isinstance(plan["motions"], list) or not plan["motions"]:
        raise ValueError("Provide approach motions")
    names = set()
    contact_started = False
    for motion in plan["motions"]:
        optional = " controller duration_s gripper_position_m" if "controller" in motion else ""
        require_fields(motion, "name flange_pose" + optional, "robot motion")
        if contact_started and not optional:
            raise ValueError("A changed gripper requires a new probe/robot collision cover before planned motion")
        if optional:
            contact_started = True
            if motion["controller"] != "differential_ik":
                raise ValueError("Only explicit differential_ik diagnostic control is supported")
            require_number(motion["duration_s"], "motion duration", minimum=dt)
            require_number(motion["gripper_position_m"], "gripper target", minimum=0, maximum=0.044)
            if duration_steps(motion["duration_s"], dt) > plan["max_motion_steps"]:
                raise ValueError("Diagnostic motion exceeds declared step limit")
        if not isinstance(motion["name"], str) or not motion["name"] or motion["name"] in names:
            raise ValueError("Motion names must be distinct nonempty strings")
        names.add(motion["name"])
        pose_matrix(motion["flange_pose"])
    if "scene_observation" in plan:
        from embodied_studio.authoring.checks.robot.robot_scene import validate_observation

        validate_observation(plan)
    return plan


def run_layout(args, plan):
    """Load real articulation presets and a candidate in an isolated native process."""
    from isaaclab.app import AppLauncher

    from embodied_studio.authoring.construction.robot_layout import verify_layout_result
    from embodied_studio.simulation.environment.camera_manager.capture.render_sync import add_zero_delay_kit_args

    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    asset = args.asset.resolve(strict=True)
    report = {
        "status": "starting",
        "mode": "layout_only",
        "task_acceptance": False,
        "robot_operation_validation": "not_run",
        "physics_steps": 0,
        "plan": plan,
        "dt": args.dt,
        "state_writes_after_initialization": False,
        "scope": "Real preset robot/controller loading and layout camera only; "
        "no reach, motion, contact or score validation",
        "limitations": [
            "The preview camera is for construction review; final task cameras must still be loaded and checked",
            "Initial contact, reach and task operations are not validated by this layout preview",
            "Final Task Setting must retain these mounting poses or obtain a new layout review",
        ],
    }
    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    try:
        from isaaclab.assets import Articulation
        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.usd
        from PIL import Image
        from pxr import UsdUtils
        import torch

        from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import (
            configure_native_collisions,
            get_robot_config as r1pro_config,
        )
        from embodied_studio.simulation.environment.robot_manager.robot_config.x5 import get_robot_config as arx_config
        from embodied_studio.simulation.physics.simulation_settings import (
            inspect_simulation_settings,
            simulation_config,
        )

        if not args.enable_cameras or not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Enable cameras and load the configured scene")
        stage = omni.usd.get_context().get_stage()
        config = parse_physics_config((asset.parent / "physics.yml").read_text())
        sim = sim_utils.SimulationContext(simulation_config(config, dt=args.dt, device=args.device))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        robots = {}
        presets = {}
        for item in plan["robots"]:
            preset = item["preset"]
            cfg = r1pro_config() if preset == "r1pro" else arx_config()
            cfg.prim_path = f"/World/ConstructionLayout/{item['name']}"
            if stage.GetPrimAtPath(cfg.prim_path).IsValid():
                raise ValueError("Robot preview path already exists in delivered scene")
            cfg.init_state.pos = tuple(item["base_pose"][:3])
            cfg.init_state.rot = tuple(item["base_pose"][3:])
            if "initial_joints" in item:
                cfg.init_state.joint_pos = dict(item["initial_joints"])
            robots[item["name"]] = Articulation(cfg)
            if preset == "r1pro":
                definition = Path(cfg.spawn.usd_path).parent.parent / "r1pro.yaml"
                configure_native_collisions(stage, cfg.prim_path, definition)
            presets[item["name"]] = {
                "prim_path": cfg.prim_path,
                "base_pose": item["base_pose"],
                "initial_joints": dict(cfg.init_state.joint_pos),
            }
            source = Path(cfg.spawn.usd_path).resolve(strict=True)
            _, _, unresolved = UsdUtils.ComputeAllDependencies(str(source))
            if unresolved:
                raise ValueError(f"Unresolved robot resources: {unresolved}")
        report["presets"] = presets
        camera = camera_rig("layout", "/World/ConstructionLayout/Light", "/World/ConstructionLayout/Camera")
        sim.reset()
        # The preset joint initialization is explicit and occurs once, before
        # the observed interval. No delivered object or robot state is changed
        # during that interval; there are no physics steps or action commands.
        for robot in robots.values():
            robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
            robot.set_joint_position_target(robot.data.default_joint_pos)
            robot.write_data_to_sim()
            robot.update(0.0)
            target = robot.data.default_joint_pos
            limits = robot.data.joint_pos_limits
            if (target < limits[:, :, 0]).any() or (target > limits[:, :, 1]).any():
                raise ValueError("Preset initial joints outside actual limits")
        report["initialization"] = {
            "preset_joint_state_written_once": True,
            "simulation_step_after_reset": int(sim.current_time_step_index),
        }
        camera.set_world_poses_from_view(
            torch.tensor([args.eye], device=sim.device), torch.tensor([args.target], device=sim.device)
        )

        def state():
            return {
                name: {
                    "joint_names": robot.joint_names,
                    "positions": robot.data.joint_pos[0].detach().cpu().tolist(),
                    "root_pose": robot.data.root_state_w[0, :7].detach().cpu().tolist(),
                    "actuators": sorted(robot.actuators),
                }
                for name, robot in robots.items()
            }

        def frame(name):
            for _ in range(16):
                sim.render()
                camera.update(args.dt, force_recompute=True)
            pixels = camera.data.output["rgb"][0].detach().cpu().numpy()[:, :, :3]
            size = CAMERA_RIGS["layout"]["camera"]
            if (
                pixels.shape != (size["height"], size["width"], 3)
                or not np.isfinite(pixels).all()
                or pixels.max() == pixels.min()
            ):
                raise ValueError("Native layout camera failed to produce a nonempty RGB image")
            Image.fromarray(pixels.astype(np.uint8), "RGB").save(output / name)

        report["capture_step_before"] = int(sim.current_time_step_index)
        report["initial_robots"] = state()
        frame("initial.png")
        frame("final.png")
        report["final_robots"] = state()
        report["capture_step_after"] = int(sim.current_time_step_index)
        report["status"] = "observed"
        verify_layout_result(report)
        from embodied_studio.simulation.scene_view import export_static

        report["scene_view"] = export_static(stage, output / "_scene3d", robots=robots.values())
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        finish_worker(app, output, report, "observed")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--eye", nargs=3, type=float, required=True)
    parser.add_argument("--target", nargs=3, type=float, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    plan = validate_robot_plan(json.loads(args.plan.read_text()), args.dt)
    if plan.get("mode") == "layout_only":
        return run_layout(args, plan)
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    asset = args.asset.resolve(strict=True)
    report = {
        "status": "starting",
        "task_acceptance": False,
        "plan": plan,
        "dt": args.dt,
        "phases": [],
        "pose_or_joint_state_writes_after_reset": False,
        "gripper_commands": "explicit finite-force joint targets"
        if any("controller" in m for m in plan["motions"])
        else "initial opening held",
        "scope": (
            "Single ARX reach/contact diagnostic; explicit differential IK has no collision avoidance; "
            "no attachments or task qualification"
        ),
    }
    app = AppLauncher(args).app
    samples = None
    try:
        from isaaclab.assets import Articulation
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import Usd, UsdPhysics, UsdUtils
        import torch

        from embodied_studio.policies.planning.curobo_planner import CuroboPlanner
        from embodied_studio.policies.planning.eef_planner import plan_near_equivalent, urdf_joint_bounds
        from embodied_studio.simulation.environment.paths import ROBOTS_PATH
        from embodied_studio.simulation.environment.robot_manager.robot_config.x5 import get_robot_config
        from embodied_studio.simulation.geometry.collision_world import collision_snapshot, install_collision_snapshot
        from embodied_studio.simulation.geometry.robot_collision import verify_cover_kinematics

        if not args.enable_cameras or not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Enable native cameras and load configured scene")
        stage = omni.usd.get_context().get_stage()
        config = parse_physics_config((asset.parent / "physics.yml").read_text())
        sim = sim_utils.SimulationContext(simulation_config(config, dt=args.dt, device=args.device))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        cfg = get_robot_config()
        cfg.prim_path = "/World/Robot"
        cfg.spawn.activate_contact_sensors = True
        cfg.init_state.pos = tuple(plan["base_pose"][:3])
        cfg.init_state.rot = tuple(plan["base_pose"][3:])
        cfg.init_state.joint_pos = dict(plan["initial_joints"])
        robot = Articulation(cfg)
        payload_view = None
        payload_contacts = []
        if "payload" in plan:
            payload_contacts = [
                ContactSensor(
                    ContactSensorCfg(
                        prim_path=f"/World/Robot/{link}",
                        filter_prim_paths_expr=[plan["payload"]],
                        update_period=0,
                        history_length=1,
                    )
                )
                for link in FINGER_LINKS
            ]
        sensors = [
            ContactSensor(ContactSensorCfg(prim_path=f"/World/Robot/{link}", update_period=0, history_length=1))
            for link in ARX_ARM_LINKS + FINGER_LINKS
        ]
        camera = camera_rig("robot", "/World/ReachLight", "/World/ReachCamera")
        sim.reset()
        camera.set_world_poses_from_view(
            torch.tensor([args.eye], device=sim.device), torch.tensor([args.target], device=sim.device)
        )
        view = tensors.create_simulation_view("torch")
        view.set_subspace_roots("/")
        bodies = {
            str(p.GetPath()): view.create_rigid_body_view(str(p.GetPath()))
            for p in Usd.PrimRange(stage.GetPrimAtPath("/Scene"))
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        if any(v.count != 1 for v in bodies.values()):
            raise ValueError("One instance per scene body required")
        if "payload" in plan:
            from embodied_studio.authoring.checks.robot.robot_payload import prepare_payload

            payload_view, payload_geometry = prepare_payload(stage, view, config, plan["payload"])
            report["payload"] = {
                "path": plan["payload"],
                "dynamic": True,
                "no_joints": True,
                "collision_vertices_local_m": payload_geometry["vertices"],
                "collision_spheres_local_m": payload_geometry["spheres"],
            }
        deformable = None
        robot_node_contacts = None
        if "scene_observation" in plan:
            from embodied_studio.authoring.checks.robot.robot_scene import prepare_observer

            deformable, kind = prepare_observer(view, stage, config, plan, args.dt)
            report.update(deformable.metadata())
            report.update(
                deformable_kind=kind,
                scene_observation=plan["scene_observation"],
                initial=deformable.sample(0),
                node_writes_after_reset=False,
                object_pose_writes_after_reset=False,
                attachments=False,
                force_observation_scope=(
                    "Native rigid-contact tensor readings; this backend does not expose all "
                    "deformable reactions through those readings. Use node-contact coverage "
                    "and actual held/released behavior for soft interactions."
                ),
            )
            if plan["scene_observation"].get("penetration_links"):
                from embodied_studio.authoring.checks.robot.robot_scene import RobotNodeContactObserver

                robot_node_contacts = RobotNodeContactObserver(
                    stage, robot, plan["scene_observation"], deformable.collision_positions
                )
                report["robot_node_contacts"] = robot_node_contacts.metadata()
                report["initial"]["node_penetration"] = robot_node_contacts.sample(deformable.collision_positions)
        joint_ids = [robot.joint_names.index(name) for name in ARX_ARM_JOINTS]
        index = robot.body_names.index(ARX_ARM_LINKS[-1])
        target = robot.data.default_joint_pos.clone()
        if (target < robot.data.joint_pos_limits[:, :, 0]).any() or (
            target > robot.data.joint_pos_limits[:, :, 1]
        ).any():
            raise ValueError("Initial joints outside actual robot limits")
        _, _, unresolved = UsdUtils.ComputeAllDependencies(str(cfg.spawn.usd_path))
        if unresolved:
            raise ValueError(f"Unresolved robot resources: {unresolved}")
        from embodied_studio.policies.planning.native.curobo_compat import load_robot_planner_config

        planner_path = Path(ROBOTS_PATH) / "x5/curobo_tmp.yml"
        bias = load_robot_planner_config(planner_path)["planner"]["frame_bias"]
        samples = (output / "samples.jsonl").open("w")
        tick = 0

        def step(phase):
            nonlocal tick
            robot.set_joint_position_target(target)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(args.dt)
            tick += 1
            forces = []
            for s in sensors:
                s.update(args.dt, force_recompute=True)
                forces.append(float(torch.linalg.norm(s.data.net_forces_w[0], dim=-1).max()))
            row = {
                "step": tick,
                "phase": phase,
                "joint_positions": robot.data.joint_pos[0].cpu().tolist(),
                "flange_pose": robot.data.body_state_w[0, index, :7].cpu().tolist(),
                "link_net_contact_force_n": forces,
            }
            if deformable is not None:
                row.update(deformable.sample(tick))
            if robot_node_contacts is not None:
                row["node_penetration"] = robot_node_contacts.sample(deformable.collision_positions)
            if not np.isfinite(row["joint_positions"] + row["flange_pose"] + forces).all():
                raise ValueError("Nonfinite native robot state")
            if payload_view is not None:
                for sensor in payload_contacts:
                    sensor.update(args.dt, force_recompute=True)
                row["payload_state_xyzw"] = (
                    torch.cat((payload_view.get_transforms()[0], payload_view.get_velocities()[0])).cpu().tolist()
                )
                row["finger_payload_force_n"] = [
                    float(torch.linalg.norm(sensor.data.force_matrix_w)) for sensor in payload_contacts
                ]
                if not np.isfinite(row["payload_state_xyzw"] + row["finger_payload_force_n"]).all():
                    raise ValueError("Nonfinite native payload/contact observations")
            samples.write(json.dumps(row, allow_nan=False) + "\n")
            return row

        def frame(name):
            save_frame(sim, camera, args.dt, output / name, renders=16)

        def snapshot():
            poses = {}
            for path, v in bodies.items():
                tf = v.get_transforms()[0].cpu().tolist()
                poses[path] = wxyz_pose(tf)
            return collision_snapshot(stage, "/Scene", plan["base_pose"], bias, body_poses=poses)

        for _ in range(plan["settle_steps"]):
            step(-1)
        frame("initial.png")
        snap = snapshot()
        write_json(output / "collision-initial.json", snap)
        if not snap["ready"] and any("controller" not in m for m in plan["motions"]):
            raise ValueError(f"Incomplete collision geometry: {snap['issues']}")
        report["scene_collision_snapshot"] = {
            "ready": snap["ready"],
            "issues": snap["issues"],
            "scope": "Required for CuRobo; explicit differential IK does not provide collision avoidance",
        }
        robot_poses = {
            f"/World/Robot/{name}": robot.data.body_state_w[0, i, :7].cpu().tolist()
            for i, name in enumerate(robot.body_names)
        }
        robot_snapshot = collision_snapshot(
            stage, "/World/Robot", [0, 0, 0, 1, 0, 0, 0], [0, 0, 0], body_poses=robot_poses
        )
        write_json(output / "robot-collision-native.json", robot_snapshot)
        planner = None
        if any("controller" not in m for m in plan["motions"]):
            held_joints = {
                name: float(robot.data.joint_pos[0, robot.joint_names.index(name)]) for name in GRIPPER_JOINTS
            }
            planner = CuroboPlanner(
                robot_origin_pose=[0, 0, 0, 1, 0, 0, 0],
                active_joints_name=list(ARX_ARM_JOINTS),
                dt=args.dt,
                yml_path=str(planner_path),
                scene_model=snap["scene_model"],
                native_robot_geometry=(robot_snapshot, robot_poses),
                held_joints=held_joints,
                num_trajopt_seeds=1,
                native_fixed_base=robot.is_fixed_base,
                native_root_link=robot.body_names[0],
            )
            report["fixed_root_world_filter"] = planner.fixed_root_world_filter
            report["trajectory_seeds_per_attempt"] = planner.num_trajopt_seeds
            report["robot_cover_kinematics"] = verify_cover_kinematics(
                planner,
                planner.robot_geometry,
                robot_poses,
                plan["base_pose"],
                robot.data.joint_pos[0, joint_ids].cpu().tolist(),
            )
            write_json(output / "robot-collision-cover.json", planner.robot_geometry)
            urdf = Path(planner.robot_cfg["robot_cfg"]["kinematics"]["urdf_path"])
            bounds, joint_types = urdf_joint_bounds(
                urdf, ARX_ARM_JOINTS, robot.data.soft_joint_pos_limits[0, joint_ids].cpu().tolist()
            )
            report["planner_source"] = {
                "yaml_path": str(planner_path),
                "frame_bias_m": bias,
                "resolved_robot_config": planner.robot_cfg,
            }
        for phase, motion in enumerate(plan["motions"]):
            if motion.get("controller") == "differential_ik":
                from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

                controller = DifferentialIKController(
                    DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
                    num_envs=1,
                    device=sim.device,
                )
                controller.set_command(torch.tensor([motion["flange_pose"]], device=sim.device))
                count = duration_steps(motion["duration_s"], args.dt)
                peak = [0.0] * len(sensors)
                for _ in range(count):
                    q = robot.data.joint_pos[:, joint_ids]
                    jacobian = robot.root_physx_view.get_jacobians()[:, index - 1, :, joint_ids]
                    desired = controller.compute(
                        robot.data.body_pos_w[:, index], robot.data.body_quat_w[:, index], jacobian, q
                    )
                    # Rate-limit the command, not the tracking error. Limiting
                    # against measured q would shrink actuator effort with dt
                    # and make an unchanged physical controller four times
                    # weaker at 960 Hz than 240 Hz.
                    commanded = target[:, joint_ids]
                    desired = commanded + (desired - commanded).clamp(-5 * args.dt, 5 * args.dt)
                    limits = robot.data.soft_joint_pos_limits[:, joint_ids]
                    target[:, joint_ids] = desired.clamp(limits[:, :, 0], limits[:, :, 1])
                    for finger in GRIPPER_JOINTS:
                        target[:, robot.joint_names.index(finger)] = motion["gripper_position_m"]
                    row = step(phase)
                    peak = [max(a, b) for a, b in zip(peak, row["link_net_contact_force_n"])]
                for _ in range(plan["settle_steps"]):
                    row = step(phase)
                    peak = [max(a, b) for a, b in zip(peak, row["link_net_contact_force_n"])]
                report["phases"].append(
                    dict(
                        name=motion["name"],
                        requested_flange_pose=motion["flange_pose"],
                        executed=True,
                        planned_steps=count,
                        planning_advanced_physics=False,
                        controller="differential_ik",
                        collision_avoidance=False,
                        peak_link_net_contact_force_n=peak,
                    )
                )
                frame(f"phase-{phase:02}.png")
                continue
            snap = snapshot()
            write_json(output / f"collision-{phase:02}.json", snap)
            install_collision_snapshot(planner, snap)
            before = sim.current_time_step_index
            current = robot.data.joint_pos[0, joint_ids].cpu().tolist()
            result, event = plan_near_equivalent(
                planner, current, motion["flange_pose"], plan["base_pose"], bounds, joint_types
            )
            if before != sim.current_time_step_index:
                raise ValueError("Planning advanced physics")
            record = {
                "name": motion["name"],
                "requested_flange_pose": motion["flange_pose"],
                "planning": event,
                "executed": False,
                "planning_advanced_physics": False,
            }
            if result.get("status") == "Success":
                trajectory = np.asarray(result["position"])
                if trajectory.ndim != 2 or trajectory.shape[1] != 6 or not np.isfinite(trajectory).all():
                    raise ValueError("Invalid planner trajectory")
                if len(trajectory) > plan["max_motion_steps"]:
                    record["reason"] = "motion_step_limit"
                    record["planned_steps"] = len(trajectory)
                else:
                    peak = [0.0] * len(sensors)
                    for q in trajectory:
                        target[:, joint_ids] = torch.as_tensor(q, device=sim.device, dtype=target.dtype)
                        row = step(phase)
                        peak = [max(a, b) for a, b in zip(peak, row["link_net_contact_force_n"])]
                    for _ in range(plan["settle_steps"]):
                        row = step(phase)
                        peak = [max(a, b) for a, b in zip(peak, row["link_net_contact_force_n"])]
                    measured = robot.data.body_state_w[0, index, :7].cpu().tolist()
                    expected = motion["flange_pose"]
                    dot = abs(
                        float(
                            np.dot(measured[3:], expected[3:])
                            / (np.linalg.norm(measured[3:]) * np.linalg.norm(expected[3:]))
                        )
                    )
                    record.update(
                        executed=True,
                        planned_steps=len(trajectory),
                        actual_flange_pose=measured,
                        position_error_m=float(np.linalg.norm(np.array(measured[:3]) - expected[:3])),
                        orientation_error_rad=2 * math.acos(min(1, dot)),
                        peak_link_net_contact_force_n=peak,
                    )
            else:
                record["reason"] = "planning_failed"
            report["phases"].append(record)
            frame(f"phase-{phase:02}.png")
        frame("final.png")
        if deformable is not None:
            report["node_motion_windows"] = deformable.finish(output)
        report.update(
            status="observed",
            physics_steps=tick,
            simulation_seconds=tick * args.dt,
            limitations=[
                "Geometry frozen during each planned segment; moving obstacles need execution checks",
                "Net link force can cancel opposing contacts; not a complete penetration certificate",
                "Current robot sphere approximation and single-arm scope retained",
            ],
        )
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        # finish_worker exits the process without flushing open files.
        if samples is not None:
            samples.close()
        finish_worker(app, output, report, "observed")


if __name__ == "__main__":
    main()
