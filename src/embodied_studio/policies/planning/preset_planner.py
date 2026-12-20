"""Preset robot geometry with the native support elevation and explicit overrides."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
import gc
import json
from pathlib import Path

import numpy as np

from embodied_studio.simulation.geometry.collision_world import pose_matrix


def basic_planning_world(value):
    """Validate optional world-frame cuboids/spheres supplied in task.yml."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) - {"cuboid", "sphere"}:
        raise ValueError("planning_world supports declared static cuboids and spheres")
    result = {}
    for kind, entries in value.items():
        if not isinstance(entries, Mapping):
            raise ValueError("Name the planning_world primitives")
        result[kind] = {}
        for name, entry in entries.items():
            fields = {"pose", "dims" if kind == "cuboid" else "radius"}
            if not isinstance(name, str) or not name or not isinstance(entry, Mapping) or set(entry) != fields:
                raise ValueError("Planning primitives require a name, pose and dims/radius")
            pose = list(entry["pose"])
            pose_matrix(pose)
            item = {"pose": [float(v) for v in pose]}
            if kind == "cuboid":
                dims = entry["dims"]
                if not isinstance(dims, Sequence) or len(dims) != 3:
                    raise ValueError("Planning cuboid dims require three positive metres")
                item["dims"] = [float(v) for v in dims]
                sizes = item["dims"]
            else:
                item["radius"] = float(entry["radius"])
                sizes = [item["radius"]]
            if not np.isfinite(sizes).all() or min(sizes) <= 0:
                raise ValueError("Planning primitive dimensions must be finite and positive")
            result[kind][name] = item
    return result


def world_in_planner_frame(world, base_pose, frame_bias):
    """Apply the same world -> robot base -> bias transform as EEF targets."""
    from embodied_studio.simulation.geometry.rotations import quat_conjugate, quat_multiply

    base = pose_matrix(base_pose)
    bias = np.asarray(frame_bias, dtype=float)
    if bias.shape != (3,) or not np.isfinite(bias).all():
        raise ValueError("Invalid preset planner frame bias")
    result = deepcopy(world)
    for entries in result.values():
        for entry in entries.values():
            target = pose_matrix(entry["pose"])
            xyz = (target[:3, 3] - base[:3, 3]) @ base[:3, :3] + bias
            quat = quat_multiply(quat_conjugate(np.asarray(base_pose[3:])), np.asarray(entry["pose"][3:]))
            entry["pose"] = [*xyz.tolist(), *quat.tolist()]
    return result


class PresetScenePlanner:
    def __init__(self, task_env, evidence, *, use_task_world=False):
        if type(use_task_world) is not bool:
            raise ValueError("use_task_world must be boolean")
        self.env = task_env
        self.evidence = Path(evidence)
        self.task_world_declared = getattr(task_env, "planning_world", None) is not None
        self.world = (
            basic_planning_world(task_env.planning_world) if use_task_world and self.task_world_declared else None
        )
        self.cached = {}

    def close(self):
        self.cached.clear()
        gc.collect()

    def prepare(self, robot, index):
        manager = self.env.robot_manager
        # A mounted fixed root intersects its support by design. Verify this
        # from the actual articulation instead of requiring a per-task patch;
        # the root keeps its self-collision geometry.
        fixed_root = False
        fixed_root_arguments = {}
        if getattr(self.env, "authored_scene", None) is not None:
            asset = manager.robot_key[manager.robot_list.index(robot)]
            fixed_root = asset.is_fixed_base is True
            if fixed_root:
                fixed_root_arguments = {
                    "native_fixed_base": True,
                    "native_root_link": asset.body_names[0],
                }
        # RobotManager retains OmegaConf ListConfig for configured mounts.
        # Use the same numeric pose as plain data for planning and evidence.
        base = [float(value) for value in robot.entity_origin_pose]
        from embodied_studio.simulation.geometry.static_support import support_world

        support = support_world(self.env, robot) if self.world is None else None
        selected_world = self.world if self.world is not None else support["world"] if support else None
        key = (robot.arm_name, tuple(base), fixed_root)
        planner = self.cached.get(key)
        if planner is None:
            from embodied_studio.policies.planning.curobo_planner import CuroboPlanner
            from embodied_studio.policies.planning.native.curobo_compat import load_robot_planner_config

            preset = load_robot_planner_config(robot.curobo_yml_path)
            world = (
                world_in_planner_frame(selected_world, base, preset["planner"]["frame_bias"])
                if selected_world is not None
                else None
            )
            planner = CuroboPlanner(
                robot_origin_pose=[0, 0, 0, 1, 0, 0, 0],
                active_joints_name=robot.arm_joints_name,
                dt=manager.dt,
                yml_path=robot.curobo_yml_path,
                # Nominal tabletop height of the basic world (0.74 m);
                # a custom task may explicitly replace this basic world.
                table_height=0.74 - base[2],
                scene_model=world,
                num_trajopt_seeds=4,
                **fixed_root_arguments,
            )
            self.cached[key] = planner
        settings = {
            "mode": "preset",
            "robot_geometry": "preset",
            "world_source": (
                "task.yml:planning_world"
                if self.world is not None
                else support["source"]
                if support
                else "robot preset"
            ),
            "native_support": support,
            "task_world_declared": self.task_world_declared,
            "task_world_enabled": self.world is not None,
            "scene_model": planner.scene_model,
            "robot_config": planner.robot_cfg,
            "base_pose": base,
            "trajectory_seeds_per_attempt": planner.num_trajopt_seeds,
            "scope": "Preset robot and basic static world; native simulator contacts remain active",
        }
        if fixed_root:
            settings["fixed_root_world_filter"] = planner.fixed_root_world_filter
            settings["fixed_root_verification"] = fixed_root_arguments
        encoded = json.dumps(settings, sort_keys=True, allow_nan=False)
        self.evidence.mkdir(parents=True, exist_ok=True)
        record = self.evidence / f"{robot.robot_name}-{robot.arm_name}.json"
        record.write_text(encoded + "\n")
        return (
            planner,
            base,
            {
                "mode": "preset",
                "settings_file": str(record.name),
                "robot_geometry": "preset",
                "trajectory_seeds_per_attempt": planner.num_trajopt_seeds,
                "world_source": settings["world_source"],
            },
        )
