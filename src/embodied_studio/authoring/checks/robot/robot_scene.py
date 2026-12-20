"""Read-only deformable observations during real robot diagnostic actions."""

import numpy as np

from embodied_studio.authoring.checks.physics.contact_checks import ROBOT_ADAPTER, evaluate_contact, validate_criteria
from embodied_studio.simulation.measurements.contact_observer import DeformableObserver, MixedDeformableObserver
from embodied_studio.simulation.physics.articulation.contact import deformable_kinds
from embodied_studio.simulation.physics.physics import (
    duration_steps,
    region,
    require_fields,
    require_number,
    require_prim,
)


def validate_observation(plan):
    observation = plan["scene_observation"]
    require_fields(
        observation,
        "node_selections" + (" penetration_links" if "penetration_links" in observation else ""),
        "robot scene observation",
    )
    if "penetration_links" in observation:
        links = observation["penetration_links"]
        if not isinstance(links, list) or not links or len(set(links)) != len(links):
            raise ValueError("Choose distinct robot links for native node-intrusion checks")
        if any(not isinstance(n, str) or not n or "/" in n for n in links):
            raise ValueError("Use native robot link names")
    if not observation["node_selections"]:
        raise ValueError("Select persistent deformable nodes for robot interaction")
    for name, selection in observation["node_selections"].items():
        if not isinstance(name, str) or not name:
            raise ValueError("Name each node selection")
        require_fields(
            selection, "body initial_region" + (" node_source" if "node_source" in selection else ""), "node selection"
        )
        require_prim(selection["body"])
        region(selection["initial_region"])
        if selection.get("node_source", "simulation") not in {"simulation", "collision"}:
            raise ValueError("Select simulation or collision nodes explicitly")
    if any(m.get("controller") != "differential_ik" for m in plan["motions"]):
        raise ValueError("Deformable robot diagnostics require explicit differential IK for every motion")


def prepare_observer(view, stage, config, plan, dt):
    validate_observation(plan)
    kinds = [k for k in ("surface", "volume") if config.get(k + "_bodies")]
    if not kinds or set(
        plan["scene_observation"]["node_selections"][n]["body"] for n in plan["scene_observation"]["node_selections"]
    ) - {p for k in kinds for p in config[k + "_bodies"]}:
        raise ValueError("Robot observation must name configured native deformables")
    for prim in stage.Traverse():
        if any("Attachment" in s or "Particle" in s for s in prim.GetAppliedSchemas()):
            raise ValueError("Robot deformable diagnostics do not allow attachments or particles")
    steps = plan["settle_steps"] + sum(
        duration_steps(m["duration_s"], dt) + plan["settle_steps"] for m in plan["motions"]
    )
    kind = "mixed" if len(kinds) == 2 else kinds[0]
    observer = MixedDeformableObserver if len(kinds) == 2 else DeformableObserver
    return observer(
        view, stage, {**config, "deformable_kind": kind}, plan["scene_observation"], steps=steps, dt=dt
    ), kind


def validate_scene_checks(criteria):
    validate_criteria({k: v for k, v in criteria.items() if k != "robot_penetration_maximum_m"}, robot=True)
    if "robot_penetration_maximum_m" in criteria:
        require_number(criteria["robot_penetration_maximum_m"], "maximum robot intrusion", minimum=0)
    for field in ("penetration_checks", "deformable_pair_checks", "chain_checks", "passage_checks"):
        if field in criteria:
            raise ValueError("This robot observer does not provide " + field + "; use the dedicated scene probe")


def evaluate_scene(report, rows, criteria, node_arrays):
    validate_scene_checks(criteria)
    if not report.get("scene_observation") or report["scene_observation"] != report["plan"].get("scene_observation"):
        raise ValueError("Missing or changed robot/deformable observation plan")
    if set(deformable_kinds(criteria)) != {k for k in ("surface", "volume") if report.get(k + "s")}:
        raise ValueError("Check every observed deformable family")
    projected = {
        **report,
        "adapter": ROBOT_ADAPTER,
        "steps": report["physics_steps"],
        "plan": {**report["scene_observation"], "phases": report["plan"]["motions"]},
    }
    base = {k: v for k, v in criteria.items() if k != "robot_penetration_maximum_m"}
    result = evaluate_contact(projected, rows, base, node_arrays=node_arrays, robot=True)
    observed = report["scene_observation"].get("penetration_links")
    if bool(observed) != ("robot_penetration_maximum_m" in criteria):
        raise ValueError("Robot node-intrusion observations and criteria must be provided together")
    if observed:
        from embodied_studio.simulation.measurements.contact_geometry import evaluate_penetration

        data = report["robot_node_contacts"]
        if set(observed) != {g["body"].rsplit("/", 1)[-1] for g in data["penetration_geometry"].values()}:
            raise ValueError("Robot node-intrusion link coverage changed")
        joint = {**projected, **data, "plan": {"penetration_pairs": data["penetration_pairs"]}}
        checked = evaluate_penetration(
            joint,
            rows,
            [
                {"id": name, "pair": name, "maximum_depth_m": criteria["robot_penetration_maximum_m"]}
                for name in data["penetration_pairs"]
            ],
        )
        result["checks"].extend(checked["checks"])
        result["issues"].extend(checked["issues"])
        result["status"] = "failed" if result["issues"] else "passed"
    return result


class RobotNodeContactObserver:
    """Selected real robot collider volumes against every observed soft body."""

    def __init__(self, stage, robot, observation, bodies):
        from embodied_studio.simulation.geometry.collision_world import (
            NATIVE_GEOMETRY_ORIGINS,
            collision_snapshot,
            pose_matrix,
        )
        from embodied_studio.simulation.measurements.contact_geometry import convex_planes

        self.robot = robot
        poses = self.poses()
        snapshot = collision_snapshot(stage, "/World/Robot", [0, 0, 0, 1, 0, 0, 0], [0, 0, 0], body_poses=poses)
        if not snapshot["ready"]:
            raise ValueError("Complete native robot collision geometry required for node checks")
        self.geometry, self.pairs = {}, {}
        selected = set(observation["penetration_links"])
        for entry in snapshot["entries"]:
            body = entry["body"]
            if not body or body.rsplit("/", 1)[-1] not in selected:
                continue
            if entry["geometry_origin"] not in NATIVE_GEOMETRY_ORIGINS:
                raise ValueError("Robot intrusion requires native convex geometry")
            inverse = np.linalg.inv(pose_matrix(poses[body]))
            parts = []
            for name in entry["planner_meshes"]:
                mesh = snapshot["scene_model"]["mesh"][name]
                points = np.asarray(mesh["vertices"]) @ inverse[:3, :3].T + inverse[:3, 3]
                parts.append(convex_planes(points, mesh["faces"]).tolist())
            for name in entry.get("planner_spheres", []):
                sphere = snapshot["scene_model"]["sphere"][name]
                center = np.asarray(sphere["pose"][:3]) @ inverse[:3, :3].T + inverse[:3, 3]
                parts.append({"center": center.tolist(), "radius": sphere["radius"]})
            collider = entry["prim"]
            self.geometry[collider] = {"body": body, "parts": parts, "source": entry["geometry_origin"]}
            for soft in bodies:
                name = f"robot_{len(self.pairs):03d}"
                self.pairs[name] = {"body": soft, "collider": collider}
        if selected != {g["body"].rsplit("/", 1)[-1] for g in self.geometry.values()}:
            raise ValueError("Requested robot link has no native collider")

    def poses(self):
        return {
            path: self.robot.data.body_link_pose_w[0, i].cpu().tolist()
            for i, path in enumerate(self.robot.root_physx_view.link_paths[0])
        }

    def metadata(self):
        return {
            "penetration_pairs": self.pairs,
            "penetration_geometry": self.geometry,
            "scope": "Selected robot links and retained deformable nodes; triangle crossing and other links unmeasured",
        }

    def sample(self, positions):
        from embodied_studio.simulation.measurements.contact_geometry import intrusion

        poses = self.poses()
        return {
            name: intrusion(
                positions[pair["body"]],
                self.geometry[pair["collider"]]["parts"],
                poses[self.geometry[pair["collider"]]["body"]],
            )
            for name, pair in self.pairs.items()
        }
