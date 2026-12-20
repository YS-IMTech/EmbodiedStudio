"""Optional measured rigid contact/transport observations for joint fixtures.

Fixtures remain explicit finite-force mechanisms, not robot-policy results.
"""

import numpy as np

from embodied_studio.simulation.geometry.collision_bounds import body_geometry, geometry_bounds
from embodied_studio.simulation.geometry.collision_world import collision_snapshot, wxyz_pose
from embodied_studio.simulation.physics.physics import require_fields, require_prim


def validate_observations(spec, config):
    require_fields(spec, "free_bodies contact_pairs", "rigid observations")
    bodies = spec["free_bodies"]
    if not isinstance(bodies, list) or len(set(bodies)) != len(bodies):
        raise ValueError("List distinct observed free rigid bodies")
    connected = {j[key] for j in config["joints"].values() for key in ("body0", "body1")}
    for body in bodies:
        require_prim(body)
        if body not in config["bodies"] or body in connected or body in config["articulations"]:
            raise ValueError("Observed payload must be dynamic and disconnected from every joint")
    pairs = spec["contact_pairs"]
    if not isinstance(pairs, dict):
        raise ValueError("Declare contact pairs by name")
    if not bodies and not pairs:
        raise ValueError("Observe at least one free body or contact pair")
    for name, pair in pairs.items():
        if not isinstance(name, str) or not name or not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("A named contact pair has two body paths")
        if pair[0] == pair[1] or any(p not in config["bodies"] for p in pair):
            raise ValueError("Contact pair requires distinct configured rigid bodies")
    return spec


def enable_contact_observations(stage, spec):
    from pxr import PhysxSchema

    for body in {pair[0] for pair in spec["contact_pairs"].values()}:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(body)).CreateThresholdAttr(0)


class RigidInteractionObserver:
    def __init__(self, view, stage, config, spec, initial, dt):
        from pxr import UsdPhysics

        validate_observations(spec, config)
        self.spec, self.dt = spec, dt
        poses = {p: wxyz_pose(s) for p, s in initial["rigid_states_xyzw"].items()}
        self.geometry = {}
        for body in spec["free_bodies"]:
            prim = stage.GetPrimAtPath(body)
            api = UsdPhysics.RigidBodyAPI(prim)
            if not api.GetRigidBodyEnabledAttr().Get() or api.GetKinematicEnabledAttr().Get():
                raise ValueError("Observed payload must be natively dynamic, not kinematic")
            # Scope geometry inspection to this payload. Other scene components
            # can be deformable and do not supply this rigid body's bounds.
            snapshot = collision_snapshot(stage, body, [0, 0, 0, 1, 0, 0, 0], [0, 0, 0], body_poses={body: poses[body]})
            if not snapshot["ready"]:
                raise ValueError(f"Cannot observe incomplete physical collision geometry: {snapshot['issues']}")
            self.geometry[body] = body_geometry(snapshot, body, poses[body])
        self.contacts = {
            name: view.create_rigid_contact_view(pair[0], [pair[1]]) for name, pair in spec["contact_pairs"].items()
        }
        if any(c.sensor_count != 1 or c.filter_count != 1 for c in self.contacts.values()):
            raise ValueError("Contact pairs must resolve to exactly one sensor and one filter")

    def metadata(self):
        return {
            "rigid_observations": self.spec,
            "free_body_collision_vertices_local_m": {p: v["vertices"] for p, v in self.geometry.items()},
            "free_body_collision_spheres_local_m": {p: v["spheres"] for p, v in self.geometry.items()},
            "free_bodies_have_no_joints": True,
            "free_bodies_are_dynamic": True,
            "contact_force_scope": "Pair normal force vectors, dt-scaled; opposing contacts can cancel",
        }

    def sample(self, states):
        bounds = {}
        for p, geometry in self.geometry.items():
            state = states["rigid_states_xyzw"][p]
            lo, hi = geometry_bounds(geometry, wxyz_pose(state))
            bounds[p] = {"min_m": lo.tolist(), "max_m": hi.tolist()}
        forces = {}
        for name, view in self.contacts.items():
            force = view.get_contact_force_matrix(self.dt).reshape(-1, 3)[0].cpu().tolist()
            if not np.isfinite(force).all():
                raise ValueError("Nonfinite native contact force")
            forces[name] = force
        return {"free_body_bounds_m": bounds, "pair_contact_force_n": forces}
