"""Shared private native state/contact access for fixed task detectors.

These observations never enter policy inputs automatically. Contact bindings use
explicit native bodies, including expanded robot groups, not ambiguous filters.
"""

import numpy as np

from embodied_studio.simulation.state.reset_bindings import authored_path, remap_path
from embodied_studio.simulation.state.tensor_reset import host_copy


def array(value):
    value = host_copy(value)
    if not np.isfinite(value).all():
        raise ValueError("Native task state contains nonfinite values")
    return value


def sample_scene(scene):
    if not scene.initialized:
        raise ValueError("Reset the fixed scene before reading task state")
    result = {"rigid": {}, "joints": {}, "surface": {}, "volume": {}, "liquid": {}}
    for native_path, view in scene.rigid_pose_views.items():
        path = authored_path(native_path, scene.root)
        result["rigid"][path] = {
            "pose_xyzw": array(view.get_transforms())[0].tolist(),
            "velocity": array(view.get_velocities())[0].tolist(),
        }
    for path, (kind, view) in scene.views.items():
        if kind == "articulation":
            names = list(view.shared_metatype.dof_names)
            positions = array(view.get_dof_positions())[0]
            velocities = array(view.get_dof_velocities())[0]
            if len(names) != len(positions) or len(names) != len(set(names)):
                raise ValueError("Native joint names and states disagree")
            result["joints"][path] = {
                name: {"position": float(positions[i]), "velocity": float(velocities[i])}
                for i, name in enumerate(names)
            }
        elif kind in {"surface", "volume"}:
            positions = array(view.get_simulation_nodal_positions())[0]
            velocities = array(view.get_simulation_nodal_velocities())[0]
            item = {
                "positions_m": positions,
                "velocities_m_s": velocities,
                "min_m": positions.min(0).tolist(),
                "max_m": positions.max(0).tolist(),
            }
            if kind == "volume":
                item["collision_positions_m"] = array(view.get_collision_nodal_positions())[0]
            result[kind][path] = item
    if scene.liquid_paths:
        from embodied_studio.simulation.state.particle_reset import read_particles, refresh_particle_readback

        refresh_particle_readback()
        for path, values in read_particles(scene.stage, scene.liquid_paths).items():
            result["liquid"][authored_path(path, scene.root)] = {name: array(value) for name, value in values.items()}
    return result


def state_summary(state):
    """Compact evidence while full node arrays remain available to the detector."""
    return {
        "rigid": state["rigid"],
        "joints": state["joints"],
        "deformables": {
            path: {
                "kind": kind,
                "node_count": len(value["positions_m"]),
                "min_m": value["min_m"],
                "max_m": value["max_m"],
            }
            for kind in ("surface", "volume")
            for path, value in state[kind].items()
        },
        "liquid": {
            path: {name: {"shape": list(value.shape)} for name, value in fields.items()}
            for path, fields in state["liquid"].items()
        },
        "contacts": state.get("contacts", {"status": "no_shared_contact_groups_configured"}),
    }


class TaskContacts:
    """Configure before native initialization; rebind after each reset/restart."""

    def __init__(self, stage, groups, *, root):
        from pxr import PhysxSchema, Usd, UsdPhysics

        if not isinstance(groups, dict) or not groups:
            raise ValueError("Declare named sensor/target contact groups")
        self.pairs = {}
        self.stage = stage
        self.sensor_setup = {}
        # SimulationContext may rewrite carb defaults while it is constructed.
        # The tensor device was already selected by FrozenPhysicsTask; restore
        # these flags here before native physics initialization creates views.
        from embodied_studio.simulation.state.contact_readback import enable_contact_readback

        enable_contact_readback()

        def actual(path):
            if not isinstance(path, str) or not path.startswith("/") or any(x in path for x in "*?[]"):
                raise ValueError("Use exact prim paths; robot-group descendants are expanded by the platform")
            return remap_path(path, root) if path == "/Scene" or path.startswith("/Scene/") else path

        for name, spec in groups.items():
            if not isinstance(spec, dict) or set(spec) != {"sensor", "targets"}:
                raise ValueError("Each contact group needs sensor and targets")
            sensor = actual(spec["sensor"])
            prim = stage.GetPrimAtPath(sensor)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f"Contact sensor must name one native rigid body: {sensor}")
            if not isinstance(spec["targets"], list) or not spec["targets"]:
                raise ValueError("Contact targets must be a nonempty list of prim paths")
            targets = []
            for path in spec["targets"]:
                parent = stage.GetPrimAtPath(actual(path))
                if not parent:
                    raise ValueError(f"Contact target is absent: {path}")
                rigid = [
                    str(child.GetPath()) for child in Usd.PrimRange(parent) if child.HasAPI(UsdPhysics.RigidBodyAPI)
                ]
                # A static collider can be a filter too.
                if not rigid:
                    rigid = [
                        str(child.GetPath())
                        for child in Usd.PrimRange(parent)
                        if child.HasAPI(UsdPhysics.CollisionAPI)
                        and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get()
                    ]
                targets.extend(path for path in rigid if path != sensor)
            targets = list(dict.fromkeys(targets))
            if not targets:
                raise ValueError(f"Contact group has no actual target bodies/colliders: {name}")
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            if sensor not in self.sensor_setup:
                from embodied_studio.simulation.state.contact_readback import configure_contact_sensor

                self.sensor_setup[sensor] = configure_contact_sensor(prim)
            from embodied_studio.simulation.physics.rigid.static_collision_surfaces import SOURCE_ATTRIBUTE

            aliases = [stage.GetPrimAtPath(path).GetAttribute(SOURCE_ATTRIBUTE).Get() or path for path in targets]
            self.pairs[name] = {"sensor": sensor, "targets": targets, "aliases": aliases}
        self.views = {}

    def initialize(self, simulation_view):
        from embodied_studio.simulation.state.contact_readback import verify_contact_sensors

        # Drop prior views before rebinding. A failed reset cannot retain a
        # previous episode's buffers or report itself as initialized.
        self.views = {}
        self.readback_report = verify_contact_sensors(self.stage, self.sensor_setup)
        views = {
            name: simulation_view.create_rigid_contact_view(spec["sensor"], spec["targets"])
            for name, spec in self.pairs.items()
        }
        for name, view in views.items():
            if view.sensor_count != 1 or view.filter_count != len(self.pairs[name]["targets"]):
                raise ValueError(f"Native contact sensor/filter count differs: {name}")
        self.views = views

    def sample(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Native contact force requires a positive finite physics dt")
        from embodied_studio.simulation.state.contact_readback import verify_contact_readback

        verify_contact_readback()
        if self.views.keys() != self.pairs.keys():
            raise ValueError("Initialize contact views after the scene reset")
        result = {}
        for name, view in self.views.items():
            targets = self.pairs[name]["targets"]
            forces = array(view.get_contact_force_matrix(dt)).reshape(-1, 3)
            if forces.shape != (len(targets), 3):
                raise ValueError(f"Contact matrix differs from explicit target count: {name}")
            canonical = {}
            for path, force in zip(self.pairs[name]["aliases"], forces):
                canonical[path] = canonical.get(path, np.zeros(3)) + force
            result[name] = {
                "forces_n": {path: force.tolist() for path, force in canonical.items()},
                "sum_magnitudes_n": float(
                    np.linalg.norm(forces.astype(np.float64, copy=False), axis=1).sum(dtype=np.float64)
                ),
            }
        return result
