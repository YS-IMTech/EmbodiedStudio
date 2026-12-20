"""Finite-force native drive commands and observations; no state assignment."""

from embodied_studio.simulation.physics.articulation.mechanism import articulation_prim_paths


class JointObserver:
    def __init__(self, view, config):
        import torch

        self.config = config
        self.articulation_paths = articulation_prim_paths(config)
        self.articulations = {
            root: view.create_articulation_view(path) for root, path in self.articulation_paths.items()
        }
        self.rigid = view.create_rigid_body_view(list(config["bodies"]))
        self.rigid_paths = list(self.rigid.prim_paths)
        if (
            self.rigid.count != len(config["bodies"])
            or len(set(self.rigid_paths)) != self.rigid.count
            or set(self.rigid_paths) != set(config["bodies"])
        ):
            raise ValueError("Native batched rigid view differs from configured bodies")
        if any(a.count != 1 for a in self.articulations.values()):
            raise ValueError("Expected one native instance per configured assembly/body")
        self.fixed_bases = {root: bool(a.shared_metatype.fixed_base) for root, a in self.articulations.items()}
        for root, fixed in self.fixed_bases.items():
            if fixed != (self.articulation_paths[root] != root):
                raise ValueError(f"Native fixed/floating base differs from configured mount: {root}; reconfigure USD")
        by_name = {p.rsplit("/", 1)[-1]: p for p, j in config["joints"].items() if j["kind"] != "fixed"}
        self.mapping, found = {}, set()
        for root, a in self.articulations.items():
            names = list(a.shared_metatype.dof_names)
            if any(name not in by_name for name in names):
                raise ValueError("Unexpected native degrees of freedom")
            self.mapping[root] = [by_name[name] for name in names]
            if found.intersection(self.mapping[root]):
                raise ValueError("Joint appeared in multiple articulations")
            found.update(self.mapping[root])
        if found != set(by_name.values()):
            raise ValueError("Native articulation omitted configured degrees of freedom")
        # Explicit USD particle readback can expose articulation tensors on CPU
        # even when the simulation and particles execute on the GPU. Commands
        # must follow the tensor backend, not SimulationContext.device.
        self.devices = {root: a.get_dof_positions().device for root, a in self.articulations.items()}
        self.indices = {root: torch.tensor([0], dtype=torch.int32, device=d) for root, d in self.devices.items()}

    def metadata(self):
        return {
            "dof_mapping": self.mapping,
            "native_articulation_paths": self.articulation_paths,
            "native_fixed_bases": self.fixed_bases,
            "joint_units": {
                p: "rad" if j["kind"] == "revolute" else "m"
                for p, j in self.config["joints"].items()
                if j["kind"] != "fixed"
            },
            "force_limits_authored": {
                p: j["drive"]["max_effort"]
                for p, j in self.config["joints"].items()
                if j["kind"] != "fixed" and j["drive"] is not None
            },
            "force_limits_are_not_measured_efforts": True,
            "pose_or_joint_state_writes_after_reset": False,
            "command_type": "finite_force_drive_targets",
            "native_tensor_devices": {p: str(d) for p, d in self.devices.items()},
            "rigid_readback": "batched_native_view_with_verified_prim_mapping",
        }

    def command(self, targets):
        import torch

        for root, a in self.articulations.items():
            target = torch.tensor(
                [[targets.get(p, 0) for p in self.mapping[root]]], device=self.devices[root], dtype=torch.float32
            )
            a.set_dof_position_targets(target, self.indices[root])

    def sample(self):
        import torch

        joints = {}
        for root, a in self.articulations.items():
            qv = torch.stack((a.get_dof_positions()[0], a.get_dof_velocities()[0])).detach().cpu()
            q, v = qv[0], qv[1]
            if not torch.isfinite(qv).all():
                raise ValueError("Nonfinite native joint state")
            joints.update(
                {p: {"position": float(q[i]), "velocity": float(v[i])} for i, p in enumerate(self.mapping[root])}
            )
        # One GPU readback per state batch, independent of link count. Native
        # ordering is explicit; never assume it matches configuration order.
        state = torch.cat((self.rigid.get_transforms(), self.rigid.get_velocities()), dim=-1).detach().cpu()
        if state.shape != (len(self.rigid_paths), 13) or not torch.isfinite(state).all():
            raise ValueError("Invalid native rigid state batch")
        bodies = dict(zip(self.rigid_paths, state.tolist()))
        return {"joints": joints, "rigid_states_xyzw": bodies}
