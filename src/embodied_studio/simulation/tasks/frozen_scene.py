"""Load and reset an already-authored scene across the supported physics adapters.

This module never creates replacement physics from object names. Import native
dependencies only after AppLauncher. A single simulation lifecycle owns hard
resets; a particle/deformable reset invalidates native views and requires rebinding.
"""

from __future__ import annotations

from pathlib import Path

from embodied_studio.simulation.physics.articulation.mechanism import articulation_prim_paths
from embodied_studio.simulation.physics.physics import parse_physics_config, validate_physics
from embodied_studio.simulation.physics.rigid.body_controls import inspect_body_controls, inspect_kinematic_bodies
from embodied_studio.simulation.state.particle_reset import (
    ParticleResetState,
    enable_particle_readback,
    refresh_particle_readback,
)
from embodied_studio.simulation.state.reset_bindings import (
    bind_reset_views,
    initialize_dynamic_volume_targets,
    remap_path,
)
from embodied_studio.simulation.state.tensor_reset import ResetError, TensorResetState


def validate_saved_config(config):
    from embodied_studio.simulation.physics.articulation import actuated_liquid, contact, mechanism, slender
    from embodied_studio.simulation.physics.deformable import surface, volume
    from embodied_studio.simulation.physics.particles import liquid
    from embodied_studio.simulation.physics.rigid import passive_planar

    validators = {
        None: validate_physics,
        passive_planar.ADAPTER: passive_planar.validate_planar,
        surface.ADAPTER: surface.validate_surface,
        volume.ADAPTER: volume.validate_volume,
        slender.ADAPTER: slender.validate_slender,
        mechanism.ADAPTER: mechanism.validate_mechanism,
        contact.ADAPTER: contact.validate_contact,
        liquid.ADAPTER: liquid.validate_liquid,
        actuated_liquid.ADAPTER: actuated_liquid.validate_actuated_liquid,
    }
    if config.get("adapter") not in validators:
        raise ResetError("The saved scene uses an unknown physics adapter")
    return validators[config.get("adapter")](config)


class FrozenPhysicsScene:
    def __init__(self, asset: Path, stage, *, root="/Scene"):
        self.asset = Path(asset).resolve(strict=True)
        self.config = validate_saved_config(parse_physics_config((self.asset.parent / "physics.yml").read_text()))
        self.stage, self.root = stage, root
        self.liquid_paths = [remap_path("/Scene/Liquid/Particles", root)] if "liquid" in self.config else []
        self.simulation_view = None
        self.views = {}
        self.initial_tensor_state = None
        self.initial_particle_state = None
        self.initial_particle_seed = None
        self.initialized = False
        self.rigid_pose_views = {}
        if self.config.get("surface_bodies") or self.config.get("volume_bodies"):
            import carb

            carb.settings.get_settings().set_bool("/physics/enableDeformableBeta", True)
        if self.liquid_paths:
            enable_particle_readback()
        self._validate_inventory()
        inspect_kinematic_bodies(self.stage, self.config, root=self.root)
        from embodied_studio.simulation.physics.rigid import passive_planar

        if self.config.get("adapter") == passive_planar.ADAPTER:
            passive_planar.inspect_planar(self.stage, self.config, root=self.root)
        inspect_body_controls(self.stage, self.config, root=self.root)
        if self.liquid_paths:
            # Preserve the authored seed BEFORE native warmup. Replaying an
            # already-warmed snapshot through warmup would advance liquid twice.
            self.initial_particle_seed = ParticleResetState.capture(self.asset, self.stage, self.liquid_paths)

    def _inventory(self):
        """The loaded physics, with prims under declared runtime constraint scopes kept apart."""
        from pxr import Usd, UsdPhysics

        from embodied_studio.simulation.physics.deformable.fabric_visual import surface_body_path

        root = self.stage.GetPrimAtPath(self.root)
        if not root:
            raise ResetError("Saved scene root is missing")
        scopes = {remap_path(scope, self.root) for scope in self.config.get("runtime_constraints", {})}
        actual = {kind: set() for kind in ("rigid", "articulation", "surface", "volume", "joints", "particles")}
        runtime = []
        prims = iter(Usd.PrimRange(root))
        for prim in prims:
            path = str(prim.GetPath())
            if path in scopes:
                runtime.append(path)
                prims.PruneChildren()
                continue
            if any("Attachment" in name for name in prim.GetAppliedSchemas()):
                raise ResetError("Unconfigured attachment physics is not supported by this bridge")
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                if not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
                    raise ResetError(f"Configured rigid body is disabled: {path}")
                actual["rigid"].add(path)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                actual["articulation"].add(path)
            if prim.IsA(UsdPhysics.Joint):
                actual["joints"].add(path)
            if prim.HasAPI("OmniPhysicsSurfaceDeformableSimAPI"):
                body_path = surface_body_path(prim)
                if body_path in actual["surface"]:
                    raise ResetError(f"Multiple simulation meshes under one surface body: {body_path}")
                actual["surface"].add(body_path)
            if prim.HasAPI("OmniPhysicsVolumeDeformableSimAPI"):
                actual["volume"].add(str(prim.GetPath().GetParentPath()))
            if prim.HasAPI("PhysxParticleSetAPI"):
                actual["particles"].add(path)
        return actual, runtime

    def _expected_inventory(self):
        expected = {
            "rigid": set(self.config["bodies"]),
            "articulation": set(articulation_prim_paths(self.config).values())
            if self.config.get("articulations")
            else set(),
            "surface": set(self.config.get("surface_bodies", {})),
            "volume": set(self.config.get("volume_bodies", {})),
            "joints": set(self.config.get("joints", {}))
            | {joint["path"] for chain in self.config.get("flexible_chains", {}).values() for joint in chain["joints"]},
        }
        expected = {kind: {remap_path(path, self.root) for path in paths} for kind, paths in expected.items()}
        expected["particles"] = set(self.liquid_paths)
        return expected

    def _check_inventory(self, when):
        actual, runtime = self._inventory()
        if runtime:
            raise ResetError(f"Runtime constraint scopes exist {when}: {runtime}")
        expected = self._expected_inventory()
        if actual != expected:
            raise ResetError(
                f"Loaded physics differs from the fixed configuration {when}: actual={actual}; expected={expected}"
            )
        return actual

    def _validate_inventory(self):
        actual = self._check_inventory("in the saved scene")
        from embodied_studio.simulation.physics.deformable.surface_rigid_bonds import inspect_bonds

        inspect_bonds(self.stage, self.config, root=self.root)
        self.paths = {kind: sorted(paths) for kind, paths in actual.items()}

    def _remove_runtime_constraints(self):
        """Check what the task created under its declared scopes, then remove it before a reset."""
        from pxr import Usd, UsdPhysics

        for scope, declared in self.config["runtime_constraints"].items():
            prim = self.stage.GetPrimAtPath(remap_path(scope, self.root))
            if not prim:
                continue
            bodies = {remap_path(body, self.root) for body in declared["bodies"]}
            for child in list(Usd.PrimRange(prim))[1:]:
                if child.GetTypeName() in ("", "Scope") and not child.GetAppliedSchemas():
                    continue
                ends = []
                if child.IsA(UsdPhysics.Joint):
                    joint = UsdPhysics.Joint(child)
                    ends = [str(t) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()) for t in rel.GetTargets()]
                if child.GetTypeName() not in declared["joint_types"] or len(ends) != 2 or not set(ends) <= bodies:
                    raise ResetError(
                        f"Runtime constraint outside its declaration: {child.GetPath()} ({child.GetTypeName()}, {ends})"
                    )
            self.stage.RemovePrim(prim.GetPath())

    @classmethod
    def mount(cls, asset, stage, *, root, simulation_owner):
        """Reference immutable asset geometry and bind its simulation owner.

        The owner relationship changes with the hosting environment's physics
        scene; masses, materials, mesh topology and joint settings are preserved.
        Single-environment callers keep this root at identity transform.
        """
        from pxr import Sdf, Usd, UsdGeom

        asset = Path(asset).resolve(strict=True)
        source = Usd.Stage.Open(str(asset))
        if source is None or not source.GetDefaultPrim() or str(source.GetDefaultPrim().GetPath()) != "/Scene":
            raise ResetError("Fixed assets need the authored /Scene default prim")
        if UsdGeom.GetStageMetersPerUnit(source) != 1 or UsdGeom.GetStageUpAxis(source) != "Z":
            raise ResetError("Fixed assets must use metres and Z up")
        if stage.GetPrimAtPath(root):
            raise ResetError(f"Scene mount already exists: {root}")
        target = UsdGeom.Xform.Define(stage, root).GetPrim()
        if not target.GetReferences().AddReference(str(asset), "/Scene"):
            raise ResetError("Cannot reference the saved scene asset")
        loaded = cls(asset, stage, root=root)
        if loaded.liquid_paths:
            from pxr import PhysxSchema

            system = PhysxSchema.PhysxParticleSystem(stage.GetPrimAtPath(remap_path("/Scene/Liquid/System", root)))
            if not system or not system.GetSimulationOwnerRel().SetTargets([Sdf.Path(simulation_owner)]):
                raise ResetError("Cannot bind saved liquid to this environment's simulation owner")
        return loaded

    def bind(self):
        import omni.physics.tensors as tensors

        self.simulation_view = tensors.create_simulation_view("torch")
        self.simulation_view.set_subspace_roots("/")
        self.views = bind_reset_views(self.simulation_view, self.config, root=self.root)
        self.rigid_pose_views = {
            path: self.simulation_view.create_rigid_body_view(path) for path in self.paths["rigid"]
        }
        if any(body.count != 1 or list(body.prim_paths) != [path] for path, body in self.rigid_pose_views.items()):
            raise ResetError("Native rigid observation paths differ from the saved configuration")

    def capture_initial_state(self):
        """Call immediately after native initialization, before task actions."""
        if self.initialized:
            raise ResetError("Initial state is already fixed; do not overwrite it after task actions")
        self.bind()
        initialize_dynamic_volume_targets(self.views)
        if self.views:
            self.initial_tensor_state = TensorResetState.capture(self.asset, self.views)
        if self.liquid_paths:
            refresh_particle_readback()
            self.initial_particle_state = ParticleResetState.capture(self.asset, self.stage, self.liquid_paths)
        self.initialized = True

    def save_initial_state(self, directory):
        if not self.initialized:
            raise ResetError("Initialize and capture the scene before saving reset state")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        records = {
            "asset": self.asset.name,
            "root": self.root,
            "tensor": None,
            "particles": None,
            "particle_seed": None,
            "initial_state_contract": "native_post_initialization_state_with_authored_particle_seed",
        }
        if self.initial_tensor_state:
            records["tensor"] = self.initial_tensor_state.save(directory / "tensor")
        if self.initial_particle_state:
            records["particles"] = self.initial_particle_state.save(directory / "particles")
            records["particle_seed"] = self.initial_particle_seed.save(directory / "particle-seed")
        import json

        (directory / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
        return records

    def load_initial_state(self, directory):
        import json

        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["asset"] != self.asset.name or manifest["root"] != self.root:
            raise ResetError("Reset state is bound to a different asset or scene mount")
        if bool(manifest["tensor"]) != bool(self.views) or bool(manifest["particles"]) != bool(self.liquid_paths):
            raise ResetError("Reset state has different native physics representations")
        if self.liquid_paths and not manifest.get("particle_seed"):
            raise ResetError("Liquid reset archive lacks its pre-warmup particle seed")
        self.initial_tensor_state = (
            TensorResetState.load(directory / "tensor", asset=self.asset) if self.views else None
        )
        if self.initial_tensor_state:
            for name, signature in self.initial_tensor_state.signatures.items():
                if signature["kind"] == "volume":
                    targets = self.initial_tensor_state.arrays[name]["simulation_nodal_kinematic_targets"]
                    if not (targets[..., 3] == 1).all():
                        raise ResetError("Dynamic volume archive has pinned node flags")
        self.initial_particle_state = (
            ParticleResetState.load(directory / "particles", asset=self.asset) if self.liquid_paths else None
        )
        self.initial_particle_seed = (
            ParticleResetState.load(directory / "particle-seed", asset=self.asset) if self.liquid_paths else None
        )
        self.initialized = True

    def restore(self, *, restart_liquid=None):
        """Restore at an episode boundary; never call from policy action execution.

        ``restart_liquid`` names the world owner's restart
        callback, also required for deformables: nodal tensor writes alone do not
        reset surface solver history or volume embedded collision/visual meshes.
        It receives a callback
        that writes particles ONLY while stopped, then reinitializes the world,
        robot/sensor wrappers and views. A component cannot silently stop the world.
        """
        if not self.initialized:
            raise ResetError("No captured initial state")
        from embodied_studio.simulation.physics.rigid import passive_planar

        if self.config.get("adapter") == passive_planar.ADAPTER:
            passive_planar.inspect_planar(self.stage, self.config, root=self.root)
        if self.config.get("bodies"):
            inspect_kinematic_bodies(self.stage, self.config, root=self.root)
        if self.config.get("runtime_constraints"):
            self._remove_runtime_constraints()
        hard_restart = bool(self.liquid_paths or self.config.get("surface_bodies") or self.config.get("volume_bodies"))
        if hard_restart:
            if not callable(restart_liquid):
                raise ResetError("Liquid/deformable reset requires the world owner's native restart callback")

            def write_stopped(timeline):
                if self.initial_particle_state:
                    self.initial_particle_seed.restore_stopped(self.asset, self.stage, timeline)

            restart_liquid(write_stopped)
            self.bind()
        report = {"tensor": None, "particles": None, "hard_restart": hard_restart}
        if self.initial_tensor_state:
            self.initial_tensor_state.restore(
                self.asset,
                self.views,
                update_articulations=self.simulation_view.update_articulations_kinematic,
            )
            report["tensor"] = self.initial_tensor_state.compare(self.views)
        if self.initial_particle_state:
            refresh_particle_readback()
            report["particles"] = self.initial_particle_state.compare(self.stage)
        if any(value and value["status"] != "matched" for key, value in report.items() if key != "hard_restart"):
            raise ResetError(f"Restored native initial state does not match: {report}")
        if self.config.get("runtime_constraints"):
            self._check_inventory("after the reset")
        return report
