"""Rigid-only scene loader for the authoring physics probe.

Import this module only after IsaacLab's AppLauncher. It loads and resets the
authored rigid bodies without reauthoring their physics. Frozen tasks use
FrozenPhysicsScene, which also covers articulations and deformables.
"""

import math
from pathlib import Path

from isaaclab.assets import RigidObject, RigidObjectCfg
import isaaclab.sim as sim_utils
from pxr import Usd, UsdGeom, UsdPhysics


class FrozenRigidScene:
    def __init__(self, asset: Path, interactive_scene, prim_path: str):
        if interactive_scene.num_envs != 1:
            raise ValueError("FrozenRigidScene supports one environment")
        asset = Path(asset).resolve(strict=True)
        source = Usd.Stage.Open(str(asset))
        if source is None or not source.GetDefaultPrim():
            raise ValueError("Authored scene requires a USD default prim")
        if UsdGeom.GetStageUpAxis(source) != "Z" or UsdGeom.GetStageMetersPerUnit(source) != 1:
            raise ValueError("Authored scene must use Z-up coordinates in meters")
        root = source.GetDefaultPrim().GetPath()
        body_paths = []
        planar_config = None
        config_path = asset.parent / "physics.yml"
        if config_path.is_file():
            from embodied_studio.simulation.physics.physics import parse_physics_config
            from embodied_studio.simulation.physics.rigid import passive_planar

            retained_config = parse_physics_config(config_path.read_text())
            if retained_config.get("adapter") == passive_planar.ADAPTER:
                planar_config = passive_planar.validate_planar(retained_config)
                passive_planar.inspect_planar(source, planar_config)
                actual = {str(p.GetPath()) for p in source.Traverse() if p.IsA(UsdPhysics.Joint)}
                if actual != set(planar_config["joints"]):
                    raise ValueError("Unexpected passive joint inventory")
        for prim in source.Traverse():
            if not prim.GetPath().HasPrefix(root):
                raise ValueError("All authored scene prims must be below the default prim")
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or (prim.IsA(UsdPhysics.Joint) and planar_config is None):
                raise ValueError("This adapter supports rigid scenes, not articulations")
            if any("Deformable" in schema or "Particle" in schema for schema in prim.GetAppliedSchemas()):
                raise ValueError("This adapter does not support deformable/particle physics")
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                if not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
                    raise ValueError("Disabled rigid bodies are not supported by this adapter")
                body_paths.append(prim.GetPath().MakeRelativePath(root).pathString)
        if not body_paths or any(path == "." for path in body_paths):
            raise ValueError("Declare rigid bodies below a non-rigid default prim")
        if any(a != b and b.startswith(a + "/") for a in body_paths for b in body_paths):
            raise ValueError("Nested rigid bodies are not supported by this adapter")
        self.bodies = {}
        self.initial_states = {}
        cfg = sim_utils.UsdFileCfg(usd_path=str(asset))
        cfg.func(prim_path, cfg)
        from isaacsim.core.utils.stage import get_current_stage

        stage = get_current_stage()
        if planar_config is not None:
            passive_planar.inspect_planar(stage, planar_config, root=prim_path)
        cache = UsdGeom.XformCache()
        for relative in body_paths:
            path = f"{prim_path}/{relative}"
            prim = stage.GetPrimAtPath(path)
            transform = cache.GetLocalToWorldTransform(prim)
            position = tuple(transform.ExtractTranslation())
            orientation = transform.ExtractRotationQuat()
            quaternion = (orientation.GetReal(), *orientation.GetImaginary())
            physics = UsdPhysics.RigidBodyAPI(prim)
            linear_velocity = tuple(physics.GetVelocityAttr().Get())
            angular_velocity = tuple(math.radians(v) for v in physics.GetAngularVelocityAttr().Get())
            body = RigidObject(
                RigidObjectCfg(
                    prim_path=path,
                    spawn=None,
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=position, rot=quaternion, lin_vel=linear_velocity, ang_vel=angular_velocity
                    ),
                )
            )
            # The scene owns update/reset buffers; no upstream object wrapper
            # may rewrite this USD's mass, collider or material settings.
            key = "authored:" + path
            if key in interactive_scene.rigid_objects:
                raise ValueError(f"Authored body already registered: {path}")
            interactive_scene.rigid_objects[key] = body
            self.bodies[relative] = body

    def reset(self):
        """Restore authored initial poses and velocities, only on reset."""
        for name, body in self.bodies.items():
            if name not in self.initial_states:
                self.initial_states[name] = body.data.default_root_state.clone()
            state = self.initial_states[name].clone()
            body.write_root_pose_to_sim(state[:, :7])
            body.write_root_velocity_to_sim(state[:, 7:])
            body.reset()
