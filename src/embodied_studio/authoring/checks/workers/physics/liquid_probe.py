"""Independent GPU liquid reload with explicit readback and retained spill evidence.

With --actuated, finite-force joint phases drive the configured assembly.
"""

import argparse
import json
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import camera_rig
from embodied_studio.authoring.checks.workers.physics.mechanism_probe import drive_phases
from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.physics.particles.liquid import (
    ADAPTER,
    LIMITATIONS,
    particle_measurements,
    validate_liquid,
    validate_regions,
)
from embodied_studio.simulation.physics.physics import parse_physics_config, positive
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config
from embodied_studio.simulation.state.particle_reset import enable_particle_readback, refresh_particle_readback


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--dt", type=float, required=True)
    p.add_argument("--eye", nargs=3, type=float, required=True)
    p.add_argument("--target", nargs=3, type=float, required=True)
    p.add_argument("--actuated", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args()
    actuated = a.actuated
    positive(a.dt, "Physics timestep")
    if (not actuated and (a.steps is None or a.steps < 1)) or not a.enable_cameras:
        raise ValueError("Supply positive steps and enable liquid cameras")
    asset = a.asset.resolve(strict=True)
    config = parse_physics_config((asset.parent / "physics.yml").read_text())
    plan = json.loads(a.plan.read_text())
    adapter, limitations = ADAPTER, LIMITATIONS
    phases = None
    if actuated:
        from embodied_studio.simulation.physics.articulation.actuated_liquid import (
            ADAPTER as adapter,
            LIMITATIONS as limitations,
            validate_actuated_liquid,
            validate_actuation_plan,
        )

        validate_actuated_liquid(config)
        phases = validate_actuation_plan(plan, config, a.dt)
        a.steps = sum(phase["steps"] for phase in phases)
    else:
        validate_liquid(config)
        validate_regions(plan)
    out = a.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "adapter": adapter,
        "experimental": True,
        "task_acceptance": False,
        "plan": plan,
        "steps": a.steps,
        "dt": a.dt,
        "particle_writes_after_reset": False,
        "object_pose_writes_after_reset": False,
        "attachments": False,
        "particle_measurements_schema_version": 1,
        "limitations": limitations,
        "scope": "Native liquid and region observations; not calibrated material or robot manipulation",
    }
    app = AppLauncher(a).app
    try:
        import carb
        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.physx
        import omni.physx.bindings._physx as pb
        import omni.usd
        from PIL import Image
        from pxr import PhysxSchema, UsdGeom, UsdPhysics
        import torch

        if not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Cannot reload configured liquid USD")
        stage = omni.usd.get_context().get_stage()
        sets = []
        for prim in stage.Traverse():
            schemas = prim.GetAppliedSchemas()
            if (prim.IsA(UsdPhysics.Joint) and not actuated) or any(
                "Attachment" in s or "Deformable" in s or "Sampling" in s for s in schemas
            ):
                raise ValueError(
                    "Liquid probe requires baked particles without deformables, attachments or sampling, "
                    "and without joints unless actuated"
                )
            if prim.HasAPI(PhysxSchema.PhysxParticleSetAPI):
                sets.append(str(prim.GetPath()))
        if sets != ["/Scene/Liquid/Particles"]:
            raise ValueError("Expected exactly the configured fixed liquid particle set")
        if actuated:
            joints = {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
            if joints != set(config["joints"]):
                raise ValueError("Loaded joints differ from configured finite-force assembly")
        seed = UsdGeom.Imageable(stage.GetPrimAtPath(config["liquid"]["source_mesh"]))
        if seed.ComputeVisibility() != "invisible":
            raise ValueError("Initial fill mesh must remain hidden after native sampling cleanup")
        points = UsdGeom.Points(stage.GetPrimAtPath(sets[0]))
        initial_particles = np.asarray(points.GetPointsAttr().Get(), dtype=float)
        if not len(initial_particles):
            raise ValueError("No fixed particles")
        # Articulation-link rendering needs IsaacLab's Fabric forward/update
        # path. Particle measurements still use explicit USD readback below.
        sim = sim_utils.SimulationContext(simulation_config(config, dt=a.dt, device=a.device, use_fabric=actuated))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        settings = carb.settings.get_settings()
        enable_particle_readback()
        camera = camera_rig("liquid", "/World/LiquidLight", "/World/LiquidCamera")
        sim.reset()
        refresh_particle_readback()
        camera.set_world_poses_from_view(
            torch.tensor([a.eye], device=sim.device), torch.tensor([a.target], device=sim.device)
        )
        driver = None
        if actuated:
            import omni.physics.tensors as tensors

            from embodied_studio.simulation.physics.articulation.joint_observer import JointObserver

            view = tensors.create_simulation_view("torch")
            view.set_subspace_roots("/")
            driver = JointObserver(view, config)
            report.update(driver.metadata())

        def sample():
            x = np.asarray(points.GetPointsAttr().Get(), dtype=float)
            v = np.asarray(points.GetVelocitiesAttr().Get(), dtype=float)
            if len(x) != len(initial_particles):
                raise ValueError("Native particle count changed; lost/spilled particles must not be deleted")
            return {**particle_measurements(x, v, plan["regions"]), **(driver.sample() if driver else {})}

        def snapshot(name):
            before = sim.current_time_step_index
            for _ in range(24):
                sim.render()
                camera.update(a.dt, force_recompute=True)
            if sim.current_time_step_index != before:
                raise ValueError("Rendering advanced native physics")
            Image.fromarray(camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]).save(out / name)
            if driver:
                cache = UsdGeom.XformCache()
                poses = {}
                for path, state in driver.sample()["rigid_states_xyzw"].items():
                    xform = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
                    q = xform.ExtractRotationQuat()
                    poses[path] = {
                        "native_xyz_xyzw": state[:7],
                        "usd_xyz_xyzw": [*xform.ExtractTranslation(), *q.GetImaginary(), q.GetReal()],
                        "reset_xform_stack": UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetResetXformStack(),
                    }
                report.setdefault("render_observations", {})[name] = {
                    "rigid_poses": poses,
                    "update_to_usd": settings.get(pb.SETTING_UPDATE_TO_USD),
                    "render_backend": "fabric" if sim.cfg.use_fabric else "usd",
                    "usd_poses_are_not_fabric_render_poses": sim.cfg.use_fabric,
                    "step": sim.current_time_step_index,
                }

        def advance():
            sim.step(render=False)
            omni.physx.get_physx_interface().update_transformations(False, True, True)

        report["initial"] = sample()
        report["native_initial_step"] = sim.current_time_step_index
        report["particle_count"] = len(initial_particles)
        report["approximate_particle_mass_kg"] = (
            8 * config["liquid"]["system"]["fluid_rest_offset_m"] ** 3 * config["liquid"]["material"]["density_kg_m3"]
        )
        report["readback"] = {"suppress_readback": False, "positions_and_velocities_to_usd": True}
        snapshot("initial.png")
        with (out / "samples.jsonl").open("w") as stream:
            if driver:
                for row, phase_end in drive_phases(phases, a.dt, driver.command, advance):
                    row.update(sample())
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    if phase_end:
                        snapshot(f"phase-{row['phase']:02d}.png")
            else:
                for step in range(1, a.steps + 1):
                    advance()
                    row = {"step": step, **sample()}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
        snapshot("final.png")
        np.savez_compressed(
            out / "particles.npz",
            initial=initial_particles,
            final=np.asarray(points.GetPointsAttr().Get()),
            velocities=np.asarray(points.GetVelocitiesAttr().Get()),
        )
        report["native_final_step"] = sim.current_time_step_index
        if report["native_final_step"] - report["native_initial_step"] != a.steps:
            raise ValueError("Unexpected physics advance outside requested steps")
        report.update(
            status="observed", final={k: v for k, v in row.items() if k not in {"step", "phase", "time_s", "targets"}}
        )
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        finish_worker(app, out, report, "observed")


if __name__ == "__main__":
    main()
