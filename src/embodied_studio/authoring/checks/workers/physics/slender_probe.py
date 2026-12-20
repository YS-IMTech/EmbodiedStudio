"""Independent passive run of a Blender-authored segmented strand."""

import argparse
import json
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import camera_rig, save_frame
from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.physics.articulation.slender import (
    ADAPTER,
    LIMITATIONS,
    chain_measurements,
    rotate_xyzw,
    validate_body_transform,
    validate_slender,
)
from embodied_studio.simulation.physics.physics import parse_physics_config, positive
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--dt", type=float, required=True)
    p.add_argument("--eye", nargs=3, type=float, required=True)
    p.add_argument("--target", nargs=3, type=float, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    positive(args.dt, "Physics timestep")
    if args.steps < 1 or not args.enable_cameras:
        raise ValueError("Require positive steps and actual camera views")
    asset = args.asset.resolve(strict=True)
    config = validate_slender(parse_physics_config((asset.parent / "physics.yml").read_text()))
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "adapter": ADAPTER,
        "experimental": True,
        "task_acceptance": False,
        "limitations": LIMITATIONS,
        "steps": args.steps,
        "dt": args.dt,
        "object_pose_writes_after_reset": False,
        "drive_target_writes_after_reset": False,
        "attachments": False,
        "chains": config["flexible_chains"],
    }
    app = AppLauncher(args).app
    try:
        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        import torch

        if not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Cannot reload segmented candidate")
        stage = omni.usd.get_context().get_stage()
        expected = {j["path"] for c in config["flexible_chains"].values() for j in c["joints"]}
        if {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)} != expected:
            raise ValueError("Native and configured joints differ")
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or any(
                s.startswith(("OmniPhysicsDeformable", "PhysxParticle")) or "Attachment" in s
                for s in prim.GetAppliedSchemas()
            ):
                raise ValueError("Unexpected native physics in passive strand")
        links = sorted({p for c in config["flexible_chains"].values() for p in c["links"]})
        local_points = {}
        for link in links:
            path = next(p for p in config["colliders"] if p.startswith(link + "/"))
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
            if not mesh:
                raise ValueError("Segment convex collider must be a Blender mesh")
            root_transform = UsdGeom.Xformable(stage.GetPrimAtPath(link)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            validate_body_transform(root_transform)
            root_inv = root_transform.GetInverse()
            transform = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * root_inv
            points = np.asarray([transform.Transform(Gf.Vec3d(*v)) for v in mesh.GetPointsAttr().Get()])
            if not len(points) or not np.isfinite(points).all():
                raise ValueError("Invalid segment collision points")
            local_points[link] = points
        report["chain_collision_vertices_local_m"] = {path: value.tolist() for path, value in local_points.items()}
        sim = sim_utils.SimulationContext(simulation_config(config, dt=args.dt, device=args.device))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        camera = camera_rig("slender", "/World/StrandDiagnosticLight", "/World/StrandDiagnosticCamera")
        sim.reset()
        camera.set_world_poses_from_view(
            torch.tensor([args.eye], device=sim.device), torch.tensor([args.target], device=sim.device)
        )
        view = tensors.create_simulation_view("torch")
        view.set_subspace_roots("/")
        bodies = {p: view.create_rigid_body_view(p) for p in config["bodies"]}
        if any(body.count != 1 for body in bodies.values()):
            raise ValueError("Missing configured native rigid bodies")

        def sample():
            states = {
                p: torch.cat([v.get_transforms()[0], v.get_velocities()[0]]).cpu().tolist() for p, v in bodies.items()
            }
            if not np.isfinite(list(states.values())).all():
                raise ValueError("Nonfinite native state")
            bounds = {}
            for link in links:
                state = states[link]
                points = rotate_xyzw(state[3:7], local_points[link]) + state[:3]
                bounds[link] = {"min_m": points.min(0).tolist(), "max_m": points.max(0).tolist()}
            return {
                "states_xyzw": states,
                "collision_geometry_bounds": bounds,
                "chains": {name: chain_measurements(c, states) for name, c in config["flexible_chains"].items()},
            }

        def snapshot(name):
            save_frame(sim, camera, args.dt, output / name)

        report["initial"] = sample()
        report["native_initial_step"] = sim.current_time_step_index
        snapshot("initial.png")
        with (output / "samples.jsonl").open("w") as stream:
            for step in range(1, args.steps + 1):
                sim.step(render=False)
                row = {"step": step, **sample()}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        snapshot("final.png")
        report["native_final_step"] = sim.current_time_step_index
        if report["native_final_step"] - report["native_initial_step"] != args.steps:
            raise ValueError("Unexpected physics advancement")
        report.update(status="observed", final=row)
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        finish_worker(app, output, report, "observed")


if __name__ == "__main__":
    main()
