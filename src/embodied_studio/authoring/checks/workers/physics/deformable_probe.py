"""Independent passive reload of explicitly configured development surface or volume bodies.

Every physics step is measured; with --volume, simulation and collision nodes are
measured separately. Initial/final node arrays and images are retained in addition
to the per-step measurements; no invisible constraints or node/pose writes are
used. Contact forces and robot manipulation are not tested.
"""

import argparse
import json
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import camera_rig, save_frame
from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.measurements.node_motion import NodeMotionWindow
from embodied_studio.simulation.physics.deformable import surface, volume
from embodied_studio.simulation.physics.deformable.fabric_visual import surface_body_path
from embodied_studio.simulation.physics.physics import parse_physics_config, positive
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--eye", nargs=3, type=float, required=True)
    parser.add_argument("--target", nargs=3, type=float, required=True)
    parser.add_argument("--volume", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    kind = "volume" if args.volume else "surface"
    positive(args.dt, "Physics timestep")
    if args.steps < 1 or not args.enable_cameras:
        raise ValueError(f"Supply positive steps and enable cameras for {kind} observations")
    asset = args.asset.resolve(strict=True)
    validate = volume.validate_volume if args.volume else surface.validate_surface
    config = validate(parse_physics_config((asset.parent / "physics.yml").read_text()))
    deformable = volume if args.volume else surface
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "adapter": deformable.ADAPTER,
        "experimental": True,
        "task_acceptance": False,
        "limitations": deformable.LIMITATIONS,
        "steps": args.steps,
        "dt": args.dt,
        "simulation_seconds": args.steps * args.dt,
        "node_writes_after_reset": False,
        "object_pose_writes_after_reset": False,
        "attachments": False,
        "scope": f"Passive {'volume' if args.volume else 'sheet'} deformation and rigid surroundings; "
        "no interaction qualification",
        **({"volume_measurements_schema_version": 1} if args.volume else {}),
        "node_diagnostics_schema_version": 1,
    }
    bodies_key = kind + "s"
    app = AppLauncher(args).app
    try:
        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import UsdPhysics
        import torch

        if not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError(f"Cannot reload configured {kind} USD")
        stage = omni.usd.get_context().get_stage()
        actual = set()
        for prim in stage.Traverse():
            schemas = prim.GetAppliedSchemas()
            if prim.IsA(UsdPhysics.Joint) or any("Attachment" in s or "Particle" in s for s in schemas):
                raise ValueError(f"Passive {kind} adapter does not support inherited joints, attachments or particles")
            if prim.HasAPI("OmniPhysics" + kind.title() + "DeformableSimAPI"):
                actual.add(str(prim.GetPath().GetParentPath()) if args.volume else surface_body_path(prim))
        if actual != set(config[kind + "_bodies"]):
            raise ValueError(f"Configured and loaded {kind} paths differ")
        sim = sim_utils.SimulationContext(simulation_config(config, dt=args.dt, device=args.device))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        camera = camera_rig(
            "deformable", f"/World/{kind.title()}DiagnosticLight", f"/World/{kind.title()}DiagnosticCamera"
        )
        sim.reset()
        camera.set_world_poses_from_view(
            torch.tensor([args.eye], device=sim.device), torch.tensor([args.target], device=sim.device)
        )
        view = tensors.create_simulation_view("torch")
        view.set_subspace_roots("/")
        create = view.create_volume_deformable_body_view if args.volume else view.create_surface_deformable_body_view
        bodies = {path: create(path) for path in actual}
        if any(body.count != 1 for body in bodies.values()):
            raise ValueError(f"Expected one native body at every configured {kind} path")
        rigid = {path: view.create_rigid_body_view(path) for path in config["bodies"]}
        if any(body.count != 1 for body in rigid.values()):
            raise ValueError("Configured rigid body missing from native view")
        initial = {path: body.get_simulation_nodal_positions()[0].cpu().numpy().copy() for path, body in bodies.items()}
        elements = {
            path: body.get_simulation_element_indices()[0].cpu().numpy().copy() for path, body in bodies.items()
        }
        if args.volume:
            rest = {path: body.get_rest_nodal_positions()[0].cpu().numpy().copy() for path, body in bodies.items()}
            for path, body in bodies.items():
                if not np.array_equal(body.get_rest_element_indices()[0].cpu().numpy(), elements[path]):
                    raise ValueError("Unsupported native rest/simulation topology mapping")
            report["tet_reference"] = "native_rest_shape"
        report[bodies_key] = {
            path: {
                "node_count": len(initial[path]),
                "element_count": len(elements[path]),
                "mass_kg_authored": stage.GetPrimAtPath(path).GetAttribute("omniphysics:mass").Get(),
                "array_key": f"{kind}_{i}",
            }
            for i, path in enumerate(sorted(bodies))
        }
        arrays = {}
        windows = {path: NodeMotionWindow(final_step=args.steps, dt=args.dt) for path in bodies}

        def sample(step):
            states = {}
            diagnostics = {}
            collision_states = {}
            quality = {}
            for path, body in bodies.items():
                x = body.get_simulation_nodal_positions()[0].cpu().numpy().copy()
                velocity = body.get_simulation_nodal_velocities()[0].cpu().numpy().copy()
                if x.shape != initial[path].shape or not np.isfinite(x).all() or not np.isfinite(velocity).all():
                    raise ValueError(f"Invalid native node state: {path}")
                windows[path].add(step, x, velocity)
                states[path] = surface.node_measurements(initial[path], x, velocity)
                diagnostics[path] = surface.node_diagnostics(x, velocity)
                key = report[bodies_key][path]["array_key"]
                arrays[key + "_final"] = x
                arrays[key + "_final_velocity"] = velocity
                if args.volume:
                    c = body.get_collision_nodal_positions()[0].cpu().numpy().copy()
                    if c.ndim != 2 or c.shape[1] != 3 or not len(c) or not np.isfinite(c).all():
                        raise ValueError(f"Invalid collision nodes: {path}")
                    collision_states[path] = {
                        "min_m": c.min(0).tolist(),
                        "max_m": c.max(0).tolist(),
                        "node_count": len(c),
                    }
                    quality[path] = volume.tetrahedral_measurements(rest[path], x, elements[path])
                    arrays[key + "_collision_final"] = c
            rigid_states = {}
            for path, body in rigid.items():
                state = torch.cat([body.get_transforms()[0], body.get_velocities()[0]])
                if not torch.isfinite(state).all():
                    raise ValueError(f"Invalid native rigid state: {path}")
                rigid_states[path] = state.cpu().tolist()
            result = {bodies_key: states, kind + "_diagnostics": diagnostics, "rigid_states_xyzw": rigid_states}
            if args.volume:
                result.update(collision_bounds=collision_states, tet_quality=quality)
            return result

        def snapshot(name):
            save_frame(sim, camera, args.dt, output / name)

        report["initial"] = sample(0)
        report["native_initial_step"] = sim.current_time_step_index
        report["native_initial_time_s"] = sim.current_time
        snapshot("initial.png")
        with (output / "samples.jsonl").open("w") as stream:
            for step in range(1, args.steps + 1):
                sim.step(render=False)
                row = {"step": step, **sample(step)}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        snapshot("final.png")
        for path, x in initial.items():
            key = report[bodies_key][path]["array_key"]
            arrays[key + "_initial"] = x
            arrays[key + "_elements"] = elements[path]
            if args.volume:
                arrays[key + "_rest"] = rest[path]
        report["node_motion_windows"] = {path: window.result() for path, window in windows.items()}
        for path, window in windows.items():
            arrays.update(window.arrays(report[bodies_key][path]["array_key"]))
        np.savez_compressed(output / "nodes.npz", **arrays)
        report.update(native_final_step=sim.current_time_step_index, native_final_time_s=sim.current_time)
        if report["native_final_step"] - report["native_initial_step"] != args.steps:
            raise ValueError("Unexpected physics advance outside requested steps")
        report.update(status="observed", final={key: value for key, value in row.items() if key != "step"})
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        finish_worker(app, output, report, "observed")


if __name__ == "__main__":
    main()
