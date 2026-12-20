"""Independent native reload, state archive round-trip, reset and replay check.

This is a small mechanism check. It provides no robot, interaction or task-success
claim. Images expose reset/render problems that state transport alone cannot prove.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import camera_rig
from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.physics.physics import positive
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config
from embodied_studio.simulation.tasks.frozen_scene import FrozenPhysicsScene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--eye", nargs=3, type=float, required=True)
    parser.add_argument("--target", nargs=3, type=float, required=True)
    initial_args, _ = parser.parse_known_args()
    out = initial_args.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "task_acceptance": False,
        "scope": "independent_reload_initial_state_archive_reset_and_replay",
    }
    app = None
    try:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args()
        positive(args.dt, "Physics timestep")
        if args.steps < 1 or not args.enable_cameras:
            raise ValueError("Require positive steps and actual native images")
        from embodied_studio.simulation.environment.camera_manager.capture.render_sync import add_zero_delay_kit_args

        args.kit_args = (getattr(args, "kit_args", "") or "") + (
            " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
        )
        add_zero_delay_kit_args(args)
        app = AppLauncher(args).app

        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.physx
        import omni.timeline
        import omni.usd
        from PIL import Image
        import torch

        from embodied_studio.simulation.physics.deformable.volume import tetrahedral_measurements
        from embodied_studio.simulation.state.particle_reset import enable_particle_readback, read_particles
        from embodied_studio.simulation.state.tensor_reset import FIELDS

        asset = args.asset.resolve(strict=True)
        if not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Cannot independently load the configured scene")
        stage = omni.usd.get_context().get_stage()
        scene = FrozenPhysicsScene(asset, stage)
        sim = sim_utils.SimulationContext(
            simulation_config(scene.config, dt=args.dt, device=args.device, use_fabric=not scene.liquid_paths)
        )
        if scene.liquid_paths:
            # SimulationContext's GPU initialization overrides readback defaults.
            enable_particle_readback()
        report["simulation_settings"] = inspect_simulation_settings(sim, scene.config)
        camera = camera_rig("reset", "/World/ResetDiagnosticLight", "/World/ResetDiagnosticCamera")
        sim.reset()
        scene.capture_initial_state()
        report["initialization_step_index"] = sim.current_time_step_index
        report["initial_state_manifest"] = scene.save_initial_state(out / "initial-state")
        # Read the retained bytes back; keeping only an in-memory clone would
        # not exercise the task's state serialization contract.
        scene.load_initial_state(out / "initial-state")
        report["archive_reloaded"] = True
        volume_rest = {
            name: (
                view.get_rest_nodal_positions()[0].cpu().numpy().copy(),
                view.get_simulation_element_indices()[0].cpu().numpy().copy(),
            )
            for name, (kind, view) in scene.views.items()
            if kind == "volume"
        }

        def snapshot(name):
            before = sim.current_time_step_index
            camera.set_world_poses_from_view(
                torch.tensor([args.eye], device=sim.device), torch.tensor([args.target], device=sim.device)
            )
            sim.forward()
            for _ in range(48):
                sim.render()
                camera.update(args.dt, force_recompute=True)
                rgb = camera.data.output.get("rgb")
                if rgb is not None and rgb.ndim == 4 and rgb.shape[-1] >= 3:
                    Image.fromarray(rgb[0].cpu().numpy()[..., :3]).save(out / name)
                    break
            else:
                raise RuntimeError("Reset camera did not deliver a valid RGB frame")
            if sim.current_time_step_index != before:
                raise ValueError("Rendering unexpectedly advanced physics")

        def sample():
            states = {}
            for name, (kind, view) in scene.views.items():
                states[name] = {}
                for field in FIELDS[kind]:
                    value = getattr(view, "get_" + field)().detach().cpu().numpy()
                    if not np.isfinite(value).all():
                        raise ValueError(f"Non-finite native state: {name}.{field}")
                    states[name][field] = {
                        "shape": list(value.shape),
                        "min": float(value.min()) if value.size else None,
                        "max": float(value.max()) if value.size else None,
                    }
                if kind == "volume":
                    rest, elements = volume_rest[name]
                    positions = view.get_simulation_nodal_positions()[0].cpu().numpy()
                    quality = tetrahedral_measurements(rest, positions, elements)
                    states[name]["tet_quality"] = quality
                    if quality["inverted_elements"] or quality["minimum_ratio"] <= 0:
                        raise ValueError(f"Volume inversion/collapse during reset/replay: {name}: {quality}")
            particles = {}
            if scene.liquid_paths:
                for path, fields in read_particles(stage, scene.liquid_paths).items():
                    x, v = fields["positions"], fields["velocities"]
                    particles[path] = {
                        "count": len(x),
                        "position_min_m": x.min(0).tolist(),
                        "position_max_m": x.max(0).tolist(),
                        "max_speed_m_s": float(np.linalg.norm(v, axis=1).max()),
                    }
            return {"components": states, "particles": particles}

        def run_episode(stream, episode):
            start = sim.current_time_step_index
            for step in range(1, args.steps + 1):
                sim.step(render=False)
                if scene.liquid_paths:
                    omni.physx.get_physx_interface().update_transformations(False, True, True)
                stream.write(json.dumps({"episode": episode, "step": step, **sample()}, allow_nan=False) + "\n")
            if sim.current_time_step_index - start != args.steps:
                raise ValueError("Unexpected physics steps during explicit replay")

        def restart_liquid(write_stopped):
            timeline = omni.timeline.get_timeline_interface()
            # Pinned IsaacLab uses this guard to distinguish controlled native
            # reset from a user STOP that leaves tensor handles invalid.
            previous = sim._disable_app_control_on_stop_handle
            sim._disable_app_control_on_stop_handle = True
            try:
                sim.stop()
                write_stopped(timeline)
                if scene.liquid_paths:
                    enable_particle_readback()
                sim.reset()
                report["hard_restart_initialization_step_index"] = sim.current_time_step_index
            finally:
                sim._disable_app_control_on_stop_handle = previous

        report["initial"] = sample()
        snapshot("initial.png")
        with (out / "samples.jsonl").open("w") as stream:
            run_episode(stream, "before_reset")
            report["before_reset"] = sample()
            snapshot("before-reset.png")
            before_reset_index = sim.current_time_step_index
            report["reset"] = scene.restore(restart_liquid=restart_liquid)
            if not report["reset"]["hard_restart"] and sim.current_time_step_index != before_reset_index:
                raise ValueError("Tensor reset unexpectedly advanced physics")
            report["after_reset"] = sample()
            snapshot("after-reset.png")
            run_episode(stream, "after_reset")
        report["after_replay"] = sample()
        snapshot("final.png")
        report.update(
            status="reset_checked",
            steps_per_episode=args.steps,
            explicit_physics_steps=2 * args.steps,
            dt=args.dt,
            simulated_seconds_per_episode=args.steps * args.dt,
        )
    except (Exception, SystemExit) as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
    finally:
        finish_worker(app, out, report, "reset_checked")
    if report["status"] != "reset_checked":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
