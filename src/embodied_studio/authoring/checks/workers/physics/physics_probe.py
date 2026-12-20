"""Observe a baked rigid scene in an independent native process.

No robot, pose interventions after reset, task scoring or inferred acceptance.
Return actual mass and state trajectories for construction feedback.
"""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.physics.physics import parse_physics_config
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--dt", type=float, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.steps <= 0 or not math.isfinite(args.dt) or args.dt <= 0:
        raise ValueError("Provide positive steps and timestep")
    asset = args.asset.resolve(strict=True)
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "task_acceptance": False,
        "scope": "Passive rigid-body observation; no robot or task-specific qualification",
        "steps": args.steps,
        "dt": args.dt,
        "simulation_seconds": args.steps * args.dt,
        "object_pose_writes_after_reset": False,
        "quaternion_order": "wxyz",
    }
    app = AppLauncher(args).app
    try:
        import isaaclab.sim as sim_utils
        import omni.usd
        import torch

        from embodied_studio.simulation.state.rigid_contact_details import RigidContactDetails
        from embodied_studio.simulation.tasks.rigid_scene import FrozenRigidScene

        config = parse_physics_config((asset.parent / "physics.yml").read_text())
        sim = sim_utils.SimulationContext(simulation_config(config, dt=args.dt, device=args.device))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        scene = FrozenRigidScene(asset, SimpleNamespace(num_envs=1, rigid_objects={}), "/World/AuthoredScene")
        from embodied_studio.simulation.physics.rigid.body_controls import inspect_body_controls

        report["body_controls"] = inspect_body_controls(
            omni.usd.get_context().get_stage(),
            config,
            root="/World/AuthoredScene",
        )
        contacts = RigidContactDetails(omni.usd.get_context().get_stage(), config, "/World/AuthoredScene")
        sim.reset()
        scene.reset()
        contacts.initialize()
        report["contact_diagnostics"] = contacts.metadata()
        masses = {name: body.root_physx_view.get_masses().cpu().tolist() for name, body in scene.bodies.items()}
        report["native_masses_kg"] = masses
        report["initial"] = {name: body.data.root_state_w[0].cpu().tolist() for name, body in scene.bodies.items()}
        minima, maxima = {}, {}
        with (output / "samples.jsonl").open("w") as samples, (output / "contacts.jsonl").open("w") as contact_rows:
            for step in range(1, args.steps + 1):
                sim.step(render=False)
                states = {}
                for name, body in scene.bodies.items():
                    body.update(sim.get_physics_dt())
                    state = body.data.root_state_w[0]
                    if not torch.isfinite(state).all():
                        raise ValueError(f"Non-finite body state at step {step}: {name}")
                    states[name] = state.cpu().tolist()
                    position = states[name][:3]
                    minima[name] = [min(a, b) for a, b in zip(minima.get(name, position), position)]
                    maxima[name] = [max(a, b) for a, b in zip(maxima.get(name, position), position)]
                samples.write(json.dumps({"step": step, "states": states}, allow_nan=False) + "\n")
                tick = sim.current_time_step_index
                contact_rows.write(
                    json.dumps({"step": step, "bodies": contacts.sample(args.dt)}, allow_nan=False) + "\n"
                )
                if sim.current_time_step_index != tick:
                    raise RuntimeError("Reading native contact points advanced physics")
        report.update(status="observed", final=states, position_min_m=minima, position_max_m=maxima)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    finally:
        finish_worker(app, output, report, "observed")


if __name__ == "__main__":
    main()
