"""Fresh native mechanism reload with finite-force drive commands and evidence."""

import argparse
import json
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import camera_rig, save_frame
from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.physics.articulation.mechanism import (
    ADAPTER,
    LIMITATIONS,
    validate_mechanism,
    validate_probe_plan,
)
from embodied_studio.simulation.physics.diagnostic_fixture import PLAN_KEY, ROOT, compose_config, compose_stage
from embodied_studio.simulation.physics.physics import parse_physics_config
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config


def diagnostic_config(fixture, config, plan, operation):
    """Compose the fixture the plan declares; return the configuration and the plan without the declaration."""
    if fixture:
        if PLAN_KEY not in plan:
            raise ValueError("An additive fixture must be explicitly declared in the retained plan")
        config = compose_config(config, parse_physics_config((fixture.parent / "physics.yml").read_text()), operation)
    elif PLAN_KEY in plan:
        raise ValueError("The declared fixture was not supplied by the host")
    return config, {k: v for k, v in plan.items() if k != PLAN_KEY}


def diagnostic_stage(fixture, asset, out, report):
    """The stage to open: the asset itself, or the asset composed with the host-supplied fixture."""
    if not fixture:
        return asset
    report.update(fixture_namespace=ROOT)
    return compose_stage(asset, fixture, out / "diagnostic-scene.usda")


def drive_phases(phases, dt, command, advance):
    """Command linearly interpolated drive targets and advance one physics step per row.

    Yields each row with whether it ends its phase.
    """
    step = 0
    for index, phase in enumerate(phases):
        for k in range(1, phase["steps"] + 1):
            alpha = k / phase["steps"]
            targets = {path: start + alpha * (phase["end"][path] - start) for path, start in phase["start"].items()}
            command(targets)
            advance()
            step += 1
            yield {"step": step, "phase": index, "time_s": step * dt, "targets": targets}, k == phase["steps"]


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--dt", type=float, required=True)
    p.add_argument("--eye", nargs=3, type=float, required=True)
    p.add_argument("--target", nargs=3, type=float, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    asset = args.asset.resolve(strict=True)
    config = parse_physics_config((asset.parent / "physics.yml").read_text())
    plan = json.loads(args.plan.read_text())
    config, probe_plan = diagnostic_config(args.fixture, config, plan, "probe-mechanism")
    phases = validate_probe_plan(probe_plan, validate_mechanism(config), args.dt)
    if not args.enable_cameras:
        raise ValueError("Enable cameras for mechanism evidence")
    out = args.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "adapter": ADAPTER,
        "experimental": True,
        "task_acceptance": False,
        "plan": plan,
        "dt": args.dt,
        "steps": sum(phase["steps"] for phase in phases),
        "limitations": LIMITATIONS,
        "pose_or_joint_state_writes_after_reset": False,
        "command_type": "finite_force_drive_targets",
        "scope": "Developer mechanism exercise, not a robot policy result or task acceptance",
    }
    app = AppLauncher(args).app
    try:
        import isaaclab.sim as sim_utils
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import UsdPhysics
        import torch

        from embodied_studio.simulation.physics.articulation.joint_observer import JointObserver
        from embodied_studio.simulation.physics.rigid.rigid_interaction import (
            RigidInteractionObserver,
            enable_contact_observations,
        )

        asset = diagnostic_stage(args.fixture, asset, out, report)
        if not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Cannot open mechanism USD")
        stage = omni.usd.get_context().get_stage()
        joints = {str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)}
        if joints != set(config["joints"]):
            raise ValueError("Configured and loaded joint paths differ")
        sim = sim_utils.SimulationContext(simulation_config(config, dt=args.dt, device=args.device))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        camera = camera_rig("mechanism", "/World/MechanismLight", "/World/MechanismCamera")
        observation_spec = plan.get("rigid_observations")
        if observation_spec is not None:
            enable_contact_observations(stage, observation_spec)
        sim.reset()
        camera.set_world_poses_from_view(
            torch.tensor([args.eye], device=sim.device), torch.tensor([args.target], device=sim.device)
        )
        view = tensors.create_simulation_view("torch")
        view.set_subspace_roots("/")
        observer = JointObserver(view, config)
        report.update(observer.metadata())
        interaction = None
        if observation_spec is not None:
            interaction = RigidInteractionObserver(view, stage, config, observation_spec, observer.sample(), args.dt)
            report.update(interaction.metadata())

        def sample():
            state = observer.sample()
            if interaction is not None:
                state.update(interaction.sample(state))
            return state

        def snapshot(name):
            save_frame(sim, camera, args.dt, out / name)

        report["initial"] = sample()
        report["native_initial_step"] = sim.current_time_step_index
        snapshot("initial.png")
        with (out / "samples.jsonl").open("w") as stream:
            for row, phase_end in drive_phases(phases, args.dt, observer.command, lambda: sim.step(render=False)):
                row.update(sample())
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if phase_end:
                    snapshot(f"phase-{row['phase']:02d}.png")
        snapshot("final.png")
        report["native_final_step"] = sim.current_time_step_index
        if report["native_final_step"] - report["native_initial_step"] != report["steps"]:
            raise ValueError("Unexpected physics steps outside the probe sequence")
        report.update(status="observed", final={k: row[k] for k in ("joints", "rigid_states_xyzw")})
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        finish_worker(app, out, report, "observed")


if __name__ == "__main__":
    main()
