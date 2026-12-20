"""Fresh finite-force joint/deformable contact exercise without pose writes."""

import argparse
import json
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import camera_rig, save_frame
from embodied_studio.authoring.checks.workers.physics.mechanism_probe import (
    diagnostic_config,
    diagnostic_stage,
    drive_phases,
)
from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.measurements.contact_observer import DeformableObserver, MixedDeformableObserver
from embodied_studio.simulation.physics.articulation.contact import (
    ADAPTER,
    LIMITATIONS,
    deformable_kinds,
    invalid_element_failure,
    validate_contact,
    validate_contact_plan,
)
from embodied_studio.simulation.physics.physics import parse_physics_config
from embodied_studio.simulation.physics.simulation_settings import inspect_simulation_settings, simulation_config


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
    config, probe_plan = diagnostic_config(args.fixture, config, plan, "probe-contact")
    phases = validate_contact_plan(probe_plan, validate_contact(config), args.dt)
    if not args.enable_cameras:
        raise ValueError("Enable cameras for contact evidence")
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
        "scope": "Finite-force joint/deformable contact fixture; not robot operation or task acceptance",
        "deformable_kind": config["deformable_kind"],
        "node_writes_after_reset": False,
        "object_pose_writes_after_reset": False,
        "attachments": bool(config.get("surface_rigid_bonds")),
        "surface_rigid_bonds": config.get("surface_rigid_bonds", {}),
    }
    app = AppLauncher(args).app
    try:
        import isaaclab.sim as sim_utils
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import UsdPhysics
        import torch

        from embodied_studio.simulation.measurements.contact_geometry import ContactGeometryObserver
        from embodied_studio.simulation.physics.articulation.chain_observer import ChainObserver
        from embodied_studio.simulation.physics.articulation.joint_observer import JointObserver
        from embodied_studio.simulation.physics.rigid.rigid_interaction import (
            RigidInteractionObserver,
            enable_contact_observations,
        )

        asset = diagnostic_stage(args.fixture, asset, out, report)
        if not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Cannot open contact USD")
        stage = omni.usd.get_context().get_stage()
        joints = {str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)}
        expected_joints = set(config["joints"]) | {
            j["path"] for c in config.get("flexible_chains", {}).values() for j in c["joints"]
        }
        if joints != expected_joints:
            raise ValueError("Configured and loaded joint paths differ")
        from embodied_studio.simulation.physics.deformable.surface_rigid_bonds import inspect_bonds, sample_bonds

        report["structural_bond_inventory"] = inspect_bonds(stage, config)
        kinds = deformable_kinds(config)
        expected = {kind: set(config.get(kind + "_bodies", {})) for kind in ("surface", "volume")}
        observed = {kind: set() for kind in ("surface", "volume")}
        from embodied_studio.simulation.physics.deformable.fabric_visual import surface_body_path

        for prim in stage.Traverse():
            schemas = prim.GetAppliedSchemas()
            if any("Attachment" in name or "Particle" in name for name in schemas):
                raise ValueError("Contact fixture does not permit attachments or particles")
            for kind in observed:
                if prim.HasAPI("OmniPhysics" + kind.title() + "DeformableSimAPI"):
                    observed[kind].add(
                        str(prim.GetPath().GetParentPath()) if kind == "volume" else surface_body_path(prim)
                    )
        if observed != expected:
            raise ValueError("Loaded deformables differ from explicit contact configuration")
        sim = sim_utils.SimulationContext(simulation_config(config, dt=args.dt, device=args.device))
        report["simulation_settings"] = inspect_simulation_settings(sim, config)
        camera = camera_rig("contact", "/World/ContactLight", "/World/ContactCamera")
        rigid_spec = plan.get("rigid_observations")
        if rigid_spec is not None:
            enable_contact_observations(stage, rigid_spec)
        sim.reset()
        camera.set_world_poses_from_view(
            torch.tensor([args.eye], device=sim.device),
            torch.tensor([args.target], device=sim.device),
        )
        view = tensors.create_simulation_view("torch")
        view.set_subspace_roots("/")
        mechanism = JointObserver(view, config)
        report.update(mechanism.metadata())
        rigid_observer = None
        if rigid_spec is not None:
            rigid_observer = RigidInteractionObserver(view, stage, config, rigid_spec, mechanism.sample(), args.dt)
            report.update(rigid_observer.metadata())
        observer = MixedDeformableObserver if len(kinds) == 2 else DeformableObserver
        deformable = observer(view, stage, config, plan, steps=report["steps"], dt=args.dt)
        report.update(deformable.metadata())
        chain = ChainObserver(stage, config) if "flexible_chains" in config else None
        if chain is not None:
            report.update(chain.metadata())

        penetration = (
            ContactGeometryObserver(stage, config, plan["penetration_pairs"]) if plan.get("penetration_pairs") else None
        )
        if penetration is not None:
            report.update(penetration.metadata())

        from embodied_studio.simulation.measurements.deformable_overlap import DeformablePairObserver

        pairs = DeformablePairObserver(view, stage, plan["deformable_pairs"]) if plan.get("deformable_pairs") else None
        if pairs is not None:
            report.update(pairs.metadata())

        from embodied_studio.simulation.measurements.node_passage import NodePassageObserver

        passages = NodePassageObserver(plan["passages"]) if plan.get("passages") else None

        def sample(step):
            state = mechanism.sample()
            if rigid_observer is not None:
                state.update(rigid_observer.sample(state))
            if chain is not None:
                state.update(chain.sample(state["rigid_states_xyzw"]))
            result = {**state, **deformable.sample(step)}
            if config.get("surface_rigid_bonds"):
                result["structural_bond_states"] = sample_bonds(
                    config, deformable.collision_positions, state["rigid_states_xyzw"]
                )
            if penetration is not None:
                result["node_penetration"] = penetration.sample(
                    deformable.collision_positions, state["rigid_states_xyzw"]
                )
            if pairs is not None:
                result["deformable_intrusion"] = pairs.sample(deformable.collision_positions)
            if passages is not None:
                result["node_passages"] = passages.sample(deformable.collision_positions)
            return result

        def snapshot(name):
            before = sim.current_time_step_index
            save_frame(sim, camera, args.dt, out / name)
            if sim.current_time_step_index != before:
                raise ValueError("Contact diagnostic rendering unexpectedly advanced physics")

        report["initial"] = sample(0)
        report["native_initial_step"] = sim.current_time_step_index
        snapshot("initial.png")
        with (out / "samples.jsonl").open("w") as stream:
            for row, phase_end in drive_phases(phases, args.dt, mechanism.command, lambda: sim.step(render=False)):
                row.update(sample(row["step"]))
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                failure = invalid_element_failure(row, plan.get("abort_on_invalid_tetrahedra", False))
                if failure is not None:
                    stream.flush()
                    report.update(
                        failure=failure,
                        failure_sample=row,
                        completed_steps=row["step"],
                        native_final_step=sim.current_time_step_index,
                    )
                    snapshot("failure.png")
                    raise ValueError("Native element inversion/collapse; partial failure evidence retained")
                if phase_end:
                    snapshot(f"phase-{row['phase']:02d}.png")
        snapshot("final.png")
        report["native_final_step"] = sim.current_time_step_index
        if report["native_final_step"] - report["native_initial_step"] != report["steps"]:
            raise ValueError("Unexpected physics steps outside the probe sequence")
        report["node_motion_windows"] = deformable.finish(out)
        report.update(
            status="observed",
            final={k: v for k, v in row.items() if k not in {"step", "phase", "time_s", "targets"}},
        )
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        finish_worker(app, out, report, "observed")


if __name__ == "__main__":
    main()
