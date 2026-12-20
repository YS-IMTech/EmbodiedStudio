"""Inspect configured collision geometry without advancing physics."""

import argparse
from pathlib import Path

from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.json_files import write_json


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-pose", type=float, nargs=7, required=True)
    parser.add_argument("--frame-bias", type=float, nargs=3, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    report = {"status": "starting", "task_acceptance": False}
    try:
        import omni.usd

        from embodied_studio.simulation.geometry.collision_world import collision_snapshot

        asset = args.asset.resolve(strict=True)
        if not omni.usd.get_context().open_stage(str(asset)):
            raise ValueError("Cannot open configured scene")
        stage = omni.usd.get_context().get_stage()
        snapshot = collision_snapshot(stage, "/Scene", args.robot_pose, args.frame_bias)
        write_json(output / "collision-world.json", snapshot)
        report.update(
            status="inspected",
            collision_geometry_ready=snapshot["ready"],
            collider_count=snapshot["collider_count"],
            entries=snapshot["entries"],
            issues=snapshot["issues"],
            scope=snapshot["scope"],
            pose_source=snapshot["pose_source"],
            robot_pose_wxyz=args.robot_pose,
            frame_bias_m=args.frame_bias,
        )
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    finally:
        finish_worker(app, output, report, "inspected")


if __name__ == "__main__":
    main()
