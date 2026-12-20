"""IsaacLab geometry import/render check; does not validate task physics.

Run in the pinned simulation environment. The output directory must be new.
This entry point intentionally imports IsaacLab only after CLI parsing.
"""

import argparse
from pathlib import Path
import traceback

from embodied_studio.authoring.checks.workers import CAMERA_RIGS, camera_rig
from embodied_studio.authoring.tools.process import finish_worker


def warmup_camera(sim, camera):
    """Let the renderer produce a frame before IsaacLab allocates RGB buffers.

    The pinned Camera allocates from its first annotator output. Reading during
    the first warmup step can permanently allocate an empty (0-sized) buffer,
    then fail when a normal frame arrives. No private buffer mutation or
    fabricated image is used here.
    """
    for _ in range(24):
        sim.step()
    camera.update(sim.get_physics_dt(), force_recompute=True)
    return camera.data.output["rgb"][0]


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eye", type=float, nargs=3, required=True)
    parser.add_argument("--target", type=float, nargs=3, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    asset = args.asset.resolve(strict=True)
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "starting", "native_physics": "not_run", "task_acceptance": False}
    application = AppLauncher(args).app
    try:
        import isaaclab.sim as sim_utils
        import numpy as np
        from PIL import Image
        from pxr import Usd, UsdGeom
        import torch

        source = Usd.Stage.Open(str(asset))
        if source is None:
            raise ValueError("Cannot open scene USD")
        if UsdGeom.GetStageMetersPerUnit(source) != 1.0 or UsdGeom.GetStageUpAxis(source) != "Z":
            raise ValueError("Expected Blender metre/Z-up export")
        report["mesh_count"] = sum(prim.IsA(UsdGeom.Mesh) for prim in source.Traverse())
        report["meshes"] = [str(prim.GetPath()) for prim in source.Traverse() if prim.IsA(UsdGeom.Mesh)]
        if report["mesh_count"] == 0:
            raise ValueError("No scene meshes")
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device=args.device))
        cfg = sim_utils.UsdFileCfg(usd_path=str(asset))
        cfg.func("/World/AuthoredScene", cfg)
        import omni.usd

        from embodied_studio.authoring.construction.appearance.visual_materials import validate_visual_materials

        report["visual_materials"] = validate_visual_materials(
            omni.usd.get_context().get_stage(), "/World/AuthoredScene"
        )
        camera = camera_rig("preview", "/World/PreviewLight", "/World/PreviewCamera")
        sim.reset()
        camera.set_world_poses_from_view(
            torch.tensor([args.eye], device=sim.device),
            torch.tensor([args.target], device=sim.device),
        )
        # Render warmup only. No bodies, contacts or robot behavior are qualified.
        pixels = warmup_camera(sim, camera).detach().cpu().numpy()
        size = CAMERA_RIGS["preview"]["camera"]
        if (
            pixels.dtype != np.uint8
            or pixels.shape[:2] != (size["height"], size["width"])
            or not np.isfinite(pixels).all()
        ):
            raise ValueError("Invalid native camera frame")
        Image.fromarray(pixels[:, :, :3]).save(output / "preview.png")
        report.update(status="loaded_and_rendered", frame_shape=list(pixels.shape))
        from embodied_studio.simulation.scene_view import export_static

        report["scene_view"] = export_static(omni.usd.get_context().get_stage(), output / "_scene3d")
    except Exception as exc:
        report.update(status="failed", error=str(exc), error_type=type(exc).__name__, traceback=traceback.format_exc())
        # os._exit in finally bypasses Python's normal exception printer.
        traceback.print_exc()
    finally:
        finish_worker(application, output, report, "loaded_and_rendered")


if __name__ == "__main__":
    main()
