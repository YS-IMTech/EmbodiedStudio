"""Bake explicit physics (rigid or one configured adapter) into a new portable USD candidate.

Run with the pinned IsaacLab Python. This performs authoring and dependency
checks, not a simulation acceptance test. Never overwrite an earlier candidate.
"""

import argparse
from importlib import import_module
from pathlib import Path
import shutil

from embodied_studio.authoring.tools.process import finish_worker
from embodied_studio.simulation.physics.physics import apply_physics, parse_physics_config, validate_physics

# Experimental adapters by module; each defines validate_<name>, apply_<name>, ADAPTER and LIMITATIONS,
# where <name> is the adapter with underscores.
ADAPTERS = {
    "planar": "embodied_studio.simulation.physics.rigid.passive_planar",
    "surface": "embodied_studio.simulation.physics.deformable.surface",
    "mechanism": "embodied_studio.simulation.physics.articulation.mechanism",
    "volume": "embodied_studio.simulation.physics.deformable.volume",
    "liquid": "embodied_studio.simulation.physics.particles.liquid",
    "slender": "embodied_studio.simulation.physics.articulation.slender",
    "contact": "embodied_studio.simulation.physics.articulation.contact",
    "actuated-liquid": "embodied_studio.simulation.physics.articulation.actuated_liquid",
}


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=("rigid", *ADAPTERS), default="rigid")
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    asset, config_path = args.asset.resolve(strict=True), args.config.resolve(strict=True)
    module = import_module(ADAPTERS[args.adapter]) if args.adapter in ADAPTERS else None
    validate, apply = validate_physics, apply_physics
    if module is not None:
        name = args.adapter.replace("-", "_")
        validate, apply = getattr(module, "validate_" + name), getattr(module, "apply_" + name)
    config_bytes = config_path.read_bytes()
    config = validate(parse_physics_config(config_bytes.decode()))
    if asset.name != "scene.usdc":
        raise ValueError("Select the Blender build's scene.usdc")
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "starting",
        "native_simulation": "not_run",
        "task_acceptance": False,
    }
    application = AppLauncher(args).app
    try:
        from pxr import Usd, UsdUtils

        def dependencies(path, root):
            layers, resources, unresolved = UsdUtils.ComputeAllDependencies(str(path))
            if unresolved:
                raise ValueError(f"Unresolved USD dependencies: {unresolved}")
            files = {Path(layer.realPath).resolve(strict=True) for layer in layers}
            files |= {Path(item).resolve(strict=True) for item in resources}
            if any(not item.is_file() or not item.is_relative_to(root) for item in files):
                raise ValueError("USD resources must be retained within the Blender output directory")
            return files

        source_files = dependencies(asset, asset.parent)
        if any(p.relative_to(asset.parent).as_posix() in {"physics.yml", "report.json"} for p in source_files):
            raise ValueError("Source dependencies conflict with reserved configuration/report names")
        for path in source_files:
            relative = path.relative_to(asset.parent)
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        # Detect absolute references back to the authoring machine as well.
        dependencies(output / "scene.usdc", output.resolve())
        stage = Usd.Stage.Open(str(output / "scene.usdc"))
        if stage is None:
            raise ValueError("Cannot open copied USD")
        if args.adapter in {"volume", "liquid", "contact", "actuated-liquid"}:
            import omni.usd

            if not omni.usd.get_context().open_stage(str(output / "scene.usdc")):
                raise ValueError("Cannot open current stage for native geometry processing")
            stage = omni.usd.get_context().get_stage()
        authored = apply(stage, config)
        if authored is not None:
            report["authored"] = authored
        stage.GetRootLayer().Save()
        (output / "physics.yml").write_bytes(config_bytes)
        dependencies(output / "scene.usdc", output.resolve())
        report.update(status="configured", effective_parameters=config)
        if module is not None:
            report.update(adapter=module.ADAPTER, experimental=True, limitations=module.LIMITATIONS)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    finally:
        finish_worker(application, output, report, "configured")


if __name__ == "__main__":
    main()
