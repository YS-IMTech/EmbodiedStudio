"""Initial-state transport for baked USD liquid points, at a stopped timeline.

The installed PhysxParticleAPI save/restore test uses stage state and timeline
stop. ParticleSystemView does not expose liquid positions. These writes are
therefore restricted to episode initialization, before native views are rebound.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from embodied_studio.simulation.state.native_contact_reports import TENSOR_DEVICE_FLAG
from embodied_studio.simulation.state.tensor_reset import RESET_ATOL, ResetError, match_status

FORMAT = "embodied-studio.particle-reset"


def enable_particle_readback():
    """Enable particle readback to USD, with world-space velocities.

    GPU pipelines suppress CPU/USD readback by default. Turning on only
    updateToUsd is insufficient and silently leaves stale particle data.
    """
    import carb
    import omni.physx.bindings._physx as physics

    settings = carb.settings.get_settings()
    settings.set_bool(TENSOR_DEVICE_FLAG, False)
    settings.set_bool(physics.SETTING_OUTPUT_VELOCITIES_LOCAL_SPACE, False)
    for name in (
        physics.SETTING_UPDATE_TO_USD,
        physics.SETTING_UPDATE_PARTICLES_TO_USD,
        physics.SETTING_UPDATE_VELOCITIES_TO_USD,
    ):
        settings.set_bool(name, True)


def refresh_particle_readback():
    """Refresh current GPU state without stepping; fail instead of reading stale USD."""
    import carb
    import omni.physx
    import omni.physx.bindings._physx as physics

    settings = carb.settings.get_settings()
    if settings.get(TENSOR_DEVICE_FLAG) or not all(
        settings.get(name)
        for name in (
            physics.SETTING_UPDATE_TO_USD,
            physics.SETTING_UPDATE_PARTICLES_TO_USD,
            physics.SETTING_UPDATE_VELOCITIES_TO_USD,
        )
    ):
        raise ResetError("Particle readback was disabled by native initialization")
    # SimulationManager's view-creation callback submits a warmup update
    # without fetching it. Synchronize that pending work, never add a step.
    omni.physx.get_physx_simulation_interface().fetch_results()
    omni.physx.get_physx_interface().update_transformations(False, True, True)


def read_particles(stage, paths):
    from pxr import PhysxSchema, UsdGeom

    result = {}
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        points = UsdGeom.Points(prim)
        if not points or not prim.HasAPI(PhysxSchema.PhysxParticleSetAPI):
            raise ResetError(f"Expected a baked liquid points prim: {path}")
        result[path] = {}
        for name, attribute in (("positions", points.GetPointsAttr()), ("velocities", points.GetVelocitiesAttr())):
            values = np.array(attribute.Get(), dtype=np.float32, copy=True)
            if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
                raise ResetError(f"Invalid native liquid state: {path}.{name}")
            result[path][name] = values
        if result[path]["positions"].shape != result[path]["velocities"].shape:
            raise ResetError("Liquid positions and velocities have different particle counts")
    return result


@dataclass
class ParticleResetState:
    asset: Path
    arrays: dict

    @classmethod
    def capture(cls, asset, stage, paths):
        arrays = read_particles(stage, paths)
        for values in arrays.values():
            for value in values.values():
                value.setflags(write=False)
        return cls(Path(asset), arrays)

    def restore_stopped(self, asset, stage, timeline):
        """Caller must stop the world and subsequently reinitialize ALL native views."""
        from pxr import UsdGeom, Vt

        if Path(asset) != Path(self.asset) or not timeline.is_stopped():
            raise ResetError("Liquid initial state requires the same asset and a stopped timeline")
        current = read_particles(stage, self.arrays)
        for path, fields in self.arrays.items():
            for name, values in fields.items():
                if values.shape != current[path][name].shape or not np.isfinite(values).all():
                    raise ResetError("Liquid count changed; reset must not delete or invent particles")
        for path, fields in self.arrays.items():
            points = UsdGeom.Points(stage.GetPrimAtPath(path))
            if not points.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(fields["positions"].copy())):
                raise ResetError("Failed to restore initial liquid positions")
            if not points.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(fields["velocities"].copy())):
                raise ResetError("Failed to restore initial liquid velocities")
        return {"particle_sets": list(self.arrays), "requires_native_reinitialization": True}

    def compare(self, stage, *, atol=RESET_ATOL):
        current = read_particles(stage, self.arrays)
        results = {}
        for path, fields in self.arrays.items():
            results[path] = {}
            for name, values in fields.items():
                if current[path][name].shape != values.shape:
                    raise ResetError("Liquid reset changed particle count")
                error = float(np.abs(current[path][name] - values).max(initial=0))
                results[path][name] = {"max_abs_error": error, "matches": error <= atol}
        return {
            "status": match_status(results),
            "absolute_tolerance": atol,
            "sets": results,
            "scope": "particle_state_only_isosurface_requires_visual_check",
        }

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        paths = list(self.arrays)
        file = directory / "particles.npz"
        np.savez_compressed(
            file,
            **{f"set_{i}_{field}": value for i, path in enumerate(paths) for field, value in self.arrays[path].items()},
        )
        manifest = {"format": FORMAT, "asset": Path(self.asset).name, "paths": paths}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest

    @classmethod
    def load(cls, directory, *, asset):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        file = directory / "particles.npz"
        if manifest.get("format") != FORMAT or manifest.get("asset") != Path(asset).name:
            raise ResetError("Particle initial state or its asset binding changed")
        paths = manifest["paths"]
        expected = {f"set_{i}_{field}" for i in range(len(paths)) for field in ("positions", "velocities")}
        arrays = {}
        with np.load(file, allow_pickle=False) as data:
            if len(paths) != len(set(paths)) or set(data.files) != expected:
                raise ResetError("Particle initial-state inventory changed")
            for i, path in enumerate(paths):
                arrays[path] = {
                    field: np.array(data[f"set_{i}_{field}"], copy=True) for field in ("positions", "velocities")
                }
                for value in arrays[path].values():
                    value.setflags(write=False)
        return cls(Path(asset), arrays)
