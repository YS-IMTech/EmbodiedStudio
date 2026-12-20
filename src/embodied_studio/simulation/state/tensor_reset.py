"""Reset state for native rigid, jointed and FEM scene components, bound to their scene asset.

The get/set pairs follow Omni Physics tensors 107.3.26. Call capture after native
initialization, before advancing task physics; call restore only at an episode
reset. This module never advances physics or substitutes reset writes for actions.
Liquid particles use a different lifecycle and are not claimed by this adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

FIELDS = {
    "rigid": ("transforms", "velocities"),
    "articulation": (
        "root_transforms",
        "root_velocities",
        "dof_positions",
        "dof_velocities",
        "dof_position_targets",
        "dof_velocity_targets",
        "dof_actuation_forces",
    ),
    "surface": ("simulation_nodal_positions", "simulation_nodal_velocities"),
    "volume": (
        "simulation_nodal_positions",
        "simulation_nodal_velocities",
        "simulation_nodal_kinematic_targets",
    ),
}
FORMAT = "embodied-studio.native-tensor-reset"
#: Default absolute tolerance between a restored native state and the saved one.
RESET_ATOL = 2e-6


class ResetError(ValueError):
    """A reset cannot be completed against the selected native scene."""


def match_status(results):
    """'matched' when every compared field of every component matches, else 'mismatch'."""
    return "matched" if all(v["matches"] for f in results.values() for v in f.values()) else "mismatch"


def host_copy(value, dtype=None):
    """A C-ordered NumPy copy, on the host, of a native tensor or array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, dtype=dtype, copy=True, order="C")


def _signature(kind, view):
    if kind not in FIELDS:
        raise ResetError(f"Unsupported tensor reset representation: {kind}")
    paths = list(view.prim_paths)
    if len(paths) != view.count or len(set(paths)) != len(paths):
        raise ResetError("Native reset view has inconsistent component identity")
    signature = {"kind": kind, "prim_paths": paths, "count": int(view.count)}
    if kind == "articulation":
        signature["dof_names"] = list(view.shared_metatype.dof_names)
        signature["fixed_base"] = bool(view.shared_metatype.fixed_base)
        signature["link_paths"] = [list(paths) for paths in view.link_paths]
        signature["dof_paths"] = [list(paths) for paths in view.dof_paths]
    if kind in {"surface", "volume"}:
        topology = host_copy(view.get_simulation_element_indices())
        if topology.dtype.kind not in "iu" or topology.shape[0] != view.count:
            raise ResetError("Native deformable topology is invalid")
        signature["topology_shape"] = list(topology.shape)
        signature["topology_dtype"] = str(topology.dtype)
        signature["topology"] = topology.tolist()
    return signature


def _fields(signature):
    return tuple(
        field for field in FIELDS[signature["kind"]] if not (signature.get("fixed_base") and field.startswith("root_"))
    )


def native_like(array, prototype):
    if hasattr(prototype, "detach"):
        import torch

        return torch.as_tensor(np.array(array, copy=True), dtype=prototype.dtype, device=prototype.device)
    if isinstance(prototype, np.ndarray):
        return np.array(array, dtype=prototype.dtype, copy=True, order="C")
    raise ResetError("Use the supported numpy or torch tensor frontend")


def native_indices(count, prototype):
    if hasattr(prototype, "detach"):
        import torch

        return torch.arange(count, dtype=torch.int32, device=prototype.device)
    return np.arange(count, dtype=np.int32)


@dataclass
class TensorResetState:
    asset: Path
    signatures: dict
    arrays: dict

    @classmethod
    def capture(cls, asset, views: dict):
        """Capture ``name: (kind, native_view)`` without retaining aliased tensors."""
        if not views:
            raise ResetError("Select at least one native component")
        signatures, arrays = {}, {}
        for name, (kind, view) in views.items():
            if not isinstance(name, str) or not name:
                raise ResetError("Give each native view a stable component identity")
            signature = _signature(kind, view)
            signatures[name] = signature
            arrays[name] = {}
            for field in _fields(signature):
                for prefix in ("get_", "set_"):
                    if not callable(getattr(view, prefix + field, None)):
                        raise ResetError(f"Native API missing: {kind}.{prefix}{field}")
                data = host_copy(getattr(view, "get_" + field)())
                if (
                    data.ndim < 1
                    or data.shape[0] != view.count
                    or data.dtype.kind != "f"
                    or not np.isfinite(data).all()
                ):
                    raise ResetError(f"Invalid initial native state: {name}.{field}")
                data.setflags(write=False)
                arrays[name][field] = data
        cls._check_disjoint(signatures)
        return cls(Path(asset), signatures, arrays)

    @staticmethod
    def _check_disjoint(signatures):
        bodies = set()
        for name, signature in signatures.items():
            paths = (
                [p for row in signature["link_paths"] for p in row]
                if signature["kind"] == "articulation"
                else signature["prim_paths"]
            )
            if bodies.intersection(paths):
                raise ResetError(f"A native body would be reset more than once: {name}")
            bodies.update(paths)

    def restore(self, asset, views: dict, *, update_articulations=None):
        """Validate every mapping before writing any state; fail on partial reset.

        The caller owns the episode boundary and must stop evaluation if a native
        setter fails. Recreating a simulation view requires rebinding ``views``;
        matching array shapes alone do not establish matching objects or DOFs.
        """
        if Path(asset) != Path(self.asset) or set(views) != set(self.signatures):
            raise ResetError("Reset state belongs to a different asset or component set")
        has_articulations = any(s["kind"] == "articulation" for s in self.signatures.values())
        if has_articulations and not callable(update_articulations):
            raise ResetError("Articulation reset requires a native kinematic update callback")
        self._check_disjoint(self.signatures)
        prepared = []
        for name, (kind, view) in views.items():
            signature = _signature(kind, view)
            if signature != self.signatures[name]:
                raise ResetError(f"Native component or DOF ordering changed: {name}")
            if set(self.arrays[name]) != set(_fields(signature)):
                raise ResetError(f"Reset fields changed: {name}")
            for field in _fields(signature):
                saved = self.arrays[name][field]
                current = getattr(view, "get_" + field)()
                if tuple(current.shape) != saved.shape or not np.isfinite(saved).all():
                    raise ResetError(f"Reset state shape or contents changed: {name}.{field}")
                value = native_like(saved, current)
                prepared.append((name, field, view, value, native_indices(view.count, current)))
        written = []
        try:
            for name, field, view, value, indices in prepared:
                if getattr(view, "set_" + field)(value, indices) is False:
                    raise RuntimeError(f"Native setter rejected {name}.{field}")
                written.append(f"{name}.{field}")
            if has_articulations and update_articulations() is False:
                raise RuntimeError("Native articulation kinematic update failed")
        except Exception as error:
            raise ResetError(f"Native reset failed after {len(written)} fields; stop this episode: {error}") from error
        return {"restored_fields": written, "physics_steps": 0}

    def compare(self, views: dict, *, atol: float = RESET_ATOL):
        """Measure reset transport error, not task success or contact quality."""
        if not np.isfinite(atol) or atol < 0 or set(views) != set(self.signatures):
            raise ResetError("Invalid comparison tolerance or component set")
        result = {}
        for name, (kind, view) in views.items():
            if _signature(kind, view) != self.signatures[name]:
                raise ResetError(f"Cannot compare changed native component identity: {name}")
            fields = {}
            for field, expected in self.arrays[name].items():
                actual = host_copy(getattr(view, "get_" + field)())
                if actual.shape != expected.shape or not np.isfinite(actual).all():
                    raise ResetError(f"Invalid restored state: {name}.{field}")
                difference = np.abs(actual - expected)
                if field in {"transforms", "root_transforms"}:
                    # q and -q are the same native xyzw orientation.
                    direct = np.abs(actual[:, 3:7] - expected[:, 3:7])
                    negated = np.abs(actual[:, 3:7] + expected[:, 3:7])
                    difference[:, 3:7] = np.where(
                        (np.linalg.norm(direct, axis=1) <= np.linalg.norm(negated, axis=1))[:, None],
                        direct,
                        negated,
                    )
                error = float(difference.max(initial=0))
                fields[field] = {"max_abs_error": error, "matches": error <= atol}
            result[name] = fields
        return {
            "status": match_status(result),
            "absolute_tolerance": atol,
            "components": result,
            "scope": "initial_state_transport_only",
        }

    def save(self, directory: Path):
        """Save arrays without pickle with their component identities."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        payload, names = {}, {}
        for i, (name, fields) in enumerate(self.arrays.items()):
            names[name] = {}
            for field, value in fields.items():
                key = f"component_{i}_{field}"
                payload[key] = value
                names[name][field] = key
        array_file = directory / "state.npz"
        np.savez_compressed(array_file, **payload)
        manifest = {
            "format": FORMAT,
            "asset": Path(self.asset).name,
            "signatures": self.signatures,
            "arrays": names,
            "scope": "episode_initial_state_not_policy_observation",
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest

    @classmethod
    def load(cls, directory: Path, *, asset):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        array_file = directory / "state.npz"
        if manifest.get("format") != FORMAT or manifest.get("asset") != Path(asset).name:
            raise ResetError("Initial-state format or its asset binding changed")
        arrays = {}
        with np.load(array_file, allow_pickle=False) as data:
            expected_keys = [key for fields in manifest["arrays"].values() for key in fields.values()]
            if len(set(expected_keys)) != len(expected_keys) or set(data.files) != set(expected_keys):
                raise ResetError("Reset array inventory changed")
            for name, fields in manifest["arrays"].items():
                arrays[name] = {}
                for field, key in fields.items():
                    value = np.array(data[key], copy=True)
                    value.setflags(write=False)
                    arrays[name][field] = value
        return cls(Path(asset), manifest["signatures"], arrays)
