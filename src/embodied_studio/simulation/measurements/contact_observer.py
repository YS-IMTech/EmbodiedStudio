"""Native deformable measurements reused by contact fixtures and robot scenes."""

import numpy as np

from embodied_studio.simulation.measurements.node_motion import NodeMotionWindow
from embodied_studio.simulation.physics.deformable.surface import node_diagnostics, node_measurements
from embodied_studio.simulation.physics.deformable.volume import tetrahedral_measurements


def selection_indices(initial, bounds):
    x = np.asarray(initial, dtype=float)
    indices = np.flatnonzero(((x >= bounds["min_m"]) & (x <= bounds["max_m"])).all(axis=1))
    if not len(indices):
        raise ValueError("Initial node selection is empty; correct geometry or measurement region")
    return indices


class DeformableObserver:
    def __init__(self, view, stage, config, plan, *, steps, dt):
        self.kind = config["deformable_kind"]
        paths = config[self.kind + "_bodies"]
        create = getattr(view, "create_" + self.kind + "_deformable_body_view")
        self.bodies = {path: create(path) for path in paths}
        if any(body.count != 1 for body in self.bodies.values()):
            raise ValueError("Expected one native deformable at each configured path")
        self.initial = {p: b.get_simulation_nodal_positions()[0].cpu().numpy().copy() for p, b in self.bodies.items()}
        self.initial_collision = (
            {p: b.get_collision_nodal_positions()[0].cpu().numpy().copy() for p, b in self.bodies.items()}
            if self.kind == "volume"
            else self.initial
        )
        self.elements = {p: b.get_simulation_element_indices()[0].cpu().numpy().copy() for p, b in self.bodies.items()}
        self.rest = self.initial
        if self.kind == "volume":
            self.rest = {p: b.get_rest_nodal_positions()[0].cpu().numpy().copy() for p, b in self.bodies.items()}
            for p, b in self.bodies.items():
                if not np.array_equal(b.get_rest_element_indices()[0].cpu().numpy(), self.elements[p]):
                    raise ValueError("Unsupported native rest/simulation mapping")
        self.windows = {p: NodeMotionWindow(final_step=steps, dt=dt) for p in paths}
        self.info = {
            p: {
                "node_count": len(self.initial[p]),
                "collision_node_count": len(self.initial_collision[p]),
                "element_count": len(self.elements[p]),
                "array_key": self.kind + "_" + str(i),
                "mass_kg_authored": stage.GetPrimAtPath(p).GetAttribute("omniphysics:mass").Get(),
            }
            for i, p in enumerate(sorted(paths))
        }
        self.selections = {
            name: {
                **s,
                "node_indices": selection_indices(
                    (self.initial_collision if s.get("node_source") == "collision" else self.initial)[s["body"]],
                    s["initial_region"],
                ).tolist(),
            }
            for name, s in plan["node_selections"].items()
        }
        self.arrays = {}
        self.collision_positions = {}
        for p, info in self.info.items():
            key = info["array_key"]
            self.arrays[key + "_initial"] = self.initial[p]
            self.arrays[key + "_collision_initial"] = self.initial_collision[p]
            self.arrays[key + "_elements"] = self.elements[p]
            if self.kind == "volume":
                self.arrays[key + "_rest"] = self.rest[p]

    def metadata(self):
        result = {
            self.kind + "s": self.info,
            "node_diagnostics_schema_version": 1,
            "node_selections": self.selections,
        }
        if self.kind == "volume":
            result.update(volume_measurements_schema_version=1, tet_reference="native_rest_shape")
        return result

    def sample(self, step):
        import torch

        states, diagnostics, positions, collisions, quality = {}, {}, {}, {}, {}
        for p, body in self.bodies.items():
            native_x = body.get_simulation_nodal_positions()[0]
            native_v = body.get_simulation_nodal_velocities()[0]
            pieces = [native_x, native_v]
            if self.kind == "volume":
                pieces.append(body.get_collision_nodal_positions()[0])
            # One readback preserves the exact native samples while avoiding a
            # separate device synchronization for each node field.
            state = torch.cat(pieces, dim=0).detach().cpu().numpy()
            n = len(native_x)
            x, velocity = state[:n].copy(), state[n : 2 * n].copy()
            if x.shape != self.initial[p].shape or not np.isfinite(x).all() or not np.isfinite(velocity).all():
                raise ValueError(f"Invalid native contact deformable state: {p}")
            self.windows[p].add(step, x, velocity)
            states[p] = node_measurements(self.initial[p], x, velocity)
            diagnostics[p] = node_diagnostics(x, velocity)
            positions[p] = x
            self.collision_positions[p] = x
            key = self.info[p]["array_key"]
            self.arrays[key + "_final"] = x
            self.arrays[key + "_final_velocity"] = velocity
            if self.kind == "volume":
                c = state[2 * n :].copy()
                if c.ndim != 2 or c.shape[1] != 3 or not len(c) or not np.isfinite(c).all():
                    raise ValueError("Invalid native volume collision state")
                if c.shape != self.initial_collision[p].shape:
                    raise ValueError("Native collision topology changed during the contact probe")
                self.collision_positions[p] = c
                collisions[p] = {
                    "min_m": c.min(0).tolist(),
                    "max_m": c.max(0).tolist(),
                    "node_count": len(c),
                }
                quality[p] = tetrahedral_measurements(self.rest[p], x, self.elements[p])
                self.arrays[key + "_collision_final"] = c
        selections = {}
        for name, selection in self.selections.items():
            source = self.collision_positions if selection.get("node_source") == "collision" else positions
            x = source[selection["body"]][selection["node_indices"]].astype(float)
            lo, hi = x.min(0), x.max(0)
            selections[name] = {
                "node_count": len(x),
                "min_m": lo.tolist(),
                "max_m": hi.tolist(),
                "centroid_m": np.clip(x.mean(0), lo, hi).tolist(),
            }
        result = {
            self.kind + "s": states,
            self.kind + "_diagnostics": diagnostics,
            "selection_states": selections,
        }
        if self.kind == "volume":
            result.update(collision_bounds=collisions, tet_quality=quality)
        return result

    def finish(self, output):
        for p, window in self.windows.items():
            self.arrays.update(window.arrays(self.info[p]["array_key"]))
        np.savez_compressed(output / "nodes.npz", **self.arrays)
        return {p: window.result() for p, window in self.windows.items()}


class MixedDeformableObserver:
    """Combine existing native observers without interchanging their node arrays."""

    def __init__(self, view, stage, config, plan, *, steps, dt):
        self.observers = []
        for kind in ("surface", "volume"):
            subplan = {
                **plan,
                "node_selections": {
                    name: value
                    for name, value in plan["node_selections"].items()
                    if value["body"] in config[kind + "_bodies"]
                },
            }
            self.observers.append(
                DeformableObserver(view, stage, {**config, "deformable_kind": kind}, subplan, steps=steps, dt=dt)
            )
        self.collision_positions = {}

    def metadata(self):
        result, selections = {}, {}
        for observer in self.observers:
            metadata = observer.metadata()
            selections.update(metadata.pop("node_selections"))
            result.update(metadata)
        return {**result, "node_selections": selections}

    def sample(self, step):
        result, selections = {}, {}
        for observer in self.observers:
            state = observer.sample(step)
            selections.update(state.pop("selection_states"))
            result.update(state)
            self.collision_positions.update(observer.collision_positions)
        return {**result, "selection_states": selections}

    def finish(self, output):
        arrays, windows = {}, {}
        for observer in self.observers:
            arrays.update(observer.arrays)
            for path, window in observer.windows.items():
                arrays.update(window.arrays(observer.info[path]["array_key"]))
                windows[path] = window.result()
        np.savez_compressed(output / "nodes.npz", **arrays)
        return windows
