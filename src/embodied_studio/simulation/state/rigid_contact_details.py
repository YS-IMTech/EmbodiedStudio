"""Read native contact/friction points without changing forces or body state."""

import numpy as np

from embodied_studio.simulation.state.reset_bindings import remap_path
from embodied_studio.simulation.state.tensor_reset import host_copy


def unpack_points(buffers, fields, filter_count):
    """Copy valid pair ranges before another native getter reuses its buffers."""
    values = [host_copy(value) for value in buffers]
    arrays, counts, starts = values[:-2], values[-2], values[-1]
    if len(arrays) != len(fields) or counts.shape != (1, filter_count) or starts.shape != counts.shape:
        raise ValueError("Native contact data has an unexpected sensor/filter layout")
    if not np.issubdtype(counts.dtype, np.integer) or not np.issubdtype(starts.dtype, np.integer):
        raise ValueError("Native contact ranges must be integer indices")
    if arrays and int(counts.sum()) >= min(len(a) for a in arrays):
        raise ValueError("Native contact buffer is full; completeness cannot be established")
    result = []
    for count, start in zip(counts[0], starts[0]):
        count, start = int(count), int(start)
        if count < 0 or count and (start < 0 or any(start + count > len(a) for a in arrays)):
            raise ValueError("Native contact buffer capacity or pair range is invalid")
        rows = []
        for index in range(start, start + count) if count else ():
            row = {}
            for (name, width), array in zip(fields, arrays):
                value = np.asarray(array[index]).reshape(-1)
                if len(value) != width or not np.isfinite(value).all():
                    raise ValueError("Nonfinite or malformed active native contact point")
                row[name] = float(value[0]) if width == 1 else value.tolist()
            rows.append(row)
        result.append(rows)
    return result


NORMAL_FIELDS = (("normal_force_n", 1), ("position_m", 3), ("normal", 3), ("separation_m", 1))
FRICTION_FIELDS = (("force_n", 3), ("position_m", 3))


class RigidContactDetails:
    """One sensor per free body, explicit filters for other bodies/static shapes."""

    def __init__(self, stage, config, root):
        from pxr import PhysxSchema

        self.bodies = list(config["bodies"])
        static = [
            path
            for path in config["colliders"]
            if not any(path == body or path.startswith(body + "/") for body in self.bodies)
        ]
        self.filters = {body: [p for p in self.bodies + static if p != body] for body in self.bodies}
        self.paths = {path: remap_path(path, root) for path in self.bodies + static}
        for body in self.bodies:
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(self.paths[body])).CreateThresholdAttr(0.0)
        self.views = {}

    def initialize(self):
        import omni.physics.tensors as tensors

        self.simulation_view = tensors.create_simulation_view("torch")
        self.simulation_view.set_subspace_roots("/")
        for body, filters in self.filters.items():
            if not filters:
                continue
            view = self.simulation_view.create_rigid_contact_view(
                self.paths[body],
                [self.paths[path] for path in filters],
                max_contact_data_count=512 * len(filters),
            )
            if view.sensor_count != 1 or view.filter_count != len(filters):
                raise ValueError("Detailed contacts must resolve to the declared body/filter pairs")
            self.views[body] = view

    def metadata(self):
        return {
            "schema_version": 1,
            "frame": "world",
            "force_units": "N",
            "pair_filters": self.filters,
            "buffer_capacity_per_sensor": {body: view.max_contact_data_count for body, view in self.views.items()},
            "scope": "Native normal contact and friction-anchor points; not grasp or task acceptance",
            "setup": "Contact-report API on diagnostic sensor prims; source USD bytes unchanged",
        }

    def sample(self, dt):
        result = {}
        for body, view in self.views.items():
            # The native API may reuse range buffers between these two getters.
            contacts = unpack_points(view.get_contact_data(dt), NORMAL_FIELDS, len(self.filters[body]))
            friction = unpack_points(view.get_friction_data(dt), FRICTION_FIELDS, len(self.filters[body]))
            result[body] = {
                path: {"contacts": normal, "friction": tangent}
                for path, normal, tangent in zip(self.filters[body], contacts, friction)
                if normal or tangent
            }
        return result
