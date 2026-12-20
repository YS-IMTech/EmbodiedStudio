"""Read discrete strand geometry, native states and connection witnesses."""

import numpy as np

from embodied_studio.simulation.physics.articulation.slender import (
    chain_measurements,
    rotate_xyzw,
    validate_body_transform,
)


class ChainObserver:
    def __init__(self, stage, config):
        from pxr import Gf, Usd, UsdGeom

        self.chains = config["flexible_chains"]
        links = {p for chain in self.chains.values() for p in chain["links"]}
        self.local_points = {}
        for link in links:
            path = next(p for p in config["colliders"] if p.startswith(link + "/"))
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
            if not mesh:
                raise ValueError("Segment convex collider must be a Blender mesh")
            root = UsdGeom.Xformable(stage.GetPrimAtPath(link)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            validate_body_transform(root)
            transform = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * root.GetInverse()
            points = np.asarray([transform.Transform(Gf.Vec3d(*v)) for v in mesh.GetPointsAttr().Get()])
            if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
                raise ValueError("Invalid segment collision points")
            self.local_points[link] = points

    def metadata(self):
        return {
            "chains": self.chains,
            "chain_collision_vertices_local_m": {p: v.tolist() for p, v in self.local_points.items()},
            "chain_drive_target_writes_after_reset": False,
        }

    def sample(self, states):
        bounds = {}
        for link, vertices in self.local_points.items():
            state = states[link]
            points = rotate_xyzw(state[3:7], vertices) + state[:3]
            bounds[link] = {"min_m": points.min(0).tolist(), "max_m": points.max(0).tolist()}
        return {
            "states_xyzw": {p: states[p] for p in self.local_points},
            "collision_geometry_bounds": bounds,
            "chains": {name: chain_measurements(c, states) for name, c in self.chains.items()},
        }
