"""Read-only browser scene snapshots. Never renders, steps, or writes to USD/PhysX.

Geometry is exported once; rigid/link poses and deformable nodes come from the
same native tensors used by simulation. Files belong to run output, never tasks.
"""

from __future__ import annotations

from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np

from embodied_studio.json_files import write_json
from embodied_studio.simulation.geometry.collision_world import pose_matrix, wxyz_pose
from embodied_studio.simulation.tasks.task_state import array

# The files a snapshot directory holds: the scene, the latest pose record, and geometry buffers, pose buffers and
# textures, each named by a random id.
SNAPSHOT_FILES = re.compile(r"(?:scene|latest)\.json|[a-f0-9]{32}\.(?:bin|png)")
# Shortest time between two published snapshots, in seconds; the observation preview uses it too.
PUBLISH_INTERVAL_S = 0.25


class NativeSceneState:
    """Read articulation links and authored bodies without synchronizing USD."""

    def __init__(self, stage, robots=(), authored=None):
        self.stage, self.authored = stage, authored
        self.robots = list({id(robot): robot for robot in robots}.values())
        self.links = {}
        from pxr import Usd, UsdPhysics

        rigid = [
            p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        for robot in self.robots:
            prefix = robot.cfg.prim_path.replace("env_.*", "env_0")
            paths = {}
            for prim in rigid:
                path = str(prim.GetPath())
                if path.startswith(prefix + "/"):
                    paths.setdefault(prim.GetName(), []).append(path)
            for index, name in enumerate(robot.body_names):
                matches = paths.get(name, [])
                if len(matches) == 1:
                    self.links[matches[0]] = (robot, index)

    def read(self):
        poses, deformables = {}, {}
        robot_poses = {id(r): array(r.data.body_link_pose_w[0]) for r in self.robots}
        for path, (robot, index) in self.links.items():
            poses[path] = pose_matrix(robot_poses[id(robot)][index])
        scene = self.authored
        if scene is not None and scene.initialized:
            from embodied_studio.simulation.state.reset_bindings import remap_path

            for path, view in scene.rigid_pose_views.items():
                xyzq = array(view.get_transforms()[0])
                poses[path] = pose_matrix(wxyz_pose(xyzq))
            for component, (kind, view) in scene.views.items():
                path = remap_path(component, scene.root)
                if kind == "surface":
                    deformables[path] = {
                        "points": array(view.get_simulation_nodal_positions()[0]),
                        "triangles": array(view.get_simulation_element_indices()[0]).reshape(-1, 3),
                    }
                elif kind == "volume":
                    deformables[path] = {"points": array(view.get_collision_nodal_positions()[0])}
        return poses, deformables


class SceneViewPublisher:
    def __init__(self, stage, directory, *, robots=(), authored=None):
        self.stage, self.directory = stage, Path(directory)
        self.native = NativeSceneState(stage, robots, authored)
        self.last = float("-inf")
        self.nodes, self.bindings, self.retained = [], [], []
        self.warnings, self.sequence = [], 0
        self.revision = uuid4().hex
        self.blob = bytearray()
        self.ready = False
        self.textures = {}

    def _buffer(self, values):
        values = np.asarray(values, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite scene geometry")
        offset = len(self.blob)
        self.blob.extend(values.tobytes())
        return {"offset": offset, "count": int(values.size)}

    def _material(self, prim):
        from pxr import UsdGeom, UsdShade

        from embodied_studio.authoring.construction.appearance.visual_materials import material_problem

        result = {"color": [0.65, 0.65, 0.65], "roughness": 0.72, "metalness": 0.0}
        color = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        if color:
            result["color"] = list(color[0])
        material, shader, problem = material_problem(prim)
        if problem:
            self.warnings.append(problem)
            result["unavailable"] = True
            return result
        if material:
            if shader:
                for target, names in (
                    ("color", ("diffuseColor", "diffuse_color_constant", "base_color")),
                    ("roughness", ("roughness", "reflection_roughness_constant")),
                    ("metalness", ("metallic", "metallic_constant")),
                ):
                    for name in names:
                        inp = shader.GetInput(name)
                        value = inp.Get() if inp else None
                        if value is not None:
                            result[target] = list(value)[:3] if target == "color" else float(value)
                            break
                # USD Preview Surface textures, exported to a bounded local image.
                texture = ""
                mdl_texture = shader.GetInput("diffuse_texture")
                if mdl_texture:
                    texture = getattr(mdl_texture.Get(), "resolvedPath", "")
                inp = shader.GetInput("diffuseColor")
                if inp and inp.HasConnectedSource():
                    source, _, _ = inp.GetConnectedSource()
                    file_input = UsdShade.Shader(source.GetPrim()).GetInput("file")
                    asset = file_input.Get() if file_input else None
                    texture = getattr(asset, "resolvedPath", "") if asset else texture
                if texture and Path(texture).is_file():
                    try:
                        from PIL import Image

                        if texture not in self.textures:
                            with Image.open(texture) as image:
                                image.thumbnail((1024, 1024))
                                name = uuid4().hex + ".png"
                                image.convert("RGB").save(self.directory / name)
                                self.textures[texture] = name
                        result["texture"] = self.textures[texture]
                        result["color"] = [1, 1, 1]
                    except (OSError, ValueError):
                        self.warnings.append("A material texture could not be previewed")
        return result

    def _mesh(self, prim):
        from pxr import UsdGeom

        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        if points.ndim != 2 or points.shape[1] != 3 or counts.sum() != len(indices):
            raise ValueError("Invalid mesh topology")
        if len(indices) and (indices.min() < 0 or indices.max() >= len(points)):
            raise ValueError("Mesh index out of range")
        holes = set(mesh.GetHoleIndicesAttr().Get() or [])
        corners, face_ids, cursor = [], [], 0
        for face, count in enumerate(counts):
            if face not in holes:
                for j in range(1, count - 1):
                    corners.extend((cursor, cursor + j, cursor + j + 1))
                    face_ids.extend((face,) * 3)
            cursor += count
        corners = np.asarray(corners, dtype=int)
        if not len(corners):
            return None, None
        if mesh.GetOrientationAttr().Get() == "leftHanded":
            corners = corners.reshape(-1, 3)[:, ::-1].reshape(-1)
        vertex_ids = indices[corners]
        data = {"kind": "mesh", "position": self._buffer(points[vertex_ids])}

        def expanded(values, interpolation):
            values = np.asarray(values)
            lookup = {
                "vertex": vertex_ids,
                "varying": vertex_ids,
                "faceVarying": corners,
                "uniform": np.asarray(face_ids),
                "constant": np.zeros(len(corners), dtype=int),
            }.get(str(interpolation))
            return values[lookup] if lookup is not None and len(values) > int(lookup.max()) else None

        normals = mesh.GetNormalsAttr().Get()
        if normals:
            value = expanded(normals, mesh.GetNormalsInterpolation())
            if value is not None:
                data["normal"] = self._buffer(value)
                # Preserve authored vertex smoothing across expanded UV corners.
                # Separate shell sides retain their distinct source vertex IDs.
                if str(mesh.GetNormalsInterpolation()) in ("vertex", "varying"):
                    data["normal_group"] = self._buffer(np.unique(vertex_ids, return_inverse=True)[1])
        uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if uv and uv.HasValue():
            value = expanded(uv.ComputeFlattened(), uv.GetInterpolation())
            if value is not None:
                data["uv"] = self._buffer(value)
        return data, (points, vertex_ids)

    def _initialize(self, poses, deformables):
        from pxr import Usd, UsdGeom

        self.directory.mkdir(parents=True, exist_ok=True)
        cache = UsdGeom.XformCache()
        triangle_count = 0
        for prim in Usd.PrimRange.Stage(self.stage, Usd.TraverseInstanceProxies()):
            kind = prim.GetTypeName()
            if kind not in {"Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone"}:
                continue
            path = str(prim.GetPath())
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() in ("guide", "proxy"):
                continue
            # Preview env_0 only. Avoid other vectorized environments.
            if "/env_" in path and "/env_0/" not in path:
                continue
            world = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
            if not np.isfinite(world).all():
                continue
            binding = {"world": world}
            if kind == "Mesh":
                geometry, mesh_data = self._mesh(prim)
                if geometry is None:
                    continue
                triangle_count += geometry["position"]["count"] // 9
                if triangle_count > 3_000_000:
                    raise ValueError("Scene exceeds the browser preview limit (3 million triangles)")
                points, vertex_ids = mesh_data
                for body_path, state in deformables.items():
                    if path == body_path or path.startswith(body_path + "/"):
                        count = len(state["points"])
                        mode = None
                        if len(points) == count:
                            mode = "nodes"
                        elif len(points) == 2 * count and path.endswith("/RenderMesh") and "triangles" in state:
                            mode = "shell"
                        if mode:
                            thickness = 0.002
                            if mode == "shell":
                                world_points = (world @ np.column_stack((points, np.ones(len(points)))).T).T[:, :3]
                                thickness = float(
                                    np.median(np.linalg.norm(world_points[:count] - world_points[count:], axis=1))
                                )
                            binding.update(deformable=body_path, vertex_ids=vertex_ids, mode=mode, thickness=thickness)
                        else:
                            self.warnings.append(f"Unsupported deformation topology: {prim.GetName()}")
                        break
            else:
                schema = getattr(UsdGeom, kind)(prim)
                geometry = {"kind": kind.lower()}
                for name in ("Size", "Radius", "Height", "Axis"):
                    getter = getattr(schema, "Get" + name + "Attr", None)
                    if getter:
                        geometry[name.lower()] = getter().Get()
            if "deformable" not in binding:
                ancestors = [p for p in poses if path == p or path.startswith(p + "/")]
                if ancestors:
                    anchor = max(ancestors, key=len)
                    # Relative transform from authored link geometry, not from
                    # a potentially already-moved native pose.
                    anchor_world = np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(anchor))).T
                    binding.update(anchor=anchor, relative=np.linalg.inv(anchor_world) @ world)
            node = {
                "id": len(self.nodes),
                "name": prim.GetName(),
                "path": path,
                "geometry": geometry,
                "material": self._material(prim),
                "matrix": world.T.reshape(-1).tolist(),
                "dynamic": "anchor" in binding or "deformable" in binding,
            }
            self.nodes.append(node)
            self.bindings.append(binding)
        if not self.nodes:
            raise ValueError("No visible geometry in this scene")
        buffer_name = self.revision + ".bin"
        (self.directory / buffer_name).write_bytes(self.blob)
        self.blob = bytearray()
        write_json(
            self.directory / "scene.json",
            {
                "schema": 1,
                "revision": self.revision,
                "up_axis": str(UsdGeom.GetStageUpAxis(self.stage)),
                "meters_per_unit": UsdGeom.GetStageMetersPerUnit(self.stage),
                "buffer": buffer_name,
                "nodes": self.nodes,
                "triangles": triangle_count,
                "warnings": sorted(set(self.warnings)),
                "scope": "Read-only native geometry. Browser lighting may differ from camera rendering.",
            },
            canonical=True,
        )
        self.ready = True

    def publish(self, *, action_step=0, simulation_time_s=0.0, force=False):
        now = time.monotonic()
        if not force and now - self.last < PUBLISH_INTERVAL_S:
            return False
        poses, deformables = self.native.read()
        if not self.ready:
            self._initialize(poses, deformables)
        changes, blob = [], bytearray()
        for node, binding in zip(self.nodes, self.bindings):
            if "deformable" in binding:
                value = deformables[binding["deformable"]]
                points = value["points"]
                if binding["mode"] == "shell":
                    from embodied_studio.simulation.physics.deformable.fabric_visual import shell_layers

                    points = shell_layers(points, value["triangles"], binding["thickness"])
                points = np.asarray(points[binding["vertex_ids"]], dtype="<f4")
                if not np.isfinite(points).all():
                    raise ValueError("Nonfinite native deformation")
                offset = len(blob)
                blob.extend(points.tobytes())
                changes.append(
                    {
                        "id": node["id"],
                        "position": {"offset": offset, "count": points.size},
                        "matrix": np.eye(4).T.reshape(-1).tolist(),
                    }
                )
            elif "anchor" in binding:
                matrix = poses[binding["anchor"]] @ binding["relative"]
                changes.append({"id": node["id"], "matrix": matrix.T.reshape(-1).tolist()})
        snapshot = uuid4().hex
        binary = snapshot + ".bin"
        (self.directory / binary).write_bytes(blob)
        self.sequence += 1
        record = {
            "revision": self.revision,
            "sequence": self.sequence,
            "snapshot": snapshot,
            "buffer": binary,
            "captured_at": time.time(),
            "action_step": int(action_step),
            "simulation_time_s": float(simulation_time_s),
            "nodes": changes,
        }
        write_json(self.directory / "latest.json", record, canonical=True)
        self.retained.append(self.directory / binary)
        if len(self.retained) > 32:
            self.retained.pop(0).unlink(missing_ok=True)
        self.last = now
        return True


def export_static(stage, directory, *, robots=(), authored=None):
    """Optional preview: a display failure must never invalidate task execution."""
    try:
        view = SceneViewPublisher(stage, directory, robots=robots, authored=authored)
        view.publish(force=True)
        return {"status": "available", "meshes": len(view.nodes)}
    except Exception as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
