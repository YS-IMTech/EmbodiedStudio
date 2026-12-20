"""Measured deformable-node intrusion into native cooked rigid convex parts.

This detects node penetration, not triangle crossing, continuous collision or
full overlap depth of a compound union. Contact skin/rest offsets are not solid
geometry. Unknown collision representations fail instead of using visual meshes.
"""

import numpy as np

from embodied_studio.simulation.geometry.collision_world import (
    cooked_convexes,
    edge_counts,
    owning_body,
    pose_matrix,
    rigid_frame,
    wxyz_pose,
)
from embodied_studio.simulation.physics.physics import require_fields, require_number


def validate_penetration_pairs(pairs, config):
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError("Declare nonempty node-penetration pairs")
    for name, pair in pairs.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Name each penetration pair")
        require_fields(pair, "body collider", "penetration pair")
        if (
            pair["body"] not in {p for family in ("surface", "volume") for p in config.get(family + "_bodies", {})}
            or pair["collider"] not in config["colliders"]
        ):
            raise ValueError("Penetration pair must name a configured deformable and rigid collider")


def penetration_coverage(config, pairs):
    """Expose unmeasured pairs so partial checks cannot look like whole-scene coverage."""
    bodies = {p for kind in ("surface", "volume") for p in config.get(kind + "_bodies", {})}
    expected = {(body, collider) for body in bodies for collider in config["colliders"]}
    observed = {(pair["body"], pair["collider"]) for pair in pairs.values()}
    return {
        "configured_pair_count": len(expected),
        "observed_pair_count": len(observed),
        "complete_rigid_pair_coverage": expected == observed,
        "unobserved_pairs": [{"body": b, "collider": c} for b, c in sorted(expected - observed)],
        "limitations": ["Node intrusion only; deformable-deformable and triangle crossings are separate checks"],
    }


def validate_penetration_checks(checks):
    if not isinstance(checks, list) or not checks:
        raise ValueError("Provide nonempty node-penetration checks")
    ids, pairs = set(), set()
    for check in checks:
        require_fields(check, "id pair maximum_depth_m", "node-penetration check")
        for key in ("id", "pair"):
            if not isinstance(check[key], str) or not check[key].strip():
                raise ValueError("Name each check and observed pair")
        if check["id"] in ids or check["pair"] in pairs:
            raise ValueError("Use one distinct check for each penetration pair")
        ids.add(check["id"])
        pairs.add(check["pair"])
        require_number(check["maximum_depth_m"], "maximum intrusion", minimum=0)


def evaluate_penetration(report, rows, criteria):
    validate_penetration_checks(criteria)
    pairs = report.get("penetration_pairs", {})
    if not pairs or pairs != report["plan"].get("penetration_pairs"):
        raise ValueError("Measured penetration pairs differ from the retained plan")
    if {c["pair"] for c in criteria} != set(pairs):
        raise ValueError("Check every observed penetration pair")
    samples = [{"step": 0, **report["initial"]}, *rows]
    checks, issues = [], []
    for c in criteria:
        deepest = None
        for row in samples:
            states = row.get("node_penetration", {})
            if set(states) != set(pairs):
                raise ValueError("Missing native node-penetration observations")
            state = states[c["pair"]]
            require_fields(
                state,
                "node_count inside_node_count maximum_depth_m witness",
                "node-penetration state",
            )
            n, inside = state["node_count"], state["inside_node_count"]
            if type(n) is not int or n < 1 or type(inside) is not int or not 0 <= inside <= n:
                raise ValueError("Invalid observed node counts")
            require_number(state["maximum_depth_m"], "observed intrusion", minimum=0)
            witness = state["witness"]
            require_fields(witness, "node_index position_m convex_part", "penetration witness")
            if type(witness["node_index"]) is not int or not 0 <= witness["node_index"] < n:
                raise ValueError("Invalid penetration node identity")
            points = np.asarray(witness["position_m"], dtype=float)
            if points.shape != (3,) or not np.isfinite(points).all():
                raise ValueError("Invalid penetration witness position")
            geometry = report["penetration_geometry"][pairs[c["pair"]]["collider"]]
            if type(witness["convex_part"]) is not int or not 0 <= witness["convex_part"] < len(geometry["parts"]):
                raise ValueError("Invalid penetration convex identity")
            if (inside == 0) != (state["maximum_depth_m"] == 0):
                raise ValueError("Penetration depth conflicts with inside-node count")
            if deepest is None or state["maximum_depth_m"] > deepest["observed_m"]:
                deepest = {
                    "observed_m": state["maximum_depth_m"],
                    "step": row["step"],
                    "witness": witness,
                }
        passed = deepest["observed_m"] <= c["maximum_depth_m"]
        checks.append({"id": c["id"], "pair": c["pair"], **deepest, "passed": passed})
        if not passed:
            issues.append(
                {
                    "check_id": c["id"],
                    "pair": c["pair"],
                    "code": "deformable_node_inside_rigid_convex",
                    **deepest,
                    "maximum_depth_m": c["maximum_depth_m"],
                    **pairs[c["pair"]],
                }
            )
    return {"checks": checks, "issues": issues}


def convex_planes(vertices, faces):
    points = np.asarray(vertices, dtype=float)
    triangles = np.asarray(faces)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 4
        or not np.isfinite(points).all()
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or not np.issubdtype(triangles.dtype, np.integer)
        or (triangles < 0).any()
        or (triangles >= len(points)).any()
    ):
        raise ValueError("Require finite cooked convex vertices and triangle indices")
    if np.linalg.matrix_rank(points - points.mean(0), tol=1e-10) != 3:
        raise ValueError("Collision convex must enclose a nonzero volume")
    if (edge_counts(triangles)[1] != 2).any():
        raise ValueError("Collision convex boundary must be closed")
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-14
    normals, a = normals[valid] / lengths[valid, None], a[valid]
    if len(normals) < 4:
        raise ValueError("Collision convex has insufficient boundary faces")
    offsets = -(normals * a).sum(axis=1)
    flip = normals @ points.mean(0) + offsets > 0
    normals[flip] *= -1
    offsets[flip] *= -1
    if (points @ normals.T + offsets).max() > 1e-5:
        raise ValueError("Cooked faces do not bound the convex vertices")
    return np.c_[normals, offsets]


def intrusion(points_world, parts, body_pose=None):
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Require actual finite native collision/surface nodes")
    local = points
    if body_pose is not None:
        transform = pose_matrix(body_pose)
        local = (points - transform[:3, 3]) @ transform[:3, :3]
    deepest = np.zeros(len(points))
    part_indices = np.zeros(len(points), dtype=int)
    if not parts:
        raise ValueError("Missing cooked convex parts")
    for part_index, planes in enumerate(parts):
        if isinstance(planes, dict):
            from embodied_studio.simulation.geometry.collision_bounds import validate_geometry

            validate_geometry({"vertices": [], "spheres": [planes]})
            depth = np.maximum(0, planes["radius"] - np.linalg.norm(local - planes["center"], axis=1))
        else:
            planes = np.asarray(planes, dtype=float)
            if planes.ndim != 2 or planes.shape[1] != 4 or not np.isfinite(planes).all():
                raise ValueError("Invalid native convex planes")
            if not np.allclose(np.linalg.norm(planes[:, :3], axis=1), 1, atol=1e-6):
                raise ValueError("Convex plane normals must have unit length")
            depth = np.empty(len(points))
            for start in range(0, len(points), 4096):
                depth[start : start + 4096] = np.maximum(
                    0,
                    -(local[start : start + 4096] @ planes[:, :3].T + planes[:, 3]).max(axis=1),
                )
        use = depth > deepest
        deepest[use], part_indices[use] = depth[use], part_index
    index = int(deepest.argmax())
    return {
        "node_count": len(points),
        "inside_node_count": int(np.count_nonzero(deepest > 0)),
        "maximum_depth_m": float(deepest[index]),
        "witness": {
            "node_index": index,
            "position_m": points[index].tolist(),
            "convex_part": int(part_indices[index]),
        },
    }


class ContactGeometryObserver:
    def __init__(self, stage, config, pairs):
        from pxr import UsdGeom, UsdPhysics

        self.pairs = pairs
        self.coverage = penetration_coverage(config, pairs)
        self.geometry = {}
        cache = UsdGeom.XformCache()
        for pair in pairs.values():
            path = pair["collider"]
            if path in self.geometry:
                continue
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError("Penetration pair requires a configured collider")
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                raise ValueError("Cannot inspect a disabled collider as physical support")
            body = owning_body(prim)
            body_path = str(body.GetPath()) if body is not None else None
            if body_path is not None and body_path not in config["bodies"]:
                raise ValueError("No native state declared for penetration-pair rigid body")
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if prim.IsA(UsdGeom.Sphere) or (prim.IsA(UsdGeom.Mesh) and approximation == "boundingSphere"):
                from embodied_studio.simulation.geometry.sphere_geometry import native_sphere

                sphere = native_sphere(stage, prim)
                self.geometry[path] = {
                    "body": sphere["body"],
                    "parts": [{"center": sphere["center"], "radius": sphere["radius"]}],
                    "source": sphere["source"],
                }
                continue
            if not prim.IsA(UsdGeom.Mesh) or approximation not in ("convexHull", "convexDecomposition"):
                raise ValueError("Node penetration requires native cooked convex geometry")
            transform = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            if body is not None:
                transform = np.linalg.inv(rigid_frame(np.asarray(cache.GetLocalToWorldTransform(body)).T)) @ transform
            parts = []
            for part in cooked_convexes(stage, prim):
                vertices = np.asarray(part["vertices"]) @ transform[:3, :3].T + transform[:3, 3]
                parts.append(convex_planes(vertices, part["faces"]).tolist())
            self.geometry[path] = {
                "body": body_path,
                "parts": parts,
                "source": "native_cooked_convex",
            }

    def metadata(self):
        return {
            "penetration_pairs": self.pairs,
            "penetration_coverage": self.coverage,
            "penetration_geometry": self.geometry,
            "penetration_scope": (
                "Surface/collision nodes inside individual native convex parts or analytic spheres; "
                "no triangle-crossing, compound-union-depth or continuous-collision certificate"
            ),
        }

    def sample(self, positions, rigid_states):
        output, measured = {}, {}
        for name, pair in self.pairs.items():
            identity = (pair["body"], pair["collider"])
            if identity in measured:
                output[name] = measured[identity]
                continue
            geometry = self.geometry[pair["collider"]]
            pose = None
            if geometry["body"] is not None:
                pose = wxyz_pose(rigid_states[geometry["body"]])
            output[name] = intrusion(positions[pair["body"]], geometry["parts"], pose)
            measured[identity] = output[name]
        return output
