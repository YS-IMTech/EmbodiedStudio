"""Measured surface-node intrusion into a native deforming collision tetra mesh.

Tests nodes, not triangle crossing, continuous collision, or contact forces.
The nearest *outer* face defines depth; internal tetra faces never hide intrusion.
"""

import numpy as np

from embodied_studio.simulation.geometry.collision_world import edge_counts
from embodied_studio.simulation.physics.physics import require_fields, require_number


def triangle_distances(point, triangles):
    a, b, c = (triangles[:, i] for i in range(3))
    ab, ac, ap = b - a, c - a, point - a
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    denom = d00 * d11 - d01 * d01
    if (denom <= 1e-24).any():
        raise ValueError("Degenerate native collision boundary triangle")
    d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
    u, v = (d11 * d20 - d01 * d21) / denom, (d00 * d21 - d01 * d20) / denom
    projected = a + u[:, None] * ab + v[:, None] * ac
    plane = np.linalg.norm(point - projected, axis=1)
    plane[(u < 0) | (v < 0) | (u + v > 1)] = np.inf
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        alpha = np.clip(((point - start) * edge).sum(1) / (edge * edge).sum(1), 0, 1)
        plane = np.minimum(plane, np.linalg.norm(point - start - alpha[:, None] * edge, axis=1))
    return plane


def node_intrusion(points, vertices, elements, faces):
    points, vertices = np.asarray(points, dtype=float), np.asarray(vertices, dtype=float)
    elements = np.asarray(elements)
    for array in (points, vertices):
        if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
            raise ValueError("Require finite native node positions")
    if elements.min() < 0 or elements.max() >= len(vertices):
        raise ValueError("Collision tetrahedra leave native node array")
    tets = vertices[elements]
    lo, hi = tets.min(1), tets.max(1)
    inside = []
    # Reject nodes outside the whole body before per-tetra comparisons.
    candidates = np.flatnonzero(((points >= lo.min(0)) & (points <= hi.max(0))).all(1))
    # Broadphase limits the solves to point/tetra AABB overlaps.
    for start in range(0, len(candidates), 256):
        selected = candidates[start : start + 256]
        p = points[selected]
        ii, tt = np.where(((p[:, None, :] >= lo) & (p[:, None, :] <= hi)).all(2))
        if not len(ii):
            continue
        tetra = tets[tt]
        matrix = np.swapaxes(tetra[:, 1:] - tetra[:, :1], 1, 2)
        determinant = np.linalg.det(matrix)
        valid = np.abs(determinant) > 1e-20
        if not valid.all():
            raise ValueError("Degenerate native collision tetrahedron")
        bary = np.linalg.solve(matrix, (p[ii] - tetra[:, 0])[..., None])[..., 0]
        keep = (bary >= -1e-10).all(1) & (bary.sum(1) <= 1 + 1e-10)
        inside.extend(selected[ii[keep]].tolist())
    inside = sorted(set(inside))
    worst, witness, positive = 0.0, None, 0
    triangles = vertices[faces]
    for index in inside:
        distances = triangle_distances(points[index], triangles)
        face = int(distances.argmin())
        depth = float(distances[face])
        if depth > 1e-10:
            positive += 1
        if depth > worst:
            worst, witness = (
                depth,
                {
                    "node_index": index,
                    "position_m": points[index].tolist(),
                    "boundary_face": face,
                    "triangle_m": triangles[face].tolist(),
                },
            )
    return {
        "node_count": len(points),
        "inside_node_count": positive,
        "maximum_depth_m": worst,
        "witness": witness,
    }


def validate_deformable_pairs(pairs, config):
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError("Declare surface/volume collision pairs")
    for name, pair in pairs.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Name each surface/volume pair")
        require_fields(pair, "surface volume", "surface/volume pair")
        if pair["surface"] not in config.get("surface_bodies", {}) or pair["volume"] not in config.get(
            "volume_bodies", {}
        ):
            raise ValueError("Pair must identify configured surface and volume bodies")


class DeformablePairObserver:
    def __init__(self, view, stage, pairs):
        from pxr import Usd, UsdPhysics

        self.pairs = pairs
        self.views, self.elements, self.faces = {}, {}, {}
        for pair in pairs.values():
            for kind in ("surface", "volume"):
                path = pair[kind]
                if path not in self.views:
                    body = getattr(view, "create_" + kind + "_deformable_body_view")(path)
                    if body.count != 1:
                        raise ValueError("Expected one body per surface/volume pair path")
                    self.views[path] = body
                if kind == "volume":
                    self.elements[path] = self.views[path].get_collision_element_indices()[0].cpu().numpy().copy()
                    collision = [
                        p
                        for p in Usd.PrimRange(stage.GetPrimAtPath(path))
                        if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetTypeName() == "TetMesh"
                    ]
                    if len(collision) != 1:
                        raise ValueError("Require one native volume collision mesh")
                    mesh = collision[0]
                    authored = np.asarray(mesh.GetAttribute("tetVertexIndices").Get(), dtype=int)
                    if not np.array_equal(authored, self.elements[path]):
                        raise ValueError("Native collision topology differs from cooked USD")
                    # PhysX cooking can produce nonconforming internal tetrahedra.
                    # Use its explicit outer surface, not a guessed face-count boundary.
                    faces = np.asarray(mesh.GetAttribute("surfaceFaceVertexIndices").Get(), dtype=int)
                    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
                        raise ValueError("Missing native collision boundary triangles")
                    if (edge_counts(faces)[1] != 2).any():
                        raise ValueError("Native collision boundary is not a closed two-manifold")
                    self.faces[path] = faces

    def metadata(self):
        return {
            "deformable_pairs": self.pairs,
            "deformable_pair_geometry": {
                p: {"collision_elements": t.tolist(), "boundary_faces": self.faces[p].tolist()}
                for p, t in self.elements.items()
            },
            "deformable_pair_scope": (
                "Surface nodes in current native volume collision tetrahedra; "
                "not triangle crossing or continuous collision"
            ),
        }

    def sample(self, collision_positions):
        return {
            name: node_intrusion(
                collision_positions[pair["surface"]],
                collision_positions[pair["volume"]],
                self.elements[pair["volume"]],
                self.faces[pair["volume"]],
            )
            for name, pair in self.pairs.items()
        }


def evaluate_pairs(report, rows, criteria):
    from embodied_studio.simulation.measurements.contact_geometry import validate_penetration_checks

    validate_penetration_checks(criteria)
    pairs = report.get("deformable_pairs", {})
    if not pairs or pairs != report["plan"].get("deformable_pairs") or {c["pair"] for c in criteria} != set(pairs):
        raise ValueError("Observe and check every declared surface/volume pair")
    checks, issues = [], []
    for c in criteria:
        values = []
        expected_count = report["surfaces"][pairs[c["pair"]]["surface"]]["node_count"]
        for row in [{"step": 0, **report["initial"]}, *rows]:
            state = row.get("deformable_intrusion", {}).get(c["pair"])
            if state is None:
                raise ValueError("Missing native surface/volume observations")
            require_fields(state, "node_count inside_node_count maximum_depth_m witness", "surface/volume observation")
            if (
                state["node_count"] != expected_count
                or type(state["inside_node_count"]) is not int
                or not 0 <= state["inside_node_count"] <= expected_count
            ):
                raise ValueError("Invalid surface/volume node counts")
            depth = state["maximum_depth_m"]
            require_number(depth, "intrusion depth", minimum=0)
            w = state["witness"]
            if w is None:
                if depth != 0 or state["inside_node_count"] != 0:
                    raise ValueError("Missing intrusion witness")
            else:
                require_fields(w, "node_index position_m boundary_face triangle_m", "surface/volume witness")
                if type(w["node_index"]) is not int or not 0 <= w["node_index"] < expected_count:
                    raise ValueError("Invalid witness node")
                face_count = len(report["deformable_pair_geometry"][pairs[c["pair"]]["volume"]]["boundary_faces"])
                if type(w["boundary_face"]) is not int or not 0 <= w["boundary_face"] < face_count:
                    raise ValueError("Invalid witness collision face")
                triangle, point = np.asarray(w["triangle_m"], dtype=float), np.asarray(w["position_m"], dtype=float)
                if (
                    triangle.shape != (3, 3)
                    or point.shape != (3,)
                    or not np.isfinite(triangle).all()
                    or not np.isfinite(point).all()
                ):
                    raise ValueError("Invalid witness coordinates")
                measured = float(triangle_distances(point, triangle[None])[0])
                if not np.isclose(measured, depth, rtol=1e-7, atol=1e-10):
                    raise ValueError("Intrusion depth disagrees with retained witness")
            values.append((depth, row["step"], w))
        maximum, step, witness = max(values, key=lambda v: v[0])
        passed = maximum <= c["maximum_depth_m"]
        checks.append({"id": c["id"], "pair": c["pair"], "maximum_depth_m": maximum, "passed": passed})
        if not passed:
            issues.append(
                {
                    "check_id": c["id"],
                    "code": "surface_node_inside_volume",
                    **pairs[c["pair"]],
                    "observed": maximum,
                    "limit": c["maximum_depth_m"],
                    "step": step,
                    "witness": witness,
                }
            )
    return {"status": "failed" if issues else "passed", "checks": checks, "issues": issues}
