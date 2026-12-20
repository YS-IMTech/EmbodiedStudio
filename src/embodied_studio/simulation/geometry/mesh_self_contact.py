"""Discrete triangle crossing diagnostics, with explicit scope and witnesses.

Tests nonadjacent triangles in one measured mesh snapshot. This does not prove
continuous collision avoidance, material thickness or absence of adjacent-face
foldover. Coplanar positive-area overlaps count; mere edge/point contact does not.
"""

import numpy as np


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _coplanar_area(a, b, normal, epsilon):
    axis = int(np.abs(normal).argmax())
    a, b = np.delete(a, axis, axis=1), np.delete(b, axis, axis=1)
    if _cross2(b[1] - b[0], b[2] - b[0]) < 0:
        b = b[::-1]
    polygon = list(a)
    for start, end in zip(b, np.roll(b, -1, axis=0)):
        clipped = []
        for p, q in zip(polygon, polygon[1:] + polygon[:1]):
            dp, dq = _cross2(end - start, p - start), _cross2(end - start, q - start)
            pin, qin = dp >= 0, dq >= 0
            if pin:
                clipped.append(p)
            if pin != qin:
                clipped.append(p + dp / (dp - dq) * (q - p))
        polygon = clipped
        if len(polygon) < 3:
            return False
    area = abs(sum(_cross2(p, q) for p, q in zip(polygon, polygon[1:] + polygon[:1]))) / 2
    return area > epsilon * epsilon


def _plane_segment(points, distances):
    # Only actual plane intersections define this segment. Including all
    # vertices within the geometric tolerance creates a false, enlarged segment
    # when two planes are nearly parallel.
    out = [p for p, d in zip(points, distances) if d == 0]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        if distances[i] * distances[j] < 0:
            out.append(points[i] + distances[i] / (distances[i] - distances[j]) * (points[j] - points[i]))
    return np.asarray(out)


def _crosses(a, b, na, nb, epsilon):
    da, db = (a - b[0]) @ nb, (b - a[0]) @ na
    if any((d > epsilon).all() or (d < -epsilon).all() for d in (da, db)):
        return False
    # Float32 native nodes can be almost coplanar while their normalized
    # normals differ enough to form a numerically unstable intersection line.
    # Project the actual polygons in this case: overlapping line projections
    # alone would falsely classify separated triangles as crossing.
    if np.abs(da).max() <= epsilon and np.abs(db).max() <= epsilon:
        return bool(_coplanar_area(a, b, na, epsilon))
    direction = np.cross(na, nb)
    length = np.linalg.norm(direction)
    if length < 1e-10:
        return False
    aa, bb = _plane_segment(a, da), _plane_segment(b, db)
    if len(aa) < 2 or len(bb) < 2:
        return False
    direction /= length
    u, v = aa @ direction, bb @ direction
    return bool(min(u.max(), v.max()) - max(u.min(), v.min()) > epsilon)


def triangle_crossings(vertices, faces):
    points, indices = np.asarray(vertices, dtype=float), np.asarray(faces)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 3
        or not np.isfinite(points).all()
        or indices.ndim != 2
        or indices.shape[1] != 3
        or not len(indices)
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or indices.max() >= len(points)
    ):
        raise ValueError("Require finite measured nodes and indexed triangles")
    triangles = points[indices]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    epsilon = 1e-7 * max(1.0, float(np.ptp(points, axis=0).max()))
    if (lengths <= epsilon * epsilon).any():
        raise ValueError("Degenerate measured triangles prevent self-crossing verification")
    normals /= lengths[:, None]
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    order = np.argsort(lower[:, 0], kind="stable")
    count, witnesses = 0, []
    for offset, i in enumerate(order):
        end = np.searchsorted(lower[order, 0], upper[i, 0] + epsilon, side="right")
        others = order[offset + 1 : end]
        others = others[((lower[others] <= upper[i] + epsilon) & (upper[others] >= lower[i] - epsilon)).all(axis=1)]
        for j in others:
            if np.isin(indices[i], indices[j]).any():
                continue
            if _crosses(triangles[i], triangles[j], normals[i], normals[j], epsilon):
                count += 1
                if len(witnesses) < 16:
                    witnesses.append(
                        {"triangles": [int(i), int(j)], "positions_m": [triangles[i].tolist(), triangles[j].tolist()]}
                    )
    return {
        "crossing_pairs": count,
        "witnesses": witnesses,
        "numeric_tolerance_m": epsilon,
        "scope": "One native snapshot; nonadjacent triangle crossings and coplanar overlaps only",
    }


def final_surface_crossings(report, body, arrays):
    if arrays is None:
        raise ValueError("Self-crossing checks require retained native node arrays")
    info = report["surfaces"][body]
    key = info["array_key"]
    faces = arrays[key + "_elements"]
    points = arrays[key + "_final"]
    if len(points) != info["node_count"] or len(faces) != info["element_count"]:
        raise ValueError("Retained surface topology disagrees with the native report")
    return triangle_crossings(points, faces)
