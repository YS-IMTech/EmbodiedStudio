"""Material-point correspondence for a fold, independent of object names.

Reference coordinates choose persistent opposite sheet nodes once. Current node
distance, opposite surface normals and signed layer clearance are separate
measurements. This is not a legal-action detector or self-intersection proof.
"""

import numpy as np

from embodied_studio.simulation.geometry.collision_world import pose_matrix
from embodied_studio.simulation.physics.physics import require_number

FIELDS = (
    "reference_pose pair_tolerance_m crease_exclusion_m minimum_pair_fraction "
    "maximum_pair_distance_m minimum_layer_gap_m maximum_normal_dot "
    "minimum_aligned_fraction layer_side"
)


def validate_fold(criteria):
    pose_matrix(criteria["reference_pose"])
    for key in ("pair_tolerance_m", "maximum_pair_distance_m"):
        require_number(criteria[key], key, minimum=1e-9)
    for key in ("crease_exclusion_m", "minimum_layer_gap_m"):
        require_number(criteria[key], key, minimum=0)
    if criteria["minimum_layer_gap_m"] >= criteria["maximum_pair_distance_m"]:
        raise ValueError("Layer gap must be smaller than allowed pair distance")
    for key in ("minimum_pair_fraction", "minimum_aligned_fraction"):
        require_number(criteria[key], key, minimum=1e-9, maximum=1)
    require_number(criteria["maximum_normal_dot"], "opposite-normal bound", minimum=-1, maximum=0)
    if type(criteria["layer_side"]) is not int or criteria["layer_side"] not in (-1, 1):
        raise ValueError("Select the expected layer side, -1 or 1")


def sheet_nodes(value):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) < 3 or not np.isfinite(array).all():
        raise ValueError("Require finite native sheet nodes")
    return array


def vertex_normals(positions, triangles):
    faces = np.asarray(triangles)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.issubdtype(faces.dtype, np.integer)
        or (faces < 0).any()
        or (faces >= len(positions)).any()
    ):
        raise ValueError("Require the sheet's actual triangular topology")
    a, b, c = (positions[faces[:, i]] for i in range(3))
    area_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(positions)
    for i in range(3):
        np.add.at(normals, faces[:, i], area_normals)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals[valid] /= lengths[valid, None]
    return normals, valid


class SheetFoldCorrespondence:
    """Reference-paired nodes; a fresh nearest-neighbor match cannot fake a fold."""

    def __init__(self, initial, triangles, criteria):
        validate_fold(criteria)
        self.initial = sheet_nodes(initial)
        self.triangles = np.asarray(triangles)
        self.criteria = criteria
        transform = pose_matrix(criteria["reference_pose"])
        local = (self.initial - transform[:3, 3]) @ transform[:3, :3]
        left = np.flatnonzero(local[:, 0] < -criteria["crease_exclusion_m"])
        right = np.flatnonzero(local[:, 0] > criteria["crease_exclusion_m"])
        if not len(left) or not len(right):
            raise ValueError("Reference fold plane must separate two nonempty sheet regions")
        reflected = local[left].copy()
        reflected[:, 0] *= -1
        matched, distances = [], []
        # Bounded temporary storage; correspondence is computed once per fold.
        for start in range(0, len(left), 128):
            distance = np.linalg.norm(reflected[start : start + 128, None] - local[right][None], axis=2)
            nearest = distance.argmin(axis=1)
            matched.extend(nearest.tolist())
            distances.extend(distance[np.arange(len(nearest)), nearest].tolist())
        matched = np.asarray(matched)
        distances = np.asarray(distances)
        frequency = np.bincount(matched, minlength=len(right))
        keep = (distances <= criteria["pair_tolerance_m"]) & (frequency[matched] == 1)
        self.a, self.b = left[keep], right[matched[keep]]
        self.pair_fraction = 2 * len(self.a) / len(self.initial)
        if len(self.a) < 3 or self.pair_fraction < criteria["minimum_pair_fraction"]:
            raise ValueError("Insufficient unique reflected reference-node pairs for this fold")
        normals, valid = vertex_normals(self.initial, self.triangles)
        if not (valid[self.a] & valid[self.b]).all() or np.any(np.sum(normals[self.a] * normals[self.b], axis=1) < 0.9):
            raise ValueError("Reference fold requires locally aligned, consistently wound sheet normals")

    def sample(self, current):
        current = sheet_nodes(current)
        if current.shape != self.initial.shape:
            raise ValueError("Fold node topology changed")
        normals, valid = vertex_normals(current, self.triangles)
        delta = current[self.a] - current[self.b]
        distance = np.linalg.norm(delta, axis=1)
        normal_dot = np.sum(normals[self.a] * normals[self.b], axis=1)
        gap = self.criteria["layer_side"] * np.sum(delta * normals[self.b], axis=1)
        aligned = (
            valid[self.a]
            & valid[self.b]
            & (distance <= self.criteria["maximum_pair_distance_m"])
            & (normal_dot <= self.criteria["maximum_normal_dot"])
            & (gap >= self.criteria["minimum_layer_gap_m"])
        )
        worst = int(np.argmax(distance))
        return {
            "pair_count": len(self.a),
            "reference_node_count": len(self.initial),
            "paired_reference_fraction": self.pair_fraction,
            "aligned_pair_fraction": float(aligned.mean()),
            "maximum_pair_distance_m": float(distance.max()),
            "median_pair_distance_m": float(np.median(distance)),
            "minimum_signed_layer_gap_m": float(gap.min()),
            "maximum_normal_dot": float(normal_dot.max()),
            "valid_normal_fraction": float((valid[self.a] & valid[self.b]).mean()),
            "farthest_pair_node_indices": [int(self.a[worst]), int(self.b[worst])],
            "passed": bool(aligned.mean() >= self.criteria["minimum_aligned_fraction"]),
            "scope": "Persistent material-point alignment, opposite normals and layer clearance; "
            "not legal folding history, contact support or absence of self-intersection",
        }


def final_fold(report, body, arrays, criteria):
    if arrays is None:
        raise ValueError("Fold checks require retained native node arrays")
    info = report["surfaces"][body]
    key = info["array_key"]
    initial = sheet_nodes(arrays[key + "_initial"])
    current = sheet_nodes(arrays[key + "_final"])
    if len(initial) != info["node_count"]:
        raise ValueError("Fold arrays do not match the observed native node count")
    for nodes, state in ((initial, report["initial"]["surfaces"][body]), (current, report["final"]["surfaces"][body])):
        if not all(
            np.allclose(actual, state[name], rtol=1e-6, atol=1e-8)
            for name, actual in (
                ("min_m", nodes.min(0)),
                ("max_m", nodes.max(0)),
                ("centroid_m", nodes.mean(0)),
            )
        ):
            raise ValueError("Fold arrays differ from retained native observations")
    return SheetFoldCorrespondence(initial, arrays[key + "_elements"], criteria).sample(current)
