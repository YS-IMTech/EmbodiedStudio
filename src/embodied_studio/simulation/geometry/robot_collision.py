"""Conservative robot sphere covers derived from retained native convexes.

Every retained grid cell is enclosed by a sphere. Cells are removed only when
one supporting plane proves the entire cell is outside the convex. This covers
volumes, not merely sampled vertices, at a recorded spatial resolution.
"""

import itertools

import numpy as np

from embodied_studio.simulation.geometry.collision_world import NATIVE_GEOMETRY_ORIGINS, pose_matrix

#: Edge length of the grid cells that cover each convex.
CELL_SIZE_M = 0.015


def _convex_cells(vertices, faces, cell_size_m):
    points = np.asarray(vertices, dtype=float)
    triangles = np.asarray(faces, dtype=int)
    if not np.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Cell size must be positive")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid native convex vertices")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or (triangles < 0).any() or (triangles >= len(points)).any():
        raise ValueError("Invalid native convex faces")
    lo, hi = points.min(0), points.max(0)
    if (hi - lo <= 1e-9).any():
        raise ValueError("Robot collision hull must have positive volume")
    a = points[triangles[:, 0]]
    normals = np.cross(points[triangles[:, 1]] - a, points[triangles[:, 2]] - a)
    length = np.linalg.norm(normals, axis=1)
    keep = length > 1e-12
    normals, a = normals[keep] / length[keep, None], a[keep]
    if not len(normals):
        raise ValueError("Degenerate native collision hull")
    normals[((points.mean(0) - a) * normals).sum(1) > 0] *= -1
    # Supporting offsets contain ALL vertices, including cooking quantization.
    offsets = -(points @ normals.T).max(0)
    counts = np.maximum(1, np.ceil((hi - lo) / cell_size_m).astype(int))
    if int(np.prod(counts)) > 1_000_000:
        raise ValueError("Robot collision resolution exceeds per-hull allocation limit")
    size = (hi - lo) / counts
    axes = [lo[i] + (np.arange(counts[i]) + 0.5) * size[i] for i in range(3)]
    centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    retained = []
    support_radius = np.abs(normals) @ (size * 0.5)
    for batch in np.array_split(centers, max(1, int(np.ceil(len(centers) / 4096)))):
        outside = batch @ normals.T + offsets - support_radius
        retained.append(batch[(outside <= 1e-10).all(1)])
    centers = np.concatenate(retained)
    return [(center, size * 0.5, normals, offsets) for center in centers]


def _spheres(cells):
    return [{"center": cell[0].tolist(), "radius": _cell_radius(cell)} for cell in cells]


def _cell_radius(cell):
    return float(cell[1][0] if cell[2] is None else np.linalg.norm(cell[1]) + 1e-6)


def _analytic_cells(snapshot, entry, transform):
    cells = []
    for name in entry.get("planner_spheres", []):
        sphere = snapshot["scene_model"]["sphere"][name]
        center = (np.asarray(sphere["pose"][:3]) - transform[:3, 3]) @ transform[:3, :3]
        cells.append((center, np.array([sphere["radius"], 0, 0]), None, None))
    return cells


def refine_robot_sphere_cover(snapshot, body_poses, self_collision_ignore):
    """Refine conservative cells where the measured robot pose has proxy overlaps.

    This keeps every convex volume covered. It neither shrinks spheres nor adds
    ignored link pairs. Real initial collisions or an excessive representation
    fail explicitly; they require geometry/pose repair or a different cover.
    The result still needs forward-kinematics and trajectory validation.
    """
    if not snapshot.get("ready") or snapshot.get("issues"):
        raise ValueError("Complete native robot geometry is required")
    if snapshot["robot_pose_wxyz"] != [0, 0, 0, 1, 0, 0, 0] or snapshot["frame_bias_m"] != [0, 0, 0]:
        raise ValueError("Supply robot geometry in world coordinates without planner bias")
    groups, transforms, mapping = {}, {}, {}
    for entry in snapshot["entries"]:
        body = entry["body"]
        if not body or body not in body_poses or entry["geometry_origin"] not in NATIVE_GEOMETRY_ORIGINS:
            raise ValueError("Robot cover needs a native convex collider and its measured body pose")
        name = body.rsplit("/", 1)[-1]
        if name in mapping and mapping[name] != body:
            raise ValueError("Robot link names are ambiguous")
        mapping[name] = body
        transform = pose_matrix(body_poses[body])
        transforms[name] = transform
        cells = groups.setdefault(name, [])
        cells.extend(_analytic_cells(snapshot, entry, transform))
        for mesh_name in entry["planner_meshes"]:
            mesh = snapshot["scene_model"]["mesh"][mesh_name]
            local = (np.asarray(mesh["vertices"]) - transform[:3, 3]) @ transform[:3, :3]
            cells.extend(_convex_cells(local, mesh["faces"], CELL_SIZE_M))
    history = []
    for iteration in range(13):
        world = {
            name: np.array(
                [
                    np.r_[cell[0] @ transforms[name][:3, :3].T + transforms[name][:3, 3], _cell_radius(cell)]
                    for cell in cells
                ]
            )
            for name, cells in groups.items()
        }
        marked = {name: set() for name in groups}
        overlaps, worst = 0, 0.0
        for a, b in itertools.combinations(groups, 2):
            if b in self_collision_ignore.get(a, []) or a in self_collision_ignore.get(b, []):
                continue
            av, bv = world[a], world[b]
            for start in range(0, len(av), 128):
                aa = av[start : start + 128]
                distances = np.linalg.norm(aa[:, None, :3] - bv[None, :, :3], axis=-1) - aa[:, None, 3] - bv[None, :, 3]
                ia, ib = np.where(distances < -1e-8)
                overlaps += len(ia)
                worst = min(worst, float(distances.min()))
                for i, j in zip(ia, ib):
                    i += start
                    a_fixed, b_fixed = groups[a][i][2] is None, groups[b][j][2] is None
                    if a_fixed and b_fixed:
                        raise ValueError("Native analytic robot spheres overlap at the initial measured pose")
                    choose_a = not a_fixed and (b_fixed or av[i, 3] >= bv[j, 3])
                    marked[a if choose_a else b].add(i if choose_a else j)
        count = sum(map(len, groups.values()))
        history.append({"iteration": iteration, "count": count, "overlaps": overlaps, "max_overlap_m": -worst})
        if not overlaps:
            return {
                "collision_spheres": {k: _spheres(v) for k, v in groups.items()},
                "collision_link_names": list(groups),
                "cell_size_m": CELL_SIZE_M,
                "sphere_count": count,
                "scope": (
                    "Conservative local-link geometry cover; FK, self-collision and trajectory checks remain required"
                ),
                "refinement": history,
            }
        if count > 12000 or iteration == 12:
            raise ValueError(
                f"Robot collision cover cannot resolve initial overlaps within allocation limit: {history[-1]}"
            )
        for name, cells in groups.items():
            refined = []
            for i, (c, h, normals, offsets) in enumerate(cells):
                if i not in marked[name]:
                    refined.append((c, h, normals, offsets))
                    continue
                half = h * 0.5
                for sign in itertools.product([-1, 1], repeat=3):
                    center = c + half * np.array(sign)
                    if np.all(normals @ center + offsets - np.abs(normals) @ half <= 1e-10):
                        refined.append((center, half, normals, offsets))
            groups[name] = refined


def collision_exclusions(kinematics, link_names):
    """Retain configured exclusions and native directly connected joint pairs."""
    from copy import deepcopy
    from xml.etree import ElementTree

    exclusions = deepcopy(kinematics.get("self_collision_ignore", {}))
    for joint in ElementTree.parse(kinematics["urdf_path"]).getroot().findall("joint"):
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        if parent in link_names and child in link_names:
            for a, b in [(parent, child), (child, parent)]:
                exclusions[a] = sorted(set(exclusions.get(a, [])) | {b})
    return exclusions


def apply_robot_geometry(kinematics, geometry, held_joints):
    """Install a measured cover and keep non-commanded joints at actual positions.

    Construct a new planner when the held opening changes. This never edits the
    robot's USD or adds state writes; it restricts the planning kinematic model.
    """
    from copy import deepcopy

    spheres = geometry["collision_spheres"]
    if set(spheres) != set(geometry["collision_link_names"]) or not spheres:
        raise ValueError("Robot collision cover is incomplete")
    joints = list(kinematics["cspace"]["joint_names"])
    if any(name not in joints or not np.isfinite(value) for name, value in held_joints.items()):
        raise ValueError("Held joints must have finite values in the declared configuration space")
    kinematics["collision_spheres"] = deepcopy(spheres)
    kinematics["collision_link_names"] = list(spheres)
    kinematics["collision_sphere_buffer"] = 0.0
    kinematics["lock_joints"] = {**(kinematics.get("lock_joints") or {}), **held_joints}
    keep = [i for i, name in enumerate(joints) if name not in held_joints]
    cspace = kinematics["cspace"]
    for key, values in list(cspace.items()):
        if isinstance(values, list):
            if len(values) != len(joints):
                raise ValueError(f"Configuration-space dimension mismatch: {key}")
            cspace[key] = [values[i] for i in keep]
    # Native joints exclude their directly connected links by default. Preserve
    # existing explicit exclusions and add only newly represented parent pairs.
    kinematics["self_collision_ignore"] = collision_exclusions(kinematics, spheres)
    for name in spheres:
        kinematics.setdefault("self_collision_buffer", {}).setdefault(name, 0.0)


def verify_cover_kinematics(planner, geometry, body_poses, base_pose, joint_positions):
    """Cross-check planner FK against measured body poses before using its cover."""
    transform = pose_matrix(base_pose)
    state = planner.motion_planner.compute_kinematics(planner.joint_state(joint_positions))
    actual = state.robot_spheres.reshape(-1, 4).detach().cpu().numpy()
    expected = []
    for name, spheres in geometry["collision_spheres"].items():
        matches = [p for p in body_poses if p.rsplit("/", 1)[-1] == name]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous native link pose: {name}")
        body = pose_matrix(body_poses[matches[0]])
        points = np.array([s["center"] for s in spheres]) @ body[:3, :3].T + body[:3, 3]
        points = (points - transform[:3, 3]) @ transform[:3, :3] + planner.frame_bias
        expected.extend(np.c_[points, [s["radius"] for s in spheres]].tolist())
    expected = np.array(expected)
    if len(actual) != len(expected) or not np.isfinite(actual).all():
        raise ValueError("Planner did not retain the complete native robot sphere cover")
    error = max(
        float(np.linalg.norm(batch[:, None, :] - actual[None, :, :], axis=-1).min(1).max())
        for batch in np.array_split(expected, max(1, int(np.ceil(len(expected) / 128))))
    )
    # Numeric frame-consistency guard, not a robot reach/task success threshold.
    if error > 1e-5:
        raise ValueError(f"Native robot/planner coordinate mismatch: {error} m")
    return {"sphere_count": len(actual), "max_pose_sphere_error_m": error, "scope": "Current measured pose only"}
