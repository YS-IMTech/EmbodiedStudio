"""Declared permanent surface-boundary/hardware bonds; never robot grasp anchors.

Native representation follows Omni Physics 107.3 VtxXformAttachment and
ElementCollisionFilter. Only a local boundary loop may be bonded to a free
dynamic rigid assembly. Filters affect its incident cloth triangles against
that assembly, preserving collisions with the remaining cloth and other bodies.
"""

import math

import numpy as np

from embodied_studio.simulation.geometry.collision_world import edge_counts
from embodied_studio.simulation.geometry.rotations import rotation_matrix
from embodied_studio.simulation.physics.physics import require_fields, require_prim
from embodied_studio.simulation.state.reset_bindings import remap_path

KEY = "surface_rigid_bonds"
TYPE = "OmniPhysicsVtxXformAttachment"
FILTER = "OmniPhysicsElementCollisionFilter"
PREFIX = "omniphysics:"


def _frame_points(value):
    if not isinstance(value, list) or not value:
        raise ValueError("Bond local_positions_m must be a nonempty list")
    for row in value:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in row)
        ):
            raise ValueError("Bond local positions must be finite XYZ coordinates")
    return np.asarray(value, dtype=float)


def free_assembly(config, target):
    """A fixed hardware assembly may move freely; it cannot reach a drive/world."""
    connected = {target}
    while True:
        before = set(connected)
        for joint in config.get("joints", {}).values():
            pair = {joint["body0"], joint["body1"]}
            if pair & connected:
                if joint["kind"] != "fixed" or None in pair:
                    raise ValueError("Structural bonds cannot connect to drives or world anchors")
                connected.update(pair)
        if before == connected:
            break
    # Native feasibility on PhysX 107.3 found centimetre-scale errors for
    # articulation links; ordinary dynamic rigid hardware retained the bond.
    if connected & set(config.get("articulations", {})):
        raise ValueError("Structural bonds require non-articulated dynamic hardware")
    chain_links = {p for c in config.get("flexible_chains", {}).values() for p in c["links"]}
    if connected & chain_links:
        raise ValueError("Structural bonds cannot attach to flexible-chain links")
    for path in connected:
        body = config["bodies"].get(path)
        if body is None or body.get("kinematic", False):
            raise ValueError("Bond hardware must remain explicitly dynamic under gravity")
    return connected


def validate_bonds(config):
    bonds = config.get(KEY, {})
    if not isinstance(bonds, dict) or (KEY in config and not bonds):
        raise ValueError("surface_rigid_bonds must be a nonempty mapping when supplied")
    used, assemblies = {}, []
    for path, spec in bonds.items():
        require_prim(path)
        if not path.startswith("/Scene/StructuralBonds/"):
            raise ValueError("Bond paths must be under /Scene/StructuralBonds")
        require_fields(spec, "surface rigid_body vertex_indices local_positions_m", "surface/rigid bond")
        if spec["surface"] not in config.get("surface_bodies", {}):
            raise ValueError("Bond must name a configured surface body")
        if spec["rigid_body"] not in config["bodies"]:
            raise ValueError("Bond must name a configured rigid hardware body")
        ids = spec["vertex_indices"]
        if (
            not isinstance(ids, list)
            or len(ids) < 3
            or len(ids) != len(set(ids))
            or any(type(i) is not int or i < 0 for i in ids)
        ):
            raise ValueError("Bond requires distinct, ordered, nonnegative boundary vertex indices")
        if len(_frame_points(spec["local_positions_m"])) != len(ids):
            raise ValueError("Bond must have one local position per material vertex")
        material = used.setdefault(spec["surface"], set())
        if material.intersection(ids):
            raise ValueError("Different bonds cannot share material vertices")
        material.update(ids)
        assembly = free_assembly(config, spec["rigid_body"])
        if any(assembly & previous for previous in assemblies):
            raise ValueError("Each hardware assembly may bond to only one boundary loop")
        assemblies.append(assembly)
    return bonds


def boundary_triangles(triangles, indices, count):
    triangles = np.asarray(triangles, dtype=int)
    ids = list(indices)
    if (
        triangles.ndim != 2
        or triangles.shape[1] != 3
        or triangles.min() < 0
        or triangles.max() >= count
        or max(ids) >= count
    ):
        raise ValueError("Bond geometry requires valid triangle/vertex identities")
    edges, counts = edge_counts(triangles)
    if counts.max() > 2:
        raise ValueError("Bonded surface must be manifold")
    boundary = {tuple(edge) for edge, n in zip(edges.tolist(), counts) if n == 1}
    loop_edges = {tuple(sorted((a, b))) for a, b in zip(ids, ids[1:] + ids[:1])}
    if not loop_edges <= boundary:
        raise ValueError("Bond vertices must follow a complete physical boundary loop")
    selected = set(ids)
    if any((a in selected) != (b in selected) for a, b in boundary):
        raise ValueError("Bond cannot select only part of a boundary loop")
    if len(selected) >= count / 2:
        raise ValueError("Bond may not rigidify most of the surface")
    return [i for i, tri in enumerate(triangles) if selected.intersection(tri.tolist())]


def _mesh(stage, body):
    from pxr import Usd

    from embodied_studio.simulation.physics.deformable.fabric_visual import surface_body_path

    root = stage.GetPrimAtPath(body)
    if not root:
        raise ValueError("Bond surface prim missing")
    meshes = [
        p
        for p in Usd.PrimRange(root)
        if p.HasAPI("OmniPhysicsSurfaceDeformableSimAPI") and surface_body_path(p) == body
    ]
    if len(meshes) != 1:
        raise ValueError("Bond requires exactly one native surface simulation mesh")
    return meshes[0]


def definitions(stage, config, root="/Scene"):
    """Resolve expected native inventory solely from explicit configuration."""
    from pxr import Gf, UsdGeom, UsdPhysics

    records = {}
    cache = UsdGeom.XformCache()
    for path, spec in validate_bonds(config).items():
        mesh = _mesh(stage, remap_path(spec["surface"], root))
        rigid = stage.GetPrimAtPath(remap_path(spec["rigid_body"], root))
        if (
            not rigid
            or not rigid.HasAPI(UsdPhysics.RigidBodyAPI)
            or rigid.GetAttribute("physics:kinematicEnabled").Get()
            or not rigid.GetAttribute("physics:rigidBodyEnabled").Get()
        ):
            raise ValueError("Bond hardware must be an enabled native dynamic body")
        usdmesh = UsdGeom.Mesh(mesh)
        counts = usdmesh.GetFaceVertexCountsAttr().Get()
        if any(n != 3 for n in counts):
            raise ValueError("Bond surface must use triangles")
        points = usdmesh.GetPointsAttr().Get()
        tris = np.asarray(usdmesh.GetFaceVertexIndicesAttr().Get(), dtype=int).reshape(-1, 3)
        triangle_ids = boundary_triangles(tris, spec["vertex_indices"], len(points))
        local = _frame_points(spec["local_positions_m"])
        mesh_world = cache.GetLocalToWorldTransform(mesh)
        rigid_world = cache.GetLocalToWorldTransform(rigid)
        for vertex, xyz in zip(spec["vertex_indices"], local):
            source = mesh_world.Transform(Gf.Vec3d(points[vertex]))
            target = rigid_world.Transform(Gf.Vec3d(*xyz))
            if (source - target).GetLength() > 1e-5:
                raise ValueError("Bond rest positions would move/snap material vertices")
        assembly = free_assembly(config, spec["rigid_body"])
        colliders = sorted(p for p in config["colliders"] if any(p == b or p.startswith(b + "/") for b in assembly))
        if not colliders:
            raise ValueError("Bond hardware must have configured physical colliders")
        mapped_path = remap_path(path, root)
        records[mapped_path] = {
            "type": TYPE,
            "src0": str(mesh.GetPath()),
            "src1": str(rigid.GetPath()),
            "attrs": {
                "vtxIndicesSrc0": spec["vertex_indices"],
                "localPositionsSrc1": spec["local_positions_m"],
                "attachmentEnabled": True,
            },
        }
        for i, collider in enumerate(colliders):
            records[mapped_path + "/CollisionFilter_" + str(i)] = {
                "type": FILTER,
                "src0": str(mesh.GetPath()),
                "src1": remap_path(collider, root),
                "attrs": {
                    "filterEnabled": True,
                    "groupElemCounts0": [len(triangle_ids)],
                    "groupElemIndices0": triangle_ids,
                    "groupElemCounts1": [],
                    "groupElemIndices1": [],
                },
            }
    return records


def author_bonds(stage, config):
    from pxr import Gf

    records = definitions(stage, config)
    for path, record in records.items():
        if stage.GetPrimAtPath(path):
            raise ValueError("Structural bond prim already exists")
        prim = stage.DefinePrim(path, record["type"])
        for name in ("src0", "src1"):
            rel = prim.GetRelationship(PREFIX + name)
            if not rel:
                raise ValueError("Installed native runtime lacks structural bond schema")
            rel.SetTargets([record[name]])
        for name, value in record["attrs"].items():
            attr = prim.GetAttribute(PREFIX + name)
            if not attr:
                raise ValueError("Installed native runtime lacks structural bond attribute")
            if name == "localPositionsSrc1":
                value = [Gf.Vec3f(*p) for p in value]
            attr.Set(value)
    inspect_bonds(stage, config)
    return {"bonds": len(config.get(KEY, {})), "native_prims": len(records)}


def inspect_bonds(stage, config, root="/Scene"):
    """Reject undeclared types/APIs, disabled bonds, changed targets or filters."""
    from pxr import Usd

    expected = definitions(stage, config, root)
    actual = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if any("Attachment" in n for n in prim.GetAppliedSchemas()):
            raise ValueError("Unconfigured attachment API")
        kind = prim.GetTypeName()
        if "Attachment" in kind or "ElementCollisionFilter" in kind:
            actual[str(prim.GetPath())] = prim
    if set(actual) != set(expected):
        raise ValueError("Loaded structural bond inventory differs from configuration")
    for path, record in expected.items():
        prim = actual[path]
        if prim.GetTypeName() != record["type"]:
            raise ValueError("Structural bond native type changed")
        for name in ("src0", "src1"):
            if list(map(str, prim.GetRelationship(PREFIX + name).GetTargets())) != [record[name]]:
                raise ValueError("Structural bond target changed")
        for name, value in record["attrs"].items():
            attr = prim.GetAttribute(PREFIX + name)
            if attr.GetNumTimeSamples():
                raise ValueError("Structural bonds cannot be animated")
            observed = attr.Get()
            if name == "localPositionsSrc1":
                if not np.allclose(np.asarray(observed), value, atol=1e-7, rtol=0):
                    raise ValueError("Structural bond local positions changed")
            elif (observed if isinstance(value, bool) else list(observed)) != value:
                raise ValueError("Structural bond attributes changed")
    return expected


def rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("Invalid native hardware orientation")
    x, y, z, w = q / np.linalg.norm(q)
    return rotation_matrix(w, x, y, z)


def sample_bonds(config, nodes, rigids):
    measured = {}
    for path, spec in config.get(KEY, {}).items():
        pose = np.asarray(rigids[spec["rigid_body"]], dtype=float)
        target = np.asarray(spec["local_positions_m"]) @ rotation(pose[3:7]).T + pose[:3]
        source = np.asarray(nodes[spec["surface"]])[spec["vertex_indices"]]
        distances = np.linalg.norm(source - target, axis=1)
        if not np.isfinite(distances).all():
            raise ValueError("Invalid native structural bond observation")
        measured[path] = {"node_count": len(distances), "max_error_m": float(distances.max())}
    return measured


def evaluate_bonds(report, rows, criteria):
    bonds = report.get(KEY, {})
    if not bonds and not criteria:
        return {"checks": [], "issues": []}
    if not bonds or not isinstance(criteria, list):
        raise ValueError("Structural bonds require matching continuity checks")
    if len(criteria) != len(bonds) or {c.get("bond") for c in criteria} != set(bonds):
        raise ValueError("Every structural bond must be checked exactly once")
    checks, issues = [], []
    samples = [report["initial"], *rows]
    for row in samples:
        if set(row.get("structural_bond_states", {})) != set(bonds):
            raise ValueError("Incomplete structural bond continuity observations")
    for criterion in criteria:
        require_fields(criterion, "id bond max_error_m", "structural bond check")
        limit = criterion["max_error_m"]
        if type(limit) not in (int, float) or not math.isfinite(limit) or not 0 < limit <= 0.005:
            raise ValueError("Bond error limit must be finite, positive and at most 5 mm")
        path = criterion["bond"]
        errors = []
        for row in samples:
            state = row["structural_bond_states"][path]
            require_fields(state, "node_count max_error_m", "bond observation")
            if state["node_count"] != len(bonds[path]["vertex_indices"]):
                raise ValueError("Structural bond material identities changed")
            error = state["max_error_m"]
            if type(error) not in (int, float) or not math.isfinite(error) or error < 0:
                raise ValueError("Invalid structural bond error")
            errors.append(error)
        passed = max(errors) <= limit
        checks.append({**criterion, "passed": passed, "observed_max_error_m": max(errors)})
        if not passed:
            index = next(i for i, error in enumerate(errors) if error > limit)
            issues.append(
                {
                    "id": criterion["id"],
                    "code": "structural_bond_separation",
                    "step": samples[index].get("step", 0),
                    "observed": errors[index],
                    "limit": limit,
                }
            )
    return {"checks": checks, "issues": issues}
