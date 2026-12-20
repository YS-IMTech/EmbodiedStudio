"""Declared cloth grasps: a closed R1 Pro or ARX X5 jaw holds the surface nodes pinched between its fingers.

On the surface-deformable beta a friction pinch creeps out of a closed jaw under a static load that a real padded
pinch holds: about 0.6 N per cloth corner slips out within 1.6 s of the hands stopping, across the meshes, friction
values and solver counts measured. A surface body that declares ``grasp_attachment: true`` is held instead: once
a jaw has closed on the sheet with both fingers and come to rest, its command not rising, the nodes between the
fingers, and any node held only through them, are attached to the motor finger link by one native
OmniPhysicsVtxXformAttachment at their current positions. The attachment is removed when the jaw's command opens and
before every reset. The prims live outside the authored scene, so its inventory and bond checks are unchanged; no
node, pose or velocity is written. While a grasp holds, the solver's velocities of the free nodes beside it read up to
metres per second where they move about a millimetre per physics step.

Runs on the simulation thread after each physics step; stage writes from the policy thread deadlock. Import after
AppLauncher.
"""

import numpy as np

from embodied_studio.simulation.environment.robot_manager.robot_config import r1pro, x5
from embodied_studio.simulation.geometry.rotations import rotation_matrix
from embodied_studio.simulation.state.reset_bindings import remap_path
from embodied_studio.simulation.tasks.task_state import array

ROOT = "/World/GraspAttachments"
ATTACHMENT = "OmniPhysicsVtxXformAttachment"
SIMULATION_MESH_API = "OmniPhysicsSurfaceDeformableSimAPI"
# A node lies between the fingers when it is within this signed distance of both fingers' cooked hulls.
CONTACT_SKIN_M = 0.004
PENETRATION_M = 0.004
# A finger closes on something when it stays this far short of its target while its drive pushes.
CLOSURE_GAP_M = 5e-5
DRIVE_FORCE_N = 0.05
# The jaw has come to rest: the motor finger moved less than SETTLE_M over SETTLE_STEPS physics steps. A closing
# finger moves about 2.5 mm in 6 steps, a finger closed on cloth jitters up to about 0.15 mm.
SETTLE_STEPS = 6
SETTLE_M = 2e-4
# A fingertip pinch of a finely meshed sheet can hold a single node between the fingers.
MIN_NODES = 1
# The jaw's command opens once the motor finger's target rises this far above its lowest value while attached.
OPEN_M = 1e-3


def declared_surfaces(config):
    """Surface bodies whose physics configuration declares grasp_attachment: true."""
    return [path for path, body in config.get("surface_bodies", {}).items() if body.get("grasp_attachment") is True]


def link_frame(points, position, quaternion_wxyz):
    """World points in a link's frame, from the link's world position and wxyz quaternion."""
    rotation = rotation_matrix(*np.asarray(quaternion_wxyz, dtype=float) / np.linalg.norm(quaternion_wxyz))
    return (np.asarray(points, dtype=float) - np.asarray(position, dtype=float)) @ rotation


def hull_distance(local, finger):
    """Signed distance of each point to the finger's cooked convex parts (negative inside); inf away from them."""
    near = ((local >= finger["lo"] - CONTACT_SKIN_M) & (local <= finger["hi"] + CONTACT_SKIN_M)).all(1)
    selected = np.flatnonzero(near)
    distance = np.full(len(local), np.inf)
    if len(selected):
        distance[selected] = np.min(
            [(local[selected] @ planes[:, :3].T + planes[:, 3]).max(1) for planes in finger["planes"]], axis=0
        )
    return distance


def pinched(distances):
    """Nodes within the contact skin of every finger."""
    between = np.ones(len(distances[0]), dtype=bool)
    for distance in distances:
        between &= (distance <= CONTACT_SKIN_M) & (distance >= -PENETRATION_M)
    return np.flatnonzero(between)


def mesh_neighbours(faces, count):
    """Each node's neighbours along the triangle edges."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    neighbours = [[] for _ in range(count)]
    for a, b in edges.tolist():
        neighbours[a].append(b)
        neighbours[b].append(a)
    return [np.asarray(sorted(n), dtype=np.int64) for n in neighbours]


def closure(core, neighbours):
    """The core plus every node all of whose neighbours lie in the set, repeated until none joins.

    Such a node (a cloth corner vertex between attached nodes, for example) is held only through attached nodes and
    otherwise swings freely."""
    members = np.zeros(len(neighbours), dtype=bool)
    members[np.asarray(core, dtype=np.int64)] = True
    while True:
        frontier = {j for i in np.flatnonzero(members) for j in neighbours[i].tolist() if not members[j]}
        joined = [k for k in sorted(frontier) if members[neighbours[k]].all()]
        if not joined:
            return np.flatnonzero(members)
        members[joined] = True


def jaw_closed(fingers):
    """Both fingers held short of their closing targets while their drives push."""
    return all(
        finger["position_m"] - finger["target_m"] > CLOSURE_GAP_M and abs(finger["drive_n"]) >= DRIVE_FORCE_N
        for finger in fingers
    )


def settled(positions):
    """The motor finger's last SETTLE_STEPS physics steps stay within SETTLE_M."""
    return len(positions) > SETTLE_STEPS and np.ptp(positions[-(SETTLE_STEPS + 1) :]) <= SETTLE_M


def opening(targets):
    """The motor finger's command rose in one of the last SETTLE_STEPS physics steps.

    An opening jaw closes on nothing, even while the cloth it pinched springs its fingers open ahead of the command and
    holds them blocked and still: the fingers can stay at about 2.2 mm while the command rises through 1.0-1.2 mm."""
    return bool(np.any(np.diff(targets[-(SETTLE_STEPS + 1) :]) > 0))


def grippers(robot_manager):
    """(hand, asset, robot root, finger links, finger joints) of every jaw, the motor finger first.

    An R1 Pro carries a left and a right jaw on one articulation; each ARX X5 arm is its own articulation with one jaw,
    left and right in the group's order."""
    jaws = []
    for group in robot_manager.embodiment_groups:
        if group.preset == "r1pro":
            asset = robot_manager.robot_key[group.arm_indices[0]]
            root = "/World/envs/env_0/" + group.scene_names[0]
            for side in ("left", "right"):
                jaws.append(
                    (f"{group.identity}:{side}", asset, root, r1pro.FINGER_LINKS[side], r1pro.GRIPPER_JOINTS[side])
                )
        elif group.preset == "arx_x5":
            for side, index, scene in zip(("left", "right"), group.arm_indices, group.scene_names):
                asset, root = robot_manager.robot_key[index], "/World/envs/env_0/" + scene
                jaws.append((f"{group.identity}:{side}", asset, root, x5.FINGER_LINKS, x5.GRIPPER_JOINTS))
        else:
            raise ValueError("grasp_attachment supports R1 Pro and ARX X5 grippers only")
    return jaws


def author_attachment(stage, path, mesh, link, indices, local):
    """One native vertex-to-link attachment, authored in one change block.

    Sdf specs inside one change block, so the native parser sees the prim complete, never a bare typed prim."""
    from pxr import Gf, Sdf, Vt

    layer = stage.GetEditTarget().GetLayer()
    with Sdf.ChangeBlock():
        if not layer.GetPrimAtPath(ROOT):
            scope = Sdf.CreatePrimInLayer(layer, ROOT)
            scope.specifier = Sdf.SpecifierDef
            scope.typeName = "Scope"
        spec = Sdf.CreatePrimInLayer(layer, path)
        spec.specifier = Sdf.SpecifierDef
        spec.typeName = ATTACHMENT
        for name, target in (("src0", mesh), ("src1", link)):
            Sdf.RelationshipSpec(spec, "omniphysics:" + name, False).targetPathList.explicitItems = [Sdf.Path(target)]
        values = (
            ("vtxIndicesSrc0", Sdf.ValueTypeNames.IntArray, Vt.IntArray([int(i) for i in indices])),
            (
                "localPositionsSrc1",
                Sdf.ValueTypeNames.Point3fArray,
                Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in local]),
            ),
            ("attachmentEnabled", Sdf.ValueTypeNames.Bool, True),
        )
        for name, kind, value in values:
            Sdf.AttributeSpec(spec, "omniphysics:" + name, kind).default = value


class SurfaceGrasps:
    """Per hand: free, then attached once its jaw has closed on the sheet, then free again once its command opens."""

    def __init__(self, task, surfaces):
        if len(surfaces) != 1:
            raise ValueError("One surface body per scene may declare grasp_attachment")
        self.task = task
        self.surface = surfaces[0]
        self.hands = None
        self.records = []
        self.count = 0

    def _bind(self):
        """The sheet's simulation mesh and every gripper finger's cooked hulls, once the robots exist."""
        from pxr import Usd, UsdGeom, UsdPhysics

        from embodied_studio.simulation.geometry.collision_world import cooked_convexes, parent_mesh_convexes
        from embodied_studio.simulation.measurements.contact_geometry import convex_planes

        task, stage = self.task, self.task.stage
        if not Usd.SchemaRegistry().FindConcretePrimDefinition(ATTACHMENT):
            raise RuntimeError(f"This runtime lacks the native {ATTACHMENT} schema")
        body = stage.GetPrimAtPath(remap_path(self.surface, task.authored_scene.root))
        meshes = [prim for prim in Usd.PrimRange(body) if prim.HasAPI(SIMULATION_MESH_API)]
        if len(meshes) != 1:
            raise ValueError(f"A grasped surface needs exactly one native simulation mesh: {self.surface}")
        self.mesh = str(meshes[0].GetPath())
        mesh = UsdGeom.Mesh(meshes[0])
        self.neighbours = mesh_neighbours(mesh.GetFaceVertexIndicesAttr().Get(), len(mesh.GetPointsAttr().Get()))
        cache = UsdGeom.XformCache()
        hands = {}
        for hand, asset, root, links, joints in grippers(task.robot_manager):
            fingers = []
            for link, joint in zip(links, joints):
                prim = stage.GetPrimAtPath(root + "/" + link)
                if not prim:
                    raise ValueError("Missing gripper finger: " + root + "/" + link)
                world = np.asarray(cache.GetLocalToWorldTransform(prim)).T
                parts, points = [], []
                for collider in Usd.PrimRange(prim):
                    if not collider.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    if not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get():
                        continue
                    transform = np.linalg.inv(world) @ np.asarray(cache.GetLocalToWorldTransform(collider)).T
                    # An ARX X5 finger has its collision API on an Xform above the mesh, an R1 Pro finger on the mesh.
                    cook = parent_mesh_convexes if collider.IsA(UsdGeom.Xform) else cooked_convexes
                    for part in cook(stage, collider):
                        vertices = np.asarray(part["vertices"]) @ transform[:3, :3].T + transform[:3, 3]
                        points.extend(vertices)
                        parts.append(convex_planes(vertices, part["faces"]))
                if not parts:
                    raise ValueError("Gripper finger has no enabled collider: " + root + "/" + link)
                points = np.asarray(points)
                fingers.append(
                    {
                        "path": str(prim.GetPath()),
                        "body": asset.body_names.index(link),
                        "joint": asset.joint_names.index(joint),
                        "planes": parts,
                        "lo": points.min(0),
                        "hi": points.max(0),
                    }
                )
            hands[hand] = {
                "asset": asset,
                "fingers": fingers,
                "positions": [],
                "targets": [],
                "path": None,
            }
        self.hands = hands

    def after_physics_step(self):
        task = self.task
        if not task.authored_scene.initialized:
            return
        if self.hands is None:
            self._bind()
        step = int(task.sim.sim.current_time_step_index)
        states, nodes = {}, None
        for name, hand in self.hands.items():
            asset = hand["asset"]
            if id(asset) not in states:
                data = asset.data
                states[id(asset)] = {
                    key: array(getattr(data, key))[0]
                    for key in ("joint_pos", "joint_pos_target", "applied_torque", "body_pos_w", "body_quat_w")
                }
            state = states[id(asset)]
            fingers = [
                {
                    "position_m": float(state["joint_pos"][finger["joint"]]),
                    "target_m": float(state["joint_pos_target"][finger["joint"]]),
                    "drive_n": float(state["applied_torque"][finger["joint"]]),
                }
                for finger in hand["fingers"]
            ]
            motor = fingers[0]
            hand["positions"] = (hand["positions"] + [motor["position_m"]])[-(SETTLE_STEPS + 1) :]
            hand["targets"] = (hand["targets"] + [motor["target_m"]])[-(SETTLE_STEPS + 1) :]
            if hand["path"] is not None:
                hand["lowest_target"] = min(hand["lowest_target"], motor["target_m"])
                if motor["target_m"] - hand["lowest_target"] > OPEN_M:
                    task.stage.RemovePrim(hand["path"])
                    hand["record"]["released_step"] = step
                    hand.update(path=None, record=None)
                continue
            if not (jaw_closed(fingers) and settled(hand["positions"])) or opening(hand["targets"]):
                continue
            if nodes is None:
                nodes = array(task.authored_scene.views[self.surface][1].get_simulation_nodal_positions())[0]
            local = [
                link_frame(nodes, state["body_pos_w"][finger["body"]], state["body_quat_w"][finger["body"]])
                for finger in hand["fingers"]
            ]
            core = pinched([hull_distance(points, finger) for points, finger in zip(local, hand["fingers"])])
            if len(core) < MIN_NODES:
                continue
            indices = closure(core, self.neighbours)
            self.count += 1
            path = f"{ROOT}/{name.replace(':', '_')}_{self.count}"
            author_attachment(task.stage, path, self.mesh, hand["fingers"][0]["path"], indices, local[0][indices])
            record = {
                "hand": name,
                "attached_step": step,
                "pinched_nodes": int(len(core)),
                "nodes": int(len(indices)),
                "released_step": None,
            }
            self.records.append(record)
            hand.update(path=path, record=record, lowest_target=motor["target_m"])

    def release_all(self):
        """Before a reset: remove every attachment and start the next episode's record."""
        stage = self.task.stage
        if stage.GetPrimAtPath(ROOT):
            stage.RemovePrim(ROOT)
        for hand in (self.hands or {}).values():
            hand.update(path=None, record=None, positions=[], targets=[])
        self.records = []

    def record(self):
        return [dict(record) for record in self.records]
