# Native sphere collision geometry

`collision_snapshot` preserves `boundingSphere` mesh approximations and native
USD spheres as analytic sphere entries. It does not substitute visual mesh
vertices, tessellate a sphere for measurement, or replace the live collider with
a convex hull. Mesh colliders use their native cooked convexes or explicit
static triangle topology.

The supported runtime is Isaac Sim 5.1 / Omni Physics 107.3.26. The installed
`IPhysxPropertyQuery.query_prim` callback provides the fitted collider's
`local_pos`, `aabb_local_min`, `aabb_local_max` and `volume`. The local pose already
includes fitting offsets relative to the owning rigid body. The bounds account
for inverse authored scale; multiplying their half extents by the collider's
world scale recovers the physical radius. The adapter checks equality across
axes and consistency with native volume. Sheared/reflected frames and incomplete
queries fail explicitly.

The property interface requires a rigid owner. A static sphere is therefore
parsed in an anonymous query stage containing the flattened collider, its exact
world transform and a temporary kinematic owner. This is native parsing of the
same approximation, not a change to the live scene. Snapshot provenance
distinguishes this from querying an existing rigid owner.

No property-query wait calls `app.update`, renders or steps physics. Current
dynamic poses come from the native rigid-body state supplied by the caller;
authored transforms alone are labeled initial geometry.

The same sphere center/radius is used by:

- CuRobo scene export, including the other arm's collision geometry.
- Contact-held payload bounds and independent region checks.
- Deformable-node intrusion depth and selected robot-link intrusion checks.
- Robot collision covers when an actual robot collider is a native sphere.

Sphere bounds are recomputed analytically after every body rotation. Six
sampled extremal vertices are insufficient because rotating them would
underestimate the true extent. Mesh and sphere geometry can coexist on one
compound rigid body.

Native sphere geometry does not establish robot reachability, task success or
all possible collision representations.
