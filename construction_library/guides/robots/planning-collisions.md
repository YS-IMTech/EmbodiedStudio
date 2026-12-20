# Planning collision geometry

Default ARX MLLM execution uses eef_step local IK with the preset/basic-static world.
The selectable continuous CuRobo mode (`curobo_continuous`) uses trajectory
planning in the same world. A `planning_world` written by the Scene Agent does
not activate custom static obstacles; the execution policy must explicitly opt in
with `use_task_planning_world`. These geometry tools are not an action
prerequisite. See [Planning world](planning-world.md) for the exact boundary.

`studio_inspect_collisions` / `native inspect-collisions` exports configured
collision geometry in the same frame as a robot planner. Supply a retained
candidate, the robot's world `xyz + wxyz` pose and the selected planner's
`frame_bias` in metres. It reports object paths and concrete unsupported cases.
No physics advances; this operation describes authored initial poses.

Supported geometry includes static triangle/convex-polygon meshes with
`none` approximation, PhysX-cooked `convexHull` / `convexDecomposition` meshes,
and analytic native USD spheres / mesh `boundingSphere` approximations.
Nonconvex or nonplanar source polygons must be triangulated in Blender. Openings
are never closed by a visual convex-hull shortcut. The native cooking contract
comes from [PhysX 107.3](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physx/docs/api/python.html).

`collision-world.json` contains per-collider provenance and a CuRobo world of
meshes and analytic spheres. See [native sphere geometry](native-sphere-geometry.md)
for fitted offsets, scale, static parsing and exact bounds.
SDF, other implicit primitives, deformable bodies and particle populations
prevent a complete-world ready result. Supported parts remain visible for
diagnosis, but cannot be installed as if the scene were complete. Physics
configuration is preserved; this tool does not change collider representations.

SDF authoring and simulation remain available, but SDF planner export is not
implemented by this snapshot tool. A functional cavity may instead be authored
as explicit solid convex pieces when that preserves its required geometry and
behavior. A single filled convex hull is not an acceptable representation of a
required hole or cavity.

For runtime snapshots, `collision_snapshot(..., body_poses=...)` requires fresh
native poses for every dynamic rigid body; it preserves local geometry and
converts world points through the robot base rotation, translation and arm bias.
Omitting `body_poses` explicitly means initial authored geometry, not live state.
`install_collision_snapshot` replaces the motion and IK collision worlds
with a complete snapshot. It does not add the preset planning table.

These are geometry tools. Contact offsets, intended grasp contacts, moving
obstacles, robot collision-sphere accuracy and reachability require separate
checks. No task acceptance follows from an exported mesh or successful planning.
Evaluation planning does not install these snapshots; see
[Planning world](planning-world.md).

Invalid planning geometry raises an infrastructure error after retaining its
private diagnostic event. It must not become an ordinary zero-score policy
episode. A valid collision/IK search that returns no trajectory remains a
planning failure, and the policy's feedback does not infer physical
unreachability from that result.

The EEF action surface derives its coarse position bounds from the two actual
robot mounting poses. The same bounds appear in tool descriptions and target
validation; they do not guarantee that IK or collision checking will succeed.
Robot mounting is public embodiment configuration, not private object state.
The policy notes do not assume a fixed table height or an extra return-home
scoring condition. Task-specific required final poses belong in the task
instruction.
