# Explicit scene controls and contact diagnostics

The optional `scene` mapping, which the Scene Agent may add to a physics
configuration, preserves supported IsaacLab scene settings through all adapter
families, native construction probes, reset/reload and `FrozenPhysicsTask`. It
is not a field that task-request users fill in.

```json
{
  "scene": {
    "enable_external_forces_every_iteration": true,
    "friction_offset_threshold": 0.001,
    "friction_correlation_distance": 0.002
  }
}
```

These numbers are examples, not universal defaults or a qualified task preset.
Omitted settings, or the whole mapping, keep the runtime defaults. Values are
read back from the initialized native USD scene; a requested setting that was
not applied fails the check.

`enable_external_forces_every_iteration` applies gravity/external forces at each
TGS position iteration. IsaacLab describes this option for noisy velocity updates.
It does not add a force, clamp a state, or enable the separate stabilization pass.
Friction offset is the maximum contact separation at which friction participates;
friction correlation distance controls merging nearby contacts into friction
anchors. Both distances are in metres and must be selected for the actual scale
and observed contact geometry. Correlation distance must be positive.

The passive rigid `studio_probe_physics` tool and its CLI counterpart also
return `contacts.jsonl`. Each step contains only active, explicitly identified
body/filter pairs, with native normal forces, positions, normals, separations,
friction forces and friction-anchor positions in world coordinates. Impulses are
converted using the actual native timestep. Contact reporting is enabled only
in the diagnostic stage; the source USD remains unchanged. Reads do not advance
physics. No body pose, velocity, mass, friction coefficient or applied force is
changed by the observer.

Normal coefficients are signed. Multiply each coefficient by its reported normal
to obtain that normal-force vector. Solver contact points and friction anchors
need not coincide with the body's end-of-step surface position; use consistent
step timing before interpreting a lever arm or angular impulse.

Pair count/start buffers determine valid data; unused padding is ignored.
The two getters can reuse native buffers, so contact ranges are copied before
reading friction. Invalid ranges, active nonfinite data and full buffers fail
instead of being represented as valid empty contacts. A force measurement alone
does not establish grasping, support quality, or successful task behavior.

This interface is based on the pinned IsaacLab `simulation_cfg.py`,
`schemas_cfg.py` and `sensors/contact_sensor/contact_sensor.py`, and the installed
Omni Physics tensors 107.3.26 API. Relevant official references:

- https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#tgs-force-application
- https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html#omni.physics.tensors.impl.api.RigidContactView.get_contact_data
- https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html#omni.physics.tensors.impl.api.RigidContactView.get_friction_data

Do not enable additional solver stabilization merely to suppress movement:
the pinned IsaacLab documentation warns that it may affect contact-force reports.
Required rolling, contact behavior and reset must be checked on the resulting
configuration. Interface availability is separate from task qualification.

An optional per-body `contact_slop_coefficient` maps directly to
`PhysxRigidBodyAPI.contactSlopCoefficient`. It is a nonnegative distance scale for
the angular contribution to a normal contact constraint. PhysX scales its effect
using angular and normal linear velocities; it is not a fixed contact offset,
rolling-friction parameter or universal tolerance. Omission preserves native
behavior (the inspected 107.3.26 schema defaults to zero).

The adapter reads the authored attribute back, and the saved-scene bridge checks
it again after mounting. This supports controlled experiments; it does not claim
that a particular coefficient fixes resting or preserves every interaction.
Validate both rest and required free rolling on the actual asset.

Source: NVIDIA PhysX `PxRigidBody.h`, `setContactSlopCoefficient`.

## Explicit kinematic supports

Rigid body configurations may opt into `kinematic: true`; omission and `false`
retain dynamic behavior. The configured value is authored through
`UsdPhysics.RigidBodyAPI.kinematicEnabled` and verified again when the frozen
asset is mounted or reset. This field does not expose policy pose control or
change the saved geometry. Nonzero dynamic initial velocities and articulated
joint endpoints are rejected for kinematic bodies.

A kinematic support can carry an explicitly authored native surface-velocity
mechanism. Its payloads must remain dynamic. Validate the actual contact
transport, interruption behavior and reset on the selected geometry; enabling
this field alone is not evidence that a conveyor or task works.

## Implicit sphere colliders

A mesh collider with the `boundingSphere` approximation encloses the mesh's
bounding box, so a ball mesh collides about 1.73 times too large. For a round
body, declare `implicit_spheres`: each entry adds a true sphere collider as a new
direct child of a declared rigid body.

```yaml
implicit_spheres:
  /Scene/Ball/contact_sphere:
    material: rubber
    radius_m: 0.02
    center_m: [0, 0, 0]
    contact_offset_m: 0.002
    rest_offset_m: 0
```

The centre is in the body's frame, which must be unscaled and unsheared. The
radius is positive, the contact offset exceeds both zero and the rest offset,
and the material is one of the configuration's materials. The sphere is
invisible; the body's mesh stays its rendered geometry. Remove the ball mesh from
`colliders` unless it should collide as well. Implicit spheres count as their
body's colliders, so they can be its only collision shapes.

## Runtime constraints

Some interactions create joints while the task runs: a snap fit that welds once
it seats, or a helical coupling that engages a thread. The saved scene never
contains these joints. Declare the scope that will hold them and the bodies they
may connect:

```yaml
runtime_constraints:
  /Scene/SnapWelds:
    joint_types: [PhysicsFixedJoint]
    bodies: [/Scene/Base, /Scene/Clip]
```

A scope is a prim path outside every rigid body, collider and implicit sphere,
absent from the saved scene; scopes do not nest. `joint_types` is a subset of
`PhysicsFixedJoint`, `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint`,
`PhysicsJoint`, `PhysxPhysicsGearJoint` and `PhysxPhysicsRackAndPinionJoint`;
`bodies` names at least two declared rigid bodies. Task code creates the scope
and its joints at run time. Every reset first checks that each prim under a
scope is such a joint between declared bodies (plain grouping prims are
allowed), removes the scopes, restores the initial state and then checks the
scene against the saved inventory again. A joint of another type or one that
touches an undeclared body fails the reset, and joints created outside a
declared scope still fail the inventory check.
