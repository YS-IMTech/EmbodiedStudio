# Development joint adapter

`jointed_rigid` configures explicit tree articulations in the installed native
runtime. This experimental tool supports fixed, revolute and prismatic joints.
It does not establish contact holding, robot manipulation or task acceptance.
Closed loops, breakable constraints and deformable attachments are not supported.
Joints that task code creates while it runs are declared as `runtime_constraints`
(see [scene physics controls](scene-physics-controls.md)).

Author separate moving assemblies in Blender with applied scale. Match the
appearance, clearances and contact surfaces to the input; a demonstration shape
is optional. Export geometry, then use `studio_configure_mechanism` with the
build ID and a physics JSON path relative to `authoring/`.

The physics JSON includes every field from the rigid configuration plus:

```json
{
  "adapter": "jointed_rigid",
  "experimental": true,
  "articulations": {
    "/Scene/Base": {
      "self_collision": false
    }
  },
  "joints": {
    "/Scene/Hinge": {
      "kind": "revolute",
      "body0": "/Scene/Base",
      "body1": "/Scene/Leaf",
      "position0_m": [0, 0, 0],
      "position1_m": [0, 0, 0],
      "rotation0_wxyz": [1, 0, 0, 0],
      "rotation1_wxyz": [1, 0, 0, 0],
      "collision_enabled": false,
      "axis": "Z",
      "limits": [-1, 1],
      "drive": {
        "stiffness": 5,
        "damping": 0.1,
        "max_effort": 2,
        "target_position": 0,
        "target_velocity": 0
      }
    }
  }
}
```

This is a field example, not a complete configuration or calibrated material.
Declare both bodies, their masses and the mesh colliders that actually participate
in contact. Each joint connects distinct declared rigid bodies. Roots can be floating
or mounted using a `fixed` joint with `body0: null`; its position0/rotation0 is then
a world frame. Fixed joints omit `axis`, `limits` and `drive` entirely. Moving
joints may set `drive: null` for passive motion. Each articulation needs a child.

An internal transmission link may have no collider. In that case, provide all
three local-frame inertia fields rather than relying on inferred native defaults:

```json
{
  "mass_kg": 0.1,
  "position_iterations": 16,
  "velocity_iterations": 4,
  "enable_ccd": false,
  "mass_properties": {
    "center_of_mass_m": [0, 0, 0],
    "diagonal_inertia_kg_m2": [0.0001, 0.0001, 0.0001],
    "principal_axes_wxyz": [1, 0, 0, 0]
  }
}
```

These numbers illustrate the schema, not a universal tuning preset. Use positive
mass and diagonal inertia appropriate to the link, metre/kilogram units, and a
unit principal-axis quaternion. Explicit mass properties can also be used on a
body with colliders. They are preserved in saved USD and checked after mounting.
Without this block, collider-bearing bodies use native mass-property inference.
The stage still needs the contact colliders required by the actual interaction.

The [Omni Physics 107.3 rigid-body documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/rigid_bodies.html)
states that no collider is required when mass properties are set explicitly.
This does not permit removing the collisions of task objects or functional
fingers to bypass a failed interaction.

For a world-mounted root, the adapter places the native articulation API on its
world fixed joint; floating roots keep the API on the body. The probe records
the native root path and `fixed_base` identity and rejects a mismatch. A body
with an external fixed constraint is not equivalent to a fixed-base articulation.
This follows the [Omni Physics 107.3 hierarchy rules](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/articulations.html#usd-hierarchy-articulation-root).

Each articulation receives the largest position/velocity iteration counts
requested by its connected links. Counts on unrelated free objects do not set
the articulation budget. Link-only attributes are insufficient for this native
articulation setting. Probes verify and record the effective USD counts.
If any rigid body requests `enable_ccd: true`, construction probes request the
scene CCD switch and check readback; the engine requires both switches. Isaac
Sim 5.1 ignores sweep CCD requests with CUDA tensors, so probes of such a scene
run on CPU PhysX. Evaluation keeps GPU dynamics for rigid contact tasks and
reads them through CPU tensors, where CCD applies. Scenes with deformable or
liquid bodies stay on the GPU, where a CCD request fails with an actionable
error: select `enable_ccd: false` there and verify contacts/penetration at the
chosen timestep. CCD is never switched off silently. The report retains
effective USD settings separately from physical checks. Configuration changes
require fresh simulation evidence.

Joint paths must remain outside body assemblies; leaf names are unique across
the scene. Parent-child structure must be a tree. Body-local anchor frames must
coincide in the authored world pose; configuration rejects inconsistent frames
instead of letting simulation snap parts together. Limits must contain zero.

All configuration coordinates are metres/radians. Linear gains use N/m and
Ns/m; angular gains use Nm/rad and Nms/rad. `max_effort` is a finite positive
N or Nm limit. The adapter converts angular coordinates **and gains** to the
native USD degree convention. Do not pre-convert them. These are force drives,
not kinematic pose writes. The probe reports authored limits separately from
measured state; it does not claim to measure drive force.

## Joint friction and spring preload

A revolute or prismatic joint may declare `friction`, the native PhysX friction
of its axis:

```yaml
friction:
  static_effort: 0.2
  dynamic_effort: 0.15
```

`static_effort` is the force (N) or torque (Nm) that holds the joint until it
slips; `dynamic_effort` resists its motion. Static is positive and dynamic does
not exceed it. The adapter applies `PhysxJointAxisAPI` with the `angular` or
`linear` instance and authors `staticFrictionEffort` and `dynamicFrictionEffort`
in these units, never per degree; they take precedence over the unitless
`physxJoint:jointFriction`. Fixed joints take no friction.

A spring drive may declare `preload_effort` when it rests on one limit and still
presses into it, like a door closer or a clip:

```yaml
limits: [0, 1.6]
drive:
  stiffness: 5
  damping: 0.1
  max_effort: 2
  target_position: 0
  target_velocity: 0
  preload_effort: 0.5
```

`target_position` is one of the joint's limits, the stiffness is positive and
the target velocity zero; the preload is positive and at most `max_effort`. The
native drive target lies `preload_effort / stiffness` beyond that limit (here
0.1 rad below 0), so at the limit the spring presses with the preload, and its
torque or force grows by `stiffness` per radian or metre as the joint moves
away. A preloaded joint is passive: probe plans cannot set its target, and
probes hold it at its native target.

## Exercise and inspect

`studio_probe_mechanism` takes `candidate_id`, `plan`, `dt`, `eye`, `target`.
The JSON plan is relative to `authoring/`:

```json
{"schema_version":1,"phases":[
  {"duration_s":1.0,"targets":{"/Scene/Hinge":0.5}},
  {"duration_s":1.0,"targets":{}},
  {"duration_s":1.0,"targets":{"/Scene/Hinge":0.0}},
  {"duration_s":1.0,"targets":{}}
]}
```

Targets interpolate from the previous target over each phase; omitted joints
retain their target. Durations must be positive whole multiples of `dt`; targets
must name driven joints and remain within limits. An empty target object is a
hold phase, not disabled actuation. Initial drive velocities remain as configured.

Each call starts a new native process, loads the frozen asset and resets once.
It records every physics step, joint positions/velocities, rigid poses and actual
initial/phase/final camera images. No body pose or joint state is rewritten after
reset. Inputs, plan, configuration and outputs retain content hashes.

`studio_check_mechanism` takes `probe_id` and `criteria` (JSON in `authoring/`):

```json
{"schema_version":1,"checks":[
  {"id":"opened","joint":"/Scene/Hinge","phase":1,
   "target":0.5,"tolerance":0.02,"max_speed":0.1,"duration_s":0.3}
]}
```

Phase indices start at zero. Position, tolerance and speed use the joint's SI
units. The checker measures the requested window ending at the phase boundary,
rejects missing/nonfinite observations and reports failing joint, time, step and
state. Insufficient recorded duration fails. Criteria are authoring proposals,
not official task thresholds; derive them from requirements and preserve failed
attempts. Do not weaken a requirement to obtain a pass.

The feedback also reports position span, position-difference speed and its
largest disagreement with reported native velocity. These are diagnostics:
they do not replace the velocity criterion. A nearly stationary assembly with
large reported velocities may warrant diagnosis when required behavior is
affected. Keep the native values and failed diagnostic, but do not repair a
functioning asset solely to reduce that number. Construction plans support
evidence-backed provisional method correction.

Matching CLI operations are `native configure-mechanism`,
`native probe-mechanism` and `check-mechanism`. Studio and CLI use the same
implementation. Changed geometry, parameters or combined interactions require
new observations. A driven fixture is not a policy result or an autonomous
construction acceptance.

## Functional observation defaults

Construction uses [functional readiness](../tasks/construction-continuation.md); its
[functional check rules](../tasks/construction-continuation.md#functional-check-rules)
give the joint check fields, `phase: "final"`, observation windows and telemetry.
