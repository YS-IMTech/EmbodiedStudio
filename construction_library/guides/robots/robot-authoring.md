# Robot reach and contact development

These are optional construction probes. Their native-scene collision checks do
not become MLLM action gates; evaluation plans with the robot presets and the
[planning world](planning-world.md).

## Construction layout before Task Setting

The same `studio_probe_robot` tool accepts a `mode: layout_only` plan. It loads
the real ARX X5 and R1 Pro presets and their controllers beside the selected
native candidate, without requiring a prepared Task Setting or passing the
appearance Critic first. This resolves construction review of the robot
installation. A single dual-arm ARX layout is:

```json
{
  "schema_version": 1,
  "mode": "layout_only",
  "robot": "embodiments",
  "robots": [
    {"name": "left", "preset": "arx_x5", "embodiment_id": "robot0",
     "base_pose": [-0.3, -0.45, 0.765, 0.7071067811865476, 0, 0, 0.7071067811865476]},
    {"name": "right", "preset": "arx_x5", "embodiment_id": "robot0",
     "base_pose": [0.3, -0.45, 0.765, 0.7071067811865476, 0, 0, 0.7071067811865476]}
  ]
}
```

Every entry is one physical articulation with a unique `name`, its `preset`
(`arx_x5` or `r1pro`), its logical `embodiment_id` and its `base_pose`. A plan
has one to four entries and at most two embodiments; each embodiment is one R1
Pro or two ARX arms sharing one `embodiment_id`. Use the embodiment IDs of the
saved robot configuration; a configuration that names none is the one
embodiment `robot0`.

Use appropriate mounting positions for the task and supply the tool's
`candidate_id`, `plan`, `dt`, `eye` and `target` arguments. Initial joint
positions come from the preset unless an entry declares `initial_joints` (see
below); actuators always come from the preset. The worker initializes joints once,
renders without stepping physics, and retains actual joint/root state and
`initial.png`/`final.png`. The native candidate is unchanged.
The images can support the construction appearance review and independent Critic.

This mode does not measure reach, contacts, grasping, reset or task operations.
`studio_check_robot` rejects it as operation evidence. Final Task Setting still
loads all actual policy cameras/controllers and performs its native hold/reset
check. Preserve the reviewed mounting poses in Task Setting; if they change,
repeat the layout preview and appearance review. Robot operation is not validated
during construction (`skipped_unverified`).

### Explicit construction layout initial joints

Each ARX entry in a `layout_only` robots list may include `initial_joints` with
all eight literal `joint1` through `joint8` values; without it, the preset's
initial joints apply. Declare finite arm radians and equal metres for the coupled
fingers; finger values must stay within 0 to 0.044 m, and the native worker
also checks the actual asset joint limits. This changes initialization only,
before native capture. The preview advances zero physics steps, commands no
motion, and verifies by name that the observed joints match the declaration and
stay unchanged. Task Setting must match that reviewed state. R1 Pro entries
cannot set `initial_joints`. The override never establishes physical gripping or
operation success.

## Mobile and two-robot layout

One R1 Pro or a team of two logical robots uses the same plan. Each R1 Pro is
one physical articulation; each ARX embodiment consists of two arm
articulations. A two-R1 layout example is:

```json
{
  "schema_version": 1,
  "mode": "layout_only",
  "robot": "embodiments",
  "robots": [
    {"name": "alpha_mobile", "preset": "r1pro", "embodiment_id": "alpha",
     "base_pose": [0, -0.8, 0, 1, 0, 0, 0]},
    {"name": "beta_mobile", "preset": "r1pro", "embodiment_id": "beta",
     "base_pose": [0, 0.8, 0, 1, 0, 0, 0]}
  ]
}
```

Use the actual task layout rather than copying these illustrative coordinates.
For an ARX member, replace its entry with two `preset: arx_x5` entries sharing
one `embodiment_id`. The native preview retains each articulation's root pose
and joint state. Task Setting matches every articulation to that reviewed
identity and mounting configuration. The layout check does not certify mobile
navigation, a grasp, or team success. See
[mobile and cooperation configuration](mobile-cooperation.md) for runtime robot
entries and evaluation budgets.

## Single-arm reach and contact

`studio_probe_robot` and `native probe-robot` share a retained, independent worker.
They load a configured candidate, the ARX X5 preset and explicit world flange
targets. Blender scene assets and authored physics remain unchanged.

The plan JSON relative to `authoring/` contains:

- `schema_version: 1`, `robot: arx_x5`.
- `base_pose`: world xyz and normalized wxyz.
- `initial_joints`: all `joint1` through `joint8`, radians for arm joints and metres
  for the two gripper prismatic joints, which must be equal (the fingers are
  coupled). These initialize the episode once.
- `settle_steps`: positive native steps before planning and after each motion.
- `max_motion_steps`: per-motion watchdog; an oversized trajectory is retained
  as unexecuted, not truncated or relabeled successful.
- `motions`: objects with distinct `name` and normalized world `flange_pose`.

Supply explicit positive `dt`, native-camera `eye` and `target`. The configured
gripper opening stays held throughout. No object or joint state is rewritten after
initialization. Actual ARX controllers execute planned joint targets; the worker
records endpoint position/orientation errors, per-step joints/flange poses, link
net contact forces and images. A planning failure remains a measured failure.

Planning events also retain bounded solver diagnostics for the pose solve and any
equivalent-joint-branch replan. They distinguish an absent trajectory candidate
from a returned result and summarize available success, feasibility and endpoint
error arrays, including nonfinite counts. Missing metrics stay missing. An absent
candidate does not identify whether collision, reach, joint limits or solver
exhaustion caused the failure; aggregate feasibility does not name a collider.

The collision world comes from the candidate's authored/cooked colliders, with
fresh native body poses before every planned segment. No fixed table substitutes
for the scene. Unsupported shapes stop the run; see [geometry support](planning-collisions.md).
Planning and rendering do not advance physics. Output retains the exact plan,
asset/configuration provenance and collision snapshots.

The robot cover is also derived from its native cooked convexes, including both
fingers and fixed camera links. Conservative cells enclose the convex volumes;
cells causing proxy overlap in the measured starting pose are subdivided without
shrinking the cover or adding ignored pairs. Unresolved overlap or an excessive
cover stops the probe. Native link poses and planner forward kinematics are checked
before executing a plan, and the retained cover records its refinement.
The two fingers are locked in the planner at their measured opening; they cannot
serve as unexecuted optimization variables. These checks do not establish
arbitrary-trajectory or grasp acceptance.

`studio_check_robot` / `check-robot` recompute measurements from complete retained
per-step samples. The explicit criteria JSON has `schema_version: 1` and nonempty
`checks`, each with `id`, `motion`, `max_position_error_m`,
`max_orientation_error_rad`, and `max_net_contact_force_n`. Force limits include
initial settling and the entire selected motion; endpoint limits apply after its
settling period. Failed plans never count as reached targets. Use `checker: robot`
in a construction plan to bind the same criteria to delivery and independent reload.

Planned motions establish approach evidence. Optional diagnostic contact motions
provide measured payload evidence, not policy results or task acceptance. It does
not ignore intended contact objects. Each segment plans a static snapshot; moving
obstacles need separate execution-time checks. Net forces can cancel opposing
contacts and do not prove absence of penetration. Conservative sphere overhang can
still reject feasible paths. General multi-arm contact and task handoff
remain separate work.

## Finite-force robot contact diagnostic

For local interaction checks, a motion may additionally declare
`controller: differential_ik`, positive `duration_s`, and
`gripper_position_m` in 0..0.044 m. It still requires the world `flange_pose`.
The actual ARX actuator limits apply, with bounded joint-target increments.
This diagnostic controller does **not** plan collision avoidance. It never writes
object poses, joint states or attachments after initialization. Preserve native
contact feedback and do not count diagnostic success as policy performance.

An optional plan `payload` names one explicitly configured, disconnected dynamic
rigid body. Native collision vertices, its per-step pose/velocity, and independent
left/right finger-to-payload contact forces are retained.

Criteria may add `payload_checks`: each has `id`, `motion`, `duration_s`, `region`
(`min_m`, `max_m` for the complete cooked body), `minimum_finger_force_n`,
`maximum_finger_force_n`, and `maximum_other_link_force_n`. The checker recomputes
bounds from native poses and collision vertices over the full final time window.
Use separate lift, hold and release checks. A raised region alone cannot establish
a grasp: require both measured finger contacts during hold and their absence on
release. Full penetration and task scoring remain separate checks.

## Deformable observations during robot motion

An optional `scene_observation.node_selections` maps names to a configured
surface/volume `body`, an `initial_region`, and optional `node_source` (`simulation`
or `collision`). All motions must explicitly use differential IK for this diagnostic;
static CuRobo snapshots do not model changing deformable geometry.

The worker retains initial node identities, per-step bounds, deformation and
volume tetrahedral quality, final node arrays and the full settling window.
Add `scene_checks` using the contact-check schema with empty `joint_checks`,
explicit `deformable_checks` and `selection_checks`. Robot endpoint/force checks
remain required. Missing arrays, changed selections or an unchecked observed
family cannot pass. The delivery verifier and independent reloader use the same
checker.

This establishes measured material movement alongside actual robot actions.
It does not infer robot-to-deformable contact forces from node movement, and this
observer measures intrusion only when the relevant links and criteria are
explicitly selected below. Scene contact checks and visual review remain
necessary; do not present this diagnostic as a complete grasp or task certificate.

For measured finger intrusion, add `scene_observation.penetration_links`, for
example `["link7", "link8"]`, and `scene_checks.robot_penetration_maximum_m`.
The observer uses native cooked convexes and current link poses, checks each
observed soft body, and retains the worst node/part witness. This does not cover
unselected links, triangle crossings or continuous collision. Each reach check
can also set `max_other_link_force_n` for links 1–6 separately from the force
allowed at the fingers. Unobserved or mismatched collision claims are rejected.

For surface/volume interactions, native rigid-contact force tensors may omit soft
reaction forces. A zero reading is not proof of no soft contact. Retain node
intrusion for every task-relevant link plus actual hold/release behavior; list
unobserved links explicitly. The grasp example checks the two
fingers, not all robot links or continuous triangle intersection.

## Actuators and pre-grasp starts

The ARX X5 preset uses the real arm's limits (arx5-sdk): joint limits in the
pinned `ARX.usd` and `X5A.urdf`, torques of 30/40/30/15/10/10 Nm and speeds of
5/5/5.5/5.5/5/5 rad/s for joints 1-6. The arm drives remain ideal high-gain
position servos (stiffness 4,400, damping 40) whose torque is capped at those
ceilings. Each action's arm path starts from the last target sent, not from the
measured joints, so an arm that holds a load, presses or is blocked keeps its
force through waits and moves. Each finger's force cap, 40 N, is its clamping
force: the stiff jaw drive reaches it within 0.04 mm of a blocked jaw, so the
grip does not depend on the object's width. Fingers move at up to 0.15 m/s: each
physics step's jaw target advances toward the goal by no more than that speed,
continuing from the previous target while the jaw still moves that way and
otherwise from the measured opening, and a repeated goal is held, so a repeated
close keeps the squeeze. The jaw alone restarts from the measured opening on a
reversal: a close is commanded far past the object, and continuing from that
target would delay the opening. An arm target is not commanded that deep, so the
arm has no such exception. The per-step jaw limit of the action specification
follows from the speed. The speed is not a PhysX joint velocity limit, which
would also cap the force of a blocked jaw.

The R1 Pro preset caps its arm joints at 55/55/25/25/18/18/18 Nm and its torso
joints at 100 Nm; its fingers keep 100 N. Its base drive is capped at 440 N (and
440 Nm in yaw): the vendor publishes no thrust, so the cap is the measured wheel
sliding load on the highest-friction C01-C05 floor, 333 N, plus the 98 kg moving
with the base at 1 m/s²; its executor gives a short base move enough time to need
no more. Its executor bounds the commanded speeds
(arm paths 1.5 rad/s, torso 0.5 rad/s, fingers 0.05 m/s), and the PhysX joint
velocity limit stays far above them, so a blocked joint presses with its full
torque. As on the ARX, a finger's path continues from its last target while that
target is ahead of the measured opening towards the goal, so a repeated close
keeps the squeeze. Each gripper of both robots has one motor, so a PhysX mimic joint makes
its second finger mirror the first: `joint8` follows `joint7` in `ARX.usd`, and
each R1 Pro `finger_joint2` follows `finger_joint1` once the robot loads. A
sideways load on a held object therefore cannot push the force-limited fingers
apart. The finger colliders of both robots use
a rubber pad material (static friction 0.9, dynamic 0.7, restitution 0, average
combine): the ARX asset binds `/X5A/finger_pad_material`, and the R1 Pro fingers
receive the same material when the robot loads.

A robot entry in the task's `env_cfg/robot/*.yml` may declare `initial_joints`,
finite values for the robot's own joint names. Evaluation spawns the robot in
that state, as the construction preview does. A jaw that starts short of fully
open, on an object placed between its fingers, is commanded closed from the
first step and clamps with the finger force; an open start keeps the open goal.
A gripper's second finger must start at the first finger's opening, since the two
are coupled. Unknown joint names, nonfinite values or unequal fingers fail when
the environment loads.
