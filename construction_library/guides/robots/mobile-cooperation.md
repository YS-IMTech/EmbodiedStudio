# Mobile and two-robot configuration

Mobile and team routes use native contact/friction grasping. There is no
assisted-grasp fallback or automatic gripper-object attachment, except on a
cloth surface that declares `grasp_attachment: true`: a closed R1 Pro or ARX X5
jaw holds the nodes it pinches until it opens.

## Standard task input

Use the standard `task.yaml` format and reference directory. One mobile robot
uses `robots: [{preset: r1pro, active_arms: both}]`. A team instead uses:

```yaml
robots:
  - id: desktop
    preset: arx_x5
    active_arms: both
  - id: mobile
    preset: r1pro
    active_arms: both
```

Task goals, initial layout, object interactions and references are required.
Robot IDs persist into configuration, messages, camera names and evaluation
records.

Every mobile/team input declares its own action budget. Optional simulation
time, decision cycles and model calls come from that same task; absent or null
optional limits are unlimited. Robot type adds no action, time or call cap of
its own. Every model request counts toward the call limit, including a request
sent again after an invalid reply; HTTP 429 rejections do not count.

## Saved runtime configuration

The saved environment selector references task-local robot and camera YAML,
as in [fixed task format](../tasks/task-format.md). A mixed roster uses these physical
entries in `env_cfg/robot/team.yml`:

```yaml
robots:
  - robot_type: arm
    robot_name: x5
    coupled: false
    embodiment_id: desktop
    default_root_pos: [-0.3, -0.45, 0.765]
    default_root_rot: [0.7071067811865476, 0, 0, 0.7071067811865476]
  - robot_type: arm
    robot_name: x5
    coupled: false
    embodiment_id: desktop
    default_root_pos: [0.3, -0.45, 0.765]
    default_root_rot: [0.7071067811865476, 0, 0, 0.7071067811865476]
  - robot_type: arm
    robot_name: r1pro
    coupled: true
    embodiment_id: mobile
    default_root_pos: [2, 0, 0]
    default_root_rot: [1, 0, 0, 0]
```

Coordinates above illustrate the schema; use the actual reviewed mounts.
Two ARX robots need four entries with two IDs. Two R1 Pro robots need two coupled
entries. All entries in a grouped configuration must carry an ID. Keep
`robot_type: arm`, which the shared RobotManager expects; the R1 Pro adapter
additionally owns its torso and planar base.

Use the selected robot assets under the shared `Robots/` resource directory and
declare the exact USD, referenced resources, planner configuration and collision
spheres in `shared_assets`. R1 Pro resources resolve under `Robots/r1pro`.
The native runtime check loads these declared resources independently.

Use the camera manager and the input's observation/control cadence, which
defaults to 30 Hz with an R1 Pro and 25 Hz for an ARX-only team. For a team,
mounted cameras are `<id>_cam_head`, `<id>_cam_left_wrist` and
`<id>_cam_right_wrist`. One robot uses the unprefixed three-camera names. Do not
replace R1 Pro's source camera frames with the ARX camera mounting transform.
For team ARX members, the head-camera calibration follows that member's
left mounting frame by default. An unprefixed `cam_head` is used as that
calibration template. An explicitly configured `<id>_cam_head` takes precedence.
Use a distinct name such as `team_overview` for an additional shared display
camera; it does not enter any robot's three-camera observation.

Save the task's agreed limits in `task.yml`, for example:

```yaml
evaluation:
  instruction: "The complete frozen task instruction"
  max_action_steps: 1800
  max_simulation_seconds: 60
  max_decision_cycles: 1800
  vlm:
    max_calls: null
```

This example represents 60 seconds at 30 Hz (a setup with an R1 Pro); it is not
a platform default. Use the selected input package's own values. The first
applicable limit ends execution. Model waiting does not advance physics.
Changing a model does not change these saved limits or the scorer.

## Policy routes

| Route | Robots | Actions |
|---|---|---|
| `single-desktop-policy` | One ARX | `move_eef` |
| `single-mobile-policy` | One R1 Pro | `move_eef_mobile` |
| `centralized` | Two ARX/R1 Pro members | One team decision with each robot's native action or `wait` |

`give_up` is absent unless explicitly enabled for the evaluation.
Mobile actions accept optional `base`, `torso` and `targets` objects. Omitted
components hold their goals; omitted fields are not zero. Base translation is
relative to heading at call start. In EEF_STEP mode the base, torso and arms move
in that order, then the requested gripper change; no `mode` is offered. The
continuous CuRobo backend also offers `mode: coordinated`, which moves base,
torso and arms together before the gripper change.

Example tool arguments (numbers illustrate the format, not a task controller):

```json
{
  "base": {"dx_m": 0.4},
  "note": "Approach the source table; retain arm and gripper joint goals."
}
```

Base `dx_m`, `dy_m` and `dyaw_deg` mean forward, left and a left turn from the
call-start heading. Torso `joint1_rad` through `joint4_rad` are absolute joint
positions. Arm `targets` use `left_` / `right_` prefixes followed by `x`, `y`, `z`,
`pitch_deg`, `roll_deg`, `yaw_deg` or `gripper`. Positions are world-frame grasp
points in meters; angles follow the desktop `move_eef` convention. Grippers use
0 closed and 1 open. Omit unused fields; do not insert null or placeholder zeros.

Each team decision is one model call that gives each robot one action. The
model sees both robots' cameras and state, the common task and the robot tools,
never private scorer data. Both physical actions start on the same clock. A
robot that finishes early holds its goals until its teammate finishes. `wait`
holds a robot for 1 up to the task's `vlm.max_wait_steps` env steps (25 when
omitted); it advances simulation and consumes the action budget like any other
action.

Mixed ARX + R1 Pro episodes use CuRobo without CUDA graph capture to avoid a
stall when the two planner lifetimes overlap. Solver settings, collision
planning, action tools and grasping are the same as in other setups; planning
can take longer. Single-robot setups and homogeneous teams do not use this
setting. The episode's `configuration.json` records this setting.

An eligible temporary model failure is retried with the identical request at
most 12 times. The delay starts at 1 second and doubles up to 30 seconds, and
random jitter adds up to as much again. Durable requests
require confirmed rejection;
unknown in-flight outcomes cannot authorize another request. Attempts are recorded
separately; HTTP 429 attempts are marked `budget_counted: false` and do not consume
the call quota. Other counted attempts use the task's declared call budget. A retry uses the same
observation, model and task; physics remains paused. Exhausting the task's call
budget ends the episode. Other failures are reported for inspection rather than
silently switching models or execution modes. Failed HTTP requests may not
provide token counters; their token use remains unknown.

Every robot setup opens one model session per episode. Generated services
leave the call ceiling unset; the task's budget remains authoritative. An
explicitly configured service ceiling must not silently replace the saved
task's limits.

Every episode retains `policy/episode-*/decisions/calls.jsonl` with each call's
request duration, invalid-reply count and returned token usage, for one robot
or two. Token counters describe individual model calls. An unavailable usage
field is recorded as null and does not reject an otherwise valid robot action.

## Verification scope

Robot loading, motion, model transport and recording checks are distinct from a
complete task evaluation. Preserve failed launches as diagnostic records.
Only actual model execution with functioning task scoring and complete camera
recordings counts as a valid evaluation; a zero task score can still be valid.
