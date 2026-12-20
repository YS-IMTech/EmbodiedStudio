# Task Setting and rule review

The same persistent Scene Agent can draft task code and settings against a selected
Blender-authored scene. It does not approve its own rules. Studio prepares a review
of the exact code, configuration, scene and physical observation; the user confirms
that review before saving a private fixed version. Official admission is separate.

For standard task-package jobs, Studio automatically continues a scene that passed
its checks and independent Critic into Task Setting in the same conversation.
It checks the authored scorer tests, prepares an unconfirmed snapshot and loads
that snapshot with the actual robot/controller/cameras before offering review.
Loading failures return concrete feedback to the same Agent. A consequential
question stops this continuation until an explicit answer; a model turn ending
alone does not make an incomplete draft ready.

Answering a retained question through the ordinary resume endpoint preserves
the Task Setting scene selection and package context. It continues draft checks
and native loading before preparing review. A question never triggers review or
save by itself. Explicit scene edits can return to construction with
`task_selection: null`; they must rerun affected checks. Model time slices retain
unfinished draft work and continue without treating a timeout as approval.

Review preparation completes the selected robot's resource family from matching
declared resources. It never fills a missing preset from a different robot revision
or overwrites an existing task asset. It freezes the resolved resources before
qualification, which records the platform version. A generated installation-specific
planner file is not a substitute for the portable canonical preset.

The native draft check first creates and restores an independent input archive.
Before creating the simulation context, the fixed-task bridge identifies static
horizontal support beneath the selected mobile robot mounts and cooks those
convex hulls with the installed native cooker. It mounts the same closed hull
boundary as invisible static triangle contact geometry, because thin cooked
convexes fail to contact GPU articulations. This uses no visual meshes and does not
enlarge the support. Materials, contact offsets, transforms, explicit exclusions
and original detector contact names are preserved. Other furniture, tabletop
contacts, and dynamic bodies retain their authored collision representation.
Applying the conversion to unrelated furniture can change deformable contact
response and is intentionally excluded. The qualification report records the
mobile mounts, selected supports and cooked surfaces;
saving requires this scoped repair and fresh execution evidence from the current
task qualification.

The worker uses only the restored task and resources, with the installed platform
runtime, through the same `FrozenPhysicsTask`, `EvalEnv`, action parser, planner and
actuators used in evaluation. It executes short holds, measured arm displacements
and gripper controls; mobile robots also exercise base and torso controls. Every
active robot/component must pass. These model-free checks prove the tested control
path, not that a model can solve the task or that every target is reachable.

The worker checks initial, post-control and restored RGB observations, including
live native camera mount poses, and records every configured camera and the action
trace. Image validity and optical pose checks do not prove useful framing; inspect
the actual views, especially wrists in the requested initial joint pose. Camera
reads and preparation must advance no physics. The worker restores initial robot
and scene state and requires reward/score reset agreement. It also executes the
evaluator's `run_reward()` setup. A task-local scorer must expose
`init_state()`, `step(env_idx_list=...)`, `get_reward(final_check=...)` and
`get_score()`, with one finite output per environment. These scorer interface
checks add no task-specific precision or success requirement.
For a single native rigid contact sensor, resolve each robot rigid body as an
explicit filter path. A wildcard matching many links does not aggregate them into
one robot filter.

## Author the runtime draft

Use the [Python/YAML task contract](task-format.md) in `runtime/`.
Set `scene_asset: assets/scene/scene.usdc` in `task.yml`. The host copies the
selected configured scene and its resources into the review candidate. Rigid,
mechanism, surface, volume, slender, liquid and coupled-contact candidates require
their matching observation family or a current basic native reset/replay check.
The review retains complete observation
artifacts, including node/particle arrays and rendered frames; saving never
promotes a limited observation into task qualification.
Do not copy editable source media into policy input. Preserve user-confirmed
rules and thresholds; ask about consequential task ambiguities.

Review preparation also records `scene_lighting` in the saved YAML. Its ordinary
default is a white dome at intensity 600, matching the construction preview.
Specify a different finite intensity/color when required, or `{type: none}` to
use only lights already authored in the USD. Runtime loading and evaluation use
this saved setting; a missing environment light must not silently turn the
reviewed scene into dark policy observations.

The isolated native draft worker finalizes its evaluation recording writers,
then saves reports and frames before using Isaac Sim's immediate process shutdown,
because the Isaac Sim 5.1 camera teardown can hang. Failed checks exit nonzero and
remain failed evidence.

Add a concise `runtime/rules.json`:

```json
{
  "instruction": "The instruction the policy actually receives",
  "success": ["Describe the complete success condition and score"],
  "partial_score": ["Describe ordered partial credit, or use an empty list"],
  "violations": ["Describe forbidden actions and their consequence"],
  "termination": ["Describe success, failure and budget termination"],
  "scoring_files": ["task.py", "score.py"],
  "notes": ["Known limitations and unverified interactions"]
}
```

The summary must match the actual scorer, including numeric thresholds, ordering
and retained/cleared progress. The policy receives `evaluation.instruction` from
`task.yml`; set it there, where task code cannot replace it, and copy it exactly
into `rules.json` `instruction`. Review preparation and saved-task inspection
reject a mismatch. The review displays both code and YAML; schema checks cannot
prove semantic agreement or physical correctness.

Episode results record executed actions, control frequency, termination reason
and each finalized camera video's size and frame count. A fixed task requires a
recording from every configured camera; encoder failures are execution failures.
For task-specific terminal causes, implement `episode_termination_reason(env_idx)`
and return the scorer's terminal reason, or `None` when termination came from the
policy or action budget. The shared evaluator otherwise records success, action
budget or the MLLM's reported stop reason. This hook reports the frozen program's
decision; it does not introduce another scoring authority.

The shared fixed-task execution layer additionally writes a private JSONL trace:
initial native robot state, each requested action and actual controller sequence,
joint/body feedback and score after execution, and terminal state. The result
retains its size and action/physics-step counts. Gaps in action indices or physics
advancement between explicit actions fail the run. These records do not enter
policy observations. Native draft checks verify trace integrity with model-free
commands. Formal model evaluation remains a separate, explicit operation.

Freeze environment and robot configuration using the selected `env_cfg` files.
Preserve robot poses, observation/action compatibility, reset rules and explicit
runtime/robot dependencies. For an existing task, retain its ID and use a new
version for changes. `task-source` can populate an empty draft from a trusted saved
task; this operation never overwrites work or imports a whole project.

## Check scoring behavior

Implement executable `unittest` cases under `runtime/` that exercise the actual
scorer: initial/reset state, ordered progress, threshold boundaries, violations,
retained versus cleared credit, and termination. The Scene Agent can call
`studio_verify_task_rules`; the equivalent command is:

```bash
embodied-studio task tools --project /path/to/project verify-rules \
  --python /path/to/runtime/bin/python --test-file test_score.py --timeout 120
```

The host copies the draft, runs the tests and retains the inputs, worker, results
and log. Empty suites, skipped tests, input mutations and timeouts do not pass.
Changing the draft makes earlier results inapplicable. Studio review includes
the current result and retains its evidence. Use the configured native evaluation
interpreter so detector dependencies match the actual task environment; invoking
the tests alone does not launch simulation. These authored tests supplement
review of the user's rules and native detector checks; they do not independently
prove semantic agreement, physical correctness or benchmark eligibility.

## Prepare, review, confirm

```bash
embodied-studio task tools --project /path/to/project task-source \
  --package /path/to/trusted/task
embodied-studio task tools --project /path/to/project prepare-task \
  --candidate-id CONFIGURE_ID --probe-id PROBE_ID --reviews /path/to/reviews
embodied-studio task tools --project /path/to/project confirm-task \
  --review /path/to/reviews/REVIEW_ID --digest REVIEW_DIGEST \
  --output /path/to/fixed/task/version --confirm-rules
```

The last command is an explicit user action; it is not a Scene Agent tool. It
requires current passing scorer tests and complete native qualification for the
exact task digest. The Studio save button, save API and complete-bundle export
all enforce the same requirement.
The automatic task pipeline returns failed control/camera findings to the author
for concrete repairs and reruns the affected draft checks before offering review.
Do not loosen tests, change the requested rules or mark failed checks as passed.
Studio exposes the same operations. A review retains editable Blender sources
separately from the proposed runtime package, with exact receipts and sampled
native states. Preparation requires a passed independent appearance Critic for
the exact candidate and requirements, unless the build turned that Critic off. It
rechecks the source/image hashes and retains the review, request and model-visible
images outside the runtime policy inputs. A newer failed review cannot be bypassed
by selecting an earlier pass. The independent Task-Quality Critic, on by default,
reviews the task after its basic qualification and returns its findings to the
author for repair. By default each critic uses the author's configured model and
effort in a separate read-only session; set another for both in the deployment
profile's `authoring.critics`, or for the appearance Critic with
`task tools agent --critic-model/--critic-effort` (see
[scene authoring](../construction/scene-authoring.md)).
Review preparation checks lineage and file integrity and parses
Python syntax without executing the task code. It is not task acceptance.

`evidence/construction/index.json` also retains the complete construction plan,
delivery mapping and recomputed physical results. Every native observation used
by a required behavior or appearance check is copied with its receipt, worker,
inputs and outputs; additive fixture configuration is included as evidence.
This preserves multiple behaviors even when Task Setting selects only one
observation. The latest candidate reset outcome is recorded explicitly; a newer
failure is not replaced by an older pass. These files stay outside the runtime
assets and policy inputs.

Confirmation records the reviewed digest and the saved version's files in
`.confirmations/<version>.json`. It checks that the native qualification ran on
the current platform version. Changed drafts, assets, receipts or review bytes
invalidate confirmation; duplicate fixed versions are refused. Existing fixed
versions remain independent of later editing. A confirmed private version can
enter the shared evaluator, which checks its runtime dependencies before launch.
A passive observation does not qualify robot contact, scoring or all task
mechanisms; those require native checks.

## Export and restore the complete deliverable

After confirmation, Studio's **Download Full ZIP** exports a Full ZIP:
the saved runtime package under `task/`, every declared shared asset under
`resources/`, and the editable Blender sources, retained task input and rebuild
settings under `editable/project/`. Only `task/` enters evaluation. Review records,
process credentials and model session directories are not exported.

```bash
embodied-studio task tools --project /path/to/task-workspace export-task \
  --review /path/to/reviews/REVIEW_ID --package /path/to/fixed/task/version \
  --assets-root /path/to/pinned/assets --output /path/to/complete-task.zip
embodied-studio task import --source /path/to/complete-task.zip \
  --output /path/to/restored-task
embodied-studio task inspect --package /path/to/restored-task/task
```

The restored evaluator configuration uses `task_package: /path/to/restored-task/task`
and `assets_root: /path/to/restored-task/resources`. Install the compatible platform
runtime separately. Existing destinations are never overwritten. Inspection and
import check the declared file list and the task identity without importing or
executing task Python. The imported draft carries no review record; it does not
approve new rules, qualify physics or admit an official benchmark.

The lighter `embodied-studio task pack` command bundles a saved package, or an
editable draft with `--profile full`, with its declared shared assets.

## Mechanical and deformable runtime bridge

Use the shared `FrozenPhysicsTask` implementation for saved task classes.
It references the saved USD and restores native rigid, articulation, surface,
volume and baked-liquid initial state through representation-specific interfaces.
The evaluator uses a fixed-task preparation hook; it does not relocate layouts
or add settling steps. Task detectors read private native state with
`read_task_state()` (see [task-state.md](task-state.md)); it must not enter
policy observations. MLLM execution plans with
robot presets and a basic static world; see [Planning world](../robots/planning-world.md).

The bridge does not claim
bitwise solver-cache equivalence, validated liquid rendering or task acceptance.
Unconfigured attachments are unsupported. See
[frozen-scene-reset.md](../physics/frozen-scene-reset.md) for the state archive,
whole-world liquid restart and independent reset/replay tool.

For complete ZIP import, saved-version history, and editable recovery, see
[Saving, exporting and continuing a task](task-lifecycle.md).
