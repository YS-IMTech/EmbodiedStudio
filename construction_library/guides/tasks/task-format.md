# Fixed task format

A version contains a trusted Python task class, native YAML settings and saved layouts. Studio's Python/CLI services save and verify the directory. Studio reviews agent-authored drafts and saves the user-confirmed version.

~~~text
draft/
  task.json                    identity and dependency declarations
  task.py                      class named exactly as task_name
  task.yml                     task objects and settings
  task_index.yml               frozen common/task runtime overrides
  rules.json                   reviewed rule summary
  env_cfg/
    arx_x5.yml                 environment selector and observation settings
    sim/sim_config.yml
    scene/default.yml
    robot/dual_x5.yml
    camera/camera_config.yml
    camera/template.py
  layouts/R02_0.json           fixed initial scene
  assets/                      optional task-local resources
~~~

Preserve every configuration selected by the YAML, including non-default scene or robot files. Generated scenes use Embodied Studio's FrozenPhysicsTask bridge, with task-specific state, instruction, termination and scoring. Relative imports may reference helpers in the saved directory.

A robot entry may declare `parked: true` to lock its arm and gripper at their
configured initial joint positions. The native joint limits and controller both
enforce this at reset. Keep the robot's existing `type: target` when retaining a
dual-arm policy's observation and action format: commands for the parked arm are
ignored, while the active arm retains its normal controls. The task instruction
should identify the active arm. Parking does not validate the chosen layout,
reachability or collision-free motion.
Parking is an optional explicit task configuration, not the default interpretation
of single-arm task instructions. Preserve the selected input's arm assignment
and participation rules. A generic example must not add arm restrictions or
planner rejection rules to another task.

An editable task.json for the R02 walkthrough starts with the example below. It is built from the official R02 task input in an independent project, so its version and content are its own, not those of the distributed official R02 task:

~~~json
{
  "id": "R02",
  "version": "0.1.0",
  "task_name": "R02",
  "environment": "arx_x5",
  "seed": 0,
  "action_types": ["joint"],
  "layouts": ["layouts/R02_0.json"],
  "shared_assets": []
}
~~~

Declare paths in `shared_assets` relative to the shared Assets directory.
The host adds the task-local `files` path list and `compatibility` on save.
Authoring and review evidence stays in the project.

Standard-package authoring also prepares `policy_context.json` and its selected
resources under `policy_context/` before Task Setting. Preserve those files and
include the `src/embodied_studio/policies/policy_context.py` dependency when used.
They contain only explicitly selected MLLM goal/demonstration context; see
[policy context](../models/policy-context.md). Only explicitly selected context enters policy observations.

Saving snapshots the files and records their paths. Do not include caches, Git metadata, credentials or symlinks in the draft. Saving never overwrites an existing version and never registers it.

~~~python
from embodied_studio.tasks import save_task, inspect_task
manifest = save_task("drafts/r02/task", "versions/r02/0.1.0")
verified = inspect_task("versions/r02/0.1.0")
~~~

Evaluation checks the declared file list, environment, seed, action type and available layouts. It creates a per-run view of declared shared resources and bundled assets. A missing declared resource fails before simulator launch. Shared assets remain separately declared. The distribution command below bundles exactly those dependencies; it is not an automatic USD dependency scanner.

Runnable packages must declare a positive `evaluation.max_action_steps` in
`task.yml`. Preserve the selected input's action budget, optional time/call/cycle
limits and cadence; robot count and policy profiles do not supply episode caps.
Null optional limits are unlimited. A task may declare
`evaluation.vlm.max_wait_steps`, the longest single `wait` the model may request;
without it a wait is at most 25 control steps, and it cannot exceed
`max_action_steps`. The common evaluator ends successfully
when the official scorer returns exactly 100 points, preserving the task's real
eligibility, disqualification and partial-credit formulas. See
[execution budgets](../evaluation/execution-budgets.md) for the shared contract.

Registration is a separate explicit operation. Export, inspection, successful evaluation and subsequent versions do not change a catalog. Studio can select private and catalog versions. Agent-authored drafts follow [Task Setting and rule review](task-setting.md) before fixed saving.

Packages execute trusted Python code. Use packages from sources you trust. Native validation checks physical behavior separately. Native validation is required for each new task and embodiment.

## Distribute a saved version

Bundle exactly the saved files and declared shared assets. Distribute the archive through the chosen trusted release host. This command does not upload or admit the task.

~~~bash
python -m embodied_studio task pack --package versions/r02/0.1.0 \
  --assets-root datasets/robocha-40/assets --output exports/r02-runtime.zip
python -m embodied_studio task fetch --source exports/r02-runtime.zip \
  --cache runtime/task-cache
# --source also accepts an HTTPS archive URL, including a Hugging Face resolve URL.
~~~

Fetch validates archive paths, declared task files and shared assets, then prints
`package` and `assets_root` for the common evaluator. The cache keeps each task by
collection, version, task ID and profile, and refuses a different archive of the
same task version. It never executes task Python or registers the task.
A download may be at most 8 GiB. An archive may unpack to at most 32 GiB in at
most 100,000 files, and its task.json and bundle.json to at most 16 MiB each.
Runtime packages and policy weights are installed separately. Preserve task/asset
licenses in the saved package.

`embodied-studio benchmark list --root datasets/robocha-40` lists installed RoboCha-40 materials.
Use `embodied-studio eval run --tasks R02 --tasks-root datasets/robocha-40 --config deploy/vlm.json`
for the official sliding number puzzle, or `--task-package` with the newly constructed
R02 package. Registering a custom task in a local catalog does not make it
an official RoboCha-40 task.

A Runtime ZIP contains `task/task.json`, the files declared below `task/`,
and the declared shared assets below `assets/`. A Full ZIP carries its own
`bundle.json` and embeds the same saved task manifest. The saved task
manifest has no `schema_version`, and Runtime packaging does not add a
separate root manifest. Both profiles validate the task manifest, files,
assets and current policy instruction before evaluation.
