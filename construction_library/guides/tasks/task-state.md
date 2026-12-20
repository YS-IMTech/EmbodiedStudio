# Shared native task interfaces

Task classes inherit `FrozenPhysicsTask`. The platform owns fixed asset load,
native reset, robot/camera setup, default instruction/action-budget hooks and
scorer interface validation. The task supplies the actual goal/history detector
and reward manager. There is no default fake scorer.

Set the required `task.yml` `evaluation.instruction` and positive
`evaluation.max_action_steps`; `max_action_steps` replaces any class-level
`step_lim`. The inherited `run_reward()` validates the installed manager without
resetting it; `get_score()` delegates to that manager. The manager implements
`init_state()`, `step(env_idx_list=...)`, `get_reward(final_check=...)` and
`get_score()`.

Call `read_task_state()` after reset for private detector observations. It returns
actual rigid poses/velocities, joint positions/velocities by native DOF name,
surface/volume nodes and liquid particle state. All values are checked for
finiteness; reading cannot advance physics. Deformable node arrays retain material
identity for fold/passage detectors. Reading these values does not itself prove a
grasp, fold, connection or success.

Optional contact groups in `task.yml`:

```yaml
contact_observations:
  ball_robot:
    sensor: /Scene/Ball
    targets:
      - /World/envs/env_0/Robot
```

Use the actual native robot path. Authored `/Scene` paths are mapped into the
mounted scene; exact robot group paths expand to their actual rigid descendants.
Do not pass wildcard patterns as a single aggregate filter. Each group has one
rigid sensor and explicit rigid/static-collider filters. The platform enables
reports before initialization and rebinds after reset. `read_task_state().contacts`
contains per-target native normal force vectors and their summed magnitudes.
This does not measure tangential friction or deformable contact forces.

The pre-save runtime check uses the same `EvalEnv` class as formal evaluation.
It resets, reads normal observations, executes short holds through
`EvalEnv.take_action` (single ARX) or `EvalEnv.step_native_targets` with the
`wait` tool (multi-robot and R1 Pro), updates the actual scorer, writes action
traces and all camera videos, then resets again. It skips model connection for
this check only. Formal evaluation connects the selected model and uses the fixed
task budget. Check success is not robot-operation qualification or policy success.
