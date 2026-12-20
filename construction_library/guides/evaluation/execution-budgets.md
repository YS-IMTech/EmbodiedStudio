# Execution budgets

Studio presents the selected strategy's resolved limits in **Evaluate** and a
per-episode consumption comparison in **Results**.

## Ownership and precedence

The task package's `task.yml` holds the `evaluation` configuration.
Reading this configuration never modifies a saved package or confirms a new
version. To change a fixed budget, use **Continue editing**, update the task
configuration, run its checks, review, and save a new task version.

Each Task Input must declare a positive `evaluation.episode.max_action_steps`.
Task Setting preserves it as `task.yml`'s `evaluation.max_action_steps`; the
frozen bridge uses that exact value even if task code sets a class-level
`step_lim`. Robot type never supplies an action cap.
Missing action declarations fail validation rather than inventing a limit.

Optional simulation time, wall time, decision cycles and model calls come from
the task package. Omitted or null optional limits do not acquire an episode cap
from a host profile. Per-action `vlm.max_motion_seconds` remains a motion-tool
setting, separate from the episode budget. Likewise `vlm.max_wait_steps` caps one
`wait` call in control steps: 25 when omitted, at most `max_action_steps`. The wait
tool offered to the model declares that maximum, and a long wait still stops at the
action budget or when the task ends. Model/account/endpoint selection is
independent of limits.

Every robot setup takes `max_decision_cycles`, `max_simulation_seconds` and
`vlm.max_calls` from the task package. A declared task call limit (including an
explicit unlimited one) replaces the profile's `max_calls`; a model service
rejects a call limit above its configured ceiling. An episode stops at the first
limit it reaches.

The GUI and evaluator use the same `execution_budget.py` resolver. Submission
checks the budget the GUI displayed. The worker checks it again before launch,
so a changed profile does not silently change a queued run. CLI/Python evaluations
use the same resolver. Simulation checks the loaded action limit and control
cadence against the snapshot before requesting model actions.

## Counting

- **Executed actions:** actual simulator control intervals, shared across the
  episode; not one budget per arm, not generated action chunks or physics steps.
- **Control cadence:** the saved environment's observation/control frequency.
  Physics frequency is displayed separately. Conflicting task-text metadata
  produces a notice and is not rewritten.
- **Decision cycles:** fresh observation/action decisions. A model-call cap adds
  no separate cycle cap.
- **Policy calls:** strategy calls including regenerated outputs. Internal HTTP
  retries are separate provider request attempts. Results use the strategy's
  recorded counter; absent evidence remains unknown.
- **Tokens:** reported usage, not a limit; there is no total-token or
  external-policy inference-count limit.
- **Simulation time:** excludes model waiting. A displayed actions/frequency
  conversion is explanatory, not an extra termination condition.

Declared simulation-time and cycle limits are enforced for every robot setup,
with or without a wall guard. Execution verifies the saved scene cadence and
uses the shared action ledger; `null` call and cycle limits are unlimited. A
configured wall guard includes model waits after the ready observation; it adds
no actions.
An episode the wall guard stops records `termination_reason: wall_guard` with the
score it reached. RoboCha-40 uses the wall guard only against hangs (86,400 s)
and sets `max_decision_cycles` equal to `max_action_steps`, so the action budget
alone limits an episode; its leaderboard reruns a wall-guard episode instead of
scoring it.

Before review/save, host validation checks the selected input's retained budget
against the actual runtime draft, including nulls and saved cadence. Numerical
budgets, scorer formulas and inputs are never silently rewritten by inspection.

## Full-score completion

The official scorer owns eligibility, disqualification and partial-credit
formulas. Once `get_score()` reports exactly 100 valid points, the common
evaluator ends the episode with `success=true` and normal `success` termination,
even at a simultaneous budget/wall cutoff or when a separate reward gate is
false. Partial scores are not rounded up. Efficiency tasks may complete through
their reward interface while retaining fewer than 100 points.

## Result portability

Each run retains `execution-budget.json` and the same snapshot in
`experiment.json`. The public result summary retains it per episode. Downloaded
result bundles include `execution-budgets.json`, strategy-call counts in the CSV,
and the comparison table in the offline report.
