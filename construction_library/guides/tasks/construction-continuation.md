# Construction readiness

## Default construction readiness

Preserve the complete user task, appearance, object counts, physical mechanisms
and formal scoring. Construction normally establishes real configuration, loading,
a short native run without obvious initial-state failure, readable state, and
independent reload/reset. It does not need to demonstrate a complete successful
folding, threading, assembly or robot-controller sequence.

Use `schema_version: 1`. The retained `requirements` contain `id`,
`description`, `source`. Separate verification entries use:

| kind | stage | Evidence |
| --- | --- | --- |
| appearance | scene | Native views and independent read-only appearance Critic |
| configuration | scene | Exact physics configuration bindings and short native reset/replay |
| physical | scene | A targeted short functional check, only when necessary |
| runtime | task_runtime | Actual robot/controller/camera/score/action/record/reset path |
| interaction | task_evaluation | Full combined goal retained; explicitly not run during construction |

For configuration entries, `bindings` lists exact key paths in `physics.yml`.
An optional `expected` value verifies a declared setting. These are implementation
bindings chosen by the Agent, not new user input fields or precise task tolerances.
Every retained requirement needs an assignment. The same requirement can have
configuration, appearance and full-interaction assignments.

```json
{
  "schema_version": 1,
  "requirements": [
    {"id":"look","description":"Two white clips hold a blue towel","source":"Task input and reference"},
    {"id":"mechanism","description":"Open both spring clips and release the flexible towel","source":"Required interaction"},
    {"id":"fold","description":"Fold the towel with both arms and store it in the basket","source":"Complete task goal"},
    {"id":"robot","description":"Use the ARX preset, cameras and executable scoring","source":"Task package"}
  ],
  "verification": [
    {"id":"appearance","requirement_ids":["look"],"stage":"scene","kind":"appearance",
     "description":"Both clips, cloth, rack, table and basket match the reference"},
    {"id":"mechanisms","requirement_ids":["mechanism","fold"],"stage":"scene","kind":"configuration",
     "description":"Both spring joints, collision jaws and flexible cloth are actually configured",
     "bindings":[{"path":["joints","/Scene/ClipLeftJoint"]},
                 {"path":["joints","/Scene/ClipRightJoint"]},
                 {"path":["surface_bodies","/Scene/Towel"]}]},
    {"id":"full_operations","requirement_ids":["mechanism","fold"],"stage":"task_evaluation",
     "kind":"interaction","description":"Complete unclipping, bimanual folds and basket storage"},
    {"id":"runtime","requirement_ids":["robot"],"stage":"task_runtime","kind":"runtime",
     "description":"Actual runtime interfaces","checks":["robots","controllers","cameras","scorer","reset"]}
  ],
  "omitted_detail": []
}
```

Use actual scene paths, not the illustrative names above. Before Blender, record
reference structure with `studio_record_reference_structure`; see
[reference-geometry.md](../construction/reference-geometry.md). This retains
counts, proportions, topology, mount/connection relationships, materials and
layout, distinguishing visible facts from inference.

Run `studio_probe_reset` on the configured candidate with a short duration suited
to detecting obvious initial-state defects. It reads native states, archives and
reloads initial state, executes short runs, and retains actual images. Reuse this
one operation for configuration and reload evidence. Do not manufacture a long
successful manipulation solely to pass construction.

```json
{
  "candidate_id":"<configured candidate>",
  "physical_evidence":{"mechanisms":"<reset probe>"},
  "functional_review":{"mechanisms":{
    "status":"configured_and_loaded",
    "observation":"Both clips and cloth load; the short native run preserves the required hanging initial state",
    "images":["initial.png","final.png"]}},
  "appearance_review":{"appearance":{
    "operation_id":"<reset probe>","image":"initial.png",
    "observation":"Reference objects, counts, major structures, colors and layout are present"}},
  "reload_evidence":{"operation_id":"<reset probe>",
    "observation":"Independent state archive reload and reset restore the initial scene"}
}
```

`configured_and_loaded` never means folding or grasping was qualified. Full
interaction entries remain `not_run_in_build` in the retained report and must
be implemented in the task goals and scorer. A targeted `physical` entry
uses the measured-outcome contract below when evidence is genuinely necessary.
An observed broken initial state or missing mechanism requires repair; a harmless
transient or untested complete sequence does not. No blanket numeric repair gates.

Once the basic checks and main appearance pass, finish construction and enter
Task Setting in the same Agent. Robot operation is not validated during
construction (`skipped_unverified`). The runtime check uses the evaluation path
for load/reset/observations/hold actions/scoring/recording. Model success is a
separate evaluation result.

## Optional targeted physical checks

The construction plan uses the following measured-interaction contract only for
explicit targeted `physical` assignments; it is not a demand to demonstrate every
full task operation during construction.

The default completion conditions are: runnable assets and robot setup, the main
requested appearance, actual physical configuration, short native initial-state
execution, readable state, and independent save/reload. Once these have evidence,
stop repairing the scene. Optional decoration, harmless oscillation, cloth
wrinkles and unrequested precision do not extend construction.
Required actions, prohibitions, geometry and explicit user precision remain mandatory.

One persistent Scene Agent performs construction and Task Setting. The host
manages evidence, continuation and the two independent critics: the appearance
Critic and the Task-Quality Critic, which checks behavior, rules, scoring and
execution after basic qualification. The Agent repairs what they find.

## Requirements and measurements

These checks use the same construction plan (`schema_version: 1`). `requirements`
retains each user requirement's `id`, `description` and `source`. A separate
`verification` list references `requirement_ids` and specifies `stage`, `kind`,
and the narrower verification `description`. One mixed user requirement can have
multiple checks.
Each physical verification has a checker, criteria, a semantic `observation_stage` and selected
`gates`. Only selected checks affect its measured readiness. Other checks remain
diagnostics, including failed proposed numerical limits.

Each gate states `required_outcome` or `user_precision` and explains why it
separates the requested result from a concrete failure. Use `user_precision` only
for precision actually specified by the user, never a number invented by the
Agent. Those explicit precision checks cannot change during ordinary repairs.
The host preserves requirement identity, description and source across revisions;
it cannot prove that an Agent's interpretation covers the complete original input.

Choose the smallest useful set of outcome checks. Do not copy all example
limits. Native velocities, forces and node motion are observations, not automatically
extra requirements or scoring gates. Numerical physics configuration such as mass,
friction and finite actuator effort is separate from acceptance precision.

## Plan example

This example illustrates a hinge's open state. The angle range is illustrative,
not a default: derive it from the actual opening. A clamp task additionally needs
actual payload hold/release evidence.

```json
{
  "schema_version": 1,
  "requirements": [
    {"id":"appearance",
     "description":"Main shapes, colors and layout match the input",
     "source":"Initial reference and scene description"},
    {"id":"opening",
     "description":"The lid opens to expose the interior",
     "source":"The user requires an opening lid"},
    {"id":"runtime",
     "description":"Configure the preset robot, controller, cameras and task scoring",
     "source":"Task package robot and evaluation sections"}
  ],
  "verification": [
    {"id":"appearance","requirement_ids":["appearance"],"stage":"scene",
     "kind":"appearance","description":"Main shapes, colors and layout"},
    {"id":"opening","requirement_ids":["opening"],"stage":"scene","kind":"physical",
     "description":"Opening exposes the interior",
     "observation_stage":"After the opening action completes",
     "checker":"mechanism",
     "criteria":{"schema_version":1,"checks":[
       {"id":"open","joint":"/Scene/Hinge","phase":"final",
        "position_range":[0.4,1.5],"duration_s":0}
     ]},
     "gates":[{"check_id":"open","basis":"required_outcome",
               "reason":"This mechanism's open range exposes its actual interior"}]},
    {"id":"runtime","requirement_ids":["runtime"],"stage":"task_runtime",
     "kind":"runtime","description":"Native runtime configuration and executable rules",
     "checks":["robots","controllers","cameras","scorer","reset"]}
  ],
  "omitted_detail": []
}
```

Write it in `scratch/` and call `studio_plan_construction` with `{"file":"requirements-01.json"}`.
The checkpoint tools (`studio_record_reference_structure`, `studio_revise_geometry_checks`,
`studio_plan_construction`, `studio_finish_construction`) read their files from `scratch/`;
`authoring/` holds only what a rebuild reads.
Checker names are `motion`, `surface`, `volume`, `mechanism`, `slender`, `liquid`,
`actuated_liquid`, `contact`, `rigid_interaction` and `robot`. Use that checker's
format. Requirements may share a probe with different gates. Check IDs must be
unique within each verification entry, including nested components. Delivery maps
use verification IDs, not user requirement IDs.

Scene checks include `appearance`, `configuration` and `physical`. Task Setting
checks use `stage: task_runtime`, `kind: runtime`, and a nonempty subset of
`robots`, `controllers`, `cameras`, `scorer`, `reset`. These remain visibly pending
while scene construction completes; they are not appearance failures. Actual robot
geometry/layout explicitly requested in the scene also needs a native visual
view, including the layout-only robot tool where appropriate.

The appearance Critic receives only scene visual assignments. It judges visible
shape/layout/color, not controller, sensor initialization or scoring internals.
Diagnostic fixture image metadata identifies test equipment excluded from delivery.
A purely nonvisual assignment mistakenly sent to it returns `out_of_scope` and
requests classification correction, never fake approval or scene regeneration.

## Functional check rules

Joint checks, rigid `body_checks` and `contact_checks`, and deformable-contact
`selection_checks` and `selection_distance_checks` accept `phase: "final"` for the
last action phase. A `duration_s` of `0` observes the endpoint; a positive
duration observes a final window. Use a window when maintaining a state is
required. End with withdrawal if the result must hold without the actuator, as
for release or storage. A semantic stage label does not prove that the trajectory
actually performed it.

Joint checks require `id`, `joint`, `phase` and `duration_s`. A position check
takes a geometry-derived `position_range: [lower, upper]` or, when an exact target
is appropriate, a `target`/`tolerance` pair. `max_speed` is optional; the measured
native maximum speed is always retained. Rigid `contact_checks` take optional
`minimum_force_n` and `maximum_force_n` pair-force limits and an `aggregation`:
`"all_samples"` (the default) checks every selected sample against the limits,
`"peak"` their maximum, for example to detect a pressure event, and `"mean"` their
average. A joint check without `position_range`, `target` or `max_speed`, or a
force check without either limit, records telemetry only and cannot gate a
required outcome. An opened joint or a force peak alone does not prove payload
support, transfer or release. Rigid payload regions measure the whole collision
geometry.

Surface `bounds_region` checks whole native node bounds without settling limits:

```json
{"id":"contained","body":"/Scene/Cloth","kind":"bounds_region",
 "region":{"min_m":[-0.2,-0.2,0.7],"max_m":[0.2,0.2,0.9]},"duration_s":0.2}
```

Derive the region from actual support/container geometry and task meaning. A
centroid inside a basket alone does not prove whole-towel containment. For volume
objects this common check uses simulation nodes; collision geometry is separate.
Retain folding correspondence and manipulation evidence when folding is required;
containment alone does not prove folded layers.

## Responding to observations

| Observation | Next action |
|---|---|
| Required outcome demonstrated | Continue without adding optional precision checks |
| Actual required behavior or main appearance defective | Repair that defect using a concrete hypothesis |
| Necessary evidence missing | Collect a minimal relevant observation |
| Unrelated diagnostic excursion | Retain the notice; do not repair the asset for it |

Before repeated tuning, check the method and timing. A pre-withdrawal pass cannot
establish the post-withdrawal result. A velocity peak alone does not establish
cloth loss. Conversely, passing a joint check cannot excuse actual payload loss.

Revise provisional methods without another user approval. Submit a new plan file
with the preserved requirements and this additional field:

```json
"revision": {
  "reason":"The old window ended before withdrawal; use the completed action",
  "evidence":[{"operation_id":"<retained native probe ID>",
               "observation":"Images and samples show withdrawal in the final phase"}]
}
```

The host retains old/new plans and the evidence they cite. Do not merely widen
numbers until failure disappears. Requirements cannot be removed or rewritten during
repair; missed requirements may be added. Consequential task-meaning, backend or
physical-route changes need a user decision.

For a phase/classification error, retain the original requirement text and revise
the separate assignment. Evidence may be a retained input or Critic/native file,
for example `{"file":"inputs/task.yaml","observation":"Robot configuration is a
Task Setting obligation, not a visible feature"}`. Use the actual retained path.
The host checks that the file is retained evidence and preserves both plans;
unsupported authored scratch notes do not count as retained evidence.
Retained observations remain reusable when their scene and method match.
No new scene build or long native probe is needed solely to correct classification.

Scene `ready_for_review` is an intermediate boundary in a task-package job. The
same Agent then performs Task Setting, including executable scorer checks and
native robot/controller/camera/reset checks. The final result identifies
`verification_phase: task_review`; deferred obligations must be satisfied before
the concrete task review can be saved. Neither boundary means user confirmation,
robot-operation qualification, policy success or official admission.

Use new filenames for revised criteria/action files. Original Blender inputs
remain immutable: editing a file that drove a retained build invalidates it.
A new checking file does not require geometry regeneration.

## Delivery and review

Run `studio_probe_reset` on the selected configured scene and inspect initial,
after-reset and final images. Functional deliveries require independently
loaded state archives and successful reset. An unresolved later failure cannot
be hidden behind an earlier pass.

```json
{
  "candidate_id":"<configured native candidate ID>",
  "physical_evidence":{"opening":"<native probe ID>"},
  "functional_review":{"opening":{
    "status":"satisfied",
    "observation":"Final native frame shows the opened lid and exposed interior",
    "images":["final.png"]}},
  "appearance_review":{"appearance":{
    "operation_id":"<native view operation ID>","image":"initial.png",
    "observation":"Main shape, color, layout and functional structure match references"}},
  "reload_evidence":{"operation_id":"<successful native reset probe ID>",
                     "observation":"Reset preserves the scene and replay still runs"}
}
```

Functional review statuses are `configured_and_loaded` for a `configuration` entry
and `satisfied`, `unmet` or `insufficient_evidence` for a `physical` entry;
delivery accepts only `satisfied`.
Every physical requirement needs native images and host-recomputed selected
outcomes; an unsupported done statement is insufficient. The host verifies source
hashes, lineage, complete native data and image identities. Failed diagnostics
remain visible without blocking satisfied outcomes. Actual failures block.

Call `studio_finish_construction`. On `awaiting_critic`, end the turn. Further
construction tools do not run after sufficient evidence is submitted. The
read-only appearance Critic checks main appearance; optional suggestions cannot
return a passing scene to repair. A pass advances to Task Setting in the same Agent.

Task Setting natively loads the robot, controllers and cameras, checks draft reset
and prepares rule review. Robot loading is explicitly pending until that check
passes. Robot operation is not validated during construction (`skipped_unverified`);
loading does not prove reachability. Formal scores use the reviewed program, not
construction diagnostics. Private save, independent package restore and policy
evaluation follow review.

## Continuation and metrics

There is no default aggregate time, model-turn, build or probe quota. A turn ending
does not complete unfinished construction. Per-operation watchdogs apply; deployment
profiles default to 1800 seconds for native tools. Model-turn timeouts exclude
host-tool execution. Service faults are not construction success. After a
consequential `studio_request_clarification`, wait for the user's actual answer.

Receipts retain wall time, host-tool calls/time, build/probe counts, decisions and
method revisions. Turn receipts separately record host-tool timing. Non-tool time
includes network and orchestration, so it is not pure model computation. Aggregate
resumed runs and external downtime explicitly when reporting total construction.

Recorded check results keep their meaning: a plan revision does not retroactively
pass failed probes or change confirmed task scores.
