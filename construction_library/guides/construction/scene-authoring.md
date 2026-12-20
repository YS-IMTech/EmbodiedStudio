# Scene authoring

One Scene Agent edits a persistent scene project, reads pinned construction references, builds in Blender and uses feedback for local repairs.

Prioritize correct basic physics, recognizable main appearance and task requirements. Incidental decoration can be simplified. A completed model turn is not scene acceptance.

Shared methods, object structure knowledge, native adapters and measurements span
five physical families and ten interaction categories. Their records distinguish
implemented code, component checks and complete-task evidence. Broad variation
campaigns are separate qualification work, not default custom-task build gates.

Library methods and example code are optional references. Reuse helpers when
appropriate, adapt a method or write new Blender code for the actual input.
Geometry, materials, textures and layout remain input-specific. A category name
does not select a mandatory shape or physical parameter set. New shapes and
combinations require fresh checks.

Construction checks must retain actual inputs, native observations and failure evidence.

## Project files

| Directory | Purpose |
|---|---|
| `inputs/` | User requirements and retained construction references |
| `authoring/` | Editable Blender/Python sources and proposed configuration |
| `scratch/` | Notes, and the plan, structure and delivery files the checkpoint tools read |
| `scratch/builds/<id>/` | Source snapshot, worker, build log and candidate outputs |
| `scratch/native/<id>/` | Independent native attempt, immutable inputs, worker, logs and outputs |
| `evidence/` | Exact request, pinned library, events, reports and preview images |
| `runtime/` | Explicitly prepared Python/YAML task and portable assets |

Construction references do not become policy observations automatically. Runtime task packages contain selected resources, not the entire authoring directory.

## Build and inspect

Author in metres, Z-up. Separate moving parts and preserve actual openings. Blender remains the required source for geometry, materials and layout. Its exporter retains `.blend`, triangulated geometry USD, object metadata and a rendered PNG; hidden editing operands are excluded.

```bash
embodied-studio task tools --project /path/to/project init
embodied-studio task tools --project /path/to/project build \
  --blender /path/to/blender --script scene.py --timeout 180
embodied-studio task tools --project /path/to/project inspect --build-id BUILD_ID
```

`inspect` verifies saved source and artifact hashes. It does not simulate physics. Builds own their process groups, preserve failed attempts and do not overwrite prior candidates. Project scripts are trusted code; host tools are not an OS sandbox.

The CLI and Studio accept standard task packages; the CLI also accepts text,
retained images and sampled video references. Author and MLLM policy each
default to `gpt/gpt-6-astra` with `high` effort (`configs/agent.json`,
`configs/policies/gpt.json`), with independent sessions and configuration.
Select a model connection explicitly
(`embodied-studio models connections list` shows those on this host); it binds the
selector to its native model ID. The read-only appearance Critic uses a separate
session and defaults to the author selection. `task tools agent` takes
`--connection`, `--model`, `--effort`, `--critic-model` and `--critic-effort` for
explicit selections. There is no provider/model fallback. Explicit timeouts are
operational limits, not benchmark budgets. `--resume AUTHOR_RUN_ID` continues a
compatible recorded conversation. Video retains its original file and timestamped
frames; it does not provide continuous motion or audio.

```bash
embodied-studio task tools --project /path/to/project reference /path/to/reference.png
embodied-studio task tools --project /path/to/project agent \
  --agent-executable /path/to/codex --blender /path/to/blender \
  --connection CONNECTION_ID --prompt-file /path/to/request.txt \
  --reference reference-IDENTIFIER/source.png \
  --timeout 600 --build-timeout 180 \
  --sim-python /path/to/isaaclab/bin/python --native-timeout 1800 --gpu 0
```

Supplying all three native options exposes the native preview, configure, probe,
collision-inspection and check tools (including `studio_check_motion`) and
`studio_verify_task_rules` to new Scene Agent conversations. The Scene Agent
receives real images, structured reports and retained failure feedback. A resumed
conversation keeps the tool specifications it registered: a tool added on the
host does not invalidate it or join its registered contract, and a changed or
unavailable registered tool rejects the resume. Without native options, native
checks are unavailable and reported as not run. Shared-library filters use exact
metadata: discover first, then read relevant IDs. Classification guidance is not
a verified recipe.

## Video references

Install FFmpeg and ffprobe on the authoring host. `task tools reference` accepts
files up to 6 MiB; pass `--start`/`--end` in seconds and `--count` 1–16 frames
(default 8, sampled at uniform interval centers). Trim longer source files to a
relevant clip. Select up to eight references and 32 combined images/frames per
turn. These are configurable sampling choices, not benchmark timing parameters.
In Studio, images and videos come only from the Task Input package.

```bash
embodied-studio task tools --project /path/to/project reference clip.mp4 \
  --start 0 --end 8 --count 8
# Pass the returned file value to agent:
# --reference reference-IDENTIFIER/source.mp4
```

The CLI also accepts `--ffmpeg` and `--ffprobe` executable paths. Original media,
decoded frame timestamps, interval, decoder version and file hashes remain in
`inputs/`. Queued work freezes these hashes; changing source, metadata or a frame
invalidates that request. Studio displays the timestamped reference images
alongside the build preview. References remain separate from
runtime tasks and policy observations.

Sparse images can show structure and sampled motion, but may miss brief contact
or fast events. Narrow the interval or supply denser frames when those details
matter. A preview reconstructed from video does not itself establish native
physics or qualify arbitrary video reconstruction.

## Native geometry and physics

Use the same retained operation service directly from scripts. Geometry preview loads the exact selected Blender USD and saves an actual camera frame:

```bash
embodied-studio task tools --project /path/to/project native \
  --sim-python /path/to/isaaclab/bin/python --native-timeout 180 --gpu 0 \
  preview --build-id BUILD_ID --eye 0.73 -1.13 1.72 --target 0 0 0.82
```

Rendering alone is not a contact, grasp or task check. One-shot workers use immediate Kit shutdown after synchronous output saves to avoid headless teardown stalls.

The rigid physics adapter supports static geometry and independent rigid assemblies. It uses explicit physics JSON, with no object-name dispatch or implicit material/mass substitution:

| Field | Required meaning |
|---|---|
| `schema_version` | Rigid authoring schema `1` |
| `materials` | Static/dynamic friction, restitution and combination rules |
| `collision_profiles` | Approximation, material, contact/rest offsets, explicit SDF resolution or null, and an optional `shrink_wrap` boolean for `convexDecomposition` |
| `bodies` | USD assembly paths, mass, solver iterations, CCD selection and optional explicit local `mass_properties` |
| `colliders` | Exact mesh paths mapped to collision profiles |

```bash
embodied-studio task tools --project /path/to/project native \
  --sim-python /path/to/isaaclab/bin/python --native-timeout 180 --gpu 0 \
  configure --build-id BUILD_ID --config physics.yml
embodied-studio task tools --project /path/to/project native \
  --sim-python /path/to/isaaclab/bin/python --native-timeout 180 --gpu 0 \
  probe --candidate-id CONFIGURE_OPERATION_ID --steps 180 --dt 0.008333333333333333
embodied-studio task tools --project /path/to/project \
  inspect-native --operation-id OPERATION_ID
```

This copies referenced layers/textures, rejects unresolved or external dependencies, applies the configuration and records exact hashes. Physics already present in the input USD is rejected to prevent inherited settings from silently overriding the selected parameters. Dynamic concave meshes require an explicit supported representation; a triangle mesh must not silently become a closed convex hull.

`configured` means parameters were written. `observed` means an independent process sampled actual rigid-body states and masses for the requested duration, without object pose writes after reset. Neither grants task acceptance. Inspect per-step `samples.jsonl` against requirements; finite states alone do not demonstrate openings, grasping or task mechanics. `inspect-native` checks hashes, not functionality. Separate callable adapters and tools handle mechanisms, surfaces, segmented strands, volumes, liquids and mixed contact; consult their documented limitations and retained evidence.

The optional physics `scene` controls and passive `contacts.jsonl` output are
described in [scene-physics-controls.md](../physics/scene-physics-controls.md). They support
native contact diagnosis while preserving the same settings in saved tasks.

For cloth, use the [fabric authoring contract](../deformables/fabric-authoring.md) and inspect actual native behavior.

Additional native contracts are documented separately:
[surface deformation](#development-surface-adapter),
[jointed mechanisms](../physics/mechanism-authoring.md),
[volume deformation](../deformables/volume-authoring.md) and
[GPU liquid](../deformables/liquid-authoring.md). These are experimental tools with
explicit limitations, not qualified production materials or
proof of combined interactions. Use only tools actually listed in the conversation.

### Rigid motion feedback

After a passive probe, a native-enabled conversation calls
`studio_check_motion` with `probe_id` and a `criteria` JSON path relative to
`authoring/`. CLI users can use the same shipped checker
through the command below. Write explicit proposed criteria in `authoring/motion.json`:

```json
{"schema_version": 1, "checks": [
  {"id": "travel", "body": "Ball", "kind": "ordered_regions", "regions": [
    {"min_m": [-0.01, -0.01, 0.22], "max_m": [0.01, 0.01, 0.24]},
    {"min_m": [-0.01, -0.01, 0.10], "max_m": [0.01, 0.01, 0.18]}
  ]},
  {"id": "retained", "body": "Ball", "kind": "settled_region",
   "region": {"min_m": [-0.025, -0.025, 0.077], "max_m": [0.025, 0.025, 0.079]},
   "duration_s": 0.25, "max_speed_m_s": 0.01}
]}
```

These dimensions illustrate the library's static opening fixture, not defaults for
new geometry. Derive regions from actual geometry and disclose tolerances. Body
names match the probe's `initial`/`final` dictionaries. An optional `displacement`
check takes `minimum_m` and compares final to initial position. An optional
`rotation` check takes `minimum_rad` and compares it with the sum of the shortest
arcs between consecutive sampled WXYZ orientations.

```bash
embodied-studio task tools --project /path/to/project check-motion \
  --probe-id PROBE_ID --criteria motion.json
```

Failed checks return measured failures and a nonzero CLI exit code. A host tool
call that successfully measured a failure has tool success with `status: failed`;
invalid arguments or changed observations are tool errors. `issues` identifies
the body/check, an unobserved ordered region, insufficient observation duration,
out-of-region samples, speed above the proposed limit or inadequate net
displacement. These observations do not by themselves diagnose the physical cause.
The retained `motion-*.json` receipt names the probe and criteria it checked.
Studio exposes job-attributed motion reports, including failed checks,
and rejects reports changed since that job. Use the
feedback to repair the scene, then probe and check again. A visit does not prove
contact or passage through a particular aperture; settled position does not
measure contact force. Sampled checks can miss events between physics steps.
Agent-written criteria remain proposals. Independent acceptance must review the
criteria against user requirements and exact geometry; changing thresholds to hide
a failure is not a repair. These diagnostics never award task or suite acceptance.

## Studio setup and operation

Studio reads its authoring settings from the `authoring` object of the deployment
profile `deploy/profiles.json`, which `embodied-studio environment configure`
writes (`bash scripts/start_studio.sh` runs it on the first start). The object holds
`agent` (`backend`, `executable`, `model`, `effort`, `connection`, `provider`),
`critics` (`model`, `effort`), `blender_binary`, `sim_python`, `timeout`,
`build_timeout`, `native_timeout` and `gpu`; `examples/authoring-settings.json`
shows a complete profile. Executables are absolute paths. Unset `backend`, `model`
and `effort` follow `configs/agent.json`; unset critic fields follow the agent. A
`null` object disables Studio authoring.

`bash scripts/start_studio.sh`, or `embodied-studio studio start --deployment deploy
--state runtime/studio`, starts the web service, the worker and, when the deployment
defines one, the local model service. To run them separately, use the same state
directory and profile:

```bash
embodied-studio studio worker --state runtime/studio --profiles deploy/profiles.json
embodied-studio studio web --state runtime/studio --profiles deploy/profiles.json --port 8080
```

Create a project, upload a standard task ZIP or select its server directory,
then choose **Build task**. Use **Apply change** below the scene preview to
continue the same construction conversation. The project retains references,
model selection, input hashes, tool events and checks. Construction previews are
retained images; evaluation cameras are live. Browser disconnection does not stop
the worker. Each worker serializes its authoring and evaluation jobs.

After construction checks and the independent appearance Critic, the project
continues into [Task Setting and rule review](../tasks/task-setting.md). A completed conversation never confirms the user's
rule review or admits an official task automatically.

## Fixed tasks and benchmark admission

Keep Blender sources and build code editable. After native validation and task-setting review, place final USD resources, effective configuration, Python task/scoring code and layouts in `runtime/`. Save using the [fixed task contract](../tasks/task-format.md). Evaluation loads this version without invoking Blender or Scene Agent.

Saved tasks use `FrozenPhysicsTask` from `embodied_studio.simulation.tasks.frozen_task`
and declare `scene_asset: assets/scene/scene.usdc` in `task.yml`. This bridge loads
the baked scene for the implemented rigid, articulated, segmented, surface,
volume, liquid and combined adapters, with representation-specific state reset.
It supports one environment. The task supplies its instruction, scorer
and termination rules. See [reset and reload](../physics/frozen-scene-reset.md) for the exact
contract.

Keep task-specific native evidence separate from source and parser checks.

## Development surface adapter

For ordinary construction, follow [functional readiness](../tasks/construction-continuation.md):
select only required outcome checks such as `bounds_region`; settling checks
serve explicit precision or diagnostics and are not prerequisites for containment
or delivery.

The optional `surface_deformable_beta` adapter uses the installed native surface
API. It is a development route with provisional parameters, not a frozen fabric
model or a benchmark-ready cloth task. Rigid operations use their own schema and
cannot load these candidates.

Use `studio_configure_surface`, `studio_probe_surface` and
`studio_check_surface` in Scene Agent conversations, or the matching CLI
operations `native configure-surface`, `native probe-surface` and `check-surface`.
Both paths use the same implementation. A resumed conversation keeps its
registered tools and pinned library; start a new construction conversation when
it lacks a needed tool.

Surface physics JSON contains all fields of the rigid schema, plus
`adapter: surface_deformable_beta`, `experimental: true`, `surface_materials` and
`surface_bodies`. Rigid colliders describe the surrounding
support geometry. Surface meshes must not also be rigid bodies or colliders.
A surface material declares `youngs_modulus_pa`, `poissons_ratio`,
`dynamic_friction`, `thickness_m` and `bending_rigidity_n_m` (see the
[fabric guide](../deformables/fabric-authoring.md)). These are not Blender visual
materials. Each surface body declares
`material`, `mass_kg`, `contact_offset_m`, `rest_offset_m`,
`position_iterations`, `self_collision`, `speculative_ccd`,
`collision_pair_update_frequency` and `collision_iteration_multiplier`.
No material or contact defaults are inferred from object names.

Make the sheet as a triangulated Blender mesh with applied scale, useful physical
resolution, named mesh data and no duplicate/degenerate/nonmanifold triangles.
Its silhouette, texture and layout follow the input, not the example rectangle.
Without `render_surface`, the adapter uses the same mesh for simulation and
appearance; with it, the original triangles become the simulation mesh under a
render-only shell. Neither adds pins or grasp attachments.

A probe requires explicit `candidate_id`, `steps`, `dt`, `eye` and `target`.
It opens the saved candidate in a fresh native process and records each step's
node bounds, centroid, maximum node speed, displacement and RMS shape residual
with best-fit rigid motion removed. Initial/final node arrays and actual camera
images are retained. Configured mass is labelled authored, not a force measurement.

Surface and volume probes include `node_motion_windows`: per-node displacement
bounds and position-derived speed over the last half second, with node and time
witnesses. The checker returns these alongside the criteria results.
Inspect local motion as well as centroid drift; opposite node movements can
cancel in the centroid. A bounding-box diagonal is an excursion upper bound,
not distance travelled. The separate `settled_positions`
criterion below can explicitly use displacement for static development checks.

Surface probes additionally retain fastest/lowest native node witnesses and
RMS speed. The checker reports the exact worst time and quiet tail for settling
failures. Native node indices refer to retained arrays, not necessarily Blender
vertex order. A localized issue helps investigation but does not establish its
physical cause.

Diagnostic criteria use schema version 1 and a nonempty `checks` list. Each check
has a unique `id`, an exact surface prim path in `body`, and one of:

- `minimum_z`: explicit `plane_z_m` and nonnegative `tolerance_m`; checks every
  sampled step, including initialization. Reports the worst node height and step.
- `shape_change`: `minimum_rms_m` and `maximum_rms_m`; checks final shape residual
  after removing rigid translation/rotation. This does not calibrate fabric.
- `bounds_region`: `region` and nonnegative `duration_s` (zero selects the final
  sample); checks the whole native node bounds in the final window without speed
  or displacement limits.
- `settled_centroid`: `region` with `min_m`/`max_m`, `duration_s` and
  `max_speed_m_s`; the whole final window must meet centroid and node-speed bounds.
- `settled_positions`: the same `region`, `duration_s: 0.5`, `max_node_span_m`
  and `max_centroid_span_m`. Checks every simulation node's final-window
  bounding-box diagonal and the whole-window centroid bounding-box diagonal.
  Native min/max node arrays are hash-bound and checked against the report.
  Insufficient history fails; endpoint return does not hide oscillation.
  Centroid means the geometric average of simulation nodes, not mass-weighted
  center of mass. Velocities remain recorded diagnostics for this criterion.
- `self_crossings_final`: no further fields; requires zero crossing or overlapping
  nonadjacent native triangles at the final frame (see
  [contact authoring](../physics/contact-authoring.md)).
- `folded_layers`: the fold correspondence fields of
  [sheet fold measurement](../deformables/sheet-fold-measurement.md); measures
  persistent material-point layers rather than a smaller bounding box.

The library's centimetre-scale passive development fixtures use 0.001 m node /
0.0005 m centroid bounds, with fresh runs and independent reload. These are not
automatic defaults for arbitrary scenes or frozen benchmark criteria. Required
interaction checks remain necessary; auxiliary mesh/contact diagnostics gate only
when needed for a required outcome. Construction plans allow evidence-backed
provisional method revision without a new user approval.

Criteria are authoring proposals. A measured failure is returned as feedback,
not a tool crash. Node crossings below a reference plane are observations, not a
diagnosis of why contact failed. Inspect the mesh, collision setup, samples and
images before changing a local part, then create a new candidate and re-probe.
Never loosen user requirements just to obtain a pass. Successful passive draping
does not establish clamping, folding, robot manipulation or task acceptance.

## Development joint tools

Native-enabled conversations can use `studio_configure_mechanism`,
`studio_probe_mechanism` and `studio_check_mechanism` for rigid tree mechanisms.
Read [the exact joint configuration and probe contract](../physics/mechanism-authoring.md).
All angular inputs and gains are SI; the adapter handles USD degree conversion.
Force limits are explicit. Configuration checks joint-frame consistency before
simulation; measured checks retain the failing joint, time and state.

### Configuration serialization

Physics configuration is JSON text, also in a file named `physics.yml`; numeric
exponents such as `5e-5` remain numbers. Original bytes are preserved and hashed;
numeric strings are not silently converted. All native configuration and reload
tools share this parser.

## Combined deformable interaction

The [experimental contact adapter](../physics/contact-authoring.md) composes finite-force joints with a surface or volume family. It records actual joint motion and persistent initial-node selections across holding and release. The surface example does not qualify robot manipulation, arbitrary contact geometry or every material. Shared method `recipe.deformable_contact` provides an optional example and limitations.

The [experimental actuated-liquid adapter](../deformables/actuated-liquid-authoring.md) combines the PBD liquid adapter with finite-force joints. Its tools record the same particles throughout initial retention and transfer, measured vessel motion, spills and separate receiver regions. The adapter does not qualify robot pouring or arbitrary containers.

## Task documents

CLI reference import also accepts UTF-8 `.txt`, `.md`, `.html` and
`.htm` task documents. Select the required task in your prompt. The project keeps
the original document and a hashed readable text copy; the author reads that
copy together with confirmed requirements. These references are not policy
inputs. Static inline embedded pages and valid `application/json` data are
included. Executable scripts, styles and templates are excluded without execution
or network access. CSS layout, embedded images and script-generated content are
not interpreted: supply those images separately or export the needed task text.
Documents exceeding 200,000 extracted characters must be supplied as an excerpt;
the importer does not silently truncate rules.
