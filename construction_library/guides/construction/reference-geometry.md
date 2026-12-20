# Reference geometry in the first build

The user supplies the ordinary task package. The author, not the user, records
`reference_structure` with `studio_record_reference_structure` before the first Blender run
of a new image-referenced continuous construction request. A resumed session keeps
the requirement recorded by its original run. This requirement does not depend on
optional refinement rounds.
The early record contains geometry interpretation only; it does not require
complete physical criteria before an asset exists. `studio_plan_construction`
later incorporates the retained structure and validates its appearance requirement IDs.

The structure object has `features` and `uncertainties` arrays. Each feature has:

| Field | Meaning |
| --- | --- |
| id, requirement_id | Unique feature, and the ID of a scene-stage `appearance` verification entry |
| reference_image, reference_sha256 | Project-relative path of a retained image under `inputs/`, and its SHA-256 |
| observation | Visible silhouette, part, ratio, opening or connection relationship |
| certainty | `visible` or `inferred`; inference must be explicit |
| objects | Intended exact editable mesh names; verify existence before delivery |
| representation | `contact_geometry` or `visual_surface` |
| verification | The useful structural view, evaluated geometry check and affected native function check |

Use a few coherent features, not a compulsory parameter sheet for every edge.
There is no object-name or material recipe whitelist. Contact-critical structure
must exist in the actual physical representation; existence of a Blender mesh
does not prove correct collision configuration.

First establish the silhouette and part relationships. Render the same view in
clay and with materials. Repair concrete differences locally. A new rail arrangement,
vessel cavity or cloth outline is a new geometry candidate, requiring fresh affected
physical checks and independent reload. Keep valid task meaning and scoring rules;
previous dimensions and layout choices are not automatically immutable requirements.

Uncertainty is not a reason to invent hidden detail. If a visible structure conflicts
with a required interaction, retain the image, exact conflict and proposed minimal
adjustment for a consequential user decision. Never silently discard main structure.

The host checks provenance and mesh coverage. It cannot establish visual fidelity
from object names. The ordinary native checks and read-only visual review remain
necessary.

The normal Blender tool automatically returns `structure.png` for these
requests, using the same camera, lighting and evaluated geometry with a temporary
neutral material override. The saved `.blend` and USD retain the authored materials.
`scene.json/component_seconds` separates source execution, save/export, beauty
render and clay render. The additional view has a real cost; it is not advertised
as free.

The author can revise `reference_structure` without changing the task requirements
or physical criteria. Both interpretations are retained, checked delivery is
invalidated, and affected evidence must be resubmitted. Optional-refinement rollback
restores the selected structure interpretation together with its source and evidence.

After geometry changes, `studio_revise_geometry_checks` accepts a JSON file with
`old_build_id`, `new_build_id`, `reason`, and a `criteria` mapping from existing
physical requirement IDs to proposed criteria. Only geometric coordinates
(`min_m`, `max_m`, `reference_pose`, `plane_z_m`) may differ. Check IDs/types, body
and selection identities, phases, tolerances, force bounds and other thresholds
remain fixed. Both builds must be retained and their USD artifacts must differ.
For example, a 9 mm taller bowl needs the same 3 mm clearance above its new top,
not the previous bowl's absolute height as a permanent task constraint.

The host retains old/new proposals and the author's explanation, invalidates
checked delivery, and requires affected evidence to be submitted again. A different
artifact hash alone does not prove a coordinate change is semantically justified:
the original task and preserved margins still require review. Never use this tool
to hide failed behavior, move a user-fixed target, or reinterpret approved scoring.
