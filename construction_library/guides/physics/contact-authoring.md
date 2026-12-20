# Experimental deformable contact tools

Construction uses [functional readiness](../tasks/construction-continuation.md); its
[functional check rules](../tasks/construction-continuation.md#functional-check-rules)
give the phases, windows, speed and force limits and telemetry of the checks below.

Surface checks can include `folded_layers`, which uses retained material-node
correspondence, opposite normals and signed layer clearance. See
[sheet fold measurement](../deformables/sheet-fold-measurement.md). It checks final geometry;
required folding history, ongoing retention and actual support remain separate.

`studio_configure_contact`, `studio_probe_contact` and `studio_check_contact`
compose the finite-force joint implementation with experimental surface,
volume, or mixed surface/volume bodies. GUI, CLI and Python call the same implementation.
This is a development fixture, not robot-policy execution or task acceptance.

Surface bodies optionally declare `linear_damping_per_s` (nonnegative, 1/s) and
`max_linear_velocity_m_s` (positive finite limit, or `-1` for the native per-node
adaptive limiter). Omission keeps the native defaults. Explicit values are
saved in the configuration; a velocity limiter is a numerical approximation,
not material calibration or proof of correct contact. The matching
[107.3 schema](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/physx_deformable_schema.html)
describes both options. Penetration, motion and required interactions remain
independent checks.

## Configuration

Use the common explicit rigid fields (`schema_version`, `materials`,
`collision_profiles`, `bodies`, `colliders`) plus:

- `adapter: deformable_contact_beta`, `experimental: true`.
- `deformable_kind: surface`, `volume`, or `mixed`.
- `articulations` and `joints` exactly as in [mechanism authoring](mechanism-authoring.md).
- `surface_materials` / `surface_bodies` as in [surface authoring](../construction/scene-authoring.md),
  or `volume_materials` / `volume_bodies` as in [volume authoring](../deformables/volume-authoring.md).
  For `mixed`, include both sets. Their body roots must be disjoint. Both families
  are validated before the common rigid configuration is applied once.

Create input-specific geometry in Blender. Rigid configuration is applied once;
the joint graph is added to those same bodies. Joint frames must agree with the
actual initial assembly. All gains, offsets, masses and force limits are explicit.
Do not join deformable material to anything through joints, pins or attachments,
and never anchor it to a robot or the world. There are two exceptions. An optional
`surface_rigid_bonds` block permanently binds a complete local material boundary
to free dynamic hardware; check it with every-step `bond_checks` and a
reset/reload. A surface body that declares `grasp_attachment: true` lets a closed
R1 Pro or ARX X5 jaw hold the nodes it pinches until it opens (see
[grasp attachment](../deformables/fabric-authoring.md#grasp-attachment)). A
standalone component passing its check does not qualify this combined scene.

`surface_rigid_bonds` maps bond paths under `/Scene/StructuralBonds/` to a
`surface` (a configured surface body), a `rigid_body` (a configured rigid body),
`vertex_indices` and `local_positions_m`. The indices are at least three distinct
vertices, in order along one complete boundary loop of a manifold triangle mesh,
and fewer than half of its vertices. `local_positions_m` gives one rigid-local XYZ
per vertex, equal to that vertex's rest position; a bond that would move a vertex
is rejected. The hardware assembly, joined only by fixed joints, must stay dynamic
and have configured colliders; no moving joint or world anchor may touch it, and
it cannot include articulations, kinematic bodies or flexible-chain links. Each
assembly bonds one boundary loop, and bonds never share vertices. The adapter
authors the native vertex attachment and filters collisions only between the
bonded boundary triangles and that hardware. `bond_checks` holds exactly one
check per bond with `id`, `bond` and `max_error_m` (positive, at most 0.005 m);
the initial state and every observed step must meet it.

## Probe

Supply `candidate_id`, `plan`, `dt`, `eye` and `target`. The JSON plan has
`schema_version: 1`, the mechanism's `phases`, and a nonempty `node_selections`:

```json
{
  "schema_version": 1,
  "phases": [
    {"duration_s": 1, "targets": {"/Scene/Joints/Jaw": 0.001}},
    {"duration_s": 1, "targets": {}}
  ],
  "node_selections": {
    "gripped_edge": {
      "body": "/Scene/Sheet/Mesh",
      "initial_region": {"min_m": [-0.002, -0.08, 0.30], "max_m": [0.002, 0.08, 0.34]}
    }
  }
}
```

Regions are example measurement boxes, not default geometry or acceptance values.
Choose them from the actual scene before testing. The initial native nodes in
that box are selected once after reset. Their IDs remain fixed during all phases;
new nodes entering the region cannot replace nodes that slipped or fell. Empty
selections fail. An optional `node_source: collision` selects the actual collision
surface instead of the default `simulation` nodes. This matters for volume bodies:
the internal tetrahedral simulation cage can extend beyond the contact surface.
Use collision nodes for physical surface regions and simulation nodes for material
deformation measurements. Both sources retain their own initial arrays and fixed
node identities; changing the source requires a new probe. Records contain joint positions/velocities, rigid states, every-step
deformable measurements, selection bounds, and initial/phase/final images.

For criteria requiring positive tetrahedral volumes, optional
`abort_on_invalid_tetrahedra: true` stops a contact probe at the first observed
inversion or collapse. It retains the failing object, native element diagnostics,
partial samples and `failure.png`. Such a run has `failed` status and cannot count
as completed physical validation; repair and rerun. Without it the probe runs to
completion and keeps complete diagnostics.
Failed output files have separate integrity hashes. The Scene Agent receives the
actual failure image with the structured failure; Studio exposes both for
inspection. Failed receipts remain ineligible for successful scene selection or
task saving.

The only action commands are finite-force joint drive targets. No rigid poses,
joint states or deformable nodes are written after reset. Gravity/contact remains
native. These methods do not measure deformable contact force or establish
penetration-free contact on every arbitrary surface.

For a rigid pusher acting on a spring-loaded jaw, the plan may also include
`rigid_observations`:

```json
{
  "free_bodies": [],
  "contact_pairs": {"press": ["/Scene/Pusher", "/Scene/Jaw"]}
}
```

This retains the actual pair normal-force vector each physics step. A plan with
no free payload must declare at least one contact pair. In mixed scenes, optional
free rigid payload bounds are inspected within each payload's own subtree, so
unrelated deformable meshes are not mistaken for rigid collision geometry.
These measurements concern rigid pairs only; keep the persistent cloth-node
checks to establish cloth retention and release.

## Checks and delivery

Criteria contain `schema_version: 1`, `deformable_kind` and these nonempty checks:

- `deformable_checks`: the selected surface/volume checker's checks.
  Keep clearance, shape, mesh-quality and any required final settling checks.
  For `mixed`, use `deformable_checks: {surface: [...], volume: [...]}`; both
  families must pass independently. A surface pass cannot hide volume inversion.
- `joint_checks`: the mechanism checker's phase-end joint checks.
- `selection_checks`: `id`, `selection`, `phase`, `region`, `duration_s`.
  Every selected node's bounds must stay inside the region over that phase's
  final observation window; insufficient duration fails.

When the plan declares `rigid_observations`, add `rigid_checks` using the
[rigid interaction criteria](rigid-interactions.md): `schema_version`,
`joint_checks`, `body_checks`, and `contact_checks`. In this mixed-contact path,
`body_checks` may be empty when actual pair-force checks are supplied. Keep
nonempty joint checks. For a pressure mechanism, check positive pusher/jaw force
during pressure and near-zero force after withdrawal, alongside jaw motion and
cloth retention/release. Criteria remain asset-specific authoring proposals.

For example, separately verify that jaws actually close and hold, that the same
cloth nodes remain suspended, that jaws actually open, and that those nodes then
fall into the expected region. Joint tracking alone cannot pass a contact check.
A node remaining suspended while the jaws open also cannot pass the release check.
Signed volume inversion remains an unconditional failure. Position-settling
bounds (`settled_positions`) apply only where explicitly chosen; they do not
relax contact geometry requirements.

For task-relevant deformable/rigid contact, the plan can also declare:

```json
"penetration_pairs": {
  "sheet_jaw": {"body": "/Scene/Sheet/Mesh", "collider": "/Scene/Jaw/Mesh"}
}
```

The criteria must then check every declared pair:

```json
"penetration_checks": [
  {"id": "jaw_intrusion", "pair": "sheet_jaw", "maximum_depth_m": 0.001}
]
```

The threshold is an example, not a global acceptance default. At every step the
observer compares actual surface nodes (or volume collision nodes) against the
native cooked convex parts, using measured rigid-body poses. It retains node
counts, deepest node, world position, collider and depth. Missing observations or
unsupported geometry fail; visible meshes never substitute for cooked colliders.
This diagnoses nodes inside individual convex solids. It does not certify triangle
crossings, continuous collision, self-contact, or full penetration depth of a
compound union. Keep the other physical checks and actual views.

Use `contact` as the construction-plan checker. The host recomputes all component
checks and verifies persistent selection identities against hash-bound native
initial arrays. Keep observed failures and repair the scene locally. Review-ready
means the declared checks passed; it is not a calibrated material,
robot grasp, full spring-clip task, or formal general-suite qualification.

## Shipped example

`recipe.deformable_contact` provides an optional Blender sheet/two-jaw example with
its checks and limitations. Its parameters do not constrain new object appearance,
and passing it is not calibrated cloth, a robot operation or general-family
qualification.

## Optional free flexible chains

A contact configuration may include `flexible_chains` using the explicit
segmented-strand schema. The same rigid configuration is applied once, followed by
the deformable, mechanism and separate D6 chain graphs. Chain links and joint paths
must not overlap the actuator graph. Chains stay unanchored, with unchanged finite
angular spring targets; no cloth, jaw or world attachment is introduced.

The contact worker retains actual link states, local collider vertices, connection
witnesses and phase images alongside persistent deformable-node observations.
Declare nonempty `chain_checks` whenever chains are present. These use the strand
check kinds; optional integer `phase` restricts a check to that observed phase.
Without `phase`, check the complete trajectory. Region/duration conditions use the
phase's final window. The checker recomputes collision bounds from retained local
vertices and poses and retains global failure steps and times. Contact forces on
cloth/line and complete surface penetration remain separate from region checks.

This extension enables combined development experiments. It does not by itself
qualify a clip/cloth/line interaction, spring behavior or a production rope model.

## Surface and volume contact feedback

An optional `deformable_pairs` plan maps names to `surface` and `volume` prim paths.
The matching `deformable_pair_checks` use `id`, `pair`, and `maximum_depth_m`.
The native observer checks actual surface nodes against the current collision
tetrahedra of the volume. Intrusion depth is distance to the outer boundary,
not to internal tetra faces. Reports retain the failing node and nearest boundary
triangle so the author can repair geometry or contact configuration.

This is discrete node-in-volume evidence. It does not prove triangle crossings,
continuous collision, material calibration, or contact forces. Rigid/deformable
checks remain separate; selecting a pair does not imply all pairs were checked.

Optional `passages` observations name a deformable `body`, a world `pose`
(position plus WXYZ rotation), two `half_extent_m` values in the plane's local
XY coordinates, and `direction` (+1 or -1 along local Z). The matching
`passage_checks` declare an `id`, `passage`, and `minimum_fraction`.
All observed collision nodes must begin upstream. Crossing witnesses interpolate
consecutive native positions, retain any crossing outside the aperture, and
report how many nodes remain downstream. Returning inside does not erase an
outside crossing. The declared plane/aperture still needs to match the actual
Blender/USD opening; these measurements are not continuous collision proof.

## Final mesh self-contact diagnostic

An optional `self_crossings_final` surface criterion checks retained native
triangles at the final frame. It reports nonadjacent transverse crossings and
coplanar positive-area overlaps with triangle IDs and coordinates. It requires
zero such pairs; missing arrays or degenerate geometry cannot pass. This is a
single-frame diagnostic, not proof of continuous collision avoidance, material
thickness or adjacent-face foldover. Contact/folding probes can include this in
`deformable_checks` alongside displacement and rigid-contact criteria.

Optional surface `self_collision_filter_distance_m` makes the native filter
distance explicit; it must be at least twice `rest_offset_m`. Pair updates must
not exceed position iterations, and collision subiterations must not exceed
half that count. These are installed [PhysX 107.3 schema bounds](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/physx_deformable_schema.html), not a guarantee of stable folding. Omitting the filter distance keeps the runtime's automatic choice.

`selection_distance_checks` can require the centroids of two named persistent
node selections to remain within `max_distance_m` throughout the final
`duration_s` of a specified phase. Fields are `id`, `selection_a`, `selection_b`,
`phase`, `duration_s`, and `max_distance_m`. Use this together with region,
self-contact and appearance checks for folding; nearby centroids alone do not
prove a neat fold or preserved material thickness.
