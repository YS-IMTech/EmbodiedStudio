# Experimental volume deformation

This adapter uses the installed PhysX 107.3 Beta in Isaac Sim 5.1. It is a
feasibility tool, not a frozen production route or calibrated foam/rubber model.
Different materials, geometries, loads and mesh resolutions require native checks.

Create the input-specific visible object in Blender. Apply scale and triangulate
its closed, consistently oriented mesh. Keep one mesh below a separate Xform;
leave `Simulation` and `Collision` children unused. Shape, color and texture remain
free. Native cooking creates separate tetrahedral simulation and collision meshes;
the simulation mesh is generated from hexahedral cells.

Use the rigid physics JSON fields for surrounding rigid objects and add:

```json
{
  "adapter": "volume_deformable_beta",
  "experimental": true,
  "volume_materials": {
    "example": {
      "youngs_modulus_pa": 50000,
      "poissons_ratio": 0.3,
      "dynamic_friction": 0.5,
      "elasticity_damping": 0
    }
  },
  "volume_bodies": {
    "/Scene/SoftBlock": {
      "mesh": "/Scene/SoftBlock/SoftBlockMesh",
      "material": "example",
      "mass_kg": 0.85,
      "contact_offset_m": 0.002,
      "rest_offset_m": 0.001,
      "position_iterations": 32,
      "self_collision": true,
      "speculative_ccd": true,
      "hex_resolution": 12,
      "linear_damping_per_s": 0
    }
  }
}
```

To remesh the cooking source explicitly, add this optional block to a volume body:

```json
{
  "collision_mesh": {
    "remeshing_resolution": 0,
    "target_triangle_count": 0,
    "force_conforming": false
  }
}
```

This enables native source remeshing/simplification before tetrahedral cooking.
Zero requests automatic resolution/count from the pinned runtime; record the actual
node counts and geometry bounds from native observations. `force_conforming` asks
native cooking to conform to the source triangle surface. This can change both
collision and simulation meshes, so recheck visual/physical agreement, contacts,
shape quality and motion. Without the block, native cooking uses the source mesh
without remeshing.

Sparse Blender topology can produce a collision mesh much coarser than its
simulation cage. Increasing solver iterations alone does not fix that mismatch.
Explicit remeshing can reduce local motion without meeting a settling criterion;
it is a configuration option, not a universal cure or an accepted material. See the
[107.3 native cooking parameters](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/physx_deformable_schema.html).

These values illustrate explicit units and configuration, not universal defaults.
`hex_resolution` is the native number of hexahedra along the longest mesh bound.
Material damping, body damping and solver iteration count are distinct controls;
increasing damping is not guaranteed to remove contact instability.

Call `studio_configure_volume(build_id, config)` to cook a candidate, then
`studio_probe_volume(candidate_id, steps, dt, eye, target)` for an independent
load and passive run. CLI uses the corresponding `native configure-volume` and
`native probe-volume` operations. Images, explicit configuration, USD, per-step
measurements and initial/final/rest arrays are retained. No node or pose writes,
attachments or hidden task completion are used.

`studio_check_volume(probe_id, criteria)` reads JSON with `schema_version: 1`
and a nonempty `checks` array. Available checks:

- `collision_minimum_z`: `id`, `body`, `kind`, `plane_z_m`, `tolerance_m`.
- `tet_ratio`: `id`, `body`, `kind`, `minimum_ratio`, `maximum_ratio`; signed
  tetrahedral volumes are compared against the actual native rest shape.
- `shape_change`: `id`, `body`, `kind`, `minimum_rms_m`, `maximum_rms_m`.
- `settled_centroid`: `id`, `body`, `kind`, `region` (`min_m`/`max_m`),
  `duration_s`, `max_speed_m_s`; all sampled simulation nodes must meet speed
  limits over the final interval, and the centroid must remain in the region.
- `bounds_region`: `id`, `body`, `kind`, `region` (`min_m`/`max_m`),
  `duration_s`; the node bounding box must stay inside the region over the final
  interval, with no settling limit.
- `settled_positions`: `id`, `body`, `kind`, `region`, `duration_s: 0.5`,
  `max_node_span_m`, `max_centroid_span_m`. Uses full-window per-node and
  geometric node-centroid bounding-box diagonals, verified against retained
  native arrays and every-step centroid samples. The centroid is not mass-weighted.
  A short run cannot pass; velocity remains diagnostic for this criterion.
  The library's centimetre-scale passive fixtures use 0.001 / 0.0005 m bounds;
  these are not defaults for other scenes. Re-run and independently reload under
  new criteria. This does not waive contact/quality/interaction checks, calibrate
  material, or freeze the formal benchmark protocol.

Any collapsed/inverted element fails the check even if the author omitted a tet
criterion. Failure identifies body, time and measured quantities; the worst
native tet/node is retained where applicable. A simulation cage node below the
ground does not by itself establish contact-surface penetration: inspect the
separate collision bounds and actual native views. Plane checks are measurements,
not diagnoses of contact causes.

Native probes also return `node_motion_windows` for the final half second (or
the available shorter run). These diagnostics locate the largest per-node
bounding-box span, its bounds, and the fastest measured position interval.
Reported velocity, position-derived speed and centroid drift remain separate.
The bounding-box diagonal bounds excursion; it is not distance travelled.
Initial/last/minimum/maximum window arrays are retained in `nodes.npz` using
O(nodes) memory. These fields help local repair; only explicitly selected
`settled_positions` uses displacement for pass/fail. A small centroid drift can
coexist with large local oscillation.

Use `volume` as the construction-plan checker and actual `probe-volume` evidence
for review readiness. Criteria remain development proposals. Passive load/contact
observations do not establish robot squeezing, grasping, tearing, plasticity or
mixed cloth/volume interaction. All such requirements need their own implementation
and checks. Concentrated loads can invert tetrahedra locally and leave persistent
local vibration; do not suppress these failures or call the material calibrated.

Implementation references: [Omni Physics 107.3 Beta deformables](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/deformable_beta.html). The installed schema/helper code is checked when applying the configuration; unsupported attributes fail explicitly.
