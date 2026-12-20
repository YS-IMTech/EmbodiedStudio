# Experimental liquid authoring

This tool uses the installed PhysX 107.3 GPU PBD liquid implementation in
Isaac Sim 5.1. It is an explicit development route, not a calibrated water model
or an approved production protocol. Blender supplies the vessel geometry, main
appearance and a closed, oriented, triangulated fill mesh defining initial liquid
volume. Shape, materials and textures remain input-specific.

Use the normal rigid physics JSON fields for surroundings, then add:

```json
{
  "adapter": "pbd_liquid",
  "experimental": true,
  "liquid": {
    "source_mesh": "/Scene/FluidSeed/FluidSeedMesh",
    "material": {
      "density_kg_m3": 1000,
      "friction": 0.2,
      "damping": 0,
      "viscosity": 1,
      "vorticity_confinement": 0,
      "surface_tension": 0,
      "cohesion": 0,
      "adhesion": 0
    },
    "sampling": {
      "distance_m": 0.007128,
      "max_particles": 50000
    },
    "system": {
      "contact_offset_m": 0.006,
      "rest_offset_m": 0.003,
      "particle_contact_offset_m": 0.006,
      "solid_rest_offset_m": 0.00594,
      "fluid_rest_offset_m": 0.003564,
      "position_iterations": 16,
      "max_neighborhood": 96,
      "max_velocity_m_s": 10,
      "enable_ccd": false
    },
    "isosurface": {
      "grid_spacing_m": 0.003564,
      "surface_distance_m": 0.0057024,
      "max_vertices": 200000,
      "max_triangles": 400000,
      "max_subgrids": 2048
    }
  }
}
```

These are the example values from `recipe.pbd_liquid`, not universal
defaults. Density uses kg/m³ and distances use metres. The remaining PBD material
coefficients are solver parameters, not direct substitutes for a measured fluid's
SI viscosity or surface tension. Select resolution and solver values for the
requested scale and validate them. Hitting the sampling capacity fails rather
than silently truncating the requested volume. Isosurface capacities govern
visual reconstruction, not particle conservation.

`studio_configure_liquid(build_id, config)` samples the exact retained Blender
mesh and saves fixed particles into a new USD candidate. The initial fill mesh is
hidden after sampler cleanup; it must not remain visible as a floating duplicate.
The candidate keeps explicit configuration and copied texture dependencies.
Evaluation/reload does not resample. `studio_probe_liquid(candidate_id, plan,
steps, dt, eye, target)` independently opens this asset and records passive
physics. `plan` names world-space measurement boxes in JSON relative to `authoring/`:

```json
{"schema_version": 1, "regions": {
  "basin": {"min_m": [-0.15, -0.15, 0.03], "max_m": [0.15, 0.15, 0.18]},
  "source": {"min_m": [-0.061, -0.061, 0.259], "max_m": [0.061, 0.061, 0.381]}
}}
```

Derive these bounds from the actual scene; a bounding box must not count particles
inside a vessel's solid wall or outside its true cavity as delivered material.
Only use box occupancy where it accurately represents the required region.
Curved/concave receivers need appropriate additional geometry-aware checks before
functional acceptance. This tool does not supply those checks.

The probe records every step's total count, region counts, bounds, centroid,
velocity and localized witnesses, plus initial/final arrays and native images.
Spilled particles are retained, including particles outside the visible workspace.
GPU readback is explicitly enabled; rendering does not advance physics. There are
no particle/object-state writes after reset.

`studio_check_liquid(probe_id, criteria)` accepts `schema_version: 1` and `checks`:

- `region_fraction`: `id`, `kind`, `region`, `minimum_fraction`,
  `maximum_fraction`, `duration_s`. Tests the final interval, with inclusive box
  boundaries and the fixed total particle count as denominator.
- `displacement`: `id`, `kind`, `minimum_m`. Measures initial-to-final centroid
  displacement. This alone does not prove useful transfer or containment.
- `minimum_z`: `id`, `kind`, `plane_z_m`, `tolerance_m`. Reports the lowest
  observed particle relative to a reference plane; it does not diagnose why a
  particle arrived there.

Counts are proportional to approximate liquid amount only for this uniform-mass
particle set. The native mass estimate is `8 × fluid_rest_offset³ × density` per
particle. A count-conserving trajectory can still spill; conservation is not task
success. Criteria remain proposals and must match user requirements.

CLI uses `native configure-liquid`, `native probe-liquid` and `check-liquid`;
the probe takes `--plan`, `--steps`, `--dt`, `--eye` and `--target`. Construction
plans select the `liquid` checker and actual `probe-liquid` evidence.

This tool's boundaries: one liquid, passive rigid surroundings, no mixing, phase
change, controlled container motion, robot pouring or fluid/deformable coupling
qualification. Independent loading and passive motion are necessary integration
evidence, not a complete fluid-transfer task. A saved task's scorer reads the
fluid state described in [liquid task state](liquid-task-state.md).

Reference: [Omni Physics 107.3 particle documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/particles/particles.html).
