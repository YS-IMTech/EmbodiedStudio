# Experimental finite-force liquid transfer

Use `studio_configure_actuated_liquid`, `studio_probe_actuated_liquid` and
`studio_check_actuated_liquid` for a Blender-authored rigid mechanism interacting
with the experimental PBD liquid. This extends the passive liquid method with
finite-force joint drive targets; it does not teleport the container or the
particles. The library method `recipe.actuated_liquid` retains the example,
proposed criteria and limits.

## Configuration and execution

The explicit configuration combines the rigid fields, `liquid` from
[liquid authoring](liquid-authoring.md), and `articulations` / `joints` from
[mechanism authoring](../physics/mechanism-authoring.md). Set `adapter: actuated_liquid` and
`experimental: true`. Rigid physics is applied once. Particle sampling and
material limitations follow liquid authoring. Author a separate fill mesh in
Blender; never put it inside a rigid-body hierarchy or replace it with animated
geometry.

The probe takes `candidate_id`, `plan`, `dt`, `eye`, and `target`. The plan is JSON
with `schema_version: 1`, explicit finite-force joint `phases`, and named
world-space `regions`. Phase targets use metres or radians. Durations must be
integer multiples of `dt`; all native steps and phase images are retained.
Choose regions that distinguish the initial contents, receiving container and
surroundings. A large region encompassing both containers does not demonstrate
transfer. Regions are measurement bounds, not collision or containment surfaces.

The same particle population is retained through all phases. Spilled particles
remain visible in counts, bounds and witnesses. Actual joint positions and
velocities are recorded alongside liquid measurements. Rendering does not advance
physics. There are no joint-state, body-pose or particle writes after reset.
The command tensors follow their actual native backend device. Moving rigid links
use IsaacLab's Fabric rendering update, while particle measurements use explicit
USD readback. A world-fixed mount joint can conflict with a positive support rest
gap; retest these settings for each new mounting geometry.

## Explicit criteria

Use the construction-plan checker `actuated_liquid`. Criteria have:

- `schema_version: 1`.
- `liquid_checks`: the liquid checks for retained fractions, displacement
  and floor clearance.
- `joint_checks`: the mechanism's measured phase-end joint checks.
- `phase_checks`: nonempty records with `id`, `phase`, `region`,
  `minimum_fraction`, `maximum_fraction`, and `duration_s`.

Every phase check covers the final requested interval of that phase. Short
observations fail. Joint tracking cannot substitute for liquid transfer, and
final receiver occupancy cannot substitute for verifying initial retention or
unwanted early spill. Choose meaningful requirements before running, inspect
actual phase views and keep failed attempts. Counts approximate liquid amount;
these tools do not calibrate water, prove arbitrary contact surfaces watertight,
or qualify robot pouring or an official benchmark.
