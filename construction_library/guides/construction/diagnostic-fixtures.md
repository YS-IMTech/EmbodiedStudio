# Temporary diagnostic fixtures

Physical interaction checks may need a finite-force test gripper, pusher or
folding device, because robot operation is not validated during construction
(`skipped_unverified`). Test equipment must not become part of the saved scene,
replace its payload or count as robot operation validation.

Build the equipment separately with Blender and configure it as `jointed_rigid`
in the same workspace. Its dynamic bodies must all belong to its own jointed
equipment; it cannot contain a substitute free payload. Keep all original build
source files unchanged. Use different script/config filenames for the fixture.

Keep the equipment as simple as the required observation permits. Internal
actuator/carriage links may be rigid Xforms without colliders, with explicit
`mass_properties` as described in [mechanism authoring](../physics/mechanism-authoring.md).
This avoids requiring physical carriage shapes merely to satisfy the adapter.
Use colliders on the actual contact fingers, pushers and support surfaces.
Do not remove task-object collision or a contact surface needed to demonstrate
the requested interaction. Non-contact links still have positive mass and
inertia and use the same finite-force joints; they do not pin or teleport a payload.
If test equipment obstructs itself, simplify that equipment before modifying
the task scene or constructing an elaborate replacement robot.

Add `diagnostic_fixture_candidate_id` to an ordinary mechanism/contact plan:

```json
{
  "schema_version": 1,
  "diagnostic_fixture_candidate_id": "RETAINED_FIXTURE_CONFIGURE_ID",
  "phases": [
    {"duration_s": 0.5, "targets": {}}
  ],
  "rigid_observations": {
    "free_bodies": ["/Scene/ActualPayload"],
    "contact_pairs": {
      "jaw_contact": ["/Scene/DiagnosticFixture/Jaw", "/Scene/ActualPayload"]
    }
  }
}
```

Pass the **original scene candidate** to `studio_probe_mechanism` for a rigid
scene or `studio_probe_contact` for a surface/volume/contact scene. The host
retains both input candidates and places the equipment under
`/Scene/DiagnosticFixture` in a new diagnostic USD layer. Equipment joint paths
and observed equipment body paths in the plan/criteria use that prefix. Original
scene paths remain unchanged. A contact plan also needs its normal node selections.
Drive only explicit finite-force joints; do not write payload poses or attach it.

Original and fixture joint leaf names must be distinct. Author the fixture in
the original scene's metre scale and world layout; the composition adds no
placement transform or parameter scaling. The original geometry, collision,
mass, material bindings and joints are retained through the original layer.
The fixture cannot author a second physics scene or occupy an existing namespace.

Check actual original-payload motion, both grasp contacts where required,
withdrawal/release and support. An actuator reaching a target alone is insufficient.
Use original-scene images, such as its reset probe, for the delivery appearance
review. The saved candidate contains only the original asset. Diagnostic layers,
fixture hashes, plans, trajectories and images remain separate validation evidence.

This additive composition covers rigid, articulated, surface, volume and mixed
surface/volume contact scenes. It does not add equipment to particle liquids or
standalone segmented-chain scenes; liquid and strand methods use their own
explicitly scoped checks. A successful diagnostic does not certify robot reach,
arbitrary object variants or a full task.
