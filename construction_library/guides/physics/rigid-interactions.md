# Rigid payload interaction development

Construction uses [functional readiness](../tasks/construction-continuation.md); its
[functional check rules](../tasks/construction-continuation.md#functional-check-rules)
give the phases, windows, speed and force limits and telemetry of the checks below.

Use `configure-mechanism` and `probe-mechanism` for explicit finite-force fixture
motion. Optionally add `rigid_observations` to the phase plan:

```json
{
  "free_bodies": ["/Scene/Payload"],
  "contact_pairs": {
    "left": ["/Scene/LeftJaw", "/Scene/Payload"],
    "right": ["/Scene/RightJaw", "/Scene/Payload"]
  }
}
```

Each payload must be an actual dynamic rigid body with no joint connection to any
body or world. The worker verifies this, retains actual cooked collision vertices
in its local frame, records its native pose/velocity each step, and recomputes its
world collision bounds. The mechanism phase plan controls only finite-force drives.
No object teleportation or temporary attachment is allowed.

Contact pairs resolve to exactly one configured sensor body and one filter body.
The native tensor interface reports the pair's normal force vector with impulse
converted using the actual physical timestep. Opposing contacts on the same pair
can cancel. A nonzero force alone does not prove a stable grasp or no penetration.
See the [PhysX 107.3 tensor API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html).

The observation plan also supports `free_bodies: []` when at least one contact
pair is present. This is useful for rigid pressure actuators in
[mixed deformable contact probes](contact-authoring.md). Their `rigid_checks`
can omit payload checks while requiring joint motion and measured pair forces.
The standalone rigid-payload checker below still requires a free payload.

`studio_check_rigid_interaction` / `check-rigid-interaction` combine:

- `schema_version: 1`.
- Nonempty `joint_checks`, using the mechanism check contract.
- Nonempty `body_checks`, each with unique `id`, `body`, `kind` and `phase`
  (an index or `"final"`).
- `contact_checks`, optionally empty; each has `id`, `pair`, `phase` and `duration_s`,
  plus optional `minimum_force_n`, `maximum_force_n` and `aggregation`.

Body check kinds:

| Kind | Additional fields | Actual measurement |
|---|---|---|
| `region` | `region: {min_m, max_m}`, `duration_s` | All collision vertices remain inside the world box over the phase's final duration |
| `minimum_z` | `plane_z_m`, `tolerance_m` | Lowest collision vertex over every sample of the selected phase |
| `displacement` | `minimum_m` | Payload origin movement from initial state to the selected phase endpoint |

Check IDs must be unique across components. Retain failed diagnostic results;
construction plans select the necessary functional gates and permit
evidence-backed method correction.
`checker: rigid_interaction` binds these observations to delivery and reload.

For a lift/hold/release exercise, verify actual jaw motion, two-sided contact and
payload clearance while lifted, then near-zero pair forces plus payload return to
a real receiver/support after opening. Region choices must describe the requested
geometry. A broad region covering the entire scene does not demonstrate transfer.
These observations are fixture evidence, not robot-policy or formal acceptance.
