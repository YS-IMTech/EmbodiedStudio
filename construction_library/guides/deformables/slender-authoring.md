# Experimental flexible strands

`segmented_flexible` represents an open strand using Blender-authored rigid
segments joined by finite D6 angular springs. It is a development option for
slender flexible objects, not a selected production rope representation or a
calibrated continuum rod. Passive draping does not establish grasping, threading,
knots, tensile stretch, breakage or combined cloth contact.

Make geometry, color and layout for the current input. The example capsules are
optional. Apply Blender scale; give each movable segment its own body and one
convex-hull mesh collider. Segment length, radius, collision offsets and gaps must
suit the requested interactions. Coarse segments cannot resolve fine threading.
Keep support geometry explicit. No segment is fixed to the world by this adapter.

Use the rigid physics JSON fields for masses, surrounding bodies, materials and
colliders. Add:

```json
{
  "adapter": "segmented_flexible",
  "experimental": true,
  "flexible_chains": {
    "cord": {
      "links": ["/Scene/Link0", "/Scene/Link1"],
      "joints": [
        {
          "path": "/Scene/Joints/Connection0",
          "position0_m": [0.01, 0, 0],
          "position1_m": [-0.01, 0, 0],
          "rotation0_wxyz": [1, 0, 0, 0],
          "rotation1_wxyz": [1, 0, 0, 0]
        }
      ],
      "angular_limits_rad": [0, 1.7453292519943295, 1.7453292519943295],
      "stiffness_nm_rad": [0, 0.001, 0.001],
      "damping_nms_rad": [0, 0.0001, 0.0001],
      "max_torque_nm": [0.02, 0.02, 0.02],
      "linear_damping_per_s": 0.02,
      "angular_damping_per_s": 0.1
    }
  }
}
```

These numbers illustrate units and fields, not universal physical defaults.
There must be one joint for each consecutive pair in `links`. Local joint frames
must coincide in the authored world pose; the tool rejects a gap or frame mismatch
instead of allowing the solver to snap an inconsistent assembly together. A zero
angular limit locks that axis. Other limits are symmetric around the authored
joint frame. Drives resist rotation with explicit finite torque; no target is
changed during a passive probe. Angular gains are converted from SI to USD's
degree convention. Adjacent collisions are disabled; nonadjacent contacts remain
active. A curved initial strand can use per-joint local frames.
When both swing axes are enabled, Y/Z stiffness, damping and torque limits must
match. This follows the installed D6 drive constraint; unsupported anisotropic
swing drives are rejected. See the [107.3 joint documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/joints.html).

Call `studio_configure_slender(build_id, config)`, then
`studio_probe_slender(candidate_id, steps, dt, eye, target)` and
`studio_check_slender(probe_id, criteria)`. CLI operations are
`native configure-slender`, `native probe-slender`, and `check-slender`.
Configuration/criteria paths are relative to the project's `authoring/`.
The `slender` construction-plan checker uses these same retained observations.

Probes independently load saved assets, sample every physics step and retain
actual initial/final views. Results include each body's position, **xyzw**
quaternion, linear/angular velocity; joint anchors and frame-angle witnesses;
and convex segment geometry bounds transformed by native poses. Bounds exclude
contact/rest offsets. There are no pose writes, anchor attachments or hidden
completions. Static springs are part of the declared representation.

Criteria use `schema_version: 1` and a nonempty `checks` array. Every check has
`id`, `chain`, `kind`, with the additional fields below:

| Kind | Fields and measurement |
| --- | --- |
| `joint_gap` | `max_gap_m`; worst world-anchor separation over every step |
| `frame_bend` | `min_angle_rad`, `max_angle_rad`; largest final relative joint-frame angle |
| `minimum_z` | `plane_z_m`, `tolerance_m`; minimum segment geometry height over every step |
| `link_region` | `link`, `region` with `min_m`/`max_m`, `duration_s`; complete segment bounds inside the box for the final interval |
| `settled` | `duration_s`, `max_linear_speed_m_s`, `max_angular_speed_rad_s`; every link meets both bounds for the final interval |
| `passage` | `pose` (XYZ/WXYZ), `half_extent_m` (two in-plane half extents), `direction` (+1/-1), `minimum_fraction`; persistent segment collision vertices cross the aperture and remain downstream |

The checker recomputes joint gaps and bending from retained body poses. It does
not trust author-written connectivity summaries. Insufficient duration, missing
steps, invalid states and native-clock mismatches cannot pass. A reported pass
only covers the proposed checks: geometry height is not a diagnosis of contact
forces, and frame bending is not a strain/material measurement. Preserve failed
attempts and recheck input-specific geometry and interacting objects.

Passage checks reconstruct every retained convex segment vertex from its native
pose at each sample. They require all vertices initially upstream, count each
vertex once and reject crossings outside the declared aperture. The aperture's
local Z axis is its normal. Only a complete trajectory is supported; phase-local
passage requests are rejected. Linear crossings between samples are not
continuous collision detection or proof that the declared aperture matches the
physical opening. Inspect the actual Blender/native collider geometry and retain
views. A narrow opening that intersects a segment cannot be replaced by a
center-point-only pass.
