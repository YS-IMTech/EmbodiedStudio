# Saved initial motion

Dynamic rigid-body records accept two optional vectors in `physics.yml`:

```json
{
  "bodies": {
    "/Scene/Ball": {
      "mass_kg": 0.05,
      "position_iterations": 16,
      "velocity_iterations": 4,
      "enable_ccd": false,
      "initial_linear_velocity_m_s": [0.1, 0, 0],
      "initial_angular_velocity_rad_s": [0, 4, 0]
    }
  }
}
```

The vectors have three finite components. Omission means zero. The example is
illustrative: a task's geometry, contact model and intended initial condition
determine its actual values. These are implementation settings, not required
fields in the user's task request.

The adapter authors velocity once. Physics determines subsequent motion; the
runtime does not replay a path or reapply velocity during policy execution.
The tensor reset archive captures and restores native pose and velocity at
episode boundaries. Independent task reload must reproduce the saved initial
condition, including any documented preparation before the action budget starts.

Input uses metres/second and radians/second. `UsdPhysicsRigidBodyAPI` stores linear
velocity in stage distance/second and angular velocity in degrees/second, in the
same space as the rigid body's transform. The adapter requires metre stages and
converts the angular vector at authoring. Native tensor state remains in its
documented native units.

Source: [UsdPhysicsRigidBodyAPI](https://openusd.org/release/api/class_usd_physics_rigid_body_a_p_i.html)
(`GetVelocityAttr`, `GetAngularVelocityAttr`). The implementation targets the
project's pinned Isaac Sim 5.1 runtime. Configuration validation alone is not
evidence of rolling or grasping; that needs native motion and reset checks.
