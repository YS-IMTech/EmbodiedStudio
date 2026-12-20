# Fixed scene loading and reset

Native reload/archive/reset/replay covers rigid bodies, articulations,
segmented strands, surface and volume deformables and baked liquid on Isaac Sim
5.1.0.0. It establishes initial-state transport, not complete interaction
coverage, robot integration or task acceptance.

`FrozenPhysicsScene` loads an already configured USD and its adjacent
`physics.yml`. It preserves authored physics and binds exact native component
paths. `FrozenPhysicsTask` mounts that scene into one robot environment.
Evaluation does not call Blender or rebuild task geometry.

| Representation | Initial state restored | Native interface |
|---|---|---|
| Rigid object | World transform and linear/angular velocity | Rigid body tensors |
| Articulation | Floating root, joints, drive targets and actuation forces | Articulation tensors |
| Segmented flexible strand | Each free rigid link; articulated links belong to their articulation | Rigid/articulation tensors |
| Surface deformable | Simulation nodes and velocities | Surface deformable tensors |
| Volume deformable | Simulation nodes, velocities and kinematic target flags | Volume deformable tensors |
| Baked liquid points | Particle positions and velocities at a stopped timeline | USD points and whole-world reinitialization |

Articulation links are excluded from independent rigid reset writes. Native
prim paths, joint names/order and deformable topology arrays must agree
before restoring a retained state. Fixed articulation bases are not teleported.
Array archives use NPZ without pickle and are checked against the configured
USD's prim paths and topology.

Dynamic volume nodes explicitly initialize their target flag to `1` (free)
before capture, following IsaacLab's initialization convention. A zero-filled
uninitialized target buffer must not be replayed: zero means a kinematically
driven node, which would pin nodes to the origin. Archives with pinned flags are
rejected by this dynamic-scene bridge. Surface and volume resets also
reinitialize the native world, because nodal tensor writes alone do not reset
surface solver history or rebuild volume embedded collision/render meshes; the
reset then verifies the saved node state. `restore(restart_liquid=...)` takes the
world owner's restart callback, which surface, volume and liquid scenes require.
Deformable-only restarts preserve GPU tensor mode; particle USD readback is
enabled only for liquid scenes.

Liquid particles do not use the deprecated particle-cloth tensor interface.
The archive stores both the authored particle seed and the state observed after
native initialization. The world owner stops the timeline, restores the seed,
repeats native initialization, and compares the result with the saved initial
state. Restoring an already-initialized particle state before warmup would
advance liquid twice. A liquid archive without its seed is rejected.
GPU readback is enabled after SimulationContext construction; pending native
results are fetched before reading USD points without advancing physics.
The task bridge also restores robot preset state after this restart. Capture
products are rebuilt after every later episode reset, including a soft rigid
reset, so prior renderer history cannot leak into the first restored observation.
The first initialization reuses its newly created products unless the world
was restarted. Product teardown preserves camera prims and sibling products.
A component cannot silently stop the world through its own reset method.

The fixed-task bridge loads the saved scene without layout reconstruction or
settling actions. Robot preset state and camera poses are restored at the episode
boundary. Rendering is checked against the native step counter. Initialization
step indices are recorded separately from executed control actions. The pinned
SimulationManager performs two initialization updates; the retained task state
is the inspected state after those updates. This does not authorize extra
settling actions or changes to user-required initial conditions.

Before consuming camera buffers, the render fence requires the configured
number of observed dispatcher deliveries. Exhausting the render bound with an
available but stalled clock raises an error instead of publishing an unverified
frame. Once a clock is observed, losing it cannot switch the fence to a render
count fallback. These render calls do not advance physics or consume actions.
Environments in which no dispatcher clock is observed use a render-count
fallback; that fallback is not dispatcher-delivery evidence.

## Run the shared reset check

After a successful physics configuration, the Scene Agent can call
`studio_probe_reset`. CLI and Python use the same `NativeRunner` operation:

```sh
embodied-studio task tools --project /path/to/task-workspace native \
  --sim-python /path/to/native-environment/bin/python \
  --native-timeout 300 --gpu 0 \
  probe-reset --candidate-id CONFIGURED_CANDIDATE_ID \
  --steps 120 --dt 0.008333333333333333 \
  --eye 1 -1 1 --target 0 0 0
```

The operation independently loads the selected asset, saves and reloads its
initial-state archive, executes two short episodes separated by reset, and
retains `initial.png`, `before-reset.png`, `after-reset.png`, `final.png`,
per-step state summaries and reset errors. It checks transport of initial state.
For volume bodies it also rejects inversion or collapse during either episode.
It does not qualify interactions, robot reachability, task scoring or policy
performance. Review actual images as well as state errors; particle-state
agreement does not establish correct liquid surface rendering.

## Task code

Generated task classes can subclass
`embodied_studio.simulation.tasks.frozen_task.FrozenPhysicsTask`. The saved task declares
`scene_asset: assets/scene/scene.usdc` in `task.yml`. Its subclass supplies the
instruction, permitted observations, scorer and termination conditions.
`last_reset_report` records reset scope and step accounting for the evaluator.

## Source and verification boundary

The implementation follows the pinned IsaacLab submodule and the installed Omni
Physics tensors 107.3.26 API.
Installed `PhysxParticleAPI.test_particles_save_restore` exercises USD particle
save, reload and timeline-stop restoration. The installed isosurface
save/restore test is skipped upstream, so it is not positive evidence: liquid
reset checks particle state, and the rendered surface needs native images.
Liquid reset does not qualify arbitrary liquids, zero-spill containment,
pouring, or a complete robot task. Required task-specific mechanisms still need
their own checks.
