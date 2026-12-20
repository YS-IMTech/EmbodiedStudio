# Planning world for MLLM execution

MLLM evaluation plans robot motion with the robot preset's collision spheres and a basic static
planning world. Planning does not export task meshes, generate native robot sphere covers or freeze
the other robot as an obstacle. These choices govern planning only: native contacts, drives, task
scoring and termination still run during every control action.

## Default planning support

By default the planner uses one static slab, 100 by 100 metres and 10 cm thick, whose top is at
the native static support measured beneath each robot mount. No other scene geometry enters the
planning world, and a mount without such a support fails. The model-facing notes do not claim a
support height.

## Task planning world

An authored `planning_world` does not automatically replace this default.
The execution policy must explicitly set `"use_task_planning_world": true`
to use it. This option is off by default, is not sent to the model, and never
changes native simulation contacts or task scoring. Default evaluations keep
the same preset/static-world method even when the Scene Agent writes extra boxes.

For an explicitly configured different layout, `planning_world` in `task.yml`
uses static world-frame cuboids and spheres. `pose` is
xyz+wxyz in metres, `dims` are full box dimensions, and `radius` is in metres.
For example:

```yaml
planning_world:
  cuboid:
    support:
      dims: [1.2, 0.9, 0.05]
      pose: [0.0, -0.1, 0.74, 1.0, 0.0, 0.0, 0.0]
```

The execution side converts this declaration through the actual mount and
preset frame bias. It replaces the measured support slab without creating
or editing native physics objects. Include only intended fixed surroundings;
movable objects and intended grasp contacts do not become mandatory obstacles.
Do not fill a functional cavity with a box approximation. The declaration
and its limitations belong in the fixed-task review.
In particular, a box touching the robot mount can intersect the preset's
conservative base spheres at every joint pose. A scene loading successfully
does not qualify a custom planning world; check this compatibility before
opting in. The default does not add this additional construction requirement.
