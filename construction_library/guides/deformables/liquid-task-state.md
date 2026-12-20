# Liquid state in fixed tasks

`read_task_state()["liquid"]` holds the configured baked fluid population alongside
the rigid, joint and deformable state; see [task-state.md](../tasks/task-state.md).
Each fluid entry, keyed by its `/Scene` path, contains copied `positions` and
`velocities` arrays. These arrays are execution-side state for the saved scorer,
not policy observations. Count spilled particles as well as those remaining
inside the source and receiver.

Readback synchronizes already submitted GPU work and updates USD without a new
physics step. The liquid adapter bakes world-coordinate points, and the
fixed-task mount preserves an identity world frame. World-space velocity output
is selected in the launched simulator process. Reset archives preserve the
authored seed and the post-initialization population separately.

This is a common liquid workflow capability, not tied to a particular task. It
does not qualify robot pouring or arbitrary liquid/material combinations.
