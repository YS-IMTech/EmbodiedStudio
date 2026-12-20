# Policy observations and supplementary references

The standard task package selects optional MLLM context in
`evaluation.policy_inputs.vlm_context`. Only `goal_reference_ids` and
`demonstration_reference_ids` enter this supplementary route.
An initial construction reference does not enter policy input merely because
the builder used it.

Before Task Setting, the host copies selected resources into
`runtime/policy_context/` and writes `runtime/policy_context.json`. The fixed
task includes these files. Preparation rejects changes to this host-prepared
selection, and review displays the selected roles and image counts. A relocated
fixed task reads its own retained files without consulting the original build
workspace.

Images are supplied as images. Video references are sampled into eight frames
at uniform interval-bin centers, or one frame when the reference specifies
`frame_time_s`. Both requested and decoded timestamps, the original video,
decoder information and sampling limitations are retained. Audio is excluded.
Sparse samples can miss fast events; this is not continuous video understanding.
There is a maximum of 64 supplementary images per inference request. Oversized
selections fail explicitly rather than silently dropping chosen references.

The MLLM receives labels distinguishing goal and demonstration images from live
state.

## Native MLLM conversations

Every MLLM evaluation, local or remote, from the GUI or CLI and for every model
family, uses the same native conversation method, recorded as `native_session`.

Each policy owner keeps one non-ephemeral native thread. The system prompt
declares the robot tools once, and the reply schema stays fixed for the session.
The first turn sends the authorized task instruction, selected supplementary
context and current sensing; later turns send only new observations and execution
feedback. The runtime retains its own previous answers, so they are not copied
into the next input. Native compaction is allowed and recorded, and selected
reference images are sent again after each compaction; external tools remain
disabled. No successful demonstrations are added unless the task's policy-input
contract selects them.

Each decision message gives the instruction and the env steps remaining, then,
for each robot, its `previous_action` feedback, its measured `state` and its
labelled camera images. `previous_action` has the `tool`, a `status`
(`completed`, `partial`, `refused`, `failed` or `stopped`), a `reason` unless the
action completed, the executed `env_steps` and, when present, `arrival` (each
arm's remaining position and angle offset from its target) and
`gripper_deferred`. `state` names values like the robot's tool arguments: grasp
points, arm joint angles and, for an R1 Pro, base and torso. When nothing moved,
the next message says so and repeats only each robot's `previous_action`, without
new state or images. Complete execution results stay in the episode's
`actions.jsonl`, separate from the model input. Camera labels and their images
stay interleaved in the native input. Both local and remote paths verify an
append-only history by its message count and the stored text of the messages
already sent; the remote wire transports only the new suffix.
A modified or shortened earlier history fails explicitly.

Codex-backed sessions limit the text of one turn to 1 MiB UTF-8. This is neither
a task budget nor a cap on cumulative context. Oversized required sensing is
rejected, not silently truncated. Persistent sessions can have growing API input
token counts, and cache hits are not guaranteed. Per-request actual API usage is
recorded, including any requests made during native compaction. Cache and
reasoning counters are subsets, never extra totals. A locally confirmed
pre-dispatch rejection is retained as a decision failure without inventing an
unknown paid API request.

A lost response acknowledgement reads the same durable response. A restarted
model service delivers only answers it has already cached; it never starts another
model decision or thread and never copies encrypted context to another account.
Ambiguous in-flight outcomes never authorize another inference. Known local input
rejections stop immediately rather than waiting for a response that cannot arrive.
HTTP/SSE retries belong to the native runtime. The adapter submits each decision
once; it does not append the same observation again after a failed native turn.
Default policy settings use `timeout_seconds: null` with durable request recovery:
a 30-second RPC timeout switches to querying the same request, not cancelling or
reissuing inference. Explicit user-configured request deadlines are honored, and
the task wall guard includes model and compaction waiting. An unrecoverable
failed or interrupted native turn with its exact thread and turn identity is
terminal: its durable receipt ends evaluation immediately, retaining reported or
unknown usage. It is never polled until the task deadline. Native model recovery
does not replay a robot action.

`context-input.json` records each delivered suffix and its text/image sizes.
`decision.json` binds the thread, turn, cursor and real token usage. Result files
and the GUI retain the context method and per-request input/output/total usage.

Task Setting records the installed platform sources in `runtime_files` as
provenance. Evaluation loads the installed platform and records its actual model
and connection configuration; task content, required assets, scoring, physics
and budgets remain verified.
