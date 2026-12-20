# Embodied Studio Task Input Package

Put `task.yaml` in a ZIP together with the images, videos or attachments it references. Include at least one initial-scene reference. Field values may be written in English or Chinese. A task gives at least an initial-scene image or a video with a chosen frame, a scene description, robot presets, a completion goal, an action budget and the instruction text for the policy.

- `scene.description` can describe the initial state, layout, sizes and appearance in separate paragraphs. `scene.interactions` lists the physical mechanisms that must be built.
- `robots` takes one or two robots. The presets are `arx_x5` and `r1pro`. `active_arms` defaults to `both`.
- `evaluation.rules` can set the division of work, an observation prelude, the action order, retries, resets and early-ending conditions. Custom points go in `evaluation.scoring.description`.
- `evaluation.policy_inputs.instruction` is the task instruction given to the policy as written. Extra images or demonstrations for the MLLM are selected explicitly in `vlm_context`.
- `evaluation.episode.max_action_steps` is the task's shared budget of control steps. Other budgets may be left out. In a cooperative setup, one control interval counts once.

In Studio, choose the ZIP or **Use a server directory** to submit a build. In the CLI, `embodied-studio task request validate --source task.zip` shows the parsed specification. Studio accepts only a Task Input that follows the field specification. Import a saved Full ZIP with **Import Full ZIP**; for evaluation, load a Runtime ZIP with **Choose local Runtime ZIP**.
