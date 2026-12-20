# Examples

- **[`r02/`](r02/)**: the task input of R02 · Sliding Number Puzzle, a `task.yaml` and one reference image. Check and
  build it from the CLI:

  ```bash
  embodied-studio task request validate --source examples/r02
  embodied-studio task build --project <project-id> --profiles deploy/profiles.json --source examples/r02 \
    --connection chatgpt --model gpt/gpt-6-astra --effort high
  ```

  In Studio, choose a ZIP of the folder as the Task Input ZIP: `(cd examples/r02 && python3 -m zipfile -c ../../R02.zip task.yaml references)`.

- **[`template/`](template/)**: a task input to start your own task. Fill in `task.yaml` and add your reference
  images ([field reference](../docs/workflow/specify.html#field-reference)).
- **[`authoring-settings.json`](authoring-settings.json)**: the `authoring` part of a deployment profile
  (`deploy/profiles.json`): the authoring agent's client, model, thinking effort and connection, and the tools a
  build uses. `scripts/start_studio.sh` writes it on its first run; this file shows the fields.

The 40 RoboCha-40 tasks are installed with `bash scripts/download_robocha40.sh`
([RoboCha-40](../docs/robocha-40.html)).
