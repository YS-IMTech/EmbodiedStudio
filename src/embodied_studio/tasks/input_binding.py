"""Bind the current Task Input to a draft before qualification."""

from __future__ import annotations

from contextlib import contextmanager
import json

from embodied_studio.tasks.task_request import selected_task_input


def stage_request(workspace, selection):
    """Host-owned selection for a plain Task Input instruction."""
    path = workspace.root / "inputs" / "instruction-selection.json"
    document = {"selection": selection}
    try:
        if json.loads(path.read_text()) == document:
            return  # Preserve the exact input already captured by a scene build.
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")


def restore_task_input(workspace, editable_root, task_id):
    """Select the Task Input included in an editable Full package."""
    from embodied_studio.tasks.task_request import import_task_request, load_task_request

    source = editable_root / "task-input"
    if not (source / "task.yaml").is_file():
        return False
    request = load_task_request(source, _assigned_task_id=task_id)
    if request.resolved_spec["task"]["id"] != task_id:
        raise ValueError("The Full package's Task Input must describe the same task")
    receipt = import_task_request(workspace, source, _assigned_task_id=task_id)
    stage_request(workspace, {"id": receipt["id"], "digest": receipt["request"]["digest"]})
    return True


@contextmanager
def validated_task_input_revision(workspace, proposal):
    """Read the Author's YAML against the original retained reference files."""
    from pathlib import Path
    import shutil
    import tempfile

    from embodied_studio.tasks.core import safe_path
    from embodied_studio.tasks.task_request import MAX_YAML_BYTES, load_task_request

    original = selected_task_input(workspace)
    path = safe_path(workspace.root, proposal)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Write the proposed Task Input to {proposal} before requesting review")
    if not 0 < path.stat().st_size <= MAX_YAML_BYTES:
        raise ValueError("Proposed task.yaml is empty or oversized")
    with tempfile.TemporaryDirectory(prefix=".input-revision-", dir=workspace.root / "scratch") as temp:
        directory = Path(temp)
        for name in original.files:
            if name == "task.yaml":
                continue
            target = safe_path(directory, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_path(original.directory, name), target)
        shutil.copyfile(path, directory / "task.yaml")
        revised = load_task_request(directory, _assigned_task_id=original.resolved_spec["task"]["id"])
        compare_task_input_revision(original, revised)
        yield revised


def stage_task_input_revision(workspace, proposal):
    """Retain exactly the validated input for preparation and export."""
    from embodied_studio.tasks.task_request import import_task_request

    with validated_task_input_revision(workspace, proposal) as revised:
        receipt = import_task_request(
            workspace, revised.directory, _assigned_task_id=revised.resolved_spec["task"]["id"]
        )
    return {"id": receipt["id"], "digest": receipt["request"]["digest"]}


def compare_task_input_revision(original, revised):
    """Retain the existing resource / embodiment contract during a text edit."""
    before, after = original.resolved_spec, revised.resolved_spec
    if after["task"]["id"] != before["task"]["id"]:
        raise ValueError("Keep the task ID in the revised Task Input")
    if after.get("robots") != before.get("robots"):
        raise ValueError("Task Input revision must preserve the robot configuration")
    if (
        after.get("references") != before.get("references")
        or after.get("attachments") != before.get("attachments")
        or {k: v for k, v in revised.files.items() if k != "task.yaml"}
        != {k: v for k, v in original.files.items() if k != "task.yaml"}
    ):
        raise ValueError("Task Input revision must preserve the reference and attachment files")
    if after["evaluation"]["policy_inputs"].get("vlm_context") != before["evaluation"]["policy_inputs"].get(
        "vlm_context"
    ):
        raise ValueError("Task Input revision must preserve policy reference permissions")


def bind_runtime_draft(workspace, source, *, request=None):
    """Bind the validated plain instruction at the Task Setting boundary."""
    if not (workspace.root / "inputs" / "instruction-selection.json").is_file():
        return None  # Standalone developer rule checks do not create a review.
    return _bind_plain_runtime_instruction(source, request or selected_task_input(workspace))


def _bind_plain_runtime_instruction(source, request):
    """Keep the policy input and readable Task Setting in sync from one source."""
    import yaml

    instruction = request.resolved_spec["evaluation"]["policy_inputs"]["instruction"]
    config_path = source / "task.yml"
    config = yaml.safe_load(config_path.read_text())
    evaluation = config.setdefault("evaluation", {})
    inputs = evaluation.setdefault("policy_inputs", {})
    if evaluation.get("instruction") != instruction or inputs.get("instruction") != instruction:
        evaluation["instruction"] = instruction
        inputs["instruction"] = instruction
        config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    rules_path = source / "rules.json"
    rules = json.loads(rules_path.read_text())
    if rules.get("instruction") != instruction:
        rules["instruction"] = instruction
        rules_path.write_text(json.dumps(rules, ensure_ascii=False, indent=2) + "\n")
    return instruction
