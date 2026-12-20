"""Read-only Studio views for retained scenes and unreviewed task drafts.

Displaying the current draft does not create a review, confirm a task, or alter a
failed job.
"""

import json

from embodied_studio.studio.backend.artifacts import authoring_artifacts
from embodied_studio.tasks.core import inventory
from embodied_studio.tasks.execution_budget import task_definition
from embodied_studio.tasks.packages.lifecycle.task_setting import rules_for


def current_draft(service, project, state):
    if not state.get("runtime_present") or state.get("current_review"):
        return None
    runtime = service.workspace(project).root / "runtime"
    try:
        before = inventory(runtime)
        manifest = json.loads((runtime / "task.json").read_text())
        rules = rules_for(runtime)
        budget = task_definition(runtime)
        if inventory(runtime) != before:
            raise ValueError("The draft changed while being read; refresh its view.")
        return {
            "status": "unreviewed_draft",
            "task": {key: manifest.get(key) for key in ("id", "version")},
            "rules": rules,
            "execution_budget": budget,
            "can_save": False,
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "draft_unavailable", "error": str(error), "can_save": False}


def retained_scene_job(service, job):
    """Use only the explicitly resumed job with the exact same selected scene."""
    if job.get("kind") != "authoring" or job.get("state") not in {
        "failed",
        "cancelled",
        "interrupted",
    }:
        return None
    request = job.get("request") or {}
    selection, resume = request.get("task_selection"), request.get("resume")
    if not selection or not resume:
        return None
    for previous in service.studio.store.list_jobs(job["project_id"]):
        result = previous.get("result") or {}
        if (
            previous["id"] != job["id"]
            and previous.get("project_id") == job["project_id"]
            and previous.get("kind") == "authoring"
            and result.get("id") == resume
            and result.get("task_selection") == selection
        ):
            return previous
    return None


def retained_artifacts(service, job, items):
    """Extend only presentation using the validated prior job's original URLs."""
    if any(item["kind"] in {"scene_info", "scene_3d"} for item in items):
        return items
    previous = retained_scene_job(service, job)
    if previous is None:
        return items
    try:
        retained = authoring_artifacts(service, previous)
    except (OSError, ValueError, KeyError):
        return items
    known = {item["url"] for item in items}
    items.extend(
        {**item, "retained_from_job": previous["id"]}
        for item in retained
        if item["kind"] in {"image", "scene_info", "scene_3d"}
        and item.get("role") != "reference"
        and item["url"] not in known
    )
    return items
