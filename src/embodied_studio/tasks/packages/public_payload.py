"""Create the runtime payload delivered to users from a workspace snapshot."""

import json
from pathlib import Path
import shutil

from embodied_studio.tasks.core import inspect_task, save_task

WORKSPACE_RECORDS = frozenset({"construction.json"})


def portable_policy_context(document):
    """Keep the strategy's content and references, excluding the authoring receipt."""
    if not document["text"] and not document["media"]:
        return None
    return {
        "text": document["text"],
        "media": [
            {
                **{key: media[key] for key in ("reference_id", "role", "kind", "source")},
                "images": [
                    {key: frame[key] for key in ("file", "time_s") if key in frame} for frame in media["images"]
                ],
            }
            for media in document["media"]
        ],
    }


def stage_public_task(source, destination):
    """Reuse a portable manifest exactly; prepare a clean copy of a work snapshot."""
    source, destination = Path(source), Path(destination)
    manifest = inspect_task(source)
    if isinstance(json.loads((source / "task.json").read_text())["files"], list) and not (
        set(manifest["files"]) & WORKSPACE_RECORDS
    ):
        shutil.copytree(source, destination)
        return inspect_task(destination)
    return save_task(source, destination)
