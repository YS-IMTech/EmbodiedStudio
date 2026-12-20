"""Explicit VLM-only reference context, separate from construction inputs."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import file_hash, inspect_task, safe_path

CONTEXT_FILE = "policy_context.json"
MAX_IMAGES = 64


def prepare_policy_context(workspace, selection):
    """Materialize only references explicitly selected in the original request.

    Run before Task Setting, so the Agent's tests and later review bind these
    files too. Existing fixed versions and original inputs remain unchanged.
    """
    from embodied_studio.authoring.tools.media import extract_video_frames
    from embodied_studio.tasks.task_request import open_task_request

    request = open_task_request(workspace, selection["id"], selection["digest"])
    from embodied_studio.tasks.input_binding import stage_request

    stage_request(workspace, selection)
    options = request.resolved_spec.get("evaluation", {}).get("policy_inputs", {}).get("vlm_context", {})
    references = {item["id"]: item for item in request.references}
    runtime = safe_path(workspace.root, "runtime")
    runtime.mkdir(exist_ok=True)
    record = {"schema_version": 1, "input_digest": request.digest, "text": "", "media": []}
    selected = [
        (role, name)
        for role, key in (
            ("goal", "goal_reference_ids"),
            ("demonstration", "demonstration_reference_ids"),
        )
        for name in options.get(key, [])
    ]
    existing = runtime / CONTEXT_FILE
    with tempfile.TemporaryDirectory(prefix=".policy-context-", dir=runtime) as temporary:
        staging = Path(temporary)
        for role, name in selected:
            reference = references[name]
            source = safe_path(request.directory, reference["file"])
            relative = f"policy_context/{role}/{name}/source{source.suffix.lower()}"
            retained = safe_path(staging, relative)
            retained.parent.mkdir(parents=True)
            shutil.copyfile(source, retained)
            if file_hash(retained) != reference["sha256"]:
                raise ValueError("Selected policy reference changed during materialization")
            item = {
                "reference_id": name,
                "role": role,
                "kind": reference["kind"],
                "source": relative,
                "source_sha256": reference["sha256"],
                "images": [],
            }
            if reference["kind"] == "image":
                item["images"].append({"file": relative, "sha256": reference["sha256"]})
            else:
                video = extract_video_frames(
                    retained,
                    retained.parent,
                    start=0,
                    end=None,
                    count=8,
                    ffmpeg="ffmpeg",
                    ffprobe="ffprobe",
                    frame_times=[reference["frame_time_s"]] if "frame_time_s" in reference else None,
                )
                item.update(
                    sampling=video["sampling"],
                    audio_used=False,
                    limitations=video["limitations"],
                    duration_s=video["duration_s"],
                    decoder=video["decoder"],
                )
                for frame in video["frames"]:
                    item["images"].append(
                        {
                            "file": str(Path(relative).parent / frame["file"]),
                            "sha256": frame["sha256"],
                            "time_s": frame["pts_time_s"],
                            "requested_time_s": frame["requested_time_s"],
                        }
                    )
            record["media"].append(item)
        validate_context(staging, record)
        for source in staging.rglob("*"):
            if source.is_file():
                target = safe_path(runtime, source.relative_to(staging).as_posix())
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        write_json(existing, record, ensure_ascii=False)
    return record


def validate_context(package, record):
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("text"), str)
        or not isinstance(record.get("media"), list)
        or ("schema_version" in record and (type(record["schema_version"]) is not int or record["schema_version"] != 1))
    ):
        raise ValueError("Invalid explicit policy context")
    private = "input_digest" in record
    count = 0
    for media in record["media"]:
        if (
            not isinstance(media, dict)
            or media.get("role") not in ("goal", "demonstration")
            or media.get("kind") not in ("image", "video")
            or not isinstance(media.get("reference_id"), str)
            or not isinstance(media.get("images"), list)
            or not media["images"]
        ):
            raise ValueError("Declare each selected goal/demonstration and its image representation")
        resources = [(media.get("source"), media.get("source_sha256"))]
        resources.extend((image.get("file"), image.get("sha256")) for image in media["images"])
        for name, expected in resources:
            if not isinstance(name, str) or not name.startswith("policy_context/"):
                raise ValueError("Supplementary images must be retained under policy_context/")
            path = safe_path(Path(package), name)
            if not path.is_file() or path.is_symlink() or (private and file_hash(path) != expected):
                raise ValueError("Policy context resource is missing or changed")
        count += len(media["images"])
    if count > MAX_IMAGES:
        raise ValueError(
            f"MLLM supplementary context supports at most {MAX_IMAGES} images; "
            f"select fewer references or designated video frames"
        )
    return {"media_count": len(record["media"]), "image_count": count, "text_present": bool(record["text"])}


def verify_selected_context(workspace, package):
    """Validate allowed content, not just a claimed input digest and valid images."""
    from embodied_studio.tasks.task_request import open_task_request

    selection_path = workspace.root / "inputs/instruction-selection.json"
    if not selection_path.is_file():
        return None
    selection = json.loads(selection_path.read_text())["selection"]
    request = open_task_request(workspace, selection["id"], selection["digest"])
    record = json.loads((Path(package) / CONTEXT_FILE).read_text())
    validate_context(package, record)
    options = request.resolved_spec.get("evaluation", {}).get("policy_inputs", {}).get("vlm_context", {})
    expected = [
        (role, ref)
        for role, key in (("goal", "goal_reference_ids"), ("demonstration", "demonstration_reference_ids"))
        for ref in options.get(key, [])
    ]
    references = {ref["id"]: ref for ref in request.references}
    actual = [(media["role"], media["reference_id"]) for media in record["media"]]
    if record.get("input_digest") != request.digest or record["text"] != "" or actual != expected:
        raise ValueError("Policy context differs from the selected input's permitted text/media")
    for media in record["media"]:
        reference = references[media["reference_id"]]
        if media["source_sha256"] != reference["sha256"] or media["kind"] != reference["kind"]:
            raise ValueError("Policy reference does not match the selected original")
        if media["kind"] == "image" and any(image["sha256"] != reference["sha256"] for image in media["images"]):
            raise ValueError("Selected image reference was replaced by unrelated pixels")
    return {"status": "passed", "input_digest": request.digest, "permitted_media": actual}


def context_for_policy(package):
    """The saved task's permitted reference parts for the model: text and labelled images."""
    from embodied_studio.policies.decisions.prompt import REFERENCES_HEADER

    if package is None:
        return []
    package = Path(package)
    manifest = inspect_task(package)
    if CONTEXT_FILE not in manifest["files"]:
        return []
    record = json.loads((package / CONTEXT_FILE).read_text())
    summary = validate_context(package, record)
    if not summary["image_count"] and not record["text"]:
        return []
    content = [{"type": "text", "text": REFERENCES_HEADER}]
    if record["text"]:
        content.append({"type": "text", "text": record["text"]})
    for media in record["media"]:
        for frame in media["images"]:
            label = f"{media['role']} reference {media['reference_id']}"
            if "time_s" in frame:
                label += f", source video timestamp {frame['time_s']:.6g} seconds (sampled frame)"
            content.append({"type": "text", "text": label + ":"})
            with Image.open(safe_path(package, frame["file"])) as picture:
                output = io.BytesIO()
                picture.convert("RGB").save(output, format="PNG")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64," + base64.b64encode(output.getvalue()).decode(),
                    },
                }
            )
    return content
