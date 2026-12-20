"""The common task.yaml intake contract for Python, CLI and Studio.

Intake preserves the original YAML and validates the fixed field contract and its files.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
from uuid import uuid4
import zipfile

from PIL import Image
import yaml

from embodied_studio.authoring.tools.media import VIDEO_SUFFIXES
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.tasks.core import content_hash, file_hash, safe_path

TASK_INPUT_REQUIRED = "Upload a Task Input ZIP to start a build"
SNAPSHOT_FORMAT = "embodied-studio/task-input-snapshot-1"
MAX_YAML_BYTES = 512 * 1024
MAX_REFERENCE_BYTES = 64 * 1024 * 1024
MAX_PACKAGE_BYTES = 256 * 1024 * 1024
MAX_PACKAGE_FILES = 1024
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
ARCHIVE_SIZE_MESSAGE = f"Use a task ZIP under {MAX_ARCHIVE_BYTES // (1024 * 1024)} MiB"


def check_archive_size(path):
    """Refuse a task ZIP file larger than ``MAX_ARCHIVE_BYTES`` before it is read."""
    if Path(path).stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(ARCHIVE_SIZE_MESSAGE)


class _UniqueLoader(yaml.SafeLoader):
    """Fail on duplicate keys instead of silently discarding a requirement."""


def _mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("task.yaml mapping keys must be strings")
        if key in result:
            raise ValueError(f"Duplicate task.yaml key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must contain text")
    return value


def _identifier(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError(f"{label} must be a short identifier using letters, digits, underscores, dots or hyphens")
    return value


def _reference_path(root, name):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or PurePosixPath(name).is_absolute()
        or any(part in {"", ".", ".."} for part in name.split("/"))
        or name == "task.yaml"
    ):
        raise ValueError("Reference files must use package-relative paths without traversal")
    cursor = root
    for part in name.split("/"):
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Reference must be a regular package file, not a symlink: {name}")
    if not cursor.is_file() or not 0 < cursor.stat().st_size <= MAX_REFERENCE_BYTES:
        raise ValueError(
            f"Missing, empty or oversized reference file (limit {MAX_REFERENCE_BYTES // (1024 * 1024)} MiB): {name}"
        )
    return cursor


@dataclass(frozen=True)
class TaskRequest:
    directory: Path
    source_text: str
    references: tuple[dict, ...]
    defaults: dict
    files: dict[str, str]
    resolved_spec: dict
    default_sources: dict

    @property
    def digest(self):
        return content_hash({"files": self.files, "defaults": self.defaults})

    def summary(self):
        return {
            "task": self.resolved_spec["task"],
            "digest": self.digest,
            "references": list(self.references),
            "resolved_defaults": self.defaults,
            "files": self.files,
            "status": "input_validated",
            "resolved_task": self.resolved_spec,
            "default_sources": self.default_sources,
            "construction_validation": "not_run",
            "rule_review": "not_reviewed",
        }

    @property
    def appearance_options(self):
        from embodied_studio.authoring.construction.appearance.appearance import AppearanceOptions

        return AppearanceOptions.parse(self.defaults["appearance_refinement"]).document()

    def author_prompt(self):
        spec_note = (
            "Complete resolved task specification (shared with both critics):\n"
            + json.dumps(self.resolved_spec, ensure_ascii=False, indent=2)
            + "\nThe host binds evaluation.policy_inputs.instruction verbatim at Task Setting. "
            "Write plain instruction fields in the draft. Set the runtime manifest ID "
            "to task.id and bind robots[].id and active_arms to the runtime. Use parked: true for the "
            "inactive split ARX arm, and active_arms on the coupled R1 Pro articulation.\n\n"
        )
        from embodied_studio.authoring.construction.completion import COMPLETION_RULE

        return spec_note + (
            "Build this task from the retained standard input package through the normal product workflow. "
            "Read the entire original YAML and the declared supporting attachments. "
            "Preserve all explicit requirements. Distinguish reference observations from "
            "implementation choices. Ask about consequential ambiguity; do not silently finalize draft rules. "
            "Use method knowledge before geometry design, selecting by behavior, structural conditions and "
            "required interactions. A same-name object entry is never required. "
            "Before the first build, record object/part counts, visible silhouette, proportions, openings and "
            "connections using studio_record_reference_structure, then attach them to the later construction "
            "plan. Full physical criteria do not need to be frozen before first geometry exists. The host generates "
            "a matched clay preview for new image-referenced construction. Main structural fidelity is "
            "required even with zero optional refinement rounds; textures cannot replace missing geometry. "
            "Produce real editable Blender sources, native physics, robot configuration and Task Setting; "
            "preserve evidence for review. "
            + COMPLETION_RULE
            + " Successful robot controllers and unrelated precision are not default construction gates either. "
            "Do not infer randomized initialization, extra prohibitions, scoring stages or polishing gates. "
            "Construction references and this authoring conversation are not policy input. "
            "Only explicitly selected supplementary context is eligible for the MLLM policy; otherwise it receives "
            "the frozen instruction and normal live observations. Model waiting must not advance physics.\n\n"
            "The input package owns execution budgets; there is no global action cap. "
            "Copy the resolved max_action_steps, max_simulation_seconds, max_decision_cycles, "
            "episode_wall_time_s and vlm.max_calls "
            "into task.yml evaluation unchanged. Null means unlimited, never substitute a finite "
            "sentinel/default. The runtime owns the independent wall guard from first ready-scene "
            "observation, including model waits; guard expiry must settle the task current valid "
            "score without a new zero-score prohibition. Environment observation remains outside "
            "the manipulation action ledger when the task requests it.\n\n"
            "Resolved fallback values (explicit input takes priority; no rules are approved by intake):\n"
            + json.dumps(self.defaults, ensure_ascii=False, indent=2)
            + "\n\nOriginal task.yaml, retained verbatim:\n"
            + self.source_text
        )


def load_task_request(source: str | Path, *, _assigned_task_id=None) -> TaskRequest:
    """Read a task directory or task.yaml without changing any source file."""
    source = Path(source).absolute()
    path = source / "task.yaml" if source.is_dir() else source
    if path.name != "task.yaml" or path.is_symlink() or not path.is_file():
        raise ValueError("Provide a task directory containing a regular task.yaml")
    root = path.parent.resolve(strict=True)
    if path.stat().st_size > MAX_YAML_BYTES:
        raise ValueError(f"task.yaml exceeds {MAX_YAML_BYTES // 1024} KiB")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
        document = _object(yaml.load(text, Loader=_UniqueLoader), "task.yaml")
        # Reject recursive aliases, non-finite values and YAML-specific objects.
        json.dumps(document, allow_nan=False)
    except (UnicodeError, yaml.YAMLError, TypeError, RecursionError) as exc:
        raise ValueError("Use a finite UTF-8 YAML document with ordinary values") from exc
    from embodied_studio.authoring.construction.appearance.appearance import AppearanceOptions
    from embodied_studio.tasks.optional_budget import episode_limits, positive
    from embodied_studio.tasks.task_input import resolve

    def validate_file(name, field):
        try:
            return _reference_path(root, name)
        except ValueError as exc:
            raise ValueError(f"{field}: {exc}") from exc

    document, default_sources = resolve(
        document,
        text=_text,
        identifier=_identifier,
        positive=positive,
        file_path=validate_file,
        video_suffixes=VIDEO_SUFFIXES,
        task_id=_assigned_task_id,
    )
    robots = document["robots"]
    evaluation = document["evaluation"]
    episode = evaluation["episode"]
    limits = episode_limits(episode, require_actions=True)
    vlm = episode["vlm"]
    files = {"task.yaml": content_hash(raw)}
    records = []
    for reference in document["references"]:
        media = _reference_path(root, reference["file"])
        kind = "video" if media.suffix.lower() in VIDEO_SUFFIXES else "image"
        if kind == "image":
            try:
                with Image.open(media) as image:
                    if image.format not in {"PNG", "JPEG", "WEBP"}:
                        raise ValueError("Use PNG, JPEG or WebP reference images")
                    image.verify()
            except (OSError, SyntaxError) as exc:
                raise ValueError(f"Cannot decode reference image: {reference['file']}") from exc
        if "frame_time_s" in reference:
            time = reference["frame_time_s"]
            if kind != "video" or type(time) not in (int, float) or not math.isfinite(time) or time < 0:
                raise ValueError("frame_time_s must be a nonnegative video timestamp in seconds")
        files[reference["file"]] = file_hash(media)
        records.append({**reference, "kind": kind, "sha256": files[reference["file"]]})
    control_hz = episode["control_frequency_hz"]
    physics_hz = episode["physics_frequency_hz"]
    defaults = {
        **limits,
        "robot_operation_validation": "skipped_unverified",
        "action_budget_unit": "executed_control_actions",
        "control_frequency_hz": control_hz,
        "physics_frequency_hz": physics_hz,
        "physics_dt_seconds": 1 / physics_hz,
        "physics_steps_per_action": round(physics_hz / control_hz),
        "robot_roster": list(robots),
        "vlm": dict(vlm),
        "scoring": evaluation["scoring"],
        "scoring_source": ("binary_default" if "evaluation.scoring" in default_sources else "provided_requires_review"),
        "instruction_source": "provided",
        "randomization": "only_if_explicitly_requested",
        "budget_source": "task_package",
        "appearance_refinement": AppearanceOptions.parse(None).document(),
    }
    if limits["episode_wall_time_s"] is not None:
        defaults["wall_guard_scope"] = "ready_observation_through_termination"
    if len(robots) > 1 or robots[0]["preset"] == "r1pro":
        defaults["grasping"] = "physical"
    if len(robots) == 2:
        defaults["allowed_policy_family"] = "vlm"
    # Retain supplementary notes too: a reference's "read handoff-notes.yaml"
    # must not become a broken pointer or silently lose draft-rule qualifications.
    total_bytes = 0
    file_count = 0
    for attachment in sorted(root.rglob("*")):
        if attachment.is_symlink():
            raise ValueError(f"Task packages cannot contain symlinks: {attachment.relative_to(root)}")
        if attachment.is_dir():
            continue
        if not attachment.is_file() or attachment.stat().st_size > MAX_REFERENCE_BYTES:
            raise ValueError(f"Task attachments must be regular files under {MAX_REFERENCE_BYTES // (1024 * 1024)} MiB")
        total_bytes += attachment.stat().st_size
        file_count += 1
        if total_bytes > MAX_PACKAGE_BYTES or file_count > MAX_PACKAGE_FILES:
            raise ValueError(
                f"Task packages are limited to {MAX_PACKAGE_BYTES // (1024 * 1024)} MiB and {MAX_PACKAGE_FILES} files"
            )
        name = attachment.relative_to(root).as_posix()
        digest = file_hash(attachment)
        if name in files and files[name] != digest:
            raise ValueError("Task input changed while reading; submit a stable package")
        files[name] = digest
    return TaskRequest(root, text, tuple(records), defaults, files, document, default_sources)


def import_task_request(workspace: SceneWorkspace, source: str | Path, *, _assigned_task_id=None) -> dict:
    """Copy a validated package into a content-bound, separately identified input."""
    workspace = SceneWorkspace.open(workspace.root)
    identifier = uuid4().hex
    request = load_task_request(source, _assigned_task_id=_assigned_task_id or identifier)
    parent = safe_path(workspace.root / "inputs", "task-requests")
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".import-", dir=parent) as temporary:
        staging = Path(temporary) / identifier
        staging.mkdir()
        package = staging / "package"
        package.mkdir()
        for name, expected in request.files.items():
            source_path = request.directory / name
            target = safe_path(package, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, target)
            if file_hash(target) != expected:
                raise ValueError("Task input changed while importing; submit a stable package")
        receipt = {
            "format": SNAPSHOT_FORMAT,
            "id": identifier,
            "request": request.summary(),
        }
        if _assigned_task_id is not None:
            receipt["assigned_task_id"] = _assigned_task_id
        (staging / "request.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        staging.rename(parent / identifier)
    return receipt


def import_task_archive(workspace: SceneWorkspace, data: bytes) -> dict:
    """Import a ZIP transport through the same validator as a task directory."""
    workspace = SceneWorkspace.open(workspace.root)
    parent = safe_path(workspace.root / "inputs", "task-requests")
    parent.mkdir(exist_ok=True)
    with task_archive_directory(data, parent) as extracted:
        return import_task_request(workspace, extracted)


@contextmanager
def task_archive_directory(data, parent):
    """Expose a checked ZIP as a temporary task directory for any intake entry point."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_ARCHIVE_BYTES:
        raise ValueError(ARCHIVE_SIZE_MESSAGE)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members, names, total = [], set(), 0
            if len(archive.infolist()) > 2 * MAX_PACKAGE_FILES:
                raise ValueError("Task ZIP has too many entries")
            for entry in archive.infolist():
                name = entry.filename.rstrip("/") if entry.is_dir() else entry.filename
                if (
                    not name
                    or "\\" in name
                    or ":" in name
                    or "\x00" in name
                    or PurePosixPath(name).is_absolute()
                    or any(part in {"", ".", ".."} for part in name.split("/"))
                ):
                    raise ValueError("ZIP entries must use package-relative paths without traversal")
                mode = entry.external_attr >> 16
                if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))):
                    raise ValueError("Task ZIP cannot contain symlinks or special files")
                if name in names:
                    raise ValueError(f"Duplicate ZIP entry: {name}")
                names.add(name)
                if entry.flag_bits & 1:
                    raise ValueError("Task ZIP cannot be encrypted")
                if entry.is_dir() or name.startswith("__MACOSX/") or PurePosixPath(name).name == ".DS_Store":
                    continue
                total += entry.file_size
                if entry.file_size > MAX_REFERENCE_BYTES or total > MAX_PACKAGE_BYTES:
                    raise ValueError("Expanded task ZIP exceeds the package size limit")
                members.append(entry)
                if len(members) > MAX_PACKAGE_FILES:
                    raise ValueError("Task ZIP has too many files")
            with tempfile.TemporaryDirectory(prefix=".upload-", dir=parent) as temporary:
                extracted = Path(temporary)
                for entry in members:
                    target = safe_path(extracted, entry.filename)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as source, target.open("xb") as output:
                        written = 0
                        while chunk := source.read(1024 * 1024):
                            written += len(chunk)
                            if written > MAX_REFERENCE_BYTES:
                                raise ValueError("Expanded ZIP file exceeds the reference size limit")
                            output.write(chunk)
                if not (extracted / "task.yaml").is_file():
                    # Common archive tools wrap the task directory in one folder.
                    children = list(extracted.iterdir())
                    if len(children) != 1 or not children[0].is_dir():
                        raise ValueError("ZIP must contain task.yaml at its root or in one enclosing task folder")
                    extracted = children[0]
                yield extracted
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, FileExistsError) as exc:
        raise ValueError("Invalid or unsupported task ZIP") from exc


def open_task_request(workspace: SceneWorkspace, identifier: str, expected_digest: str | None = None) -> TaskRequest:
    """Verify retained bytes and defaults again before executing queued work."""
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise ValueError("Select a retained task request")
    directory = safe_path(workspace.root / "inputs", f"task-requests/{identifier}")
    receipt = json.loads(safe_path(directory, "request.json").read_text())
    if receipt.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(TASK_INPUT_REQUIRED)
    request = load_task_request(directory / "package", _assigned_task_id=receipt.get("assigned_task_id", identifier))
    summary = receipt.get("request")
    if (
        receipt.get("id") != identifier
        or summary != request.summary()
        or (expected_digest is not None and request.digest != expected_digest)
    ):
        raise ValueError("Retained task input changed after import")
    return request


def require_task_request(workspace, selection):
    """Verify the exact input at any entry to complete construction."""
    if (
        not isinstance(selection, dict)
        or set(selection) != {"id", "digest"}
        or not isinstance(selection["digest"], str)
    ):
        raise ValueError(TASK_INPUT_REQUIRED)
    return open_task_request(workspace, selection["id"], selection["digest"])


def construction_input(workspace, selection=None, *, previous=None):
    """Resume only the same validated input; a different input starts a new build.

    ``previous`` is the retained request of the authoring run being continued; the caller
    that read it has checked the run id.
    """
    if previous:
        if selection is not None and selection != previous.get("task_request"):
            raise ValueError(TASK_INPUT_REQUIRED)
        selection = previous.get("task_request")
    return selection, require_task_request(workspace, selection)


def selected_task_input(workspace):
    """Read the host's staged construction input before preparing or saving a task."""
    path = workspace.root / "inputs" / "instruction-selection.json"
    if not path.is_file():
        raise ValueError(TASK_INPUT_REQUIRED)
    return require_task_request(workspace, json.loads(path.read_text()).get("selection"))


def request_references(workspace: SceneWorkspace, request: TaskRequest) -> dict:
    """Provide construction images with original roles; never a policy payload."""
    from embodied_studio.authoring.tools.media import retain_reference, select_references

    inputs = workspace.root / "inputs"
    prefix = request.directory.relative_to(inputs).as_posix()
    selected = {
        "files": {f"{prefix}/{name}": digest for name, digest in request.files.items()},
        "images": {},
        "records": [],
    }
    for reference in request.references:
        name = f"{prefix}/{reference['file']}"
        record = {**reference, "name": reference["id"], "file": name}
        if reference["kind"] == "video":
            video = retain_reference(
                workspace,
                Path(reference["file"]).name,
                (inputs / name).read_bytes(),
                frame_times=[reference["frame_time_s"]] if "frame_time_s" in reference else None,
                max_bytes=MAX_REFERENCE_BYTES,
            )
            record.update(video)
            retained = select_references(workspace, [video["file"]])
            selected["files"].update(retained["files"])
            selected["images"].update(retained["images"])
        else:
            selected["images"][name] = reference["sha256"]
        selected["records"].append(record)
    return selected
