"""Authoring-job artifacts: stable links to job-owned files, receipt lookup, and the list the Build view shows."""

from functools import partial
import json
from pathlib import Path
import re
from urllib.parse import quote

from embodied_studio.authoring.checks.checkers import result_key
from embodied_studio.authoring.checks.rule_checks import inspect_rule_check
from embodied_studio.authoring.construction.blender.blender import inspect_build
from embodied_studio.authoring.tools.native import (
    OPERATIONS,
    evidence_name,
    identity,
    inspect_native,
    inspect_native_failure,
)
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.tasks.core import file_hash, safe_path
from embodied_studio.tasks.packages.lifecycle.task_setting import scene_selection

# The label of each physical check kind, in the order the Build view lists them.
CHECK_LABELS = {
    "rigid_interaction": "Rigid interaction check",
    "robot": "Robot check",
    "contact": "Contact check",
    "actuated_liquid": "Actuated liquid check",
    "slender": "Strand check",
    "volume": "Volume check",
    "liquid": "Liquid check",
    "mechanism": "Mechanism check",
    "surface": "Surface check",
    "motion": "Motion check",
}
# The report statuses of successful IsaacLab operations.
_SUCCESSES = {operation.success for operation in OPERATIONS.values()}


def artifact_url(job_id, path, roots):
    # A link names the file by its place under the job's roots, so a new build never moves earlier links.
    path = Path(path)
    for index, root in enumerate(roots):
        if path.is_relative_to(root):
            key = f"{index}/{path.relative_to(root).as_posix()}"
            return f"/api/jobs/{job_id}/artifacts/{quote(key, safe='')}"
    raise ValueError("Artifact is outside the job's folders")


def inspect_authoring_receipt(workspace, project, job_id, relative, inspect):
    """Resolve an attributed receipt across this job's retained rollback roots.

    Rollback copies the author chain back to scene/ but retains rejected checks
    in the old workspace. Keep receipt validation intact in its original root.
    Never search other jobs/projects or substitute an unvalidated file.
    """

    def read(owner):
        path = safe_path(owner.root, relative)
        if any(
            part.is_symlink()
            for part in (path, *path.parents)
            if part != owner.root and part.is_relative_to(owner.root)
        ):
            raise ValueError("Artifact receipt must not use a symlink")
        return owner, inspect(owner)

    try:
        return read(workspace)
    except FileNotFoundError:
        pass
    directory = safe_path(project, f"reviews/.quality/{identity(job_id)}")
    if directory.is_symlink():
        raise ValueError("Artifact quality directory must not be a symlink")
    if directory.is_dir():
        for path in sorted(directory.iterdir()):
            if not re.fullmatch(r"retained-attempt-[a-f0-9]{32}", path.name):
                continue
            safe_path(project, path.relative_to(project).as_posix())
            if path.is_symlink():
                raise ValueError("Retained artifact workspace must not be a symlink")
            if not (path / relative).exists():
                continue
            try:
                return read(SceneWorkspace.open(path))
            except FileNotFoundError:
                continue
    raise FileNotFoundError(f"Retained artifact receipt is unavailable: {relative}")


def authoring_artifacts(service, job):
    """The files an authoring job shows, each with a stable URL; a missing file stays listed as unavailable."""
    workspace = service.workspace(job["project_id"])
    project = service.studio.project_directory(job["project_id"])
    parent = workspace.root.parent
    lifecycle_path = parent / "lifecycle.json"
    if lifecycle_path.exists():
        archived = json.loads(lifecycle_path.read_text()).get("job_workspaces", {}).get(job["id"])
        if archived:
            workspace = SceneWorkspace.open(safe_path(parent, archived))
    retained, runtime_checks, author_ids, latest_author = _retained_reports(service.studio.store, job)
    selected_build = _selected_build(workspace, job, retained)
    artifacts = []
    receipt = partial(_receipt, artifacts, workspace, project, job["id"])
    cycle_authors = _author_chain(artifacts, workspace, job, latest_author)
    _refinements(artifacts, workspace, job, author_ids, cycle_authors)
    _runtime_checks(artifacts, receipt, runtime_checks)
    _rule_checks(artifacts, receipt, retained["rule_checks"].values())
    _references(artifacts, workspace, job)
    _builds(artifacts, receipt, retained["builds"].values())
    _operations(artifacts, receipt, retained["native_operations"].values())
    _check_groups(artifacts, receipt, retained)
    for artifact in artifacts:
        if artifact.get("available") is not False and not Path(artifact["path"]).is_file():
            artifact.update(
                name=artifact["name"] + " · unavailable",
                kind="report",
                available=False,
                unavailable_reason="The retained artifact file is missing",
            )
        if artifact["kind"] == "scene_info" and artifact["id"] == selected_build:
            artifact["selected_scene"] = True
        artifact["url"] = artifact_url(job["id"], artifact["path"], [project])
    return artifacts


def _retained_reports(store, job):
    """The items this job reported by result key, its task runtime checks, its author runs and the latest one."""
    keys = ("rule_checks", "builds", "native_operations", *map(result_key, CHECK_LABELS))
    retained = {key: {} for key in keys}
    runtime_checks = []
    author_ids = set()
    latest_author = None

    def retain(report):
        nonlocal latest_author
        # Progress snapshots belong to individual pipeline phases. An empty
        # Task Setting snapshot must not erase this job's completed scene.
        # IDs deduplicate repeated snapshots; later status updates win.
        for key in keys:
            for item in report.get(key, []):
                retained[key][item["id"]] = item
        for key in ("id", "construction_run_id"):
            if re.fullmatch(r"[a-f0-9]{32}", str(report.get(key, ""))):
                author_ids.add(report[key])
        if re.fullmatch(r"[a-f0-9]{32}", str(report.get("id", ""))):
            latest_author = report["id"]

    # Only expose outputs attributed to this job, including progress before completion.
    def retained_events():
        cursor = 0
        while True:
            page = store.events(job["id"], after=cursor, limit=1000)
            if not page:
                return
            yield from page
            cursor = page[-1]["sequence"]
            if len(page) < 1000:
                return

    for event in retained_events():
        if event["kind"] == "progress.task_runtime_completed":
            runtime_checks.append(event["details"])
        if event["kind"] in {"progress.authoring_result", "progress.authoring_artifacts"}:
            retain(event["details"])
    retain(job.get("result") or {})
    return retained, runtime_checks, author_ids, latest_author


def _selected_build(workspace, job, retained):
    """The build of the scene this job selected, attributed to the job with its configured candidate."""
    selection = (job.get("result") or {}).get("task_selection")
    if not selection:
        return None
    # A revision may adopt a retained build from an earlier attempt.
    # Attribute that exact scene's editable source to this job too.
    chosen = scene_selection(workspace, **selection)
    selected_build = chosen["build"]["build_id"]
    retained["builds"][selected_build] = {"id": selected_build, "status": "built"}
    candidate = chosen["candidate"]
    retained["native_operations"][selection["candidate_id"]] = {
        "id": selection["candidate_id"],
        "operation": candidate["operation"],
        "status": "configured",
    }
    return selected_build


def _receipt(artifacts, workspace, project, job_id, relative, label, item_id, inspect):
    """The receipt's owner workspace and inspected record, or None once it is listed as unavailable."""
    try:
        return inspect_authoring_receipt(workspace, project, job_id, relative, inspect)
    except FileNotFoundError:
        # A missing attachment is listed as unavailable; events, previews and other valid files still load.
        artifacts.append(
            {
                "name": label + " · unavailable",
                "kind": "report",
                "id": item_id,
                "path": str(safe_path(workspace.root, relative)),
                "available": False,
                "unavailable_reason": "Receipt or its retained evidence is missing",
            }
        )
        return None


def _author_chain(artifacts, workspace, job, latest_author):
    """The author runs of the current cycle, after listing the review settings of the current one."""
    # A single authoritative setting also covers runs without a refinement
    # progress snapshot, including zero optional rounds.
    current_author = latest_author or job.get("request", {}).get("resume")
    cycle_authors, cursor = set(), current_author
    if job.get("request", {}).get("new_scene_edit") and latest_author is None:
        cursor = None  # No author has started this new cycle yet.
    while cursor and cursor not in cycle_authors:
        cycle_authors.add(cursor)
        path = safe_path(workspace.root / "evidence", f"author-{cursor}-request.json")
        if not path.is_file():
            break
        item = json.loads(path.read_text())
        if item.get("new_scene_edit"):
            break
        parent = item.get("resume_from")
        cursor = parent if re.fullmatch(r"[a-f0-9]{32}", str(parent or "")) else None
    if re.fullmatch(r"[a-f0-9]{32}", str(current_author or "")):
        current_path = workspace.root / "evidence" / f"author-{current_author}-request.json"
        if current_path.is_file():
            from embodied_studio.authoring.construction.appearance.appearance import AppearanceOptions

            current_request = json.loads(current_path.read_text())
            effective = (
                job["request"].get("appearance_refinement")
                or AppearanceOptions.parse(current_request.get("appearance_refinement")).document()
            )
            artifacts.append(
                {
                    "name": "Review settings",
                    "kind": "appearance_settings",
                    "id": current_author,
                    "options": effective,
                    "path": str(current_path.with_name(f"author-{current_author}-result.json")),
                }
            )
    return cycle_authors


def _refinements(artifacts, workspace, job, author_ids, cycle_authors):
    """The appearance refinement of each author run of this job and its resume chain, oldest first."""
    # Read only this job's attributed author runs and explicit resume chain.
    # Phase transitions must not erase completed review counts, and Blender
    # build counts are not a substitute for actual refinement decisions.
    pending, seen, refinements = list(author_ids), set(), []
    resume = job.get("request", {}).get("resume")
    if re.fullmatch(r"[a-f0-9]{32}", str(resume or "")):
        pending.append(resume)
    while pending:
        author_id = pending.pop()
        if author_id in seen:
            continue
        seen.add(author_id)
        path = safe_path(workspace.root / "evidence", f"author-{author_id}-result.json")
        request_path = path.with_name(f"author-{author_id}-request.json")
        if request_path.is_file():
            request = json.loads(request_path.read_text())
            parent = request.get("resume_from")
            if re.fullmatch(r"[a-f0-9]{32}", str(parent or "")):
                pending.append(parent)
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        refinement = report.get("appearance_refinement")
        if report.get("id") != author_id or not isinstance(refinement, dict):
            continue
        visible = {
            key: refinement[key]
            for key in (
                "options",
                "phase",
                "review_rounds_completed",
                "modified_rounds",
                "accepted_candidates",
                "end_reason",
                "requested_rounds_completed",
                "elapsed_seconds",
                "selected_candidate",
                "events",
            )
            if key in refinement
        }
        refinements.append(
            (
                report.get("started_at", 0),
                author_id,
                {
                    "name": "Appearance refinement",
                    "kind": "appearance_refinement",
                    "id": author_id,
                    "path": str(path),
                    "refinement": visible,
                    "current_cycle": author_id in cycle_authors,
                },
            )
        )
    artifacts.extend(item for _, _, item in sorted(refinements))


def _runtime_checks(artifacts, receipt, runtime_checks):
    """Each task runtime check: its 3D scene, report and camera images."""
    from embodied_studio.authoring.checks.task_runtime import inspect_task_runtime

    for check in runtime_checks:
        try:
            found = receipt(
                f"evidence/task-runtime-{identity(check['id'])}.json",
                "Task runtime",
                check["id"],
                lambda owner: inspect_task_runtime(owner, check["id"])["report"],
            )
        except (OSError, ValueError, KeyError):
            continue
        if found is None:
            continue
        owner, retained = found
        output = owner.root / retained["directory"] / "output"
        if "_scene3d/scene.json" in retained["artifacts"]:
            artifacts.append(
                {
                    "name": "Task 3D scene",
                    "kind": "scene_3d",
                    "id": retained["id"] + "-3d",
                    "path": str(output / "_scene3d/scene.json"),
                }
            )
        artifacts.append(
            {
                "name": "Task runtime · " + retained["status"],
                "kind": "report",
                "label": "Task runtime report",
                "id": retained["id"],
                "path": str(owner.root / "evidence" / f"task-runtime-{retained['id']}.json"),
            }
        )
        for name in retained["artifacts"]:
            if name.endswith(".png") and not name.startswith("_scene3d/"):
                artifacts.append(
                    {
                        "name": "Task camera · " + name,
                        "kind": "image",
                        "id": retained["id"] + "-" + name,
                        "path": str(output / name),
                    }
                )


def _rule_checks(artifacts, receipt, rule_checks):
    """The report of each rule behavior test run."""
    for check in rule_checks:
        found = receipt(
            f"evidence/rule-check-{identity(check['id'])}.json",
            "Rule behavior tests",
            check["id"],
            lambda owner: inspect_rule_check(owner, check["id"], check["sha256"]),
        )
        if found is None:
            continue
        owner, checked = found
        artifacts.append(
            {
                "name": "Rule behavior tests · " + checked["report"]["status"],
                "path": str(owner.root / "evidence" / f"rule-check-{check['id']}.json"),
                "kind": "report",
                "label": "Rule behavior test report",
                "id": check["id"],
            }
        )


def _references(artifacts, workspace, job):
    """The job's reference images, document texts and video frames whose bytes still match."""
    reference_records = list(job["request"].get("references", {}).get("records", []))
    # A continued conversation can add no new references while retaining its
    # original task package. Keep that package's images available for comparison.
    if selection := job["request"].get("task_request"):
        from embodied_studio.tasks.task_request import open_task_request

        task_request = open_task_request(workspace, selection["id"], selection["digest"])
    else:
        task_request = None
    if task_request is not None:
        prefix = task_request.directory.relative_to(workspace.root / "inputs").as_posix()
        known = {record["file"] for record in reference_records}
        for reference in task_request.references:
            file = f"{prefix}/{reference['file']}"
            if reference["kind"] == "image" and file not in known:
                reference_records.append({**reference, "name": reference["id"], "file": file})
                known.add(file)
    for reference in reference_records:
        if reference.get("kind") == "image":
            path = safe_path(workspace.root / "inputs", reference["file"])
            if file_hash(path) == reference["sha256"]:
                artifacts.append(
                    {
                        "name": "Reference · " + reference["name"],
                        "path": str(path),
                        "kind": "image",
                        "role": "reference",
                        "id": reference["file"],
                    }
                )
            continue
        if reference.get("kind") == "document":
            path = safe_path(workspace.root / "inputs", reference["text_file"])
            if file_hash(path) == reference["text_sha256"]:
                artifacts.append(
                    {
                        "name": f"Requirements · {reference['name']}",
                        "path": str(path),
                        "kind": "text",
                        "id": reference["text_file"],
                    }
                )
            continue
        if reference.get("kind") != "video":
            continue
        for frame in reference["frames"]:
            path = safe_path(workspace.root / "inputs", frame["file"])
            if file_hash(path) != frame["sha256"]:
                continue
            artifacts.append(
                {
                    "name": f"Reference · {reference['name']} · {frame['pts_time_s']:.3f} s",
                    "path": str(path),
                    "kind": "image",
                    "role": "reference",
                    "id": frame["file"],
                }
            )


def _builds(artifacts, receipt, builds):
    """Each Blender build: its preview, clay render and object properties."""
    for build in builds:
        if build["status"] != "built":
            continue
        found = receipt(
            f"evidence/blender-{identity(build['id'])}.json",
            "Blender build",
            build["id"],
            lambda owner: inspect_build(owner, build["id"]),
        )
        if found is None:
            continue
        owner, checked = found
        path = owner.root / checked["directory"] / "output/preview.png"
        if path.is_file():
            artifacts.append({"name": "Blender preview", "path": str(path), "kind": "image", "id": build["id"]})
        if "structure.png" in checked["artifacts"]:
            artifacts.append(
                {
                    "name": "Blender clay",
                    "path": str(path.parent / "structure.png"),
                    "kind": "image",
                    "id": build["id"] + "-structure",
                }
            )
        artifacts.append(
            {
                "name": "Blender object properties",
                "path": str(path.parent / "scene.json"),
                "kind": "scene_info",
                "id": build["id"],
            }
        )


def _operations(artifacts, receipt, operations):
    """Each IsaacLab operation: a failure's report and image, or a success's output and observation images."""
    for operation in operations:
        if operation["status"] == "failed":
            try:
                found = receipt(
                    f"evidence/native-{identity(operation['id'])}.json",
                    "Failed " + operation["operation"],
                    operation["id"],
                    lambda owner: inspect_native_failure(owner, operation["id"]),
                )
            except (OSError, ValueError):
                continue
            if found is None:
                continue
            owner, checked = found
            output = owner.root / checked["directory"] / "output"
            for name in ("report.json", "failure.png"):
                if name in checked["failure_artifacts"]:
                    image = name.endswith(".png")
                    artifacts.append(
                        {
                            "name": "Failed " + operation["operation"] + " · " + name,
                            "path": str(output / name),
                            "kind": "image" if image else "report",
                            "id": operation["id"] + "-" + name,
                            **({} if image else {"label": "Failed operation report"}),
                        }
                    )
            continue
        if operation["status"] not in _SUCCESSES:
            continue
        found = receipt(
            f"evidence/native-{identity(operation['id'])}.json",
            "IsaacLab " + operation["operation"],
            operation["id"],
            lambda owner: inspect_native(owner, operation["id"]),
        )
        if found is None:
            continue
        owner, checked = found
        output = owner.root / checked["directory"] / "output"
        name = operation["operation"]
        if "_scene3d/scene.json" in checked["artifacts"]:
            artifacts.append(
                {
                    "name": "Build 3D scene",
                    "kind": "scene_3d",
                    "id": operation["id"] + "-3d",
                    "path": str(output / "_scene3d/scene.json"),
                }
            )
        if name == "preview":
            artifacts.append(
                {
                    "name": "IsaacLab preview",
                    "path": str(output / "preview.png"),
                    "kind": "image",
                    "id": operation["id"],
                }
            )
            continue
        definition = OPERATIONS[name]
        label = {"configured": "Physical configuration report", "inspected": "Collision inspection report"}.get(
            definition.success, "Native robot report" if name == "probe-robot" else "Physical observation report"
        )
        artifacts.append(
            {
                "name": "IsaacLab " + name,
                "path": str(output / "report.json"),
                "kind": "report",
                "label": label,
                "id": operation["id"],
            }
        )
        images = list(definition.images)
        if name in {"probe-contact", "probe-actuated-liquid", "probe-robot"}:
            images[1:1] = sorted(n for n in checked["artifacts"] if n.startswith("phase-") and n.endswith(".png"))
        for image_name in images:
            artifacts.append(
                {
                    "name": name + " · " + image_name,
                    "path": str(output / image_name),
                    "kind": "image",
                    "id": operation["id"] + "-" + image_name,
                }
            )


def _check_groups(artifacts, receipt, retained):
    """The report of each physical check, family by family."""
    for kind, label in CHECK_LABELS.items():
        for check in retained[result_key(kind)].values():
            check_id = identity(check["id"])
            relative = "evidence/" + evidence_name(kind, check_id)

            def inspect_check(owner):
                path = safe_path(owner.root, relative)
                if file_hash(path) != check["sha256"]:
                    raise ValueError(label + " report changed after this authoring job")
                return path

            found = receipt(relative, label, check_id, inspect_check)
            if found is not None:
                artifacts.append(
                    {
                        "name": label + " · " + check["status"],
                        "path": str(found[1]),
                        "kind": "report",
                        "label": label,
                        "id": check_id,
                    }
                )
