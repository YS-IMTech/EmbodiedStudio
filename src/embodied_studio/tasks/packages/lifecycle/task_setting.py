"""Review and fixed-save handoff shared by Studio and the authoring CLI.

The agent writes a portable runtime draft and readable rules. Host code binds
those bytes to one retained scene and observation. Only an explicit user action
confirms a review. A confirmed rule set is not physical qualification or admission.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
import json
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import yaml

# Shared control/settlement sources are evidence dependencies, not task-owned
# edits. Capture them only from the platform version that ran native qualification.
from embodied_studio import __version__
from embodied_studio.authoring.checks.basic_delivery import PLATFORM_SOURCES
from embodied_studio.authoring.checks.rule_checks import latest_rule_check
from embodied_studio.authoring.construction.appearance.selection import construction_bundle
from embodied_studio.authoring.construction.blender.blender import inspect_build
from embodied_studio.authoring.review.evidence.construction_evidence import archive_construction_evidence
from embodied_studio.authoring.tools.native import CONFIGURERS, PROBERS, copied_from, identity, inspect_native
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.resources.paths import resource_root, source_path
from embodied_studio.tasks.core import (
    content_hash,
    file_hash,
    inspect_task,
    inventory,
    portable_manifest,
    safe_path,
    save_task,
    validate_confirmed_task,
)

CONFIRM_REVIEW_MESSAGE = "Confirm the exact review shown to you"
# The files of a rule-check and a task-runtime run, with the receipt field holding each file's hash.
RECEIPT_FILES = {
    "rule-check": (("tests.log", "log_sha256"), ("result.json", "result_sha256")),
    "task-runtime": (("native.log", "log_sha256"),),
}


def normalize_runtime(workspace, *, input_request=None):
    """Apply host defaults before rule/native checks freeze the runtime bytes."""
    path = Path(workspace.root) / "runtime/task.yml"
    if not path.is_file():
        return {"changed": False, "reason": "no_task_configuration"}
    related = ("task.yml", "rules.json")
    originals = {name: (path.parent / name).read_bytes() for name in related if (path.parent / name).is_file()}
    # Freeze the selected instruction before rule checks record the draft bytes.
    from embodied_studio.tasks.input_binding import bind_runtime_draft

    binding = bind_runtime_draft(workspace, path.parent, request=input_request)
    original = path.read_bytes()
    config = yaml.safe_load(original)
    if not isinstance(config, dict):
        raise ValueError("Runtime task.yml must contain a mapping")
    from embodied_studio.resources.runtime.runtime_config import task_lighting

    lighting = task_lighting(config.get("scene_lighting"))
    lighting_changed = config.get("scene_lighting") != lighting
    config["scene_lighting"] = lighting
    normalized = yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode() if lighting_changed else original
    if yaml.safe_load(normalized) != config:
        raise ValueError("Runtime normalization changed parsed task semantics")
    if path.read_bytes() != original:
        raise ValueError("Runtime changed during normalization")
    if normalized != original:
        path.write_bytes(normalized)
    current = {name: (path.parent / name).read_bytes() for name in related if (path.parent / name).is_file()}
    changed = [name for name in related if originals.get(name) != current.get(name)]
    if not changed:
        return {"changed": False}
    evidence = Path(workspace.root) / "evidence/runtime-normalizations" / uuid4().hex
    evidence.mkdir(parents=True)
    for name in changed:
        if name in originals:
            (evidence / ("original-" + name)).write_bytes(originals[name])
        if name in current:
            (evidence / ("normalized-" + name)).write_bytes(current[name])
    record = {
        "changed": True,
        "fields": (["scene_lighting"] if lighting_changed else [])
        + (["retained_instruction_binding"] if binding is not None else []),
        "files": changed,
        "directory": evidence.relative_to(workspace.root).as_posix(),
        "scope": "Host lighting and exact retained-input instruction binding before "
        "rule/native checks; no budget/scoring changes.",
    }
    (evidence / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def archive_quality_runtime_sources(runtime_root, report, destination):
    """Copy the shared sources of the platform version that ran native qualification.

    The review's ``files`` inventory binds the copies.
    """
    if report.get("platform_version") != __version__:
        raise ValueError(
            "Qualified shared runtime sources belong to another platform version; run the native check again"
        )
    destination = Path(destination)
    destination.mkdir(parents=True)
    index = {"scope": "Exact shared sources; reading code is not an executed check", "captured": [], "unavailable": {}}
    from embodied_studio.authoring.review.evidence.sources import EVALUATION_SOURCES, robot_sources

    for name in dict.fromkeys((*PLATFORM_SOURCES, *robot_sources(report), *EVALUATION_SOURCES)):
        target = safe_path(destination, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path(name, runtime_root), target)
        index["captured"].append(name)
    (destination / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def rules_for(directory: Path) -> dict:
    rules = json.loads((directory / "rules.json").read_text())
    fields = {"instruction", "success", "partial_score", "violations", "termination", "scoring_files"}
    if not isinstance(rules, dict) or set(rules) - fields - {"notes"} or not fields <= rules.keys():
        raise ValueError(
            "Provide rules.json with instruction, success, partial_score, violations, termination, scoring_files"
        )
    if not isinstance(rules["instruction"], str) or not rules["instruction"].strip():
        raise ValueError("Describe the instruction the policy actually receives")
    for key in fields - {"instruction"} | {"notes"}:
        values = rules.get(key, [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError(f"Rule field {key} must be a list of nonempty text")
    if not rules["success"] or not rules["termination"] or not rules["scoring_files"]:
        raise ValueError("Success, termination and scoring_files must be explicit")
    for name in rules["scoring_files"]:
        path = safe_path(directory, name)
        if path.suffix != ".py" or not path.is_file():
            raise ValueError("Select existing Python scoring files")
    return rules


def scene_selection(workspace: SceneWorkspace, candidate_id: str, probe_id: str) -> dict:
    candidate = inspect_native(workspace, identity(candidate_id))
    probe = inspect_native(workspace, identity(probe_id))
    fixture_observation = probe.get("diagnostic_fixture") is not None and probe["operation"] in {
        "probe-mechanism",
        "probe-contact",
    }
    if candidate["operation"] not in CONFIGURERS or (
        PROBERS.get(probe["operation"]) != candidate["operation"]
        and not fixture_observation
        and probe["operation"] != "probe-reset"
    ):
        raise ValueError("Select a configured scene and a matching physics observation")
    if probe["arguments"]["candidate_id"] != candidate_id:
        raise ValueError("Observation belongs to a different scene candidate")
    build = inspect_build(workspace, candidate["arguments"]["build_id"])
    if not copied_from(probe, candidate):
        raise ValueError("Observation did not inspect the selected scene")
    return {"build": build, "candidate": candidate, "probe": probe}


def seed_runtime(workspace: SceneWorkspace, package: Path) -> dict:
    """Explicitly start from a trusted saved task; never overwrite editable work."""
    manifest = inspect_task(package)
    if any((workspace.root / "runtime").iterdir()):
        raise ValueError("Runtime draft already exists; continue editing it instead of replacing it")
    staging = Path(tempfile.mkdtemp(prefix=".import-", dir=workspace.root))
    try:
        for name in manifest["files"]:
            # Generated construction provenance belongs to its original scene/version.
            if name == "construction.json":
                continue
            target = safe_path(staging, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_path(package, name), target)
        draft = portable_manifest(manifest)
        draft.pop("files")
        (staging / "task.json").write_text(json.dumps(draft, indent=2) + "\n")
        # Rename over an empty directory atomically; a concurrent nonempty draft is refused.
        staging.rename(workspace.root / "runtime")
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"id": manifest["id"], "version": manifest["version"]}


def prepare_review(
    workspace: SceneWorkspace, candidate_id: str, probe_id: str, reviews: Path, *, input_revision=None
) -> dict:
    """Prepare an immutable review candidate, without confirming or registering."""
    workspace = SceneWorkspace.open(workspace.root)
    from embodied_studio.tasks.task_request import require_task_request, selected_task_input

    request = selected_task_input(workspace)
    if input_revision is not None:
        from embodied_studio.tasks.input_binding import compare_task_input_revision

        revised = require_task_request(workspace, input_revision)
        compare_task_input_revision(request, revised)
        request = revised
    selected = scene_selection(workspace, candidate_id, probe_id)
    appearance = construction_bundle(workspace, candidate_id)
    source = workspace.root / "runtime"
    from embodied_studio.tasks.input_binding import bind_runtime_draft
    from embodied_studio.tasks.runtime_instruction import check_runtime_instruction

    bind_runtime_draft(workspace, source, request=request)
    check_runtime_instruction(source)
    from embodied_studio.tasks.execution_budget import verify_request_limits

    input_budget_check = verify_request_limits(source, request)
    before = inventory(source)
    rules = rules_for(source)
    from embodied_studio.policies.policy_context import CONTEXT_FILE, validate_context, verify_selected_context

    policy_context = json.loads((source / CONTEXT_FILE).read_text()) if (source / CONTEXT_FILE).exists() else None
    if policy_context is not None:
        validate_context(source, policy_context)
    policy_input_check = verify_selected_context(workspace, source)
    for name in before:
        if name.endswith(".py"):
            ast.parse(safe_path(source, name).read_text(), filename=name)
    # Native imports or untrusted task code are never executed during preparation.
    reviews = Path(reviews).absolute()
    if reviews.resolve().is_relative_to(source):
        raise ValueError("Review outputs must be outside the runtime draft")
    reviews.mkdir(parents=True, exist_ok=True)
    review_id = uuid4().hex
    staging = Path(tempfile.mkdtemp(prefix=".review-", dir=reviews))
    destination = reviews / review_id
    try:
        draft = staging / "draft"
        shutil.copytree(source, draft)
        if inventory(draft) != before or inventory(source) != before:
            raise ValueError("Runtime draft changed during preparation")
        config_path = draft / "task.yml"
        config_text = config_path.read_text()
        config = yaml.safe_load(config_text)
        if not isinstance(config, dict) or config.get("scene_asset") != "assets/scene/scene.usdc":
            raise ValueError("Authored tasks must declare scene_asset: assets/scene/scene.usdc")
        from embodied_studio.resources.runtime.runtime_config import task_lighting

        resolved_lighting = task_lighting(config.get("scene_lighting"))
        if config.get("scene_lighting") != resolved_lighting:
            config["scene_lighting"] = resolved_lighting
            config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        assets = draft / "assets/scene"
        if assets.exists():
            shutil.rmtree(assets)  # Only replace the new staging copy's old scene.
        assets.mkdir(parents=True)
        candidate = selected["candidate"]
        output = workspace.root / candidate["directory"] / "output"
        for name, expected in candidate["artifacts"].items():
            if name == "report.json":
                continue
            target = safe_path(assets, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_path(output, name), target)
            if file_hash(target) != expected:
                raise ValueError("Selected scene changed during preparation")
        construction = {
            "blender_build": selected["build"]["build_id"],
            "candidate_id": candidate_id,
            "probe_id": probe_id,
            "configuration_operation": candidate["operation"],
            "observation_operation": selected["probe"]["operation"],
            "observation": selected["probe"]["result"],
            "task_acceptance": False,
            "benchmark_admission": "not_requested",
            "appearance_critic": {key: appearance["receipt"][key] for key in ("id", "status", "scope")},
        }
        if selected["probe"].get("diagnostic_fixture"):
            construction["diagnostic_fixture"] = selected["probe"]["diagnostic_fixture"]
        from embodied_studio.authoring.construction.robot_layout import reviewed_layout

        robot_layout = reviewed_layout(workspace, appearance)
        if robot_layout is not None:
            construction["robot_layout"] = robot_layout
        (draft / "construction.json").write_text(json.dumps(construction, indent=2) + "\n")
        from embodied_studio.tasks.packages.task_dependencies import freeze_dependencies, resource_roots

        freeze_dependencies(draft, resource_roots(workspace))
        frozen = save_task(draft, staging / "task", private_review=True)
        shutil.rmtree(draft)
        build_directory = workspace.root / selected["build"]["directory"]
        shutil.copytree(build_directory / "source", staging / "editable/source")
        shutil.copytree(workspace.root / "inputs", staging / "editable/inputs")
        shutil.copyfile(build_directory / "output/scene.blend", staging / "editable/scene.blend")
        if (
            inventory(staging / "editable/source") != selected["build"]["sources"]
            or file_hash(staging / "editable/scene.blend") != selected["build"]["artifacts"]["scene.blend"]
        ):
            raise ValueError("Editable build changed during preparation")
        tools = staging / "editable/build-tools"
        tools.mkdir()
        for name in ("worker.py", "appearance_blender.py"):
            shutil.copyfile(build_directory / name, tools / name)
        receipts = staging / "evidence"
        receipts.mkdir()
        # The author's index may locate relevant existing originals outside the
        # selected probe. Capture their bytes for the normal bounded critic,
        # retaining provenance without promoting index prose into validation.
        from embodied_studio.authoring.review.evidence.quality_evidence import capture_workspace_evidence

        capture_workspace_evidence(
            workspace,
            receipts / "quality-indexed",
            selected={
                f"native-{candidate_id}.json",
                f"native-{probe_id}.json",
                f"blender-{selected['build']['build_id']}.json",
            },
        )
        for name, source_file in appearance["files"].items():
            target = safe_path(receipts / "appearance-critic", name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, target)
            if file_hash(target) != appearance["sha256"][name]:
                raise ValueError("Independent appearance evidence changed during review preparation")
        for key, value in selected.items():
            (receipts / f"{key}.json").write_text(json.dumps(value, indent=2) + "\n")
        construction_evidence = archive_construction_evidence(
            workspace,
            appearance,
            receipts / "construction",
        )
        # Keep all measured arrays, geometry and rendered evidence. A samples-only
        # copy cannot reproduce deformable/particle or penetration checks.
        probe_output = workspace.root / selected["probe"]["directory"] / "output"
        for name, expected in selected["probe"]["artifacts"].items():
            target = safe_path(receipts, "observation/" + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_path(probe_output, name), target)
            if file_hash(target) != expected:
                raise ValueError("Observation changed during preparation")
        if selected["probe"].get("diagnostic_fixture"):
            # Equipment is retained as evidence, never copied into task/assets.
            observation_dir = workspace.root / selected["probe"]["directory"]
            shutil.copytree(observation_dir / "input", receipts / "observation-input")
            if inventory(receipts / "observation-input") != selected["probe"]["inputs"]:
                raise ValueError("Diagnostic observation inputs changed")
        behavior = latest_rule_check(workspace)
        if "report" in behavior:
            report = behavior["report"]
            rule_receipts = receipts / "rule-checks"
            rule_receipts.mkdir()
            shutil.copyfile(
                workspace.root / "evidence" / f"rule-check-{report['id']}.json", rule_receipts / "report.json"
            )
            if file_hash(rule_receipts / "report.json") != behavior["receipt_sha256"]:
                raise ValueError("Rule receipt changed during review preparation")
            directory = safe_path(workspace.root, report["directory"])
            for name, digest in report.get("validation_files", {}).items():
                target = safe_path(rule_receipts / "validation", name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(safe_path(directory / "runtime", name), target)
                if file_hash(target) != digest:
                    raise ValueError("Validation source changed during review preparation")
            for name, key in RECEIPT_FILES["rule-check"]:
                if report.get(key):
                    shutil.copyfile(directory / name, rule_receipts / name)
                    if file_hash(rule_receipts / name) != report[key]:
                        raise ValueError("Rule evidence changed during review preparation")
            shutil.copyfile(directory / "worker.py", rule_receipts / "worker.py")
        if inventory(source) != before:
            raise ValueError("Runtime draft changed before review was ready")
        if inventory(staging / "editable/inputs") != inventory(workspace.root / "inputs"):
            raise ValueError("Task inputs changed before review was ready")
        scene_selection(workspace, candidate_id, probe_id)
        if construction_bundle(workspace, candidate_id)["receipt"] != appearance["receipt"]:
            raise ValueError("Independent appearance review changed during preparation")
        from embodied_studio.authoring.checks.task_runtime import latest_task_runtime

        runtime_verification = latest_task_runtime(workspace, candidate_id, frozen["digest"])
        if "report" in runtime_verification:
            runtime_report = runtime_verification["report"]
            native_directory = safe_path(workspace.root, runtime_report["directory"])
            native_evidence = receipts / "task-runtime"
            native_evidence.mkdir()
            shutil.copyfile(
                workspace.root / "evidence" / f"task-runtime-{runtime_report['id']}.json",
                native_evidence / "receipt.json",
            )
            if file_hash(native_evidence / "receipt.json") != runtime_verification["receipt_sha256"]:
                raise ValueError("Native runtime receipt changed")
            for name, key in RECEIPT_FILES["task-runtime"]:
                shutil.copyfile(native_directory / name, native_evidence / name)
                if file_hash(native_evidence / name) != runtime_report[key]:
                    raise ValueError("Native runtime log changed")
            shutil.copyfile(native_directory / "worker.py", native_evidence / "worker.py")
            if (native_directory / "output").is_dir():
                shutil.copytree(native_directory / "output", native_evidence / "output")
            else:
                # Bootstrap failures can produce only a log. Retain that
                # failure in the review so the repair workflow can continue.
                (native_evidence / "output").mkdir()
            if inventory(native_evidence / "output") != runtime_report["artifacts"]:
                raise ValueError("Native runtime outputs changed")
            archive_quality_runtime_sources(resource_root(), runtime_report, receipts / "platform-runtime")
        review = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).timestamp(),
            "id": review_id,
            "status": "awaiting_user_confirmation",
            "runtime_files": before,
            "task": {k: frozen[k] for k in ("id", "version", "task_name", "environment", "digest")},
            "rules": rules,
            "policy_context": policy_context,
            "behavior_verification": behavior,
            "runtime_verification": runtime_verification,
            "construction": construction,
            "construction_evidence": construction_evidence,
            "input_binding": {"budget": input_budget_check, "policy_inputs": policy_input_check},
            "files": inventory(staging),
        }
        if input_revision is not None:
            review["task_input_revision"] = input_revision
        appearance_input = json.loads(appearance["files"]["request.json"].read_text())
        from embodied_studio.authoring.construction.readiness import runtime_obligation_results

        review["runtime_obligations"] = runtime_obligation_results(
            appearance_input["construction_plan"],
            runtime_verification.get("report", {}),
            behavior,
        )
        from embodied_studio.authoring.checks.basic_delivery import build_basic_contract

        review["basic_contract"] = build_basic_contract(staging, review)
        (receipts / "basic-contract.json").write_text(json.dumps(review["basic_contract"], indent=2) + "\n")
        review["files"] = inventory(staging)
        review["digest"] = content_hash({k: v for k, v in review.items() if k != "digest"})
        (staging / "review.json").write_text(json.dumps(review, indent=2) + "\n")
        staging.rename(destination)
        return review
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def inspect_review(directory: Path, *, files=True) -> dict:
    """Check the review record; with ``files``, also its retained files and private task."""
    directory = Path(directory)
    review = json.loads((directory / "review.json").read_text())
    identity(review["id"])
    if review.get("schema_version") != 1 or review.get("digest") != content_hash(
        {k: v for k, v in review.items() if k != "digest"}
    ):
        raise ValueError("Task review identity changed")
    if not files:
        return review
    actual = inventory(directory)
    actual.pop("review.json", None)
    if actual != review["files"]:
        raise ValueError("Reviewed source, assets, rules or evidence changed")
    if inspect_task(directory / "task")["digest"] != review["task"]["digest"]:
        raise ValueError("Reviewed task identity changed")
    return review


def saved_confirmation(package):
    """Read the workspace confirmation of a saved version; the delivered task carries none."""
    package = Path(package)
    record = package.parent / ".confirmations" / (package.name + ".json")
    if not record.is_file():
        return None
    value = json.loads(record.read_text())
    if inventory(package) != value.get("files"):
        raise ValueError("Saved task changed after confirmation")
    return value["confirmation"]


def confirm_task(workspace: SceneWorkspace, review_directory: Path, expected_digest: str, destination: Path) -> dict:
    """Called only by explicit user confirmation, never by Scene Agent tools."""
    review = inspect_review(review_directory)
    if review["digest"] != expected_digest:
        raise ValueError(CONFIRM_REVIEW_MESSAGE)
    from embodied_studio.authoring.checks.task_qualification import require_qualified_review
    from embodied_studio.tasks.task_request import selected_task_input

    if inventory(workspace.root / "runtime") != review["runtime_files"]:
        raise ValueError("Task draft changed after review; prepare and review it again")
    require_qualified_review(review)
    from embodied_studio.authoring.review.quality_issues import require_no_known_basic_defect

    require_no_known_basic_defect(Path(review_directory).parent, review)
    request = selected_task_input(workspace)
    input_revision = review.get("task_input_revision")
    if input_revision is not None:
        from embodied_studio.tasks.task_request import require_task_request

        original = json.loads((Path(review_directory) / "editable/inputs/instruction-selection.json").read_text())
        if original["selection"]["digest"] != request.digest:
            raise ValueError("The Task Input used to create the edit has changed; prepare a new review")
        request = require_task_request(workspace, input_revision)
    input_budget = review.get("input_binding", {}).get("budget") or {}
    if input_budget.get("input_digest") != request.digest:
        raise ValueError("Prepare the exact selected Task Input for review before saving")
    # The review retains the actual worker and source evidence of its native
    # check. Installing newer platform code does not invalidate saving those
    # reviewed task bytes, or retroactively claim a new qualification.
    if any(item["status"] != "satisfied" for item in review.get("runtime_obligations", {}).values()):
        raise ValueError("Deferred runtime obligations must be checked before a fixed task can be saved")
    scene_selection(workspace, review["construction"]["candidate_id"], review["construction"]["probe_id"])
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".confirm-", dir=destination.parent) as temporary:
        confirmation = {
            "review_digest": expected_digest,
            "review_id": review["id"],
            "confirmed_at": datetime.now(UTC).isoformat(),
            "confirmed_by": "user",
            "scope": "Rules and selected task content; not physical qualification or benchmark admission",
        }
        from embodied_studio.authoring.review.task_quality import saved_quality_summary

        quality = saved_quality_summary(workspace, Path(review_directory).parent, review)
        if quality is not None:
            confirmation["quality_review"] = quality
        from embodied_studio.tasks.packages.public_payload import stage_public_task

        staged = Path(temporary) / "saved"
        saved = stage_public_task(Path(review_directory) / "task", staged)
        validate_confirmed_task(staged, Path(review_directory) / "task")
        # The confirmation stays in the workspace, beside the version it confirms.
        record = {"files": inventory(staged), "confirmation": confirmation}
        confirmations = destination.parent / ".confirmations"
        confirmations.mkdir(exist_ok=True)
        pending = Path(temporary) / "confirmation.json"
        pending.write_text(json.dumps(record, indent=2) + "\n")
        # Reserve the version exclusively during publication of its private receipt.
        if destination.exists():
            raise FileExistsError("Task version already exists")
        destination.mkdir()
        receipt_path = confirmations / (destination.name + ".json")
        try:
            pending.replace(receipt_path)
            for path in staged.iterdir():
                path.rename(destination / path.name)
        except BaseException:
            shutil.rmtree(destination)
            receipt_path.unlink(missing_ok=True)
            raise
        return saved
