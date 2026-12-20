"""Content-bound native loading check for an unconfirmed task review."""

import asyncio
import json
import os
from pathlib import Path
import time
from uuid import uuid4
import zipfile

from embodied_studio import __version__
from embodied_studio.authoring.checks.rule_checks import latest_receipt
from embodied_studio.authoring.construction.robot_layout import LAYOUT_REVIEW_RECOVERY
from embodied_studio.authoring.tools.process import blocking_checkpoint, start_process, stop_process
from embodied_studio.evaluation.evaluation import ROOT, source_environment
from embodied_studio.json_files import write_json
from embodied_studio.resources.runtime.isolation import kit_arguments
from embodied_studio.tasks.core import file_hash, inspect_task, inventory, materialize_assets, safe_path
from embodied_studio.tasks.packages.lifecycle.task_setting import inspect_review

# Control actions of the explicit hold that every qualification runs.
HOLD_ACTIONS = 30


class NativeIntegrityFailure(RuntimeError):
    """A changed qualification boundary needs host diagnosis, not author edits."""

    def __init__(self, reason, details):
        self.recovery = {"phase": "platform", "reason": reason, "details": details}
        super().__init__("Native qualification integrity failed: " + reason)


def _launch_settings(review_directory, settings):
    from embodied_studio.resources.runtime.runtime_config import native_tensor_device

    return {
        "python": str(Path(settings.python).absolute()),
        "gpu": settings.gpu,
        "timeout_seconds": settings.timeout,
        "steps": HOLD_ACTIONS,
        "tensor_device": native_tensor_device(Path(review_directory) / "task/task.yml", "cuda:0"),
        "kit_arguments": kit_arguments(),
    }


def reusable_task_runtime(workspace, review_directory, settings):
    """Reuse the current complete qualification, never an incomplete or changed one."""
    from embodied_studio.authoring.checks.task_qualification import require_qualified_review

    review_directory = Path(review_directory)
    review = inspect_review(review_directory)
    native = review.get("runtime_verification", {}).get("report", {})
    if native.get("status") != "passed":
        return None
    try:
        require_qualified_review(review)
        if inventory(workspace.root / "runtime") != review["runtime_files"]:
            return None
        checked = inspect_task_runtime(workspace, native["id"])
        if checked != review["runtime_verification"]:
            return None
        manifest = inspect_task(review_directory / "task")
        if (
            manifest["digest"] != native["task_digest"]
            or native.get("runtime_files") != review["runtime_files"]
            or native.get("candidate_id") != review["construction"]["candidate_id"]
            or native.get("platform_version") != __version__
        ):
            return None
        launch = _launch_settings(review_directory, settings)
        if native["launch_settings"] != launch:
            return None
        result = native["result"]
        if (
            result.get("resolved_config", {}).get("sim", {}).get("device") != launch["tensor_device"]
            or result.get("explicit_hold", {}).get("requested_control_actions") != HOLD_ACTIONS
            or result.get("explicit_hold", {}).get("executed_control_actions") != HOLD_ACTIONS
        ):
            return None
    except (KeyError, ValueError, OSError, TypeError):
        # An ineligible receipt is not reused; a new native qualification runs.
        return None
    return native


def _prepare_runtime(workspace, review_directory, settings):
    review_directory = Path(review_directory)
    from embodied_studio.tasks.runtime_instruction import check_runtime_instruction

    check_runtime_instruction(review_directory / "task")
    review = inspect_review(review_directory)
    identity = uuid4().hex
    directory = workspace.root / "scratch/task-runtime" / identity
    directory.mkdir(parents=True)
    reviewed_package = review_directory / "task"
    manifest = inspect_task(reviewed_package)
    if manifest["digest"] != review["task"]["digest"]:
        raise ValueError("Task changed while preparing its native loading check")
    shared = os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT")
    imported = workspace.root.parent / "resources"
    if imported.is_dir():
        shared = str(imported)
    # Exercise an actual archive round trip with copied resources.
    # The worker cannot satisfy a missing package file from the project cache.
    archive_path = directory / "qualification-input.zip"
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in [*manifest["files"], "task.json"]:
            archive.write(safe_path(reviewed_package, name), "task/" + name)
        for name in manifest["shared_assets"]:
            if shared is None:
                raise ValueError("Task qualification requires its declared shared resources")
            source = safe_path(Path(shared), name)
            if not source.is_file():
                raise ValueError(f"Missing qualification resource: {name}")
            archive.write(source, "resources/" + name)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(directory / "unpacked")
    package = directory / "unpacked/task"
    inspect_task(package)
    materialize_assets(package, directory / "unpacked/resources", directory / "assets", manifest)
    before = inventory(package)
    worker = directory / "worker.py"
    worker.write_bytes((Path(__file__).parent / "workers" / "qualification" / "task_runtime_worker.py").read_bytes())
    report = {
        "id": identity,
        "status": "running",
        "review_id": review["id"],
        "review_digest": review["digest"],
        "task_digest": manifest["digest"],
        "runtime_files": review["runtime_files"],
        "candidate_id": review["construction"]["candidate_id"],
        "directory": str(directory.relative_to(workspace.root)),
        "platform_version": __version__,
        "task_files": before,
        "task_acceptance": False,
        "input_archive_sha256": file_hash(archive_path),
        "package_directory": "unpacked/task",
        "scope": "Independent archive restore, native policy action execution, cameras, scoring, recording and reset",
        "launch_settings": _launch_settings(review_directory, settings),
    }
    command = [
        str(settings.python),
        "-B",
        "-u",
        str(worker),
        "--output",
        str(directory / "output"),
        "--steps",
        str(HOLD_ACTIONS),
        "--headless",
        "--enable_cameras",
        "--device",
        report["launch_settings"]["tensor_device"],
        "--kit_args",
        " ".join(["--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera", *kit_arguments()]),
    ]
    environment = {
        **os.environ,
        **source_environment(ROOT, settings.gpu),
        "PYTHONDONTWRITEBYTECODE": "1",
        "EMBODIED_STUDIO_TASK_PACKAGE": str(package),
        "EMBODIED_STUDIO_ASSETS_ROOT": str(directory / "assets"),
    }
    return directory, report, command, environment


def _verify_runtime_result(directory, review_directory, report):
    output = directory / "output"
    if (output / "report.json").is_file():
        report["result"] = json.loads((output / "report.json").read_text())
    result = report.get("result", {})
    actual = inventory(directory / report["package_directory"])
    expected = report["task_files"]
    if actual != expected:
        raise NativeIntegrityFailure(
            "qualification_input_changed",
            {
                "added": sorted(actual.keys() - expected.keys()),
                "removed": sorted(expected.keys() - actual.keys()),
                "changed": sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name]),
            },
        )
    if (
        not (directory / "qualification-input.zip").is_file()
        or file_hash(directory / "qualification-input.zip") != report["input_archive_sha256"]
    ):
        raise NativeIntegrityFailure("qualification_archive_changed", {})
    try:
        review_digest = inspect_review(review_directory)["digest"]
    except (OSError, ValueError, KeyError) as error:
        raise NativeIntegrityFailure(
            "qualification_review_changed", {"inspection_error": type(error).__name__}
        ) from error
    if review_digest != report["review_digest"]:
        raise NativeIntegrityFailure("qualification_review_changed", {})
    if report["returncode"] != 0 or result.get("status") != "passed":
        raise ValueError(result.get("error", "Native task worker did not complete"))
    if result.get("task_acceptance") is not False:
        raise ValueError("Native loading report must not grant task acceptance")
    from embodied_studio.authoring.checks.task_qualification import require_control_qualification

    require_control_qualification(result)
    from embodied_studio.authoring.checks.qualification.qualification_segments import (
        verify_initial_boundary,
        verify_reset_phase_artifacts,
    )

    verify_initial_boundary(output, result)
    verify_reset_phase_artifacts(output, result.get("reset_validation", {}).get("environment_phase"))
    for key in ("initial_cameras", "held_cameras", "restored_cameras"):
        if not result.get(key) or any(not (output / item["file"]).is_file() for item in result[key]):
            raise ValueError("Native task worker omitted camera evidence")
    if "qualification_segments" in result:
        from embodied_studio.authoring.checks.qualification.qualification_segments import verify_segment_artifacts

        verify_segment_artifacts(output, result)
        report["status"] = "passed"
        return
    hold = result.get("explicit_hold", {})
    requested = hold.get("requested_control_actions")
    executed = hold.get("executed_control_actions")
    if type(requested) is not int or requested < 1 or type(executed) is not int or executed != requested:
        raise ValueError("Native check did not complete the requested explicit hold")
    if (
        not executed
        or not result.get("execution_trace", {}).get("no_uncommanded_steps_between_actions")
        or not result.get("recordings")
    ):
        raise ValueError("Native check omitted evaluation action, trace or recording evidence")
    for item in [result["execution_trace"], *result["recordings"]]:
        path = safe_path(output, item["file"])
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError("Native check action/video evidence changed")
    report["status"] = "passed"


async def probe_task_runtime(workspace, review_directory, settings, *, inherited_fds=()):
    directory, report, command, environment = await blocking_checkpoint(
        _prepare_runtime,
        workspace,
        review_directory,
        settings,
    )
    process = None
    started = time.monotonic()
    log = directory / "native.log"
    receipt = workspace.root / "evidence" / f"task-runtime-{report['id']}.json"
    write_json(receipt, report)
    try:
        with log.open("wb") as stream:
            process = await start_process(command, cwd=directory, env=environment, log=stream, pass_fds=inherited_fds)
            report["returncode"] = await asyncio.wait_for(process.wait(), settings.timeout)
        await blocking_checkpoint(_verify_runtime_result, directory, review_directory, report)
    except TimeoutError:
        report["status"] = "timed_out"
    except asyncio.CancelledError:
        report["status"] = "cancelled"
        raise
    except NativeIntegrityFailure as error:
        report.update(status="failed", error=str(error), recovery=error.recovery)
    except Exception as error:
        report.update(status="failed", error=str(error))
        recovery = report.get("result", {}).get("recovery")
        if recovery == LAYOUT_REVIEW_RECOVERY:
            report["recovery"] = recovery
    finally:
        if process is not None:
            await stop_process(process)
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["log_sha256"] = file_hash(log)
        report["log_tail"] = log.read_text(errors="replace")[-10000:]
        report["artifacts"] = inventory(directory / "output") if (directory / "output").is_dir() else {}
        write_json(receipt, report)
    return report


def inspect_task_runtime(workspace, check_id):
    from embodied_studio.authoring.tools.native import identity

    receipt = workspace.root / "evidence" / f"task-runtime-{identity(check_id)}.json"
    report = json.loads(receipt.read_text())
    directory = safe_path(workspace.root, report["directory"])
    if (
        report["id"] != check_id
        or inventory(directory / report["package_directory"]) != report["task_files"]
        or file_hash(directory / "native.log") != report["log_sha256"]
        or (inventory(directory / "output") if (directory / "output").is_dir() else {}) != report["artifacts"]
        or inspect_task(directory / report["package_directory"])["digest"] != report["task_digest"]
    ):
        raise ValueError("Native task loading evidence changed")
    if file_hash(directory / "qualification-input.zip") != report["input_archive_sha256"]:
        raise ValueError("Qualification input archive changed")
    return {"report": report, "receipt_sha256": file_hash(receipt)}


def latest_task_runtime(workspace, candidate_id, task_digest):
    return latest_receipt(
        workspace,
        "task-runtime",
        inspect_task_runtime,
        runtime_files=inventory(workspace.root / "runtime"),
        candidate_id=candidate_id,
        task_digest=task_digest,
    )
