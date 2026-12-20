"""Run authored rule behavior tests against an immutable runtime snapshot.

These tests supplement user/native review; authored assertions alone cannot prove
agreement with natural language or correct simulator detectors.
"""

import asyncio
import json
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

from embodied_studio.authoring.tools.native import identity
from embodied_studio.authoring.tools.process import start_process, stop_process
from embodied_studio.json_files import write_json
from embodied_studio.simulation.physics.physics import positive
from embodied_studio.tasks.core import file_hash, inventory, safe_path


async def verify_rules(workspace, python, test_files, *, timeout, input_request=None):
    positive(timeout, "Rule verification timeout")
    python = Path(python).absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("Select an executable Python for rule verification")
    source = workspace.root / "runtime"
    validation = workspace.root / "validation"
    if validation.is_symlink() or (validation.exists() and not validation.is_dir()):
        raise ValueError("Validation area must be a real workspace directory")
    validation_files = inventory(validation) if validation.exists() else {}
    if set(validation_files) & set(inventory(source)):
        raise ValueError("Validation files must not replace runtime files")
    if not isinstance(test_files, list) or not test_files or len(set(test_files)) != len(test_files):
        raise ValueError("Select distinct rule test files relative to runtime/")
    for name in test_files:
        path = safe_path(validation if name in validation_files else source, name)
        if path.suffix != ".py" or not path.is_file():
            raise ValueError("Rule tests must be existing Python files")
    from embodied_studio.tasks.packages.lifecycle.task_setting import normalize_runtime

    normalization = normalize_runtime(workspace, input_request=input_request)
    before = inventory(source)
    check_id = uuid4().hex
    directory = workspace.root / "scratch/rule-checks" / check_id
    directory.mkdir(parents=True)
    snapshot = directory / "runtime"
    shutil.copytree(source, snapshot)
    for name in validation_files:
        target = safe_path(snapshot, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe_path(validation, name), target)
    snapshot_files = {**before, **validation_files}
    if (
        inventory(snapshot) != snapshot_files
        or inventory(source) != before
        or (inventory(validation) if validation.exists() else {}) != validation_files
    ):
        raise ValueError("Rule draft changed during snapshot")
    worker = directory / "worker.py"
    worker.write_bytes((Path(__file__).parent / "workers" / "qualification" / "rule_checks_worker.py").read_bytes())
    request = {"runtime": str(snapshot), "test_files": test_files, "output": str(directory / "result.json")}
    (directory / "request.json").write_text(json.dumps(request))
    report = {
        "id": check_id,
        "status": "running",
        "runtime_files": before,
        "validation_files": validation_files,
        "test_files": test_files,
        "directory": str(directory.relative_to(workspace.root)),
        "python": str(python),
        "task_acceptance": False,
        "scope": "Authored rule tests; not native detector qualification or user approval",
        "normalization": normalization,
    }
    process = None
    started = time.monotonic()
    try:
        with (directory / "tests.log").open("wb") as log:
            process = await start_process(
                [str(python), "-B", str(worker), str(directory / "request.json")],
                cwd=snapshot,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                log=log,
            )
            report["returncode"] = await asyncio.wait_for(process.wait(), timeout)
        if (directory / "result.json").is_file():
            report["result"] = json.loads((directory / "result.json").read_text())
        result = report.get("result", {})
        passed = (
            report["returncode"] == 0
            and result.get("tests_run", 0) > 0
            and result.get("failures") == 0
            and result.get("errors") == 0
            and result.get("skipped") == 0
            and result.get("expected_failures") == 0
            and result.get("unexpected_successes") == 0
        )
        if (
            inventory(snapshot) != snapshot_files
            or inventory(source) != before
            or (inventory(validation) if validation.exists() else {}) != validation_files
        ):
            raise ValueError("Rule verification changed its input or draft changed while testing")
        report["status"] = "passed" if passed else "failed"
    except TimeoutError:
        report["status"] = "timed_out"
    except asyncio.CancelledError:
        report["status"] = "cancelled"
        raise
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    finally:
        if process is not None:
            await stop_process(process)
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["log_sha256"] = file_hash(directory / "tests.log")
        report["result_sha256"] = (
            file_hash(directory / "result.json") if (directory / "result.json").is_file() else None
        )
        report["log_tail"] = (directory / "tests.log").read_text(errors="replace")[-12000:]
        write_json(workspace.root / "evidence" / f"rule-check-{check_id}.json", report)
    return report


def inspect_rule_check(workspace, check_id, expected_hash=None):
    path = workspace.root / "evidence" / f"rule-check-{identity(check_id)}.json"
    if expected_hash is not None and file_hash(path) != expected_hash:
        raise ValueError("Rule check receipt changed")
    report = json.loads(path.read_text())
    directory = safe_path(workspace.root, report["directory"])
    if (
        report["id"] != check_id
        or inventory(directory / "runtime") != {**report["runtime_files"], **report["validation_files"]}
        or set(report["runtime_files"]) & set(report["validation_files"])
        or file_hash(directory / "tests.log") != report["log_sha256"]
    ):
        raise ValueError("Rule check evidence changed")
    if report.get("result_sha256") and file_hash(directory / "result.json") != report["result_sha256"]:
        raise ValueError("Rule test results changed")
    return {"report": report, "receipt_sha256": file_hash(path)}


def latest_receipt(workspace, prefix, inspect, **expected):
    """Inspect the newest evidence/<prefix>-*.json receipt whose fields equal expected."""
    for path in sorted(
        (workspace.root / "evidence").glob(prefix + "-*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        report = json.loads(path.read_text())
        if all(report.get(key) == value for key, value in expected.items()):
            return inspect(workspace, report["id"])
    return {"status": "not_run_for_current_draft"}


def latest_rule_check(workspace):
    current = inventory(workspace.root / "runtime")
    validation = workspace.root / "validation"
    if validation.is_symlink() or (validation.exists() and not validation.is_dir()):
        raise ValueError("Validation area must be a real workspace directory")
    return latest_receipt(
        workspace,
        "rule-check",
        inspect_rule_check,
        runtime_files=current,
        validation_files=inventory(validation) if validation.exists() else {},
    )
