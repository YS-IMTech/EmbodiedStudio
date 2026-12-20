"""Run trusted project-local Blender code and retain versioned build evidence.

Each build snapshots inputs and authoring sources, never overwrites a previous
candidate, and owns its child process group. Host tools are not OS sandboxes.
No simulation check or benchmark admission is performed by this tool.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

from embodied_studio.authoring.tools.process import start_process, stop_process
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import inventory, safe_path

BOOTSTRAP = Path(__file__).with_name("blender_worker.py")


def blender_environment(directory: Path) -> dict[str, str]:
    """Use Blender's documented user-path overrides for each retained build."""
    directory = directory.resolve(strict=True)
    runtime = directory / "runtime"
    paths = {
        "BLENDER_USER_RESOURCES": runtime / "user",
        "BLENDER_USER_CONFIG": runtime / "user/config",
        "BLENDER_USER_SCRIPTS": runtime / "user/scripts",
        "BLENDER_USER_DATAFILES": runtime / "user/datafiles",
        "BLENDER_USER_EXTENSIONS": runtime / "user/extensions",
        "XDG_CACHE_HOME": runtime / "cache",
        "TMPDIR": runtime / "tmp",
    }
    for path in paths.values():
        if not path.resolve().is_relative_to(directory):
            raise ValueError("Blender runtime paths must stay inside the retained build")
        path.mkdir(parents=True, exist_ok=True)
    return {**os.environ, **{key: str(path) for key, path in paths.items()}, "PYTHONDONTWRITEBYTECODE": "1"}


class BlenderBuilder:
    def __init__(self, executable: Path, *, inherited_fds: tuple[int, ...] = (), on_record=None):
        self.executable = Path(executable).resolve(strict=True)
        self.inherited_fds = inherited_fds
        self.on_record = on_record
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise ValueError("Select an executable Blender binary")

    async def build(
        self,
        workspace: SceneWorkspace,
        script: str,
        *,
        timeout: float,
        render: bool = True,
        structure_review: bool = False,
    ) -> dict:
        """Execute an authoring-relative Python script; timeout is explicit.

        Candidate USD is an intermediate geometry export, not the frozen task
        format. Native physics configuration and evidence must be added later.
        """
        workspace = SceneWorkspace.open(workspace.root)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int | float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Provide a positive finite Blender timeout")
        if type(render) is not bool:
            raise ValueError("render must be a boolean")
        if type(structure_review) is not bool or (structure_review and not render):
            raise ValueError("Structure review requires preview rendering")
        source = safe_path(workspace.root / "authoring", script)
        if source.suffix != ".py" or not source.is_file():
            raise ValueError("Select an existing authoring Python script")
        lock_path = workspace.root / "scratch" / ".blender.lock"
        with os.fdopen(os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another Blender build owns this project") from exc
            return await self._build(workspace, script, timeout, render, structure_review)

    async def _build(self, workspace, script, timeout, render, structure_review):
        identity = uuid4().hex
        directory = workspace.root / "scratch" / "builds" / identity
        directory.mkdir(parents=True)
        snapshot, output = directory / "source", directory / "output"
        snapshot.mkdir()
        output.mkdir()
        report = {
            "schema_version": 1,
            "build_id": identity,
            "status": "preparing",
            "script": script,
            "timeout_seconds": timeout,
            "render_requested": render,
            "structure_review_requested": structure_review,
            "directory": directory.relative_to(workspace.root).as_posix(),
            "native_physics": "not_run",
            "benchmark_admission": "not_requested",
        }
        evidence = workspace.root / "evidence" / f"blender-{identity}.json"
        started = time.monotonic()
        process = None
        try:
            for name in ("inputs", "authoring"):
                original = workspace.root / name
                before = inventory(original)
                shutil.copytree(original, snapshot / name)
                if inventory(snapshot / name) != before or inventory(original) != before:
                    raise ValueError("Authoring sources changed during snapshot")
            report["sources"] = inventory(snapshot)
            # Retain the exact host worker along with the selected script.
            worker = directory / "worker.py"
            shutil.copyfile(BOOTSTRAP, worker)
            shutil.copyfile(BOOTSTRAP.with_name("appearance_blender.py"), directory / "appearance_blender.py")
            request = directory / "request.json"
            request.write_text(
                json.dumps(
                    {
                        "script": str(snapshot / "authoring" / script),
                        "output": str(output),
                        "inputs": str(snapshot / "inputs"),
                        "render": render,
                        "structure_review": structure_review,
                    }
                )
                + "\n"
            )
            command = [
                str(self.executable),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(worker),
                "--",
                str(request),
            ]
            report["status"] = "running"
            write_json(evidence, report)
            environment = blender_environment(directory)
            with (directory / "blender.log").open("wb") as log:
                process = await start_process(
                    command, cwd=snapshot / "authoring", env=environment, log=log, pass_fds=self.inherited_fds
                )
                try:
                    code = await asyncio.wait_for(process.wait(), timeout)
                except TimeoutError:
                    report["status"] = "timed_out"
                    return report
            report["returncode"] = code
            if code != 0:
                report["status"] = "failed"
                return report
            artifacts = inventory(output)
            required = {"scene.blend", "scene.usdc", "scene.json"}
            if render:
                required.add("preview.png")
            if structure_review:
                required.add("structure.png")
            if not required <= artifacts.keys() or any((output / f).stat().st_size == 0 for f in required):
                raise ValueError("Blender did not produce the requested artifacts")
            if inventory(snapshot) != report["sources"]:
                raise ValueError("Build changed its source snapshot; candidate is not reproducible")
            report["artifacts"] = artifacts
            report["scene"] = json.loads((output / "scene.json").read_text())
            report["status"] = "built"
            return report
        except asyncio.CancelledError:
            report["status"] = "cancelled"
            raise
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = str(exc)
            return report
        finally:
            if process is not None:
                await stop_process(process)
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            write_json(evidence, report)
            if self.on_record is not None:
                self.on_record(report)


def inspect_build(workspace: SceneWorkspace, build_id: str) -> dict:
    """Reject stale artifacts without turning integrity into physics acceptance."""
    from embodied_studio.authoring.tools.native import identity  # The native tools import this module.

    identity(build_id, "Invalid Blender build id")
    report = json.loads((workspace.root / "evidence" / f"blender-{build_id}.json").read_text())
    if report.get("build_id") != build_id or report.get("status") != "built":
        raise ValueError("No completed Blender build")
    directory = workspace.root / "scratch" / "builds" / build_id
    if inventory(directory / "source") != report["sources"] or inventory(directory / "output") != report["artifacts"]:
        raise ValueError("Blender build source or artifacts changed")
    return report
