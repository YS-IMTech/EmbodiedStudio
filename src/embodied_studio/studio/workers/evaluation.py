"""Durable jobs execute the same CLI evaluator in an owned process group."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import signal
import sys

from embodied_studio.evaluation.evaluation import (
    ROOT,
    EvaluationConfig,
    evaluation_plan,
    source_environment,
    validate_result,
)
from embodied_studio.json_files import write_json
from embodied_studio.studio.workers.supervisor import JobOutcome

_REQUEST_FIELDS = {"config", "task_identity", "execution_budget", "robots"}
# Seconds a cancelled controller has to exit before its process group is killed.
STOP_GRACE_SECONDS = 5
# The job file that lists the result directory of each evaluation run.
RESULT_DIRECTORIES = "result-directories.json"


class EvaluationJob:
    def __init__(self, state_directory):
        self.state = Path(state_directory).resolve()
        self.directory = self.state / "jobs"
        self.root = ROOT.resolve()

    def prepare(self, job):
        request = job["request"]
        if (
            not isinstance(request, dict)
            or not _REQUEST_FIELDS <= set(request)
            or set(request) - {*_REQUEST_FIELDS, "benchmark"}
            or not isinstance(request["config"], dict)
        ):
            raise ValueError("Evaluation jobs require a config, task identity, execution budget and robots")
        try:
            config = EvaluationConfig.from_record(request["config"], self.state)
        except TypeError as error:
            raise ValueError(f"Invalid evaluation configuration: {error}") from error
        manifest = config.validate_sources()
        from embodied_studio.tasks.execution_budget import budget_for_config

        if request["execution_budget"] != budget_for_config(config):
            raise ValueError("Execution budget changed after queueing. Review the effective budget and submit again.")
        if request["task_identity"] != {key: manifest[key] for key in ("id", "version")}:
            raise ValueError("The saved task no longer matches the queued task identity. Select the task again.")
        settings = config.resolved_policy_settings()
        if "endpoint" not in settings:
            raise ValueError("Background evaluations require the independent model service")
        attempt = self.directory / job["id"]
        attempt.mkdir(parents=True, exist_ok=False)
        policy_file = attempt / "policy.json"
        write_json(policy_file, settings)
        config = replace(config, policy_config=str(policy_file))
        config_file = attempt / "evaluation.json"
        write_json(config_file, asdict(config))
        plans = evaluation_plan(config, run_id=job["id"])
        if any(Path(plan["result_file"]).parent.exists() for plan in plans):
            raise ValueError("This job already has a result directory; interrupted jobs are never replayed")
        write_json(attempt / RESULT_DIRECTORIES, [plan["result_file"] for plan in plans])
        return config, settings, config_file, plans

    async def _stop(self, process):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        if process.returncode is None:
            try:
                await asyncio.wait_for(process.wait(), STOP_GRACE_SECONDS)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)

    async def __call__(self, job, context):
        try:
            config, settings, config_file, plans = self.prepare(job)
        except (ValueError, OSError) as error:
            return JobOutcome("failed", error=f"Evaluation setup failed: {error}")
        command, env = self._controller_command(job, context, config, config_file)
        cancelled, code = await self._run_controller(job, context, command, env, config_file.parent, settings, plans)
        if cancelled:
            return JobOutcome("cancelled", {"run_id": job["id"], "execution_stopped": True})
        if code != 0:
            return JobOutcome("failed", {"run_id": job["id"]}, self._failure(plans))
        return JobOutcome("succeeded", {"run_id": job["id"], "evaluations": self._reports(config, plans)})

    def _controller_command(self, job, context, config, config_file):
        """The CLI evaluator command and environment for this job's controller process."""
        command = [
            sys.executable,
            "-u",
            "-m",
            "embodied_studio",
            "eval",
            "run",
            "--config",
            str(config_file),
            "--run-id",
            job["id"],
        ]
        if context.inherited_fds:
            command.extend(["--worker-lock-fd", str(context.inherited_fds[0])])
        env = {**os.environ, **source_environment(self.root, config.sim_gpu)}
        # The controller does not consume CUDA; simulation reselects the physical GPU itself.
        env.pop("CUDA_VISIBLE_DEVICES", None)
        return command, env

    async def _run_controller(self, job, context, command, env, attempt, settings, plans):
        """Run the controller until it exits or the job is cancelled; returns (cancelled, exit code).

        The controller is always stopped and each run persisted before this returns.
        """
        cancelled, process, code = False, None, None

        async def cleanup():
            if process is not None:
                await self._stop(process)
            from embodied_studio.models.service.remote import close_remote_sessions

            for plan in plans:
                await asyncio.to_thread(close_remote_sessions, Path(plan["result_file"]).parent / "policy")

        try:
            with (attempt / "worker.log").open("xb") as log:
                spawning = asyncio.create_task(
                    asyncio.create_subprocess_exec(
                        *command,
                        cwd=self.root,
                        env=env,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                        pass_fds=context.inherited_fds,
                    )
                )
                try:
                    process = await asyncio.shield(spawning)
                except BaseException:
                    process = await spawning
                    raise
                context.progress(
                    "evaluation_started",
                    {
                        "run_id": job["id"],
                        "process_id": process.pid,
                        "results": [plan["result_file"] for plan in plans],
                    },
                )
                waiter, cancel_waiter = asyncio.create_task(process.wait()), asyncio.create_task(context.cancel.wait())
                try:
                    await asyncio.wait({waiter, cancel_waiter}, return_when=asyncio.FIRST_COMPLETED)
                    cancelled = context.cancel.is_set()
                    if not cancelled:
                        code = waiter.result()
                finally:
                    cancel_waiter.cancel()
                    await asyncio.gather(cancel_waiter, return_exceptions=True)
        except asyncio.CancelledError:
            cancelled = True
        finally:
            # Never acknowledge cancellation while the native child or its account conversation is alive.
            cleaning = asyncio.create_task(cleanup())
            try:
                await asyncio.shield(cleaning)
            except asyncio.CancelledError:
                cancelled = True
                await cleaning
            for plan in plans:
                path = Path(plan["result_file"]).parent / "experiment.json"
                if cancelled and path.is_file():
                    manifest = json.loads(path.read_text())
                    manifest.update(status="cancelled", error="Stopped by the background worker")
                    write_json(path, manifest)
                from embodied_studio.evaluation.records.evaluation_results import persist_run

                try:
                    persist_run(path.parent, state="cancelled" if cancelled else None)
                except Exception as error:
                    context.progress("result_summary_pending", {"error_type": type(error).__name__})
        return cancelled, code

    @staticmethod
    def _reports(config, plans):
        """Each task's result file with its validated result."""
        reports = []
        for plan in plans:
            path = Path(plan["result_file"])
            result = validate_result(path, config.episodes)
            reports.append({"task": plan["task"], "result_file": str(path), "result": result})
        return reports

    @staticmethod
    def _failure(plans):
        """The error the failed run recorded, as its summary shows it; otherwise where to look."""
        from embodied_studio.evaluation.records.evaluation_results import read_json

        for plan in plans:
            summary = read_json(Path(plan["result_file"]).parent / "evaluation-summary.json", {})
            if isinstance(summary, dict) and summary.get("error"):
                return summary["error"]
        return "Evaluator failed; inspect the saved run logs"
