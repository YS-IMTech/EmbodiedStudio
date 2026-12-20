"""Public build controls and one durable deadline for GUI and CLI jobs."""

import asyncio
from dataclasses import asdict, dataclass, replace
import functools
import json
import math
import time

from embodied_studio.json_files import write_json


@dataclass(frozen=True)
class WorkflowOptions:
    appearance_critic: bool = True
    author_self_review: bool = False
    max_seconds: float | None = None

    @classmethod
    def parse(cls, value=None):
        if value is None:
            return cls()
        if not isinstance(value, dict) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError("Unknown authoring workflow option")
        result = cls(**value)
        if any(type(getattr(result, k)) is not bool for k in ("appearance_critic", "author_self_review")):
            raise ValueError("Critic and self-review controls must be boolean")
        if result.max_seconds is not None and (
            type(result.max_seconds) not in (float, int)
            or not math.isfinite(result.max_seconds)
            or result.max_seconds <= 0
        ):
            raise ValueError("Total build time must be positive and finite, or null")
        return result

    def document(self):
        return asdict(self)


def construction_deadline(function):
    """One host-owned budget across construction, review and repair, with a lock.

    A crash conservatively charges time until recovery. Only recorded host pauses
    may exclude infrastructure downtime. Reconnecting never resets consumed time.
    No model-supplied field can extend this allowance.
    """

    @functools.wraps(function)
    async def run(self, job, context):
        import fcntl

        from embodied_studio.studio.workers.supervisor import JobOutcome

        request = job["request"]
        options = WorkflowOptions.parse(request.get("workflow"))
        root = self.directory / "projects" / job["project_id"] / "scene"
        root.mkdir(parents=True, exist_ok=True)
        lock = (root / ".construction.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise ValueError("This project already has an active build")
        path = root / "construction-budget.json"
        try:
            previous = json.loads(path.read_text()) if path.exists() else None
            resume = bool(request.get("resume") or request.get("quality_cycle"))
            if resume and previous:
                if previous["options"] != options.document():
                    raise ValueError("Resume must retain the original workflow and build budget")
                state = previous
            else:
                if previous:
                    history = root / "evidence" / ("construction-budget-" + previous["job_id"] + ".json")
                    history.parent.mkdir(parents=True, exist_ok=True)
                    if not history.exists():
                        history.write_bytes(path.read_bytes())
                state = {
                    "job_id": job["id"],
                    "options": options.document(),
                    "elapsed_seconds": 0.0,
                    "started_at": time.time(),
                    "status": "running",
                }
            # A clean pause already charged the complete active interval. A crash
            # left active_since behind; conservatively charge it before admission.
            now = time.time()
            if state.get("active_since") is not None:
                state["elapsed_seconds"] += max(0, now - state["active_since"])
            state.update(active_since=now, status="running")
            write_json(path, state, durable=True)
            remaining = None if options.max_seconds is None else max(0, options.max_seconds - state["elapsed_seconds"])
            if remaining == 0:
                state.pop("active_since", None)
                state["status"] = "time_limit"
                write_json(path, state, durable=True)
                return JobOutcome(
                    "failed",
                    {"status": "stopped", "workflow": options.document()},
                    "Build budget exhausted; retained progress was not restarted",
                )
            try:
                async with asyncio.timeout(remaining) as timer:
                    owned_context = replace(context, inherited_fds=(*context.inherited_fds, lock.fileno()))
                    result = await function(self, job, owned_context)
                if timer.expired():
                    state["status"] = "time_limit"
                    return JobOutcome("failed", result.result, "Build deadline reached; exact partial result retained")
                state["status"] = result.state
                return result
            except TimeoutError:
                state["status"] = "time_limit"
                return JobOutcome(
                    "failed",
                    {"status": "stopped", "workflow": options.document()},
                    "Build budget exhausted; logs and partial artifacts retained",
                )
            finally:
                state["elapsed_seconds"] += max(0, time.time() - state.pop("active_since", now))
                write_json(path, state, durable=True)
        finally:
            lock.close()

    return run
