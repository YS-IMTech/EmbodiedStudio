"""Serial server-owned execution of durable jobs, independent of client reads.

Handlers are trusted async adapters, responsible for stopping their subprocesses.
This worker does not replay interrupted jobs or infer scene/task success.
The POSIX process lock is also passed to owned child processes by our adapters.

That inherited worker flock is the execution fence. Acquiring it afresh proves
that the previous worker and every child retaining that fence have exited. The
fact is recorded for exact interrupted job records, so an unrelated live worker
cannot make an already quiescent project's files undeletable forever.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import threading
import time

from embodied_studio.studio.backend.state import CLAIMED_STATES, Claim, JobStore, StateError
from embodied_studio.tasks.core import content_hash

QUIESCENCE_EVENT = "execution.quiescent"


class SupervisorError(RuntimeError):
    pass


@contextmanager
def worker_lock(database: Path):
    """Never unlink/unlock explicitly: inherited descriptors retain ownership."""
    path = Path(str(database) + ".worker.lock")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SupervisorError("A worker or its owned child still holds this state directory") from error
        yield fd
    finally:
        os.close(fd)


def _evidence(job):
    return {"version": 1, "basis": "exclusive_worker_lock", "fingerprint": content_hash(job)}


def has_quiescence_evidence(jobs, events):
    """Progress messages cannot forge this reserved, non-progress event kind."""
    return all(
        any(
            event["job_id"] == job["id"] and event["kind"] == QUIESCENCE_EVENT and event["details"] == _evidence(job)
            for event in events
        )
        for job in jobs
        if job["state"] == "interrupted"
    )


def _record_quiescence(store):
    """Only called while holding a freshly acquired exclusive worker flock."""
    with store.project_access(), store._write() as db:
        now = time.time()
        # A lease may not yet have expired after a worker crash. The process
        # fence is stronger evidence than that lease: its old owner is gone.
        for row in db.execute(f"SELECT id FROM jobs WHERE state IN {CLAIMED_STATES}").fetchall():
            db.execute(
                """UPDATE jobs SET state='interrupted',updated_at=?,
                   claim_token=NULL,lease_until=NULL,error=? WHERE id=?""",
                (now, "Previous worker and its owned children exited; execution outcome is unknown", row["id"]),
            )
            store._event(db, row["id"], "interrupted", now)
        for row in db.execute("SELECT * FROM jobs WHERE state='interrupted'").fetchall():
            details = json.dumps(_evidence(store._public(row)), sort_keys=True)
            if not db.execute(
                "SELECT 1 FROM events WHERE job_id=? AND kind=? AND details_json=?",
                (row["id"], QUIESCENCE_EVENT, details),
            ).fetchone():
                store._event(db, row["id"], QUIESCENCE_EVENT, now, details)


@contextmanager
def quiescent_worker_lock(store):
    with worker_lock(store.database) as fd:
        _record_quiescence(store)
        yield fd


@dataclass(frozen=True)
class JobOutcome:
    state: str
    result: dict | None = None
    error: str | None = None


@dataclass
class JobContext:
    store: JobStore
    claim: Claim
    cancel: asyncio.Event
    inherited_fds: tuple[int, ...]

    def progress(self, kind: str, details: dict) -> None:
        self.store.append_progress(self.claim, kind, details)


class JobSupervisor:
    """One local worker per state directory; one job at a time.

    Lease/poll/stop timings are execution settings, not scene repair budgets.
    A handler ignoring cancellation keeps the worker occupied; it is never
    marked cancelled while still running. Use owned-process adapters for tools.
    A renewal thread keeps the lease alive while a handler blocks the event
    loop, for example during a synchronous host evidence check.
    """

    def __init__(
        self,
        store: JobStore,
        handlers: dict,
        *,
        worker_id: str,
        lease_seconds: float,
        poll_seconds: float,
        cancel_grace_seconds: float,
    ):
        values = (lease_seconds, poll_seconds, cancel_grace_seconds)
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("Worker timings must be finite positive seconds")
        if poll_seconds >= lease_seconds / 3:
            raise ValueError("Poll interval must be less than one third of the lease")
        if not handlers or any(not callable(handler) for handler in handlers.values()):
            raise ValueError("Provide callable job handlers")
        self.store, self.handlers, self.worker_id = store, dict(handlers), worker_id
        self.lease_seconds, self.poll_seconds = lease_seconds, poll_seconds
        self.cancel_grace_seconds = cancel_grace_seconds
        self._running = False

    async def _execute(self, claim, inherited_fds, stop):
        finished = threading.Event()

        def renew():
            while not finished.wait(self.poll_seconds):
                try:
                    self.store.heartbeat(claim, lease_seconds=self.lease_seconds)
                except Exception:
                    # Never revive a lost claim or retry database failures in a
                    # loop. The supervising heartbeat and finish check ownership.
                    return

        renewal = threading.Thread(target=renew, name=f"studio-lease-{claim.job_id}", daemon=False)
        renewal.start()
        try:
            return await self._supervise(claim, inherited_fds, stop)
        finally:
            finished.set()
            # Retain the process fence until the final database operation ends.
            while renewal.is_alive():
                await asyncio.sleep(min(self.poll_seconds, 0.05))
            renewal.join()

    async def _supervise(self, claim, inherited_fds, stop):
        job = self.store.get_job(claim.job_id)
        context = JobContext(self.store, claim, asyncio.Event(), inherited_fds)
        task = asyncio.create_task(self.handlers[job["kind"]](job, context))
        loop = asyncio.get_running_loop()
        cancel_at = None
        forced = False
        ownership_lost = False
        try:
            while not task.done():
                try:
                    current = self.store.heartbeat(claim, lease_seconds=self.lease_seconds)
                except StateError:
                    ownership_lost = True
                    context.cancel.set()
                    if not forced:
                        task.cancel()
                        forced = True
                else:
                    if current["state"] == "cancel_requested" or stop.is_set():
                        context.cancel.set()
                if context.cancel.is_set() and cancel_at is None:
                    cancel_at = loop.time()
                if cancel_at is not None and loop.time() - cancel_at >= self.cancel_grace_seconds and not forced:
                    task.cancel()
                    forced = True
                await asyncio.wait({task}, timeout=self.poll_seconds)
            outcome = self._checked_outcome(task)
            if ownership_lost:
                self.store.expire_leases()
                raise SupervisorError("Execution ownership was lost; the adapter has stopped")
            try:
                return self.store.finish(
                    claim,
                    outcome.state,
                    result=outcome.result,
                    error=outcome.error,
                )
            except StateError as error:
                # The adapter can finish before the loop observes lease loss.
                # Preserve interrupted status instead of leaving a dead worker
                # indefinitely displayed as running; never replay the job.
                self.store.expire_leases()
                raise SupervisorError("Execution ownership was lost; the adapter has stopped") from error
        finally:
            if not task.done():
                context.cancel.set()
                task.cancel()
                # Do not release the worker and claim cancellation before cleanup.
                await asyncio.gather(task, return_exceptions=True)

    @staticmethod
    def _checked_outcome(task):
        """The finished handler's outcome; anything malformed becomes a failure."""
        try:
            outcome = task.result()
        except asyncio.CancelledError:
            return JobOutcome("cancelled", {"execution_stopped": True, "forced_adapter_cancellation": True})
        except Exception as error:
            # Do not put raw provider/account diagnostics in public records.
            return JobOutcome(
                "failed", error=f"Job adapter failed ({type(error).__name__}); inspect retained project evidence"
            )
        try:
            if not isinstance(outcome, JobOutcome) or outcome.state not in ("succeeded", "failed", "cancelled"):
                raise ValueError("Invalid outcome")
            if outcome.result is not None and not isinstance(outcome.result, dict):
                raise ValueError("Invalid result")
            json.dumps(outcome.result, allow_nan=False)
            if outcome.state == "failed":
                if not isinstance(outcome.error, str) or not outcome.error.strip():
                    raise ValueError("Missing failure reason")
            elif outcome.error is not None:
                raise ValueError("Unexpected failure reason")
        except (TypeError, ValueError):
            return JobOutcome("failed", error="Job adapter returned an invalid outcome")
        return outcome

    async def run(self, stop: asyncio.Event, *, once: bool = False):
        if self._running:
            raise SupervisorError("This worker is already running")
        self._running = True
        try:
            # Record cleanup proof for interrupted jobs before claiming any work.
            with quiescent_worker_lock(self.store) as fd:
                while not stop.is_set():
                    claim = self.store.claim_next(
                        self.worker_id,
                        self.handlers,
                        lease_seconds=self.lease_seconds,
                    )
                    if claim is not None:
                        await self._execute(claim, (fd,), stop)
                    if once:
                        break
                    if claim is None:
                        try:
                            await asyncio.wait_for(stop.wait(), self.poll_seconds)
                        except TimeoutError:
                            pass
        finally:
            self._running = False
