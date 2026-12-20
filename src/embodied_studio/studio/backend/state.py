"""Durable internal project/job records, not a task schema or execution engine.

Workers claim jobs with expiring ownership tokens. Browser reads never renew,
cancel, or finish a job. A supervisor must explicitly expire lost leases, and
domain workers must actually stop before acknowledging cancellation.

SQLite must live on the application's local disk. This component does not
schedule GPUs, serialize scene-workspace edits, restart workers, execute jobs,
or fence a stale worker's external side effects.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from functools import wraps
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Iterable, Iterator
from uuid import uuid4

_SCHEMA_VERSION = 1
_ACCESS_LOCKS = {}
_ACCESS_REGISTRY_LOCK = threading.Lock()
# A claimed job holds a worker lease; an active job is queued or claimed. Each tuple's text is also an SQL list.
CLAIMED_STATES = ("running", "cancel_requested")
ACTIVE_STATES = ("queued", *CLAIMED_STATES)
_OUTCOMES = ("succeeded", "failed", "cancelled")
# The longest project title, also the import file name limit; options() serves it to the GUI.
MAX_TITLE_CHARS = 200
_KIND = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_SCHEMA = (
    """CREATE TABLE projects (
        id TEXT PRIMARY KEY, title TEXT NOT NULL,
        created_at REAL NOT NULL
    )""",
    """CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id),
        kind TEXT NOT NULL, request_json TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN (
            'queued', 'running', 'cancel_requested',
            'succeeded', 'failed', 'cancelled', 'interrupted')),
        created_at REAL NOT NULL, updated_at REAL NOT NULL,
        worker_id TEXT, claim_token TEXT, lease_until REAL,
        result_json TEXT, error TEXT,
        batch_id TEXT, batch_index INTEGER,
        UNIQUE (project_id, kind, batch_id, batch_index)
    )""",
    """CREATE TABLE events (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT NOT NULL REFERENCES jobs(id),
        kind TEXT NOT NULL, created_at REAL NOT NULL,
        details_json TEXT NOT NULL
    )""",
    "CREATE INDEX job_queue ON jobs(state, kind, created_at, id)",
    "CREATE INDEX job_events ON events(job_id, sequence)",
    """CREATE TABLE project_deletions (
        project_id TEXT PRIMARY KEY REFERENCES projects(id), plan_json TEXT NOT NULL
    )""",
)


class StateError(RuntimeError):
    """Unknown records, unsupported state files, or lost worker ownership."""


def project_operation(method):
    """Serialize project filesystem operations with deletion, including CLI calls."""

    @wraps(method)
    def call(self, *args, **kwargs):
        with self.studio.store.project_access():
            return method(self, *args, **kwargs)

    return call


@dataclass(frozen=True)
class Claim:
    """Worker-only capability; do not expose the token in a browser response."""

    job_id: str
    token: str


def _json(value: dict) -> str:
    if not isinstance(value, dict):
        raise ValueError("Job requests, results, and event details must be objects")
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _label(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _title(value: str) -> str:
    title = _label(value, "Title")
    if len(title) > MAX_TITLE_CHARS:
        raise ValueError(f"Use a project title up to {MAX_TITLE_CHARS} characters")
    return title


def _kind(value: str) -> str:
    if not isinstance(value, str) or not _KIND.fullmatch(value):
        raise ValueError("Kinds must be short lowercase names, optionally namespaced")
    return value


def _duration(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("Lease duration must be a positive number of seconds")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Lease duration must be a positive number of seconds")
    return float(value)


class JobStore:
    """Internal persistence boundary for a single Studio application.

    Payloads contain non-secret input and fixed resource/configuration references.
    Credential handling is a separate responsibility. Store methods open and
    close their own database connections so callers do not own job lifetime.
    """

    def __init__(self, database: Path) -> None:
        self.database = Path(database).expanduser().resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
        with self._write() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
            elif version != _SCHEMA_VERSION:
                raise StateError(f"Unsupported state schema: {version}")

    @contextmanager
    def project_access(self):
        # One reentrant gate per database and process; flock also fences other
        # Studio/CLI processes. Workers use durable active job states instead.
        with _ACCESS_REGISTRY_LOCK:
            lock, local = _ACCESS_LOCKS.setdefault(str(self.database), (threading.RLock(), threading.local()))
        with lock:
            if getattr(local, "depth", 0):
                local.depth += 1
                try:
                    yield
                finally:
                    local.depth -= 1
                return
            fd = os.open(str(self.database) + ".projects.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                local.depth = 1
                yield
            finally:
                local.depth = 0
                os.close(fd)

    def project_deletion(self, project_id):
        with self._connect() as db:
            row = db.execute("SELECT plan_json FROM project_deletions WHERE project_id=?", (project_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def deletion_records(self, project_id, *, include_other_results=False):
        """Unpaginated ownership records; deletion must include old runs too."""
        with self._connect() as db:
            project = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
            if project is None:
                raise StateError(f"Unknown project: {project_id}")
            jobs = [self._public(row) for row in db.execute("SELECT * FROM jobs")]
            events = [
                {"kind": row["kind"], "job_id": row["job_id"], "details": json.loads(row["details_json"])}
                for row in db.execute(
                    "SELECT events.* FROM events JOIN jobs ON jobs.id=events.job_id "
                    "WHERE jobs.project_id=? OR (? AND events.kind='progress.evaluation_started')",
                    (project_id, include_other_results),
                )
            ]
            return dict(project), jobs, events

    def begin_project_deletion(self, project_id, plan):
        with self._write() as db:
            if db.execute(
                f"SELECT id FROM jobs WHERE project_id=? AND state IN {ACTIVE_STATES}",
                (project_id,),
            ).fetchone():
                raise StateError("Stop all queued or running jobs before deleting this project.")
            db.execute(
                "INSERT OR IGNORE INTO project_deletions(project_id,plan_json) VALUES(?,?)",
                (project_id, _json(plan)),
            )

    def finish_project_deletion(self, project_id):
        with self._write() as db:
            if not db.execute("SELECT project_id FROM project_deletions WHERE project_id=?", (project_id,)).fetchone():
                raise StateError("Project deletion has not started")
            db.execute("DELETE FROM events WHERE job_id IN (SELECT id FROM jobs WHERE project_id=?)", (project_id,))
            db.execute("DELETE FROM jobs WHERE project_id=?", (project_id,))
            db.execute("DELETE FROM project_deletions WHERE project_id=?", (project_id,))
            db.execute("DELETE FROM projects WHERE id=?", (project_id,))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(str(self.database), timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            yield db
        finally:
            db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def _job(db: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise StateError(f"Unknown job: {job_id}")
        return row

    @staticmethod
    def _public(row: sqlite3.Row) -> dict:
        data = dict(row)
        data.pop("claim_token")
        data["request"] = json.loads(data.pop("request_json"))
        result = data.pop("result_json")
        data["result"] = None if result is None else json.loads(result)
        return data

    @staticmethod
    def _event(
        db: sqlite3.Connection,
        job_id: str,
        kind: str,
        now: float,
        details_json: str = "{}",
    ) -> None:
        db.execute(
            "INSERT INTO events(job_id,kind,created_at,details_json) VALUES(?,?,?,?)",
            (job_id, kind, now, details_json),
        )

    @classmethod
    def _owned(
        cls,
        db: sqlite3.Connection,
        claim: Claim,
        now: float,
    ) -> sqlite3.Row:
        row = cls._job(db, claim.job_id)
        if (
            row["state"] not in CLAIMED_STATES
            or row["claim_token"] != claim.token
            or row["lease_until"] is None
            or row["lease_until"] <= now
        ):
            raise StateError("Worker no longer owns an active, unexpired claim")
        return row

    def create_project(self, title: str) -> dict:
        project = {
            "id": uuid4().hex,
            "title": _title(title),
            "created_at": time.time(),
        }
        with self._write() as db:
            db.execute(
                "INSERT INTO projects(id,title,created_at) VALUES(:id,:title,:created_at)",
                project,
            )
        return project

    def list_projects(self) -> list[dict]:
        with self._connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM projects ORDER BY created_at,id")]

    def publish_project(self, title: str, identity: str) -> dict:
        """Publish a completely staged import; retries return the same project."""
        if not re.fullmatch(r"[a-f0-9]{32}", identity):
            raise ValueError("Invalid project identity")
        project = {"id": identity, "title": _title(title), "created_at": time.time()}
        with self.project_access(), self._write() as db:
            previous = db.execute("SELECT * FROM projects WHERE id=?", (identity,)).fetchone()
            if previous:
                return dict(previous)
            db.execute("INSERT INTO projects(id,title,created_at) VALUES(:id,:title,:created_at)", project)
        return project

    def has_active_jobs(self, project_id: str) -> bool:
        with self._connect() as db:
            return (
                db.execute(
                    f"SELECT 1 FROM jobs WHERE project_id=? AND state IN {ACTIVE_STATES} LIMIT 1", (project_id,)
                ).fetchone()
                is not None
            )

    def submit(self, project_id: str, kind: str, request: dict) -> dict:
        kind, encoded = _kind(kind), _json(request)
        job_id, now = uuid4().hex, time.time()
        with self.project_access(), self._write() as db:
            if (
                db.execute(
                    "SELECT id FROM projects WHERE id=?",
                    (project_id,),
                ).fetchone()
                is None
            ):
                raise StateError(f"Unknown project: {project_id}")
            if db.execute("SELECT project_id FROM project_deletions WHERE project_id=?", (project_id,)).fetchone():
                raise StateError("Project deletion is incomplete. Retry deletion before using this project.")
            db.execute(
                """INSERT INTO jobs(
                    id,project_id,kind,request_json,state,created_at,updated_at
                ) VALUES(?,?,?,?,'queued',?,?)""",
                (job_id, project_id, kind, encoded, now, now),
            )
            self._event(db, job_id, "queued", now)
            return self._public(self._job(db, job_id))

    def get_job(self, job_id: str) -> dict:
        with self._connect() as db:
            return self._public(self._job(db, job_id))

    def submit_batch(self, project_id: str, kind: str, requests: list[dict], *, batch_id: str) -> list[dict]:
        """One transaction and the recorded batch membership make HTTP retries safe for a batch."""
        kind = _kind(kind)
        if not requests or not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("A batch requires requests and an identity")
        encoded = [_json(request) for request in requests]
        ids = [uuid4().hex for _ in encoded]
        now = time.time()
        with self.project_access(), self._write() as db:
            if db.execute("SELECT id FROM projects WHERE id=?", (project_id,)).fetchone() is None:
                raise StateError(f"Unknown project: {project_id}")
            if db.execute("SELECT project_id FROM project_deletions WHERE project_id=?", (project_id,)).fetchone():
                raise StateError("Project deletion is incomplete")
            prior = db.execute(
                "SELECT * FROM jobs WHERE project_id=? AND kind=? AND batch_id=? ORDER BY batch_index",
                (project_id, kind, batch_id),
            ).fetchall()
            if prior:
                if len(prior) != len(encoded):
                    raise ValueError("This batch identity has a different task count")
                if any(row["request_json"] != value for row, value in zip(prior, encoded)):
                    raise ValueError("This batch identity already belongs to different requests")
                return [self._public(row) for row in prior]
            for index, (identity, value) in enumerate(zip(ids, encoded)):
                db.execute(
                    """INSERT INTO jobs(
                        id,project_id,kind,request_json,state,created_at,updated_at,batch_id,batch_index
                    ) VALUES(?,?,?,?,'queued',?,?,?,?)""",
                    (identity, project_id, kind, value, now, now, batch_id, index),
                )
                self._event(db, identity, "queued", now, _json({"batch_id": batch_id, "batch_size": len(encoded)}))
            return [self._public(self._job(db, identity)) for identity in ids]

    def list_jobs(self, project_id: str) -> list[dict]:
        with self._connect() as db:
            if (
                db.execute(
                    "SELECT id FROM projects WHERE id=?",
                    (project_id,),
                ).fetchone()
                is None
            ):
                raise StateError(f"Unknown project: {project_id}")
            return [
                self._public(row)
                for row in db.execute(
                    """SELECT * FROM jobs WHERE project_id=?
                       ORDER BY created_at DESC,id DESC""",
                    (project_id,),
                )
            ]

    def events(self, job_id: str, *, after: int = 0, limit: int = 200) -> list[dict]:
        if type(after) is not int or after < 0:
            raise ValueError("Event cursor must be a non-negative integer")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Event page size must be between 1 and 1000")
        with self._connect() as db:
            self._job(db, job_id)
            records = []
            for row in db.execute(
                """SELECT * FROM events WHERE job_id=? AND sequence>?
                   ORDER BY sequence LIMIT ?""",
                (job_id, after, limit),
            ):
                item = dict(row)
                item["details"] = json.loads(item.pop("details_json"))
                records.append(item)
            return records

    def claim_next(
        self,
        worker_id: str,
        kinds: Iterable[str],
        *,
        lease_seconds: float,
    ) -> Claim | None:
        worker_id, duration = _label(worker_id, "Worker identity"), _duration(lease_seconds)
        if isinstance(kinds, str):
            raise ValueError("Pass a collection of supported job kinds")
        kinds = sorted({_kind(kind) for kind in kinds})
        if not kinds:
            raise ValueError("At least one supported job kind is required")
        placeholders = ",".join("?" for _ in kinds)
        with self._write() as db:
            now = time.time()
            row = db.execute(
                f"""SELECT id FROM jobs WHERE state='queued'
                    AND kind IN ({placeholders}) ORDER BY created_at,id LIMIT 1""",
                kinds,
            ).fetchone()
            if row is None:
                return None
            claim = Claim(row["id"], uuid4().hex)
            db.execute(
                """UPDATE jobs SET state='running',worker_id=?,claim_token=?,
                   lease_until=?,updated_at=? WHERE id=?""",
                (worker_id, claim.token, now + duration, now, claim.job_id),
            )
            self._event(db, claim.job_id, "claimed", now, _json({"worker_id": worker_id}))
            return claim

    def heartbeat(self, claim: Claim, *, lease_seconds: float) -> dict:
        duration = _duration(lease_seconds)
        with self._write() as db:
            now = time.time()
            self._owned(db, claim, now)
            db.execute(
                "UPDATE jobs SET lease_until=?,updated_at=? WHERE id=?",
                (now + duration, now, claim.job_id),
            )
            return self._public(self._job(db, claim.job_id))

    def append_progress(self, claim: Claim, kind: str, details: dict) -> None:
        kind, encoded = _kind(kind), _json(details)
        with self._write() as db:
            now = time.time()
            self._owned(db, claim, now)
            # Progress entries cannot masquerade as lifecycle transitions.
            self._event(db, claim.job_id, "progress." + kind, now, encoded)
            db.execute(
                "UPDATE jobs SET updated_at=? WHERE id=?",
                (now, claim.job_id),
            )

    def request_cancel(self, job_id: str) -> dict:
        with self._write() as db:
            row, now = self._job(db, job_id), time.time()
            state = {"queued": "cancelled", "running": "cancel_requested"}.get(row["state"])
            if state is not None:
                db.execute(
                    "UPDATE jobs SET state=?,updated_at=? WHERE id=?",
                    (state, now, job_id),
                )
                self._event(db, job_id, state, now)
            return self._public(self._job(db, job_id))

    def finish(
        self,
        claim: Claim,
        outcome: str,
        *,
        result: dict | None = None,
        error: str | None = None,
    ) -> dict:
        """Record actual worker outcome, not presumed success/cancellation.

        A cancellation request may race with real completion. It remains in
        the event history; the worker must report what actually happened.
        """
        if outcome not in _OUTCOMES:
            raise ValueError("Outcome must be succeeded, failed, or cancelled")
        if outcome == "failed":
            error = _label(error, "Failure reason")
        elif error is not None:
            raise ValueError("Only failed outcomes take a failure reason")
        encoded = None if result is None else _json(result)
        with self._write() as db:
            now = time.time()
            self._owned(db, claim, now)
            db.execute(
                """UPDATE jobs SET state=?,result_json=?,error=?,updated_at=?,
                   claim_token=NULL,lease_until=NULL WHERE id=?""",
                (outcome, encoded, error, now, claim.job_id),
            )
            self._event(db, claim.job_id, outcome, now)
            return self._public(self._job(db, claim.job_id))

    def expire_leases(self) -> list[str]:
        """Mark lost execution ownership; never requeue or rerun a job."""
        with self._write() as db:
            now = time.time()
            rows = db.execute(
                f"""SELECT id FROM jobs WHERE state IN {CLAIMED_STATES}
                   AND lease_until<=? ORDER BY created_at,id""",
                (now,),
            ).fetchall()
            for row in rows:
                db.execute(
                    """UPDATE jobs SET state='interrupted',updated_at=?,
                       claim_token=NULL,lease_until=NULL,error=? WHERE id=?""",
                    (now, "Worker lease expired; execution outcome is unknown", row["id"]),
                )
                self._event(db, row["id"], "interrupted", now)
            return [row["id"] for row in rows]
