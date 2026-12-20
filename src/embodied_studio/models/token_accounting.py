"""Durable, host-owned model usage; never part of a versioned scene or budget.

Operations are model turns, requests are transport attempts. Only requests are
summed. App-server notifications are a partial fallback, not an additional bill.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from embodied_studio.json_files import json_text, write_json

FIELDS = ("input", "output", "total", "cached_input", "cache_write_input", "reasoning_output")
ALIASES = {
    "input": ("input_tokens", "inputTokens", "prompt_tokens"),
    "output": ("output_tokens", "outputTokens", "completion_tokens"),
    "total": ("total_tokens", "totalTokens"),
    "cached_input": ("cachedInputTokens", "cached_input_tokens"),
    "cache_write_input": ("cacheWriteInputTokens", "cache_creation_input_tokens"),
    "reasoning_output": ("reasoningOutputTokens", "reasoning_tokens"),
}
# The source of a request row: the HTTP capture of each recorder (the Codex proxy, native CLI clients,
# Claude on Amazon Bedrock and on the Anthropic API), an app-server notification, or no report at all.
SOURCES = frozenset(
    {
        "responses_http",
        "native_cli_http",
        "claude_bedrock_http",
        "claude_anthropic_http",
        "app_server_notification",
        "missing",
    }
)
_context = ContextVar("model_usage_context", default=None)


def counters(raw):
    raw = raw if isinstance(raw, dict) else {}
    result = {
        key: next((raw[n] for n in names if type(raw.get(n)) is int and raw[n] >= 0), None)
        for key, names in ALIASES.items()
    }
    for key, parents, child in (
        ("cached_input", ("input_tokens_details", "prompt_tokens_details"), "cached_tokens"),
        ("cache_write_input", ("input_tokens_details",), "cache_write_tokens"),
        ("reasoning_output", ("output_tokens_details", "completion_tokens_details"), "reasoning_tokens"),
    ):
        for parent in parents:
            detail = raw.get(parent)
            value = detail.get(child) if isinstance(detail, dict) else None
            if result[key] is None and type(value) is int and value >= 0:
                result[key] = value
    if result["total"] is None and result["input"] is not None and result["output"] is not None:
        result["total"] = result["input"] + result["output"]
    return result


def numeric_usage(raw):
    """Allowlist counters, excluding response text, endpoints and credentials."""
    if not isinstance(raw, dict):
        return {}
    names = {n for aliases in ALIASES.values() for n in aliases} | {
        "cached_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
    }
    result = {k: v for k, v in raw.items() if k in names and type(v) is int and v >= 0}
    for name in ("input_tokens_details", "output_tokens_details", "prompt_tokens_details", "completion_tokens_details"):
        if isinstance(raw.get(name), dict):
            result[name] = numeric_usage(raw[name])
    return result


def request_usage(raw):
    """The counters of one model request from a Codex usage notification.

    A notification with no input or output tokens is Codex's estimate of the context size; it describes no
    request and must not replace the counters of the last one.
    """
    usage = numeric_usage(raw)
    values = counters(usage)
    return usage if values["input"] or values["output"] else {}


def summarize(rows):
    rows = list(rows)
    known = [r for r in rows if all(r["tokens"].get(k) is not None for k in ("input", "output", "total"))]
    resolved = [r for r in known if r.get("coverage_complete")]
    complete = bool(rows) and len(known) == len(rows) and all(r.get("coverage_complete") for r in rows)
    totals = {
        k: sum(v) if (v := [r["tokens"][k] for r in rows if r["tokens"].get(k) is not None]) else None for k in FIELDS
    }
    return {
        "status": "complete"
        if complete
        else "partial"
        if any(v is not None for v in totals.values())
        else "unavailable",
        **totals,
        "reported_requests": len(known),
        "expected_requests": len(rows),
        "unknown_requests": len(rows) - len(resolved),
        "unknown_failed_requests": sum(
            r.get("outcome") in {"failed", "interrupted", "incomplete", "cancelled", "started", "unknown"}
            and r not in resolved
            for r in rows
        ),
        "coverage_complete": complete,
        "request_count_is_lower_bound": any(not r.get("coverage_complete") for r in rows),
    }


def validate_document(value):
    """Validate the portable, numeric-only server→client usage receipt."""
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != 1
        or not isinstance(value.get("operation_id"), str)
        or not isinstance(value.get("requests"), list)
    ):
        raise ValueError("Invalid model usage receipt")
    for row in value["requests"]:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or row.get("operation_id") != value["operation_id"]
            or type(row.get("coverage_complete")) is not bool
            or row.get("source") not in SOURCES
            or not isinstance(row.get("raw_usage"), dict)
            or numeric_usage(row["raw_usage"]) != row["raw_usage"]
            or row.get("tokens") != counters(row["raw_usage"])
        ):
            raise ValueError("Invalid model usage request")
    if value.get("total") != summarize(value["requests"]):
        raise ValueError("Invalid model usage total")
    return value


class UsageLedger:
    def __init__(self, path):
        self.path = Path(path).resolve()

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS operations (id TEXT PRIMARY KEY, labels TEXT, outcome TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS requests (
            id TEXT PRIMARY KEY, operation TEXT NOT NULL, source TEXT NOT NULL,
            tokens TEXT NOT NULL, raw TEXT NOT NULL, outcome TEXT NOT NULL, complete INTEGER NOT NULL)""")
        return db

    def begin(self, labels):
        identity = uuid4().hex
        with self._connect() as db:
            db.execute(
                "INSERT INTO operations VALUES (?,?,?)", (identity, json.dumps(labels, sort_keys=True), "started")
            )
        return Operation(self, identity, labels)

    def finish(self, identity, outcome):
        with self._connect() as db:
            db.execute("UPDATE operations SET outcome=? WHERE id=? AND outcome='started'", (outcome, identity))

    def record(self, identity, operation, source, raw=None, *, outcome="started", complete=False):
        if source not in SOURCES:
            raise ValueError(f"Unknown model usage source: {source}")
        raw = numeric_usage(raw)
        with self._connect() as db:
            old = db.execute("SELECT operation,source,raw FROM requests WHERE id=?", (identity,)).fetchone()
            if old and old[:2] != (operation, source):
                raise ValueError("Usage request identity belongs to another operation")
            # Late failure/cleanup cannot erase already observed usage.
            raw = {**(json.loads(old[2]) if old else {}), **raw}
            db.execute(
                """INSERT INTO requests VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET tokens=excluded.tokens,raw=excluded.raw,
                outcome=excluded.outcome,complete=excluded.complete""",
                (identity, operation, source, json.dumps(counters(raw)), json.dumps(raw), outcome, int(complete)),
            )

    def rows(self, **selection):
        if not self.path.exists():
            return []
        # API reads do not create, repair, replay or increment ledger entries.
        db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        try:
            operations = db.execute("SELECT id,labels,outcome FROM operations ORDER BY rowid").fetchall()
            requests = db.execute(
                "SELECT id,operation,source,tokens,raw,outcome,complete FROM requests ORDER BY rowid"
            ).fetchall()
        finally:
            db.close()
        result = []
        for identity, labels, outcome in operations:
            labels = json.loads(labels)
            if any((identity if k == "operation_id" else labels.get(k)) != v for k, v in selection.items()):
                continue
            records = [r for r in requests if r[1] == identity]
            # Provider HTTP usage supersedes the lossy app-server projection.
            http = [r for r in records if r[2] == "responses_http"]
            for row in http or records:
                rid, _, source, tokens, raw, status, complete = row
                result.append(
                    {
                        **labels,
                        "id": rid,
                        "operation_id": identity,
                        "source": source,
                        "tokens": json.loads(tokens),
                        "raw_usage": json.loads(raw),
                        "outcome": (
                            outcome if source == "app_server_notification" and outcome != "started" else status
                        ),
                        "coverage_complete": bool(complete),
                    }
                )
            if not records and outcome != "not_submitted":
                result.append(
                    {
                        **labels,
                        "id": identity + ":unknown",
                        "operation_id": identity,
                        "source": "missing",
                        "tokens": counters(None),
                        "raw_usage": {},
                        "outcome": outcome,
                        "coverage_complete": False,
                    }
                )
        return result

    def summary(self, **selection):
        return summarize(self.rows(**selection))

    def report(self, **selection):
        rows = self.rows(**selection)
        groups = {}
        for row in rows:
            key = (row.get("cycle_id"), row.get("stage"), row.get("round"))
            groups.setdefault(key, []).append(row)
        rounds = []
        for (cycle, stage, number), values in groups.items():
            item = {"cycle_id": cycle, "stage": stage, "round": number, "tokens": summarize(values)}
            if stage == "B":
                item["cumulative_b"] = summarize(
                    row
                    for row in rows
                    if row.get("cycle_id") == cycle
                    and row.get("stage") == "B"
                    and type(number) is int
                    and type(row.get("round")) is int
                    and row["round"] <= number
                )
            rounds.append(item)
        return {
            "schema_version": 1,
            "total": summarize(rows),
            "stage_a": summarize(r for r in rows if r.get("stage") == "A"),
            "stage_b": summarize(r for r in rows if r.get("stage") == "B"),
            "first_critic": summarize(r for r in rows if r.get("stage") == "B" and r.get("round") == 0),
            "evidence_delivery": summarize(
                r for r in rows if r.get("stage") == "B" and r.get("component") == "platform_evidence_supplement"
            ),
            "components": [
                {
                    "component": component,
                    "tokens": summarize(r for r in rows if r.get("stage") == "B" and r.get("component") == component),
                }
                for component in sorted({r["component"] for r in rows if r.get("stage") == "B" and r.get("component")})
            ],
            "rounds": rounds,
            "definition": "Provider usage where captured; UNKNOWN/incomplete elsewhere. Cache/reasoning are subsets. "
            "Includes failed, interrupted and unselected candidates. Never a task execution budget.",
        }


class Operation:
    def __init__(self, ledger, identity, labels):
        self.ledger, self.id, self.labels = ledger, identity, labels
        self.thread_id = self.turn_id = None

    def observe(self, event):
        params = event.get("params", {})
        if params.get("threadId") != self.thread_id or (
            self.turn_id and params.get("turnId", self.turn_id) != self.turn_id
        ):
            return
        if event.get("method") == "thread/tokenUsage/updated":
            usage = params.get("tokenUsage") or {}
            raw = request_usage(usage.get("last"))
            if raw:
                # A cumulative snapshot is an event identity ONLY. Never bill its
                # totals, which may include preceding turns/resumed history.
                totals = numeric_usage(usage.get("total")) or raw
                self.ledger.record(
                    self.id + ":" + json_text(totals, canonical=True),
                    self.id,
                    "app_server_notification",
                    raw,
                    outcome="reported",
                    complete=False,
                )
        if event.get("method") == "turn/completed":
            turn = params.get("turn") or {}
            if not self.turn_id or turn.get("id") == self.turn_id:
                self.ledger.finish(self.id, turn.get("status", "unknown"))

    def document(self):
        rows = self.ledger.rows(operation_id=self.id)
        return {"schema_version": 1, "operation_id": self.id, "requests": rows, "total": summarize(rows)}


def construction_ledger(workspace):
    root = Path(workspace.root).resolve()
    # Sibling of scene: activate/retain/import/edit cannot replace these bytes.
    return UsageLedger(root.parent / "token-accounting.sqlite3")


@contextmanager
def usage_scope(*, ledger=None, **labels):
    previous = _context.get()
    state = {
        "ledger": ledger or (previous or {}).get("ledger"),
        "labels": {**(previous or {}).get("labels", {}), **labels},
    }
    token = _context.set(state)
    try:
        yield state
    finally:
        _context.reset(token)


def bind_usage(**labels):
    previous = _context.get()
    if previous:
        _context.set({**previous, "labels": {**previous["labels"], **labels}})


def operation_factory(fallback):
    state = _context.get()
    ledger = state["ledger"] if state and state["ledger"] else UsageLedger(Path(fallback) / "token-accounting.sqlite3")
    labels = {"stage": "evaluation", "round": None, "cycle_id": None, **(state["labels"] if state else {})}
    return lambda: ledger.begin(labels)


async def in_usage_scope(operation, **labels):
    with usage_scope(**labels):
        return await operation


def account_author(function):
    @wraps(function)
    async def wrapped(workspace, *args, **kwargs):
        state = _context.get()
        ledger = (state or {}).get("ledger") or construction_ledger(workspace)
        with usage_scope(
            ledger=ledger,
            **({"stage": "A", "round": None, "cycle_id": None} if state is None else {}),
            component="author",
        ):
            result = await function(workspace, *args, **kwargs)
            result["token_accounting"] = construction_ledger(workspace).report()
            return result

    return wrapped


def account_component(name):
    def decorate(function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            with usage_scope(component=name):
                return await function(*args, **kwargs)

        return wrapped

    return decorate


def account_construction_job(function):
    @wraps(function)
    async def wrapped(self, job, context):
        ledger = UsageLedger(self.directory / "projects" / job["project_id"] / "token-accounting.sqlite3")
        with usage_scope(
            ledger=ledger,
            job_id=job["id"],
            cycle_id=job["request"].get("quality_cycle", job["id"]),
            stage="A",
            round=None,
        ):
            try:
                return await function(self, job, context)
            finally:
                write_json(
                    self.directory / "jobs" / job["id"] / "token-accounting.json",
                    ledger.report(job_id=job["id"]),
                    ensure_ascii=False,
                )

    return wrapped
