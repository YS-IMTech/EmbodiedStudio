"""Opt-in, durable inference delivery for a still-running policy decision.

This does not restore a simulator or a policy.act stack. A lost acknowledgement
is recovered by reading the same request's durable response. An unknown upstream
outcome is never converted into permission to invoke the model again.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import time

from embodied_studio.json_files import json_text, write_json

# Seconds between two queries for a request whose outcome is still unknown.
POLL_SECONDS = 1.0
SINGLE_ATTEMPT_BYPASS = "Durable inference does not permit a single-attempt bypass"


def durable_json(path, value):
    """A model-session record: canonical UTF-8, fsynced before the caller acknowledges it, owner-only (0600)."""
    write_json(path, value, canonical=True, ensure_ascii=False, durable=True, private=True)


def checked_identity(value):
    if not isinstance(value, str) or re.fullmatch("[a-f0-9]{32}", value) is None:
        raise ValueError("Invalid inference identity")
    return value


class RequestStore:
    """A single request's response and history, independent of WebSocket IDs."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _directory(self, session, request_id):
        return self.root / checked_identity(session) / checked_identity(request_id)

    @contextmanager
    def _locked(self, session, request_id):
        directory = self._directory(session, request_id)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            yield directory

    def begin(self, session, request_id):
        """Only the first persisted submission owns permission to call upstream."""
        with self._locked(session, request_id) as directory:
            path = directory / "state.json"
            if path.exists():
                return self._read(directory), False
            state = {
                "schema_version": 1,
                "session_id": session,
                "inference_request_id": request_id,
                "phase": "submitted",
                "submitted_at": time.time(),
                "events": [],
                "scope": "Inference delivery only; it never restores a conversation",
            }
            durable_json(path, state)
            return state, True

    def _read(self, directory):
        return json.loads((directory / "state.json").read_text())

    def status(self, session, request_id):
        with self._locked(session, request_id) as directory:
            if not (directory / "state.json").exists():
                return {"phase": "not_submitted"}
            state = self._read(directory)
            result = {"inference_state": state}
            if state["phase"] == "response_durable":
                # A prior writer may have failed *after* rename but before
                # fsync returned. Seeing valid bytes is not a durability proof.
                # Re-establish the barrier before every delivery, including
                # recovery in a different process. Failure propagates, no ACK.
                for name in ("response.json", "state.json"):
                    with (directory / name).open("rb") as stream:
                        os.fsync(stream.fileno())
                for parent in (directory, directory.parent, self.root, self.root.parent):
                    fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                result["response"] = json.loads((directory / "response.json").read_text())
            return result

    def complete(self, session, request_id, response):
        with self._locked(session, request_id) as directory:
            state = self._read(directory)
            if state["phase"] == "response_durable":
                stored = (directory / "response.json").read_text(encoding="utf-8")
                if json_text(response, canonical=True, ensure_ascii=False) != stored:
                    raise ValueError("A durable inference response cannot be replaced")
                return state
            if state["phase"] != "submitted":
                raise ValueError("Pending owner evidence cannot be replaced with a new response")
            durable_json(directory / "response.json", response)
            state.update(phase="response_durable", response_durable_at=time.time())
            durable_json(directory / "state.json", state)
            return state

    def pending(self, session, request_id, failure):
        with self._locked(session, request_id) as directory:
            state = self._read(directory)
            if state["phase"] == "response_durable":
                return state
            terminal = failure.get("upstream_outcome") == "terminal_failed"
            state.update(phase="terminal_failed" if terminal else "pending_owner")
            # Actual usage is retained as reported, including unknown usage.
            state["events"].append({"at": time.time(), **failure})
            durable_json(directory / "state.json", state)
            durable_json(
                directory / "owner-event.json",
                {
                    "kind": "inference_terminal_failure" if terminal else "inference_no_progress",
                    "session_id": session,
                    "inference_request_id": request_id,
                    "failure": failure,
                    "automatic_resubmission": False,
                    "resume_condition": (
                        "No inference resubmission; finish this evaluation with the retained failure"
                        if terminal
                        else "Resolve the same upstream request or settle at the original task wall limit"
                    ),
                },
            )
            return state


def classify_failure(error):
    """Classification is diagnostic; it never authorizes an unknown retry."""
    attempts = getattr(error, "inference_attempts", None)
    status = getattr(error, "http_status", None)
    if status == 429:
        kind = "upstream_rate_limit"
    elif status in (408, 504):
        kind = "upstream_timeout"
    elif isinstance(status, int) and 500 <= status <= 599:
        kind = "upstream_server_failure"
    elif transport_failure(error):
        kind = "transport_outcome_unknown"
    else:
        kind = "inference_or_protocol_failure"
    result = {
        "kind": kind,
        "error_type": type(error).__name__,
        "http_status": status,
        "attempt_usage": attempts,
        "upstream_outcome": "unknown",
        "automatic_resubmission": False,
    }
    if getattr(error, "model_request_state", None) == "not_submitted":
        # Nothing reached the API, so the reason is the local check's own, never upstream text.
        result.update(
            kind="local_input_rejection",
            model_request_state="not_submitted",
            upstream_outcome="not_submitted",
            error_message=str(error),
        )
    else:
        terminal = getattr(error, "native_terminal", None)
        if (
            isinstance(terminal, dict)
            and terminal.get("status") in ("failed", "interrupted")
            and all(isinstance(terminal.get(k), str) and terminal[k] for k in ("thread_id", "turn_id"))
        ):
            result.update(
                upstream_outcome="terminal_failed",
                native_terminal={k: terminal[k] for k in ("thread_id", "turn_id", "status")},
            )
        local = getattr(error, "inference_terminal", None)
        if (
            isinstance(local, dict)
            and local.get("owner_closed") is True
            and isinstance(local.get("thread_id"), str)
            and local["thread_id"]
        ):
            result.update(upstream_outcome="terminal_failed", inference_terminal=local)
    return result


def transport_failure(error):
    if isinstance(error, (ConnectionError, TimeoutError, OSError)):
        return True
    from embodied_studio.transport.errors import ErrorCode, TransportError

    # A timed-out (possibly still running) call is transient. Invalid frames,
    # rejected methods and bad inputs must not disappear into a retry loop.
    return isinstance(error, TransportError) and error.code == ErrorCode.TIMEOUT


def recover_response(request, send, query, *, checkpoint, check_wall):
    """Remain in the caller's one live complete() stack until response or cutoff.

    A transport exception only permits querying. Even a not_submitted response
    after an uncertain send is not proof that the original server did no work.
    """
    reference = {"session_id": request["session_id"], "inference_request_id": request["inference_request_id"]}
    checkpoint({"phase": "submitted", **reference})
    try:
        check_wall()
        reply = send(request)
    except Exception as error:
        if not transport_failure(error):
            raise
        checkpoint({"phase": "pending", **reference, "failure": classify_failure(error)})
        reply = None
    reported = None
    while True:
        check_wall()
        if isinstance(reply, dict) and "inference_state" in reply:
            state = reply["inference_state"]
            if any(state.get(k) != v for k, v in reference.items()):
                raise ValueError("Recovered inference response belongs to another request")
            if state.get("phase") == "response_durable":
                checkpoint(state)
                return reply.get("response")
            if state.get("phase") == "terminal_failed":
                # This is the owning service's completed failed turn, bound to
                # this exact request. It cannot become a pending response.
                checkpoint(state)
                failure = (state.get("events") or [{}])[-1]
                error = RuntimeError(
                    "Model inference ended with a failed native turn"
                    if failure.get("native_terminal")
                    else "Model inference owner closed after a local failure"
                )
                error.native_terminal = failure.get("native_terminal")
                error.inference_terminal = failure.get("inference_terminal")
                error.http_status = failure.get("http_status")
                error.inference_attempts = failure.get("attempt_usage")
                raise error
            if (
                state.get("phase") == "pending_owner"
                and state.get("events")
                and state["events"][-1].get("model_request_state") == "not_submitted"
            ):
                # The owning model service positively verified no dispatch.
                # Preserve the rejection and its reason and stop; querying cannot fix input.
                checkpoint(state)
                reason = state["events"][-1].get("error_message")
                text = "Model service rejected input before API dispatch"
                error = ValueError(f"{text}: {reason}" if reason else text)
                error.model_request_state = "not_submitted"
                raise error
            phase = state.get("phase")
        elif reply == {"phase": "not_submitted"} or reply is None:
            phase = "pending_unknown_server_outcome"
        else:
            raise ValueError("Invalid durable inference response envelope")
        if phase != reported:
            checkpoint({"phase": phase, **reference, "automatic_resubmission": False})
            reported = phase
        time.sleep(POLL_SECONDS)
        check_wall()
        try:
            reply = query(reference)
        except Exception as error:
            if not transport_failure(error):
                raise
            # Keep the simulator and authoritative conversation alive. The
            # enclosing EpisodeGuard alarm remains responsible for task cutoff.
            if reported != type(error).__name__:
                checkpoint({"phase": "pending", **reference, "failure": classify_failure(error)})
                reported = type(error).__name__
            reply = None
