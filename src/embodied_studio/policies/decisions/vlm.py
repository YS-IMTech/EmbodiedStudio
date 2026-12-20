"""MLLM policy settings and the native model client every policy decides through."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
from pathlib import Path
import time

from embodied_studio.models.providers.selection import selection
from embodied_studio.models.session.context import EMPTY
from embodied_studio.models.session.failure import TransientInferenceError
from embodied_studio.models.session.native_conversation import NativeConversationMixin
from embodied_studio.models.session.recovery import SINGLE_ATTEMPT_BYPASS

SETTINGS_OBJECT_REQUIRED = "MLLM policy settings must be an object"


def read_settings(path):
    """Policy settings as written, before route binding and validation."""
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(SETTINGS_OBJECT_REQUIRED)
    return value


def load_settings(path):
    from embodied_studio.models.service.settings import bind_model_route

    return validate_settings(bind_model_route(read_settings(path)))


def validate_settings(data, *, require_connection=True):
    """Check policy settings; without ``require_connection`` they may name no route (an unbound model service)."""
    if not isinstance(data, dict):
        raise ValueError(SETTINGS_OBJECT_REQUIRED)
    data = dict(data)
    required = {
        "schema_version",
        "model",
        "effort",
        "max_calls",
        "timeout_seconds",
        "gripper_dwell_step",
        "purpose",
    }
    if (
        set(data)
        - (
            required
            | {
                "endpoint",
                "planning_mode",
                "max_motion_seconds",
                "disable_give_up",
                "use_task_planning_world",
                "connection",
                "provider",
                "request_recovery",
                "compaction",
                "client",
                "model_family",
            }
        )
        or not required <= set(data)
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
    ):
        raise ValueError("MLLM policy settings must supply the documented fields")
    data.setdefault("max_motion_seconds", None)
    for key in ("model", "effort", "purpose"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Invalid MLLM policy {key}")
    from embodied_studio.models.connections import validate_identity

    validate_identity(data.get("connection"), data.get("provider"))
    from embodied_studio.policies.planning.motion_backend import DEFAULT_MODE, validate_mode

    data["planning_mode"] = validate_mode(data.get("planning_mode", DEFAULT_MODE))
    data.setdefault("use_task_planning_world", False)
    if type(data["use_task_planning_world"]) is not bool:
        raise ValueError("use_task_planning_world must be boolean")
    data.setdefault("disable_give_up", True)
    if type(data["disable_give_up"]) is not bool:
        raise ValueError("disable_give_up must be boolean")
    if "request_recovery" in data and type(data["request_recovery"]) is not bool:
        raise ValueError("request_recovery must be boolean")
    if data["max_calls"] is not None and (type(data["max_calls"]) is not int or data["max_calls"] < 1):
        raise ValueError("max_calls must be a positive integer or null (unlimited)")
    if data["timeout_seconds"] is None and not data.get("request_recovery"):
        raise ValueError("Native waiting without an outer deadline requires durable request recovery")
    for key in ("timeout_seconds", "max_motion_seconds", "gripper_dwell_step"):
        if key in ("timeout_seconds", "max_motion_seconds") and data[key] is None:
            continue
        if type(data[key]) not in (int, float) or not math.isfinite(data[key]) or data[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    selection(data)
    from embodied_studio.models.session.compaction import validate_policy_compaction

    validate_policy_compaction(data)
    from embodied_studio.models.client_settings import client_command, client_executable, validate_client
    from embodied_studio.models.providers.selection import needs_client_executable, validate_family_settings

    data = validate_client(data)
    unbound = not require_connection and all(data.get(key) is None for key in ("connection", "provider", "endpoint"))
    if not unbound:
        # The family checks need a route; an unbound service's sessions run them on the route each one names.
        validate_family_settings(data)
    if "endpoint" in data:
        from urllib.parse import urlparse

        parsed = urlparse(data["endpoint"]) if isinstance(data["endpoint"], str) else None
        if (
            parsed is None
            or parsed.scheme not in ("ws", "wss")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            raise ValueError("endpoint must be a WebSocket URL without embedded credentials")
        if client_executable(data) is not None or client_command(data) is not None:
            raise ValueError("Remote inference keeps the client executable on the model host; omit client.executable")
    else:
        from embodied_studio.models.service.settings import with_local_client

        data = with_local_client(data)
        if needs_client_executable(data) and (
            not isinstance(client_executable(data), str) or not Path(client_executable(data)).is_file()
        ):
            raise ValueError("Install the model client on this host or set client.executable")
    return data


class VLMClient(NativeConversationMixin):
    """One native conversation per policy: its system prompt once, then one user turn per decision.

    The session starts with the first decision. Holds no credentials.
    """

    def __init__(self, settings, workspace):
        from embodied_studio.models.session.compaction import policy_compaction

        # Its own copy: the family session completes it with the client's options.
        settings = policy_compaction(dict(settings))
        self.settings, self.workspace = settings, Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=False)
        self._native_cursor = dict(EMPTY)
        self._native_sent = []
        self._native_poisoned = False
        self._system_prompt = self._reply_schema = self._receipt = None
        self._reference_compactions = 0
        self.sent = self.calls = 0
        self.loop = asyncio.new_event_loop()
        self._pending_operation = None
        self._stop_requested = False
        self._single_attempt = self._restart_after_transient = self._native_request_started = False
        self.session = None

    def _start_session(self, thread_id=None):
        if self.session is not None:
            return
        from embodied_studio.models.providers.selection import family_session

        session = family_session(
            self.settings, self.workspace, resume_thread_id=thread_id, instructions=self._system_prompt
        )
        try:
            self.loop.run_until_complete(session.__aenter__())
        except BaseException:
            with contextlib.suppress(Exception):
                self.loop.run_until_complete(session.__aexit__())
            raise
        self.session = session

    def _decide_once(self, items, schema, directory, *, after_compaction=None):
        """Submit once; the native client owns transport retries within its turn."""
        started = time.monotonic()
        deadline = None if self.settings["timeout_seconds"] is None else started + self.settings["timeout_seconds"]
        attempts = []
        attempt_directory = directory / "attempts"
        attempt_directory.mkdir()

        def within_deadline(operation):
            if self._stop_requested:
                operation.close()
                raise InterruptedError("Policy inference was stopped")
            pending = self.loop.create_task(
                asyncio.wait_for(operation, timeout=None if deadline is None else max(0, deadline - time.monotonic()))
            )
            self._pending_operation = pending
            try:
                return self.loop.run_until_complete(pending)
            finally:
                self._pending_operation = None

        # The native client owns HTTP/SSE retry. The host never replays a failed turn's
        # observation into retained history or starts a second model decision.
        terminal_failure = None
        try:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Policy inference request deadline exhausted")
            record = within_deadline(
                self.session.decide(
                    "", (), schema, timeout=remaining, content_items=items, after_compaction=after_compaction
                )
            )
        except Exception as error:
            error.inference_attempts = attempts
            diagnostic = self.session.last_diagnostic or {}
            # An earlier transient event must not override the final error
            # or turn an invalid/model response into another model call.
            if diagnostic.get("outcome") not in ("turn_failed", "protocol_failure"):
                raise
            if self.settings.get("request_recovery"):
                # Only the current terminal error can prove rejection.
                # Earlier stream events must not authorize a new decision.
                key = "turn_error" if diagnostic["outcome"] == "turn_failed" else "request_error"
                terminal = diagnostic.get(key)
                status = terminal.get("http_status") if isinstance(terminal, dict) else None
                status = status if type(status) is int else None
                if status is not None:
                    error.http_status = status
                response_evidence = bool(
                    diagnostic.get("token_usage")
                    or diagnostic.get("messages")
                    or "agentMessage" in diagnostic.get("item_types", [])
                )
                retryable = status == 429 and not response_evidence
                terminal_failure = {
                    "http_status": status,
                    "terminal_error_source": key,
                    "upstream_outcome": "rejected_before_response" if retryable else "unknown",
                    "rejection_retry_eligible": retryable,
                }
            else:
                statuses = [
                    entry.get("http_status")
                    for entry in [
                        diagnostic.get("turn_error", {}),
                        diagnostic.get("request_error", {}),
                        *diagnostic.get("error_events", []),
                    ]
                    if isinstance(entry, dict)
                ]
                status = next((value for value in statuses if type(value) is int), None)
                # Durable inference never takes a single attempt (complete_one_attempt refuses it).
                if self._single_attempt and status is not None and (status in (408, 429) or 500 <= status <= 599):
                    usage = (
                        {
                            "turn_id": diagnostic.get("turn_id"),
                            "token_usage": diagnostic.get("token_usage"),
                            "token_accounting": diagnostic.get("token_accounting"),
                        }
                        if any(diagnostic.get(k) for k in ("turn_id", "token_usage", "token_accounting"))
                        else None
                    )
                    raise TransientInferenceError(status, usage=usage) from None
            raise

        finally:
            diagnostic = self.session.last_diagnostic
            if diagnostic is not None:
                (attempt_directory / "attempt-0000.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
            attempts.append(
                {
                    "attempt": 1,
                    "outcome": (diagnostic or {}).get("outcome", "request_failed"),
                    "turn_id": (diagnostic or {}).get("turn_id"),
                    "token_usage": (diagnostic or {}).get("token_usage"),
                    "token_accounting": (diagnostic or {}).get("token_accounting"),
                    "model_request_state": (diagnostic or {}).get("model_request_state"),
                    **(terminal_failure or {}),
                }
            )
            transport = {
                "scope": "HTTP transport attempts within one policy decision and the existing request timeout",
                "request_attempts": len(attempts),
                "timeout_seconds": self.settings["timeout_seconds"],
                "elapsed_seconds": time.monotonic() - started,
                "attempts": attempts,
            }
            (directory / "transport.json").write_text(json.dumps(transport, indent=2) + "\n")
        record["transport"] = transport
        record["attempt_usage"] = attempts
        return record

    def complete(self, messages, schema):
        if self._restart_after_transient:
            self.loop.run_until_complete(self.session.__aexit__())
            thread_id = self.session.persistent_thread_id
            if not thread_id:
                raise ValueError("Cannot recover a native decision without its original thread")
            self.session = None
            self._start_session(thread_id)
            self._restart_after_transient = False
        try:
            return self._complete_native(messages, schema)
        except Exception as error:
            if not self._native_request_started:
                error.model_request_state = "not_submitted"
            raise

    def request_stop(self):
        """Signal the owned loop from the evaluator/service thread without waiting."""
        self._stop_requested = True

        def cancel_pending():
            pending = self._pending_operation
            if pending is not None and not pending.done():
                pending.cancel()

        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(cancel_pending)

    def close(self):
        try:
            if self.session is not None:
                self.loop.run_until_complete(self.session.__aexit__())
        finally:
            self.loop.close()

    def complete_one_attempt(self, messages, schema):
        """An externally counted team call must not hide extra model attempts."""
        if self.settings.get("request_recovery"):
            raise ValueError(SINGLE_ATTEMPT_BYPASS)
        self._single_attempt = True
        try:
            return self.complete(messages, schema)
        except TransientInferenceError:
            # Keep each failed request's diagnostic directory. The next
            # explicitly counted call recreates inference with the same history.
            self.calls += 1
            self._restart_after_transient = True
            raise
        finally:
            self._single_attempt = False
