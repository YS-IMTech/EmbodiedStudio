"""Structured multimodal decisions through a tool-free Codex app-server thread.

The caller supplies observations and an explicit output schema. Model failure is
an infrastructure failure, never an invented motion or a successful episode.
An evaluated policy (``policy=True``) runs without Codex's own developer text,
returns its reply unvalidated and has every model request checked.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import shutil

from embodied_studio.models.agents.backends.codex.app_server import AppServer
from embodied_studio.models.agents.backends.codex.launch import app_server_settings
from embodied_studio.models.agents.runtime import AgentProtocolError
from embodied_studio.models.client_versions import client_name
from embodied_studio.models.connections import provider_for, runtime_provider
from embodied_studio.models.session.compaction import exceeds_image_limit, image_capacity, image_threshold
from embodied_studio.models.session.context import CHECK_FAILED, check_request, request_view, turn_signature
from embodied_studio.models.session.image_limits import error_text, read_rejection, refused
from embodied_studio.models.session.protocol_metadata import error_metadata, message_metadata, parse_decision
from embodied_studio.models.token_accounting import request_usage

# Codex limits the text of a new turn to 1 MiB.
MAX_TURN_TEXT_BYTES = 1024 * 1024
# Codex's own developer text and helper tools, verified absent from a policy request on Codex 0.167.2:
# the permission, environment, collaboration-mode and multi-agent notes, the user-input and plan tools.
# Every Codex process starts without skills, plugins and apps (launch.CLIENT_FEATURES_OFF).
POLICY_CONFIG = (
    "include_permissions_instructions=false",
    "include_environment_context=false",
    "include_collaboration_mode_instructions=false",
    'features.multi_agent_v2.root_agent_usage_hint_text=""',
    'features.multi_agent_v2.multi_agent_mode_hint_text=""',
    "tools.experimental_request_user_input.enabled=false",
    "tools.update_plan.enabled=false",
)


def turn_input(text, image_paths, items):
    """Codex turn input: the text, then the given items (text and image data URLs) or local image files."""
    inputs = [{"type": "text", "text": text}] if text else []
    if items is not None:
        inputs.extend(items)
    else:
        inputs.extend({"type": "localImage", "path": str(Path(p).resolve(strict=True))} for p in image_paths)
    if len("\n".join(part["text"] for part in inputs if part["type"] == "text").encode()) > MAX_TURN_TEXT_BYTES:
        error = ValueError("Current native input exceeds the transport limit; no input truncated")
        error.model_request_state = "not_submitted"
        raise error
    return inputs


def image_items(inputs):
    return sum(part["type"] in ("localImage", "image") for part in inputs)


class CodexStructuredSession:
    """One JSON decision per turn from a tool-free Codex thread."""

    def __init__(
        self,
        binary: Path,
        workspace: Path,
        *,
        instructions: str,
        model: str,
        effort: str,
        connection=None,
        provider=None,
        resume_thread_id=None,
        compaction=None,
        policy=False,
    ):
        self.instructions = instructions
        self.policy = policy
        self.binary, self.workspace = Path(binary).resolve(), Path(workspace).resolve()
        self.model, self.effort = model, effort
        self.connection_settings = {
            k: v for k, v in {"connection": connection, "provider": provider}.items() if v is not None
        }
        self.compaction = {} if compaction is None else {"compaction": compaction}
        self.server = None
        self.thread_id = None
        self.resolved_model = None
        self._running = False
        self.last_diagnostic = None
        self._capacity = None
        self._hard_image_limit = None
        self._fresh_context = False
        self._last_native_turn = None
        self.resume_thread_id = resume_thread_id
        self.persistent_thread_id = resume_thread_id

    async def __aenter__(self):
        self.workspace.mkdir(parents=True, exist_ok=True)
        options = [
            "-c",
            'permissions.embodied-policy-observations.filesystem={":minimal"="read",'
            + json.dumps(str(self.workspace))
            + '="read"}',
            "-c",
            "permissions.embodied-policy-observations.network.enabled=false",
            "-c",
            'default_permissions="embodied-policy-observations"',
        ]
        if self.policy:
            for option in POLICY_CONFIG:
                options.extend(["-c", option])
        if "token_threshold" in self.compaction.get("compaction", {}):
            options.extend(
                ["-c", "model_auto_compact_token_limit=" + str(self.compaction["compaction"]["token_threshold"])]
            )
        hard_limit = image_capacity({**self.connection_settings, "model": self.model}, "gpt", bind_connection=True)
        threshold = image_threshold(self.compaction, hard_limit)
        command, environment = app_server_settings(
            self.binary,
            self.workspace,
            model=self.model,
            effort=self.effort,
            options=options,
            **self.connection_settings,
        )
        # On a Responses endpoint Codex declares its own tools; the policy proxy removes them.
        responses = provider_for(self.connection_settings) in ("openai", "openai-compatible")
        self._relayed = responses
        self._image_threshold = threshold
        relay_policy = (
            {
                "model": self.model,
                "effort": self.effort,
                "hard_limit": hard_limit,
                "image_threshold": threshold,
                "system_prompt": self.instructions if self.policy else None,
            }
            if responses
            else None
        )
        self.server = AppServer(command, self.workspace, environment=environment, relay_policy=relay_policy)
        await self.server.__aenter__()
        try:
            from embodied_studio.models.agents.backends.codex.catalog import read_models
            from embodied_studio.models.service.catalog import validate_selection

            # Codex's own list adds Thinking levels and image input for the models it names; any other
            # exact ID comes from the connection's catalogue and runs as selected.
            listed = await read_models(self.server)
            if any(row["model"] == self.model for row in listed):
                validate_selection(listed, self.model, self.effort)
            self._thread_settings = {
                "cwd": str(self.workspace),
                "model": self.model,
                "modelProvider": runtime_provider(self.connection_settings),
                "allowProviderModelFallback": False,
                "permissions": "embodied-policy-observations",
                "approvalPolicy": "never",
                "ephemeral": False,
                "environments": [],
                "dynamicTools": [],
                "selectedCapabilityRoots": [],
                "baseInstructions": self.instructions,
                "config": {
                    "web_search": "disabled",
                    "project_doc_max_bytes": 0,
                    # Empty dynamicTools does not disable Codex's built-in tools.
                    # Policy observations must yield decisions only; Scene Agent
                    # has a separate tool-enabled session.
                    **{
                        f"features.{name}": False
                        for name in (
                            "image_generation",
                            "shell_tool",
                            "unified_exec",
                            "browser_use",
                            "computer_use",
                            "multi_agent",
                            "multi_agent_v2",
                            "view_image",
                            "sleep_tool",
                            "goals",
                        )
                    },
                },
            }
            params = dict(self._thread_settings)
            if self.resume_thread_id:
                params.pop("ephemeral")
                params.pop("baseInstructions")
                params.update(threadId=self.resume_thread_id, excludeTurns=True)
            response = await self.server.request("thread/resume" if self.resume_thread_id else "thread/start", params)
            self.thread_id = response["thread"]["id"]
            if self.resume_thread_id and self.thread_id != self.resume_thread_id:
                raise AgentProtocolError("Native policy resumed a different conversation")
            self.persistent_thread_id = self.thread_id
            if threshold is not None or hard_limit is not None:
                from embodied_studio.models.agents.backends.codex.capacity import NativeCapacity

                self._capacity = NativeCapacity(
                    Path(environment["CODEX_HOME"]),
                    self.thread_id,
                    rollout_path=response["thread"].get("path"),
                    limit=threshold,
                    omit_codex_tool_declarations=responses,
                )
                self._hard_image_limit = hard_limit
                self._fresh_context = self.resume_thread_id is None
            self.resolved_model = response.get("model")
            if self.resolved_model and self.resolved_model != self.model:
                raise AgentProtocolError("The agent runtime selected a different model")
            return self
        except BaseException:
            await self.server.close()
            raise

    async def __aexit__(self, *unused):
        if self.server:
            await self.server.close()
        if not self.policy:
            # A critic's thread is never resumed: its Codex home (rollouts, caches) has no later reader.
            shutil.rmtree(self.workspace / ".model-runtime", ignore_errors=True)

    async def _capacity_snapshot(self):
        from embodied_studio.models.agents.backends.codex.capacity import CapacityUnavailable

        until = asyncio.get_running_loop().time() + 5
        while True:
            try:
                return self._capacity.snapshot(
                    expected_turn=self._last_native_turn,
                    fresh=self._fresh_context,
                )
            except (CapacityUnavailable, OSError, ValueError) as error:
                if asyncio.get_running_loop().time() >= until:
                    raise AgentProtocolError("Cannot verify the completed native context capacity") from error
                await asyncio.sleep(0.05)

    def _status(self, phase, **data):
        from embodied_studio.models.session.recovery import durable_json

        durable_json(
            self.workspace / "native-status.json",
            {
                "phase": phase,
                "thread_id": self.thread_id,
                **data,
            },
        )

    def _accounting(self, diagnostic):
        from embodied_studio.models.token_accounting import summarize

        operation = getattr(self.server, "usage_operation", None)
        current = operation.document() if operation else None
        compact = (diagnostic.get("capacity_compaction") or {}).get("token_accounting")
        if not compact and not current:
            return None
        rows = {row["id"]: dict(row) for doc in (compact, current) if doc for row in doc["requests"]}
        path = self.workspace / "native-requests.jsonl"
        if path.exists():
            for line in path.read_bytes().split(b"\n")[:-1]:
                event = json.loads(line)
                if event["id"] in rows:
                    rows[event["id"]]["request_metadata"] = event
        return {
            "schema_version": 1,
            "operation_id": (current or compact)["operation_id"],
            "requests": list(rows.values()),
            "total": summarize(rows.values()),
        }

    def _relay_rows(self, diagnostic):
        """The relay's check rows of this decision's requests, its compaction's included."""
        operation = getattr(self.server, "usage_operation", None)
        compaction = (diagnostic.get("capacity_compaction") or {}).get("token_accounting")
        operations = {operation.id} if operation else set()
        if compaction:
            operations.add(compaction["operation_id"])
        path = self.workspace / "native-requests.jsonl"
        if not operations or not path.exists():
            return []
        rows = (json.loads(line) for line in path.read_bytes().split(b"\n")[:-1])
        return [
            row
            for row in rows
            if row.get("operation_id") in operations and row.get("event") in ("submitted", "blocked") and "check" in row
        ]

    def _request_failure(self, diagnostic=None):
        return next((row["failure"] for row in self._relay_rows(diagnostic or {}) if row.get("failure")), None)

    def _check_turn(self, turn, checks, diagnostic):
        """Check a completed policy turn's model requests: each relayed one, else what the thread recorded.

        Without a Studio relay (Bedrock, where Codex holds the connection) the thread's recorded base
        instructions and latest user message stand in for its requests.
        """
        after = diagnostic["native_capacity"]["after"]
        checks.update(
            client=client_name("gpt"),
            client_version=after.get("cli_version"),
            image_threshold=self._image_threshold,
            reply_schema_binding="outputSchema",
        )
        if self._relayed:
            checks["request_checks"] = "relay"
            checks["requests"] += [row["check"] for row in self._relay_rows(diagnostic)]
        else:
            checks["request_checks"] = "thread record"
            recorded = {
                "instructions": self._capacity.base_instructions or "",
                "input": [self._capacity.last_user_message] if self._capacity.last_user_message else [],
            }
            entry = check_request(request_view(recorded), self.instructions, turn)
            # Codex sends its own tool declarations straight to the API; the thread record does not show them.
            checks["requests"].append({**entry, "images": after["active_images"], "tools": None})
        current = [r for r in checks["requests"] if r["kind"] == "decision"]
        failure = next((r["failure"] for r in current if r.get("failure")), None)
        if failure or not any(r.get("current_turn") for r in current):
            raise AgentProtocolError(
                CHECK_FAILED + (failure or "no model request of this turn carried the complete current turn")
            )

    async def _ensure_capacity(self, new_images, deadline, diagnostic, *, images_after_compaction=None):
        """Compact first when the turn would pass the image threshold; return the compaction, if any.

        ``images_after_compaction`` is what the turn sends once it compacted (it adds the task references).
        """
        if self._capacity is None:
            return None
        limit = self._capacity.limit
        if exceeds_image_limit(0, new_images, limit) or exceeds_image_limit(0, new_images, self._hard_image_limit):
            raise ValueError("Current observation exceeds the provider image capacity")
        before = await self._capacity_snapshot()
        diagnostic["native_capacity"] = {
            "before": before,
            "new_images": new_images,
            "image_limit": limit,
            "qualification": "Connection-specific limit / version-qualified native rollout",
            "provider": provider_for(self.connection_settings),
            "model": self.model,
        }
        if not exceeds_image_limit(before["active_images"], new_images, limit):
            if exceeds_image_limit(before["active_images"], new_images, self._hard_image_limit):
                raise AgentProtocolError(
                    "Projected request exceeds the API image limit; configure an image compaction threshold"
                )
            return None
        self._status("compacting", capacity=diagnostic["native_capacity"])
        started = asyncio.get_running_loop().time()
        compact_turn = None
        item_complete = False
        # Acknowledgement is not completion. One compaction only per admission:
        # insufficient room afterwards must not become an unbounded repair loop.
        diagnostic["model_request_state"] = "submission_started"
        try:
            await self.server.request("thread/compact/start", {"threadId": self.thread_id})
            while True:
                if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                    raise AgentProtocolError("Native compaction exceeded the explicit request deadline")
                event = await self.server.next_event(timeout=0.2)
                if event is None:
                    continue
                params = event.get("params", {})
                if params.get("threadId") != self.thread_id:
                    continue
                method = event.get("method")
                if method == "turn/started":
                    compact_turn = params.get("turn", {}).get("id")
                    if self.server.usage_operation:
                        self.server.usage_operation.turn_id = compact_turn
                elif method == "item/completed" and params.get("turnId") == compact_turn:
                    if params.get("item", {}).get("type") == "contextCompaction":
                        item_complete = True
                elif method == "turn/completed" and compact_turn and params.get("turn", {}).get("id") == compact_turn:
                    turn = params["turn"]
                    if turn.get("status") != "completed" or not item_complete:
                        error = AgentProtocolError("Native compaction did not complete")
                        error.native_terminal = {
                            "thread_id": self.thread_id,
                            "turn_id": compact_turn,
                            "status": turn.get("status", "failed"),
                        }
                        raise error
                    break
            self._last_native_turn = compact_turn
            self._fresh_context = False
            after = await self._capacity_snapshot()
            diagnostic["context_compactions"] += 1
            diagnostic["native_capacity"]["after_compaction"] = after
            kept = after["active_images"]
            new_images = images_after_compaction or new_images
            if kept + new_images > limit:
                # Codex keeps its most recent requests through compaction; the threshold must leave room for them.
                raise AgentProtocolError(
                    f"Codex kept {kept} images through compaction; "
                    f"set the image threshold to at least {kept + new_images}"
                )
        finally:
            operation = self.server.usage_operation
            diagnostic["capacity_compaction"] = {
                "turn_id": compact_turn,
                "elapsed_seconds": asyncio.get_running_loop().time() - started,
                "token_accounting": operation.document() if operation else None,
            }
        # A compact request occurred, even if the following model decision never
        # starts. Its usage remains attached to this decision's durable record.
        return {
            "method": "thread/compact/start",
            "before_images": before["active_images"],
            "after_images": after["active_images"],
        }

    async def decide(
        self,
        text: str,
        image_paths: list[Path],
        schema: dict,
        *,
        timeout: float | None,
        content_items=None,
        after_compaction=None,
    ) -> dict:
        """One decision turn. A policy passes its whole turn as ``content_items`` (text and image data URLs)
        and, when the turn drops task references, ``after_compaction``: the same turn with them, sent instead
        when the session compacts first."""
        if not self.thread_id or self._running:
            raise AgentProtocolError("Start a policy session and serialize decisions")
        if (
            not (text.strip() or any(item.get("type") == "text" and item["text"] for item in content_items or ()))
            or not isinstance(schema, dict)
            or (
                timeout is not None
                and (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0)
            )
        ):
            raise ValueError("Provide observations, output schema and a positive timeout")
        inputs = turn_input(text, image_paths, content_items)
        later = None if after_compaction is None else turn_input(text, (), after_compaction)
        self._running = True
        turn_id = None
        clock = asyncio.get_running_loop().time
        started = clock()
        diagnostic = self.last_diagnostic = {
            "schema_version": 1,
            "outcome": "protocol_failure",
            "turn_status": None,
            "messages": [],
            "messages_omitted": 0,
            "error_events": [],
            "completed_turn_item_count": None,
            "item_types": [],
            "model_request_state": "not_submitted",
            "thread_id": self.thread_id,
            "context_compactions": 0,
        }
        token_usage = None
        item_types = set()
        previous_usage_operation = getattr(self.server, "usage_operation", None)
        checks = {"compactions": [], "requests": [], "rate_limit_wait_seconds": 0.0}
        rate_limited_at = None
        try:
            deadline = None if timeout is None else started + timeout
            compaction = await self._ensure_capacity(
                image_items(inputs),
                deadline,
                diagnostic,
                images_after_compaction=None if later is None else image_items(later),
            )
            if compaction is not None:
                checks["compactions"].append(compaction)
                if later is not None:
                    inputs = later
                    checks["references_after_compaction"] = True
            input_text = "\n".join(part["text"] for part in inputs if part["type"] == "text")
            policy_turn = {"kind": "decision", **turn_signature(inputs)} if self.policy else None
            self.server.policy_turn = policy_turn
            compactions_known = len(self._capacity.kept_after_compaction) if self.policy else 0
            self._status("inferring")
            diagnostic["input_transport"] = {
                "mode": "turn_input",
                "text_characters": len(input_text),
                "image_count": image_items(inputs),
            }
            diagnostic["model_request_state"] = "submission_started"
            response = await self.server.request(
                "turn/start",
                {
                    "threadId": self.thread_id,
                    "input": inputs,
                    **({"effort": self.effort} if self.effort != "default" else {}),
                    "outputSchema": schema,
                    "environments": [],
                    "permissions": "embodied-policy-observations",
                },
            )
            turn_id = response["turn"]["id"]
            final = None
            while True:
                if deadline is not None and clock() >= deadline:
                    diagnostic["outcome"] = "timeout"
                    raise AgentProtocolError("Codex policy decision timed out")
                event = await self.server.next_event(timeout=0.2)
                if event is None:
                    continue
                params = event.get("params", {})
                if params.get("threadId") != self.thread_id or params.get("turnId", turn_id) != turn_id:
                    continue
                if rate_limited_at is not None:
                    checks["rate_limit_wait_seconds"] += clock() - rate_limited_at
                    rate_limited_at = None
                if event["method"] == "thread/tokenUsage/updated":
                    # Use this turn's final `last` counters, not cumulative
                    # thread totals or a sum of repeated usage notifications.
                    usage = params.get("tokenUsage")
                    counters = request_usage(usage.get("last") if isinstance(usage, dict) else None)
                    if counters:
                        token_usage = counters
                    continue
                if event["method"] in ("item/started", "item/completed"):
                    item = params.get("item", {})
                    item_type = item.get("type")
                    item_types.add(item_type)
                    if item_type == "contextCompaction":
                        if event["method"] == "item/completed":
                            diagnostic["context_compactions"] += 1
                        continue
                    if item_type not in ("userMessage", "agentMessage", "reasoning"):
                        diagnostic["outcome"] = "unexpected_item"
                        raise AgentProtocolError("Unexpected policy tool or item")
                    if event["method"] == "item/completed" and item_type == "agentMessage":
                        if len(diagnostic["messages"]) < 64:
                            diagnostic["messages"].append(message_metadata(item, schema))
                        else:
                            diagnostic["messages_omitted"] += 1
                        if item.get("phase") in (None, "final_answer"):
                            final = item.get("text")
                if event["method"] == "error":
                    error_event = error_metadata(params.get("error"))
                    if len(diagnostic["error_events"]) < 16:
                        diagnostic["error_events"].append(error_event)
                    if params.get("willRetry") and (
                        error_event.get("http_status") == 429 or "rate_limit" in error_event.get("signals", ())
                    ):
                        # Codex waits out its own backoff before the retry's next event.
                        rate_limited_at = clock()
                if event["method"] == "turn/completed" and params.get("turn", {}).get("id") == turn_id:
                    turn = params["turn"]
                    status = turn.get("status")
                    diagnostic["turn_status"] = (
                        status if status in ("completed", "failed", "interrupted") else "unknown"
                    )
                    diagnostic["completed_turn_item_count"] = len(turn.get("items") or [])
                    diagnostic["turn_error"] = error_metadata(turn.get("error"))
                    if status != "completed" or final is None:
                        diagnostic["outcome"] = "missing_final_answer" if status == "completed" else "turn_failed"
                        rejection = read_rejection(error_text(turn.get("error"))) if status == "failed" else None
                        if rejection is not None:
                            connection = self.connection_settings.get("connection")
                            error = refused(connection, self.model, "gpt", rejection)
                        else:
                            error = AgentProtocolError("Codex policy " + diagnostic["outcome"])
                        if status in ("failed", "interrupted"):
                            error.native_terminal = {
                                "thread_id": self.thread_id,
                                "turn_id": turn_id,
                                "status": status,
                            }
                        # Host-only diagnostic, like AppServer request errors;
                        # provider text must not enter user/job records verbatim.
                        error.protocol_error = turn.get("error")
                        failure = self._request_failure(diagnostic)
                        if failure:
                            error = AgentProtocolError(CHECK_FAILED + failure)
                            error.native_terminal = {"thread_id": self.thread_id, "turn_id": turn_id, "status": status}
                        raise error
                    if not self.policy:
                        diagnostic["outcome"] = "invalid_decision"
                        value = parse_decision(final, schema)
                        if not isinstance(value, dict):
                            raise AgentProtocolError("Codex policy decision must be an object")
                    diagnostic["outcome"] = "completed"
                    diagnostic["token_usage"] = token_usage
                    self._last_native_turn = turn_id
                    self._fresh_context = False
                    if self._capacity:
                        diagnostic["native_capacity"]["after"] = await self._capacity_snapshot()
                    if self.policy:
                        # Codex's own compactions within the turn, at its token limit.
                        checks["compactions"] += [
                            {"method": "auto", "before_images": None, "after_images": kept}
                            for kept in self._capacity.kept_after_compaction[compactions_known:]
                        ]
                        self._check_turn(policy_turn, checks, diagnostic)
                    self._status(
                        "completed",
                        turn_id=turn_id,
                        capacity=diagnostic.get("native_capacity"),
                        compactions=diagnostic["context_compactions"],
                    )
                    return {
                        **({"reply": final, "native_checks": checks} if self.policy else {"decision": value}),
                        "thread_id": self.thread_id,
                        "turn_id": turn_id,
                        "model": self.resolved_model or self.model,
                        "effort": self.effort,
                        "auth": provider_for(self.connection_settings),
                        "connection": self.connection_settings.get("connection"),
                        "item_types": sorted(item_types),
                        "token_usage": token_usage,
                        "token_accounting": self._accounting(diagnostic),
                        "input_transport": diagnostic["input_transport"],
                        "context_compactions": diagnostic["context_compactions"],
                        "native_capacity": diagnostic.get("native_capacity"),
                        "capacity_compaction": diagnostic.get("capacity_compaction"),
                    }
        except BaseException as error:
            error.model_request_state = diagnostic["model_request_state"]
            # This local owner has stopped before returning a decision. Once
            # its native session is closed, polling cannot produce an answer.
            # Retain paid compaction usage, but never wait out the task wall
            # limit for a known local capacity/protocol failure.
            if isinstance(error, Exception) and not hasattr(error, "native_terminal"):
                error.inference_terminal = {
                    "thread_id": self.thread_id,
                    "turn_id": turn_id,
                    "reason": diagnostic["outcome"],
                    "owner_closed": True,
                }
            if hasattr(error, "protocol_error"):
                diagnostic["request_error"] = error_metadata(error.protocol_error)
            self._status("failed", outcome=diagnostic["outcome"], turn_id=turn_id)
            if turn_id:
                try:
                    await self.server.request("turn/interrupt", {"threadId": self.thread_id, "turnId": turn_id})
                except AgentProtocolError:
                    pass
            await self.server.close()
            self.thread_id = None
            raise
        finally:
            if self.server is not None:
                self.server.policy_turn = None
            diagnostic["token_usage"] = token_usage
            operation = getattr(self.server, "usage_operation", None)
            if operation and operation is not previous_usage_operation:
                diagnostic["token_accounting"] = self._accounting(diagnostic)
            diagnostic["turn_id"] = turn_id
            diagnostic["elapsed_seconds"] = round(clock() - started, 6)
            diagnostic["item_types"] = sorted(
                name if name in ("userMessage", "agentMessage", "reasoning", "contextCompaction") else "unexpected"
                for name in item_types
            )
            self._running = False
