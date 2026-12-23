"""Private Agent SDK owner process. JSON-line IPC is not a model/history proxy.

The SDK/Claude Code owns the conversation, structured output and compaction.
Only visible observation deltas enter it; robot execution stays in the evaluator.
Every session runs under the caller's instructions as its system prompt. A critic's
session returns its schema's JSON, validated; an evaluated policy's returns the reply
as the model gave it, with each model request checked.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import uuid

import embodied_studio
from embodied_studio.json_files import write_json
from embodied_studio.models.client_settings import client_name
from embodied_studio.models.connections import AWS_CREDENTIALS
from embodied_studio.models.providers.claude.session import MESSAGES_ROUTES
from embodied_studio.models.providers.claude.usage import canonical_model
from embodied_studio.models.session.context import CHECK_FAILED
from embodied_studio.models.session.image_limits import read_rejection
from embodied_studio.models.session.native_conversation import IMAGE_TYPES
from embodied_studio.models.token_accounting import Operation, UsageLedger


def image_usage(value):
    count = size = 0
    if isinstance(value, dict):
        if value.get("type") == "image":
            source = value.get("source", {})
            if source.get("type") != "base64" or not isinstance(source.get("data"), str):
                raise ValueError("Unknown native image source")
            return 1, len(source["data"])
        for item in value.values():
            c, b = image_usage(item)
            count, size = count + c, size + b
    elif isinstance(value, list):
        for item in value:
            c, b = image_usage(item)
            count, size = count + c, size + b
    return count, size


class NativeOwner:
    """The SDK owner of one Claude session: its relay, isolation checks and request loop."""

    # The native tools and SDK MCP servers a session may load, and whether a turn returns structured output.
    tools = frozenset({"StructuredOutput"})
    mcp_servers = frozenset()
    structured = True

    def __init__(self, config):
        self.config = config
        self.root = Path(config["workspace"])
        self.work = Path(config["cwd"]) if config.get("cwd") else self.root / "native-workspace"
        self.work.mkdir(exist_ok=True)
        self.epoch = uuid.uuid4().hex
        self.ledger = UsageLedger(self.root / "claude-usage.sqlite3")
        self.operation = None
        self.partial = {}
        self.current_message = None
        self.session_id = config["session_id"]
        self.has_history = bool(config.get("resume"))
        self.compaction_seen = False
        self.compactions_observed = 0
        self.boundary_error = None
        self.interrupted = False
        # The evaluated policy's current turn, which the relay checks each request against.
        self.current_turn = None
        (self.root / "claude-results").mkdir(exist_ok=True)
        (self.root / "claude-decisions").mkdir(exist_ok=True)

    def observe(self, message):
        """Record one message of the SDK's stream and check what it reports.

        The CLI's init message at each turn's start names the session's tools, servers, session and model; a
        compaction boundary marks a compaction; each streamed response names its model and usage.
        """
        from claude_agent_sdk import StreamEvent, SystemMessage

        record = {type(message).__name__: dataclasses.asdict(message)}
        with (self.root / "claude-protocol.jsonl").open("a") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            file.flush()
        if isinstance(message, SystemMessage) and message.subtype == "init":
            value = message.data
            servers = {server.get("name") for server in value.get("mcp_servers") or []}
            if (
                set(value.get("tools", [])) != self.tools
                or servers != self.mcp_servers
                or value.get("additional_directories")
                or value.get("session_id") != self.session_id
                or value.get("model") != self.config["model"]
            ):
                self.boundary_error = "Claude native input/tool/session boundary changed"
        if isinstance(message, SystemMessage) and message.subtype == "compact_boundary":
            self.compaction_seen = True
            self.compactions_observed += 1
        if isinstance(message, StreamEvent):
            event = message.event
            if event.get("type") == "message_start":
                message = event.get("message", {})
                if message.get("model") != canonical_model(self.config["model"]):
                    self.boundary_error = "Claude response came from an unselected model"
                self.current_message = message.get("id")
                if self.current_message:
                    self.partial[self.current_message] = dict(message.get("usage") or {})
            elif event.get("type") == "message_delta" and self.current_message:
                self.partial[self.current_message].update(event.get("usage") or {})

    def bind_operation(self, request, labels):
        """The request's token-accounting operation: the caller's, else one in this session's own ledger."""
        usage = request.get("usage")
        if usage is None:
            return self.ledger.begin(labels)
        return Operation(UsageLedger(usage["ledger"]), usage["operation_id"], labels)

    def snapshot(self):
        from claude_agent_sdk import get_session_messages

        messages = get_session_messages(self.session_id, directory=str(self.work))
        if self.has_history and not messages:
            raise ValueError("Owned Claude transcript is missing; capacity is unknown")
        contents = [message.message for message in messages]
        count, size = image_usage(contents)
        return {
            "active_images": count,
            "base64_image_bytes": size,
            "messages": len(messages),
            "source": "claude-agent-sdk/get_session_messages",
        }

    async def result(self, prompt, *, compact=False, on_message=None):
        """Run one native turn to its result; an interrupted turn ends without raising."""
        from claude_agent_sdk import ResultMessage

        self.partial, self.current_message = {}, None
        if isinstance(prompt, str):
            await self.client.query(prompt)
        else:

            async def inputs():
                yield {
                    "type": "user",
                    "message": {"role": "user", "content": prompt},
                    "parent_tool_use_id": None,
                    "session_id": self.session_id,
                }

            await self.client.query(inputs())
        result = None
        # A message that arrives between turns waits in the SDK's stream and is read with the next turn.
        async for item in self.client.receive_response():
            self.observe(item)
            if on_message is not None:
                on_message(item)
            if isinstance(item, ResultMessage):
                result = item
        if result is None:
            raise RuntimeError("Claude native turn ended without a result")
        raw = dataclasses.asdict(result)
        write_json(self.root / "claude-results" / (result.uuid + ".json"), raw, ensure_ascii=False)
        # The HTTP boundary records actual provider attempts, including internal
        # compaction and failed/retried requests. SDK cumulative meters are kept
        # as original diagnostics only; they must never bill the same tokens twice.
        for _ in range(1000):
            with self.http.guard:
                pending = bool(self.http.pending)
            if not pending:
                break
            await asyncio.sleep(0.01)
        else:
            raise RuntimeError("Claude HTTP usage journal did not settle")
        if result.session_id != self.session_id or self.boundary_error:
            raise RuntimeError(self.boundary_error or "Claude changed native session")
        if result.is_error and not self.interrupted:
            error = RuntimeError("Claude native turn failed: " + result.subtype)
            # A turn the client refuses itself (its context check sends nothing) reads like an endpoint's refusal.
            error.rejection = read_rejection(result.result)
            raise error
        if not compact and self.structured and not isinstance(result.structured_output, dict):
            raise ValueError("Claude did not return the required structured decision")
        self.has_history = True
        return result

    def message_parts(self, contents, images_root):
        """Text and base64 images of one user message; image files must belong to ``images_root``."""
        parts = []
        for item in contents:
            if item["type"] == "text":
                parts.append({"type": "text", "text": item["text"]})
            elif item["type"] == "image":
                media = next((kind for prefix, kind in IMAGE_TYPES.items() if item["url"].startswith(prefix)), None)
                if not media:
                    raise ValueError("Unsupported Claude image format")
                data = item["url"].partition(";base64,")[2]
                parts.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
            elif item["type"] == "localImage":
                path = Path(item["path"]).resolve(strict=True)
                if not path.is_relative_to(images_root.resolve()):
                    raise ValueError("Claude image must belong to the owning workspace")
                media = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
                    path.suffix.lower()
                )
                if not media:
                    raise ValueError("Unsupported Claude image format")
                parts.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media,
                            "data": base64.b64encode(path.read_bytes()).decode(),
                        },
                    }
                )
            else:
                raise ValueError("Unsupported Claude message content")
        new_count, new_bytes = image_usage(parts)
        from embodied_studio.models.session.compaction import exceeds_image_bytes, exceeds_image_limit

        limits = self.config["capacity"]
        threshold = self.config.get("image_threshold", limits["images"])
        if (
            exceeds_image_limit(0, new_count, limits["images"])
            or exceeds_image_bytes(0, new_bytes, limits["image_bytes"])
            or exceeds_image_limit(0, new_count, threshold)
        ):
            raise ValueError("Current message exceeds the route's image limits; nothing truncated")
        return parts, new_count, new_bytes

    async def admit(self, new_count, new_bytes, diagnostic, *, byte_budget=None, after_compaction=None):
        """Compact the owned history first when this message would exceed its image capacity.

        ``byte_budget`` compacts earlier than the route's byte limit, keeping room for later images.
        ``after_compaction`` is the (images, bytes) the message carries once compacted. Returns the
        compaction, if any.
        """
        from embodied_studio.models.session.compaction import exceeds_image_bytes, exceeds_image_limit

        limits = self.config["capacity"]
        threshold = self.config.get("image_threshold", limits["images"])
        budget = byte_budget if byte_budget is not None else limits["image_bytes"]
        before = self.snapshot()
        diagnostic["native_capacity"] = {
            "before": before,
            "incoming_images": new_count,
            "incoming_image_bytes": new_bytes,
            "image_limit": limits["images"],
            "image_bytes_limit": limits["image_bytes"],
        }
        if exceeds_image_limit(before["active_images"], new_count, threshold) or (
            threshold is not None and exceeds_image_bytes(before["base64_image_bytes"], new_bytes, budget)
        ):
            self.compaction_seen = False
            compact = await self.result("/compact", compact=True)
            after = self.snapshot()
            diagnostic["capacity_compaction"] = {"result_id": compact.uuid, "after": after}
            new_count, new_bytes = after_compaction or (new_count, new_bytes)
            if (
                not self.compaction_seen
                or exceeds_image_limit(after["active_images"], new_count, threshold)
                or exceeds_image_bytes(after["base64_image_bytes"], new_bytes, limits["image_bytes"])
            ):
                raise RuntimeError("Native compaction did not release verified image capacity")
            return {
                "method": "/compact",
                "before_images": before["active_images"],
                "before_image_bytes": before["base64_image_bytes"],
                "after_images": after["active_images"],
                "after_image_bytes": after["base64_image_bytes"],
            }
        elif exceeds_image_limit(before["active_images"], new_count, limits["images"]) or exceeds_image_bytes(
            before["base64_image_bytes"], new_bytes, limits["image_bytes"]
        ):
            raise RuntimeError("Projected request exceeds the route's image limits; configure image compaction")
        return None

    async def decide(self, request):
        from embodied_studio.models.session.context import turn_signature

        state_path = self.root / "claude-decisions" / (request["id"] + ".json")
        write_json(state_path, {"id": request["id"], "state": "validating"}, ensure_ascii=False)
        contents = request["contents"]
        parts, new_count, new_bytes = self.message_parts(contents, self.root)
        later = request.get("after_compaction")
        later_parts = self.message_parts(later, self.root) if later else None
        policy = self.config.get("policy", False)
        diagnostic = {
            "backend": "claude_agent_sdk",
            "thread_id": self.session_id,
            "model": self.config["model"],
            "outcome": "started",
            "connection": self.config["connection"],
            "auth": self.config["provider"],
            "inference_request_id": request["id"],
        }
        self.operation = self.bind_operation(
            request,
            {
                "component": "vlm_native",
                "model": self.config["model"],
                "backend": "claude_agent_sdk",
                "stage": "evaluation",
                "native_request_id": request["id"],
            },
        )
        write_json(
            state_path,
            {"id": request["id"], "state": "submitted", "operation_id": self.operation.id},
            ensure_ascii=False,
        )
        checks = {"compactions": [], "requests": [], "rate_limit_wait_seconds": 0.0}
        try:
            compaction = await self.admit(
                new_count, new_bytes, diagnostic, after_compaction=later_parts and later_parts[1:]
            )
            if compaction is not None:
                checks["compactions"].append(compaction)
                if later_parts:
                    contents, parts = later, later_parts[0]
                    checks["references_after_compaction"] = True
            self.current_turn = {"kind": "decision", **turn_signature(contents)} if policy else None
            observed = self.compactions_observed
            result = await self.result(parts)
            with self.http.guard:
                records = [rec for rec in self.http.records.values() if rec.get("operation_id") == self.operation.id]
            if policy:
                self.policy_checks(checks, records, observed)
                reply = json.dumps(result.structured_output, ensure_ascii=False)
                diagnostic.update(reply=reply, native_checks=checks)
            else:
                from jsonschema import validate

                # A critic's decision is its schema's JSON, unchanged.
                validate(result.structured_output, request["schema"])
                diagnostic["decision"] = result.structured_output
            diagnostic["native_capacity"]["decision_request_images"] = next(
                (rec.get("images") for rec in reversed(records) if rec.get("state") == "completed"), None
            )
            diagnostic.update(
                {
                    "outcome": "turn_completed",
                    "turn_id": result.uuid,
                    "effort": self.config["effort"],
                    "native_structured_decision": result.structured_output,
                    "native_session_id": self.session_id,
                    "native_terminal_reason": result.terminal_reason,
                }
            )
            self.snapshot()  # Persisted transcript must be readable before a recoverable boundary is issued.
            self.operation.ledger.finish(self.operation.id, "completed")
            return diagnostic
        except BaseException as error:
            self.operation.ledger.finish(self.operation.id, "failed")
            diagnostic.update({"outcome": "turn_failed", "error_type": type(error).__name__, "error": str(error)})
            if self.http.check_failure:
                diagnostic["request_check_failure"] = self.http.check_failure
            with self.http.guard:
                refusals = [
                    rec
                    for rec in self.http.records.values()
                    if rec.get("operation_id") == self.operation.id and rec.get("rejection")
                ]
            if refusals:
                # Only the refusal's kind and limit cross to the session, never the provider's text.
                diagnostic["rejection"] = {
                    **refusals[-1]["rejection"],
                    "images": refusals[-1].get("images"),
                    "image_bytes": refusals[-1].get("base64_image_bytes"),
                }
            elif getattr(error, "rejection", None):
                # The client refused the request itself: it carried the history the client held and the message.
                capacity = diagnostic.get("native_capacity") or {}
                held = (diagnostic.get("capacity_compaction") or {}).get("after") or capacity.get("before") or {}
                images = [held.get("active_images"), capacity.get("incoming_images")]
                size = [held.get("base64_image_bytes"), capacity.get("incoming_image_bytes")]
                diagnostic["rejection"] = {
                    **error.rejection,
                    "images": sum(images) if all(type(value) is int for value in images) else None,
                    "image_bytes": sum(size) if all(type(value) is int for value in size) else None,
                }
            raise
        finally:
            diagnostic["token_accounting"] = self.operation.document()
            self.current_turn = None
            self.operation = None
            self.last_diagnostic = diagnostic
            write_json(self.root / "claude-last-diagnostic.json", diagnostic, ensure_ascii=False)
            write_json(
                state_path, {"id": request["id"], "state": "finished", "diagnostic": diagnostic}, ensure_ascii=False
            )

    def policy_checks(self, checks, records, observed):
        """This turn's request checks, compactions and rate-limit waits; fail unless one request carried it."""
        from claude_agent_sdk import __version__

        checks.update(
            client=client_name("claude"),
            client_version=__version__,
            image_threshold=self.config.get("image_threshold"),
            request_checks="relay",
            reply_schema_binding="output_format",
            requests=[rec["check"] for rec in records if rec.get("check")],
        )
        # Claude Code's own compactions within the turn, at its context limit.
        checks["compactions"] += [
            {"method": "auto", "before_images": None, "after_images": None}
            for _ in range(self.compactions_observed - observed)
        ]
        ordered = sorted(records, key=lambda rec: rec["started_at"])
        for index, rec in enumerate(ordered[:-1]):
            if rec.get("http_status") == 429 and rec.get("ended_at"):
                waited = datetime.fromisoformat(ordered[index + 1]["started_at"]) - datetime.fromisoformat(
                    rec["ended_at"]
                )
                checks["rate_limit_wait_seconds"] += max(0.0, waited.total_seconds())
        if not any(
            rec.get("state") == "completed"
            and (rec.get("check") or {}).get("kind") == "decision"
            and rec["check"].get("current_turn")
            for rec in records
        ):
            raise RuntimeError(CHECK_FAILED + "no completed model request carried the current turn")

    def bind_runtime(self, info):
        """A resumed session must run the platform, SDK and CLI versions it was created with.

        ``info`` is the CLI's start report (``get_server_info``), which names the CLI's version before any
        model request.
        """
        import claude_agent_sdk

        binding = {
            "platform_version": embodied_studio.__version__,
            "sdk_version": claude_agent_sdk.__version__,
            "cli_version": info.get("claude_code_version"),
        }
        binding_path = self.root / "claude-runtime-binding.json"
        if self.config.get("resume"):
            if not binding_path.is_file() or json.loads(binding_path.read_text()) != binding:
                raise ValueError("Native Claude runtime changed; the completed session cannot be silently resumed")
        else:
            write_json(binding_path, binding, ensure_ascii=False)

    def cli_environment(self):
        direct = self.config["provider"] in MESSAGES_ROUTES
        relay = (
            {"ANTHROPIC_BASE_URL": self.http_url, "ANTHROPIC_API_KEY": "local-relay-only"}
            if direct
            else {"ANTHROPIC_BEDROCK_BASE_URL": self.http_url, "CLAUDE_CODE_SKIP_BEDROCK_AUTH": "1"}
        )
        # The relay authenticates upstream; the CLI and any tool it runs get no AWS credential or
        # credential source (profile, credential files, container or web identity), only the region.
        region = ("AWS_REGION", "AWS_DEFAULT_REGION")
        sources = [key for key in os.environ if key.startswith("AWS_") and key not in region]
        # Claude Code keeps its own temporary files, file-watch probes among them, in the session folder.
        scratch = self.root / "tmp"
        scratch.mkdir(exist_ok=True)
        scratch.chmod(0o700)
        return {**relay, **dict.fromkeys((*AWS_CREDENTIALS, *sources), ""), "CLAUDE_CODE_TMPDIR": str(scratch)}

    def common_options(self):
        """Options of every owned session: one model and effort, no ambient settings, the relay."""
        return dict(
            cwd=str(self.work),
            model=self.config["model"],
            skills=[],
            strict_mcp_config=True,
            plugins=[],
            setting_sources=[],
            permission_mode="dontAsk",
            effort=self.config["effort"],
            settings=json.dumps({"availableModels": [self.config["model"]]}),
            env=self.cli_environment(),
            thinking={"type": "adaptive"},
            cli_path=self.config.get("cli_path"),
            resume=self.session_id if self.config.get("resume") else None,
            session_id=None if self.config.get("resume") else self.session_id,
            stderr=lambda line: (self.root / "claude-stderr.log").open("a").write(line + "\n"),
        )

    def options(self):
        from claude_agent_sdk import ClaudeAgentOptions

        return ClaudeAgentOptions(
            **self.common_options(),
            tools=[],
            allowed_tools=[],
            mcp_servers={},
            system_prompt=self.config["instructions"],
            output_format={"type": "json_schema", "schema": self.config["decision_schema"]},
            include_partial_messages=True,
        )

    def allowed_mcp_tools(self, entries):
        return entries == []

    def check_start(self, info, context):
        """The CLI must use the selected provider and model and load nothing ambient."""
        cli_provider = info.get("account", {}).get("apiProvider")
        direct = self.config["provider"] in MESSAGES_ROUTES
        expected_providers = {"firstParty", "anthropic"} if direct else {"bedrock"}
        if cli_provider not in expected_providers:
            raise ValueError("Claude native session is not using the selected provider")
        model = next((m for m in info.get("models", []) if m.get("resolvedModel") == self.config["model"]), None)
        if (
            not model
            or not model.get("supportsAdaptiveThinking")
            or self.config["effort"] not in model.get("supportedEffortLevels", [])
        ):
            raise ValueError("Installed Claude harness does not support this model/effort contract")
        if any(context.get(key) != [] for key in ("memoryFiles", "mcpInstructions", "agents")) or not (
            self.allowed_mcp_tools(context.get("mcpTools"))
        ):
            raise ValueError("Claude native session loaded ambient memory, agents or external tools")

    async def serve(self):
        while line := await asyncio.to_thread(sys.stdin.readline):
            request = json.loads(line)
            if request["operation"] == "close":
                return
            try:
                self.last_diagnostic = {}
                result = await self.decide(request)
                emit({"id": request["id"], "result": result})
            except Exception as error:
                emit(
                    {
                        "id": request["id"],
                        "error": type(error).__name__,
                        "diagnostic": getattr(self, "last_diagnostic", {}),
                    }
                )
                # No implicit replay, clearing, model fallback or fresh session.
                return

    async def run(self):
        from claude_agent_sdk import ClaudeSDKClient

        from embodied_studio.models.providers.claude.transport import NativeAnthropicTransport, NativeBedrockTransport

        direct = self.config["provider"] in MESSAGES_ROUTES
        self.http = NativeAnthropicTransport(self) if direct else NativeBedrockTransport(self)
        self.http_url = self.http.start()
        async with ClaudeSDKClient(self.options()) as self.client:
            info = await self.client.get_server_info()
            write_json(self.root / "claude-capabilities.json", info, ensure_ascii=False)
            self.bind_runtime(info)
            context = await self.client.get_context_usage()
            write_json(self.root / ("claude-start-context-" + self.epoch + ".json"), context, ensure_ascii=False)
            try:
                self.check_start(info, context)
            except ValueError as error:
                # Studio's own words; the owning session reports the installed client failing its start check.
                emit({"ready": False, "start_check": str(error)})
                return
            emit({"ready": True, "thread_id": self.session_id, "capabilities": info})
            await self.serve()


def emit(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def main(owner_class=NativeOwner):
    line = sys.stdin.readline()
    config = json.loads(line) if line.strip() else {"operation": "close"}
    if config.get("operation") == "close":
        # The owning session closed before it configured this worker: nothing was started, nothing to report.
        return
    owner = owner_class(config)
    try:
        asyncio.run(owner.run())
    finally:
        if hasattr(owner, "http"):
            owner.http.close()


if __name__ == "__main__":
    main()
