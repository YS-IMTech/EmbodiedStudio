"""Authoring owner process: Claude Code in the scene workspace, Studio's host tools over JSON-line IPC."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid

from embodied_studio.models.agents.backends.claude.session import EFFORT_CHANGED
from embodied_studio.models.providers.claude.worker import NativeOwner, emit, main

# Claude Code's own tools, as Codex's workspace-write sandbox allows: reads anywhere, writes in the
# workspace, a shell inside the native sandbox without network.
WORKSPACE_TOOLS = ("Read", "Write", "Edit", "Glob", "Grep", "Bash")
SERVER = "studio"
TOOL_NAME_NOTE = (
    "In this runtime Studio's tools are named mcp__studio__<name>: when the instructions name "
    "the Studio tool x, call mcp__studio__x."
)
# Host tools keep their own watchdogs; a native simulation call may run for 30 minutes.
TOOL_TIMEOUT_MS = 2 * 60 * 60 * 1000
# Tool results stay inline, as Codex receives them, instead of being written to a file.
RESULT_CHARS = 400_000


def mcp_content(item):
    """A neutral tool-result item as MCP content: a data-URL image becomes a base64 image block."""
    if item.get("type") == "text":
        return {"type": "text", "text": item["text"]}
    if item.get("type") == "image":
        header, _, data = item["url"].partition(",")
        if not header.startswith("data:image/") or not header.endswith(";base64"):
            raise ValueError("Studio tool images must be base64 data URLs")
        return {"type": "image", "data": data, "mimeType": header.removeprefix("data:").removesuffix(";base64")}
    raise ValueError("Unsupported tool result content")


class AuthoringOwner(NativeOwner):
    """One authoring conversation; each Studio tool call is answered by the host."""

    mcp_servers = frozenset({SERVER})
    structured = False

    def __init__(self, config):
        super().__init__(config)
        self.host_tools = config["tools"]
        self.tool_names = {"mcp__" + SERVER + "__" + spec["name"] for spec in self.host_tools}
        self.tools = frozenset({*WORKSPACE_TOOLS, *self.tool_names})
        self.calls = {}
        self.turn_id = None

    def bind_runtime(self, info):
        # An authoring thread continues after an update, as a Codex thread does.
        pass

    def cli_environment(self):
        environment = super().cli_environment()
        return {
            **environment,
            "TMPDIR": environment["CLAUDE_CODE_TMPDIR"],
            "XDG_CACHE_HOME": str(self.root / "cache"),
            "MCP_TOOL_TIMEOUT": str(TOOL_TIMEOUT_MS),
            "MAX_MCP_OUTPUT_TOKENS": str(RESULT_CHARS // 4),
        }

    def options(self):
        from claude_agent_sdk import ClaudeAgentOptions, HookMatcher, create_sdk_mcp_server

        return ClaudeAgentOptions(
            **self.common_options(),
            tools=list(WORKSPACE_TOOLS),
            allowed_tools=[*WORKSPACE_TOOLS, "mcp__" + SERVER],
            mcp_servers={SERVER: create_sdk_mcp_server(SERVER, tools=[self.forward(s) for s in self.host_tools])},
            hooks={"PreToolUse": [HookMatcher(matcher="Write|Edit", hooks=[self.confine_write])]},
            # The native sandbox confines the shell; the hook confines file writes, which run in the CLI.
            sandbox={"enabled": True, "autoAllowBashIfSandboxed": True, "allowUnsandboxedCommands": False},
            system_prompt={
                "type": "preset",
                "preset": "claude_code",
                "append": self.config["instructions"] + "\n\n" + TOOL_NAME_NOTE,
            },
            include_partial_messages=False,
            # Tool results echo image data, beyond the SDK's default message buffer.
            max_buffer_size=64 * 1024 * 1024,
        )

    def allowed_mcp_tools(self, entries):
        # Studio's server connects with the first turn, whose init message must list exactly its tools.
        return {entry.get("serverName") for entry in entries or []} <= {SERVER}

    def forward(self, spec):
        from claude_agent_sdk import ToolAnnotations, tool

        @tool(spec["name"], spec["description"], spec["inputSchema"], ToolAnnotations(maxResultSizeChars=RESULT_CHARS))
        async def call(arguments):
            reply = await self.host_call(spec["name"], arguments)
            return {"content": [mcp_content(item) for item in reply["content"]], "is_error": not reply["success"]}

        return call

    async def host_call(self, name, arguments):
        if self.turn_id is None or self.interrupted:
            raise RuntimeError("Studio tool call outside the active turn")
        identity = uuid.uuid4().hex
        reply = asyncio.get_running_loop().create_future()
        self.calls[identity] = reply
        emit({"tool_call": {"id": identity, "turn": self.turn_id, "tool": name, "arguments": arguments}})
        try:
            return await reply
        finally:
            self.calls.pop(identity, None)

    async def confine_write(self, data, tool_use_id, context):
        """File writes stay inside the scene workspace and out of this session's own state."""
        raw = (data.get("tool_input") or {}).get("file_path")
        if isinstance(raw, str) and raw:
            target = (self.work / raw).resolve()
            if target.is_relative_to(self.work.resolve()) and not target.is_relative_to(self.root.resolve()):
                return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": "Studio authoring writes files only inside the scene workspace",
            }
        }

    def report(self, message):
        """Progress for the host: assistant text and tool names, never image data."""
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock

        if isinstance(message, AssistantMessage):
            text = "".join(block.text for block in message.content if isinstance(block, TextBlock))
            tools = [block.name for block in message.content if isinstance(block, ToolUseBlock)]
            emit({"event": {"type": "assistant", "text": text, "tools": tools}})
        elif isinstance(message, ResultMessage):
            emit({"event": {"type": "result", "subtype": message.subtype, "terminal_reason": message.terminal_reason}})
        else:
            emit({"event": {"type": type(message).__name__}})

    async def turn(self, request):
        if request.get("effort") != self.config["effort"]:
            raise ValueError(EFFORT_CHANGED)
        parts, new_count, new_bytes = self.message_parts(request["contents"], self.work)
        self.last_diagnostic = {"backend": "claude_agent_sdk", "thread_id": self.session_id, "turn": request["id"]}
        self.operation = self.bind_operation(request, {})
        self.turn_id, self.interrupted = request["id"], False
        status = "failed"
        try:
            # Half of the image bytes one request may carry stay free for the images this turn's tools return.
            limit = self.config["capacity"]["image_bytes"]
            await self.admit(
                new_count, new_bytes, self.last_diagnostic, byte_budget=None if limit is None else limit // 2
            )
            result = await self.result(parts, on_message=self.report)
            self.snapshot()  # The transcript is readable before the host continues it.
            status = "interrupted" if self.interrupted else "completed"
            return {"turn": {"id": result.uuid, "status": status}, "terminal_reason": result.terminal_reason}
        except Exception as error:
            with self.http.guard:
                records = list(self.http.records.values())
            # Only a refusal's kind and limit cross to the host, never the provider's text.
            rejection = next(
                (
                    {
                        **record["rejection"],
                        "images": record.get("images"),
                        "image_bytes": record.get("base64_image_bytes"),
                    }
                    for record in reversed(records)
                    if record.get("operation_id") == self.operation.id and record.get("rejection")
                ),
                None,
            )
            self.last_diagnostic.update(error_type=type(error).__name__, rejection=rejection)
            raise
        finally:
            self.operation.ledger.finish(self.operation.id, status)
            self.turn_id = self.operation = None

    async def serve(self):
        requests = asyncio.Queue()

        async def read():
            try:
                while line := await asyncio.to_thread(sys.stdin.readline):
                    message = json.loads(line)
                    if message["operation"] == "tool_result":
                        reply = self.calls.get(message["id"])
                        if reply is not None and not reply.done():
                            reply.set_result(message)
                    elif message["operation"] == "interrupt":
                        if self.turn_id is not None and not self.interrupted:
                            self.interrupted = True
                            await self.client.interrupt()
                    else:
                        await requests.put(message)
            finally:
                await requests.put({"operation": "close"})

        reader = asyncio.create_task(read())
        try:
            while (request := await requests.get())["operation"] == "turn":
                try:
                    emit({"id": request["id"], "result": await self.turn(request)})
                except Exception as error:
                    emit({"id": request["id"], "error": type(error).__name__, "diagnostic": self.last_diagnostic})
                    # A failed turn ends the session, as in Codex.
                    return
        finally:
            reader.cancel()


if __name__ == "__main__":
    main(AuthoringOwner)
