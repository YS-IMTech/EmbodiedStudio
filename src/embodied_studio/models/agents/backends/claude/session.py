"""Studio side of a Claude authoring session: host tools, confirmed turn ends, neutral progress events."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
import uuid

from embodied_studio.models.agents.runtime import (
    CONFIRM_SECONDS,
    MESSAGE_COMPLETED,
    OUTSIDE_TURN,
    TOOL_COMPLETED,
    TOOL_STARTED,
    AgentProtocolError,
    AuthoringSession,
)
from embodied_studio.models.agents.tools import ToolResult
from embodied_studio.models.providers.claude.session import (
    claude_capacity,
    read_line,
    require_sdk,
    spawn_worker,
    stop_worker,
    write_line,
)

WORKER = "embodied_studio.models.agents.backends.claude.worker"
# Studio and the worker both refuse a turn at another effort than the session's.
EFFORT_CHANGED = "A Claude authoring session keeps the effort it started with"


def neutral_event(message):
    """Name the progress a generic host consumes; keep the worker's summary for evidence."""
    event = message["event"]
    if event.get("type") == "assistant" and event.get("text"):
        return {"method": MESSAGE_COMPLETED, "params": {"text": event["text"]}, "raw": message}
    return {"method": "runtime/event", "params": {}, "raw": message}


class ClaudeAuthoringSession(AuthoringSession):
    """Single-thread authoring with Studio's host tools and confirmed turn ends.

    Claude Code works in the scene workspace and keeps its state in ``.model-runtime/claude``,
    which retained versions and packages exclude. Tool handlers confine their own effects.
    """

    def __init__(self, settings, workspace, tools, *, inherited_fds=()):
        super().__init__(tools)
        self.settings = settings
        self.workspace = Path(workspace).resolve(strict=True)
        self.root = self.workspace / ".model-runtime" / "claude"
        self.inherited_fds = inherited_fds
        self.process = self.connection = None
        self._read = None
        self._calls = set()

    async def start(self, workspace, *, model, instructions, resume_thread_id=None):
        self._claim_thread()
        if Path(workspace).resolve(strict=True) != self.workspace or model != self.settings["model"]:
            raise ValueError("Start the session in its own workspace with its own model")
        from embodied_studio.models.client_settings import client_executable
        from embodied_studio.models.connections import ConnectionStore

        python, _ = require_sdk(self.settings)
        selected = ConnectionStore().resolve(self.settings)
        self.connection = selected["id"]
        self.root.mkdir(parents=True, exist_ok=True)
        capacity = claude_capacity(self.settings)
        session_id = resume_thread_id or str(uuid.uuid4())
        config = {
            "workspace": str(self.root),
            "cwd": str(self.workspace),
            "session_id": session_id,
            "resume": resume_thread_id is not None,
            "model": model,
            "effort": self.settings["effort"],
            "connection": selected["id"],
            "provider": selected["provider"],
            "cli_path": client_executable(self.settings),
            "capacity": capacity,
            # Compacting at half the image count leaves room for the images a turn's tools return.
            "image_threshold": capacity["images"] // 2 if capacity["images"] is not None else None,
            "instructions": instructions,
            "tools": [
                {"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}
                for tool in self.tools.values()
            ],
        }
        self.process, _ = await spawn_worker(
            python, self.settings, self.root, config, module=WORKER, inherited_fds=self.inherited_fds
        )
        self.thread_id = session_id
        return session_id

    def _tidy(self):
        """Remove the empty staging folder Claude Code's file writes leave in the workspace."""
        for folder in (self.workspace / ".claude" / ".cc-writes", self.workspace / ".claude"):
            with contextlib.suppress(OSError):
                folder.rmdir()

    async def _next(self, timeout):
        """The worker's next message, or None after ``timeout``; a pending read is never lost."""
        if self._read is None:
            self._read = asyncio.create_task(read_line(self.process))
        done, _ = await asyncio.wait({self._read}, timeout=timeout)
        if not done:
            return None
        task, self._read = self._read, None
        return task.result()

    async def _call(self, call, on_event):
        tool = self.tools.get(call.get("tool"))
        if not self._in_turn(call.get("turn")) or tool is None:
            result = ToolResult([{"type": "text", "text": OUTSIDE_TURN}], False)
        else:
            await self._notify(
                on_event, {"method": TOOL_STARTED, "params": {"tool": tool.name}, "raw": {"call": call["id"]}}
            )
            try:
                result = await self._run_tool(tool, call.get("arguments"))
            except Exception as error:
                # The model reads a failed call; the error's details stay with the host.
                result = ToolResult([{"type": "text", "text": "Studio tool failed: " + type(error).__name__}], False)
            await self._notify(
                on_event, {"method": TOOL_COMPLETED, "params": {"tool": tool.name}, "raw": {"call": call["id"]}}
            )
        reply = {"operation": "tool_result", "id": call["id"], "content": result.content, "success": result.success}
        await write_line(self.process, reply)

    def _failure(self, message):
        rejection = (message.get("diagnostic") or {}).get("rejection")
        if rejection:
            from embodied_studio.models.session.image_limits import refused

            return refused(
                self.connection,
                self.settings["model"],
                "claude",
                rejection,
                images=rejection.get("images"),
                image_bytes=rejection.get("image_bytes"),
            )
        return AgentProtocolError("Claude authoring turn failed: " + str(message.get("error")))

    async def turn(
        self,
        text,
        *,
        effort,
        timeout,
        on_event=None,
        cancel=None,
        image_paths=None,
        exclude_host_tool_time=False,
    ):
        self._begin_turn(text, timeout)
        if effort != self.settings["effort"]:
            raise ValueError(EFFORT_CHANGED)
        from embodied_studio.models.token_accounting import operation_factory

        self._running, self._stopping = True, False
        stop_reason = None
        loop = asyncio.get_running_loop()
        started = loop.time()
        self.host_time.reset()
        deadline = started + timeout
        self.turn_id = uuid.uuid4().hex
        operation = operation_factory(self.workspace)()
        contents = [{"type": "text", "text": text}]
        contents += [{"type": "localImage", "path": str(Path(p).resolve(strict=True))} for p in image_paths or []]
        try:
            await write_line(
                self.process,
                {
                    "operation": "turn",
                    "id": self.turn_id,
                    "contents": contents,
                    "effort": effort,
                    "usage": {"ledger": str(operation.ledger.path), "operation_id": operation.id},
                },
            )
            while True:
                now = loop.time()
                effective_deadline = deadline + (self.host_time.seconds(now) if exclude_host_tool_time else 0)
                if not self._stopping and (now >= effective_deadline or (cancel and cancel.is_set())):
                    stop_reason = "cancelled" if cancel and cancel.is_set() else "turn_timeout"
                    self._stopping = True
                    await write_line(self.process, {"operation": "interrupt"})
                    deadline = loop.time() + CONFIRM_SECONDS
                elif self._stopping and now >= deadline:
                    raise AgentProtocolError("Claude did not confirm the interrupted turn")
                message = await self._next(0.2)
                if message is None:
                    continue
                if "tool_call" in message:
                    self._calls.add(asyncio.create_task(self._call(message["tool_call"], on_event)))
                elif "event" in message:
                    await self._notify(on_event, neutral_event(message))
                elif message.get("id") != self.turn_id:
                    raise AgentProtocolError("Claude replied for another turn")
                elif "error" in message:
                    raise self._failure(message)
                else:
                    return self._turn_result(
                        message["result"]["turn"],
                        started=started,
                        stop_reason=stop_reason,
                        exclude_host_tool_time=exclude_host_tool_time,
                        token_accounting=operation.document(),
                    )
        except BaseException:
            self._poisoned = True
            await self.close()
            raise
        finally:
            for call in self._calls:
                call.cancel()
            self._calls.clear()
            self._running = False
            self.turn_id = None
            self._tidy()

    async def close(self):
        if self._read is not None:
            self._read.cancel()
            self._read = None
        await stop_worker(self.process)
        self.process = None
