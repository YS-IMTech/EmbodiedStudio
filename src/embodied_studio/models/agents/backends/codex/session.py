"""Codex authoring session: host tools, confirmed turn ends, neutral progress events."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable

from embodied_studio.models.agents.backends.codex.app_server import AppServer
from embodied_studio.models.agents.runtime import (
    CONFIRM_SECONDS,
    MESSAGE_COMPLETED,
    OUTSIDE_TURN,
    TOOL_COMPLETED,
    TOOL_STARTED,
    AgentProtocolError,
    AuthoringSession,
)
from embodied_studio.models.agents.tools import Tool


def wire_content(items: list[dict]) -> list[dict]:
    """Convert neutral tool-result items to Codex input items."""
    converted = []
    for item in items:
        if item.get("type") == "text":
            converted.append({"type": "inputText", "text": item["text"]})
        elif item.get("type") == "image":
            converted.append({"type": "inputImage", "imageUrl": item["url"]})
        else:
            raise AgentProtocolError("Unsupported tool result content")
    return converted


def neutral_event(event: dict) -> dict:
    """Name the progress a generic host consumes; keep the native event for evidence."""
    method, params = event.get("method"), event.get("params", {})
    item = params.get("item", {}) if isinstance(params, dict) else {}
    if method in ("item/started", "item/completed") and item.get("type") == "dynamicToolCall":
        kind = TOOL_STARTED if method == "item/started" else TOOL_COMPLETED
        return {"method": kind, "params": {"tool": item.get("tool")}, "raw": event}
    if method == "item/completed" and item.get("type") == "agentMessage":
        return {"method": MESSAGE_COMPLETED, "params": {"text": item.get("text", "")}, "raw": event}
    return {"method": "runtime/event", "params": {}, "raw": event}


class CodexAuthoringSession(AuthoringSession):
    """Single-thread authoring with explicit host tools and confirmed turn ends.

    A Codex workspace sandbox does not sandbox a host-side tool callback.
    """

    def __init__(self, server: AppServer, tools: list[Tool], *, provider: str):
        super().__init__(tools)
        self.server = server
        self.provider = provider
        self._ready = asyncio.Event()
        self.server.request_handler = self._handle_request

    async def start(
        self,
        workspace: Path,
        *,
        model: str,
        instructions: str,
        resume_thread_id: str | None = None,
    ) -> str:
        self._claim_thread()
        workspace = Path(workspace).resolve(strict=True)
        if not workspace.is_dir():
            raise ValueError("An existing authoring workspace is required")
        params = {
            "cwd": str(workspace),
            "model": model,
            "modelProvider": self.provider,
            "allowProviderModelFallback": False,
            "sandbox": "workspace-write",
            "approvalPolicy": "never",
            "developerInstructions": instructions,
            # One conversation owns the workspace; Codex sub-agents are not used.
            "config": {"features.multi_agent": False},
        }
        if resume_thread_id is None:
            params["dynamicTools"] = [tool.specification() for tool in self.tools.values()]
        else:
            # Resume preserves the original dynamic tool specifications. The
            # authoring host must verify that its callback set still matches.
            params["threadId"] = resume_thread_id
            # Restore the model's persisted context without returning its earlier,
            # image-heavy turns to this host.
            params["excludeTurns"] = True
        response = await self.server.request("thread/resume" if resume_thread_id else "thread/start", params)
        self.thread_id = response["thread"]["id"]
        return self.thread_id

    async def _handle_request(self, method, params):
        if method != "item/tool/call":
            raise AgentProtocolError("This adapter does not approve interactive server requests")
        await asyncio.wait_for(self._ready.wait(), self.server.request_timeout)
        if (
            not self._in_turn(params.get("turnId"))
            or params.get("threadId") != self.thread_id
            or params.get("namespace") not in (None, "")
        ):
            raise AgentProtocolError(OUTSIDE_TURN)
        tool = self.tools.get(params.get("tool"))
        if tool is None:
            raise AgentProtocolError("Unknown Studio tool")
        result = await self._run_tool(tool, params.get("arguments"))
        return {"contentItems": wire_content(result.content), "success": result.success}

    async def turn(
        self,
        text: str,
        *,
        effort: str,
        timeout: float,
        on_event: Callable | None = None,
        cancel: asyncio.Event | None = None,
        image_paths: list[Path] | None = None,
        exclude_host_tool_time: bool = False,
    ) -> dict:
        self._begin_turn(text, timeout)
        self._running, self._stopping = True, False
        stop_reason = None
        self._ready.clear()
        loop = asyncio.get_running_loop()
        started = loop.time()
        self.host_time.reset()
        deadline = started + timeout
        try:
            inputs = [{"type": "text", "text": text}]
            for path in image_paths or []:
                inputs.append({"type": "localImage", "path": str(Path(path).resolve(strict=True))})
            response = await self.server.request(
                "turn/start",
                {
                    "threadId": self.thread_id,
                    "input": inputs,
                    **({"effort": effort} if effort != "default" else {}),
                },
            )
            self.turn_id = response["turn"]["id"]
            self._ready.set()
            while True:
                now = loop.time()
                effective_deadline = deadline + (self.host_time.seconds(now) if exclude_host_tool_time else 0)
                if not self._stopping and (now >= effective_deadline or (cancel and cancel.is_set())):
                    stop_reason = "cancelled" if cancel and cancel.is_set() else "turn_timeout"
                    self._stopping = True
                    try:
                        await self.server.request(
                            "turn/interrupt",
                            {
                                "threadId": self.thread_id,
                                "turnId": self.turn_id,
                            },
                        )
                    except AgentProtocolError as error:
                        # A turn that ends on its own as the limit passes has nothing left to interrupt: Codex
                        # answers with an error, whatever its release's code and wording, and the turn/completed
                        # event follows within the confirmation window. No answer at all still ends the turn here.
                        if not hasattr(error, "protocol_error"):
                            raise
                    await self.server.stop_tools()
                    deadline = loop.time() + CONFIRM_SECONDS
                elif self._stopping and now >= deadline:
                    raise AgentProtocolError("Codex did not confirm the interrupted turn")
                event = await self.server.next_event(timeout=0.2)
                if event is None:
                    continue
                await self._notify(on_event, neutral_event(event))
                params = event.get("params", {})
                from embodied_studio.models.agents.backends.codex.installation import execution_warning

                runtime_error = execution_warning(event)
                if runtime_error is not None and params.get("threadId") in (None, self.thread_id):
                    raise runtime_error
                if (
                    event["method"] == "turn/completed"
                    and params.get("threadId") == self.thread_id
                    and params.get("turn", {}).get("id") == self.turn_id
                ):
                    operation = getattr(self.server, "usage_operation", None)
                    return self._turn_result(
                        params["turn"],
                        started=started,
                        stop_reason=stop_reason,
                        exclude_host_tool_time=exclude_host_tool_time,
                        token_accounting=operation.document() if operation else None,
                    )
        except BaseException:
            self._poisoned = True
            await self.server.close()
            raise
        finally:
            await self.server.stop_tools()
            self._running = False
            self._ready.clear()
