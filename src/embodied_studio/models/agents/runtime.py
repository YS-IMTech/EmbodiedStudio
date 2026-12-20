"""Agent runtime errors, progress events and the authoring-session base both backends extend.

Authoring and the critics use only these names; a backend under ``backends/<name>/`` implements
one agent runtime.
"""

from __future__ import annotations

import asyncio
import inspect

from embodied_studio.models.agents.tools import HostToolTime, ToolResult

# Neutral progress events an authoring session passes to ``turn(on_event=...)``.
TOOL_STARTED = "tool/started"
TOOL_COMPLETED = "tool/completed"
MESSAGE_COMPLETED = "message/completed"
# An interrupted turn must confirm its end within this time.
CONFIRM_SECONDS = 15
OUTSIDE_TURN = "Tool call is outside the active Studio turn"


class AgentRuntimeError(RuntimeError):
    """An installation failure that another model turn cannot repair."""

    code = "agent_runtime_unavailable"
    recovery = (
        "Restore the complete agent runtime installation, check Environment, "
        "then continue the same project. Do not repeatedly retry the model."
    )


class AgentProtocolError(RuntimeError):
    """Protocol failure; request contents and credential values are not echoed."""


class AuthoringSession:
    """One tool-using authoring conversation with confirmed turn ends; a backend adds its transport.

    Tool handlers validate their own arguments and confine their own effects.
    """

    def __init__(self, tools):
        self.tools = {tool.name: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError("Studio tool names must be unique")
        self.thread_id = self.turn_id = None
        self.host_time = HostToolTime()
        self._running = self._stopping = self._poisoned = False

    @staticmethod
    async def _notify(on_event, event):
        """Pass ``event`` to the caller's ``on_event``, awaiting it when it returns an awaitable."""
        if on_event:
            result = on_event(event)
            if inspect.isawaitable(result):
                await result

    def _claim_thread(self):
        if self.thread_id is not None:
            raise AgentProtocolError("This session already owns a thread")

    def _begin_turn(self, text, timeout):
        if self.thread_id is None or self._running or self._poisoned:
            raise AgentProtocolError("Start a session and wait for the prior turn to end")
        if not text.strip() or timeout <= 0:
            raise ValueError("Provide non-empty input and a positive turn timeout")

    def _in_turn(self, turn_id):
        """Whether a tool call of ``turn_id`` belongs to the running turn, which is not being stopped."""
        return self._running and not self._stopping and turn_id == self.turn_id

    async def _run_tool(self, tool, arguments):
        """Run one host tool, timed as host-tool time; arguments that are not an object fail without a call."""
        if not isinstance(arguments, dict):
            return ToolResult([{"type": "text", "text": "Tool arguments must be an object"}], False)
        async with self.host_time.measure():
            result = await tool.invoke(arguments)
        if not isinstance(result, ToolResult):
            raise AgentProtocolError("Studio tool returned an invalid result")
        return result

    def _turn_result(self, turn, *, started, stop_reason, exclude_host_tool_time, token_accounting):
        finished = asyncio.get_running_loop().time()
        return {
            "thread_id": self.thread_id,
            "turn": turn,
            "stop_requested": self._stopping,
            "stop_reason": stop_reason,
            "wall_seconds": finished - started,
            "host_tool_seconds": self.host_time.seconds(finished),
            "timeout_scope": "excluding_host_tools" if exclude_host_tool_time else "wall_time",
            "token_accounting": token_accounting,
        }
