"""Host tools offered to an authoring agent, in a backend-neutral content format.

Tool results carry ``{"type": "text", "text": ...}`` and ``{"type": "image", "url": ...}`` items;
each backend converts them to its own wire format.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
from typing import Awaitable, Callable


@dataclass(frozen=True)
class ToolResult:
    content: list[dict]
    success: bool = True

    @classmethod
    def text(cls, value: dict, *, success: bool = True) -> ToolResult:
        return cls([{"type": "text", "text": json.dumps(value, allow_nan=False)}], success)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    invoke: Callable[[dict], Awaitable[ToolResult]]

    def specification(self) -> dict:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


class HostToolTime:
    """Wall time inside host tools during one turn; overlapping calls count once.

    A turn deadline that excludes host-tool time is extended by this amount.
    """

    def __init__(self):
        self.active, self.started, self.elapsed = 0, None, 0.0

    def reset(self):
        self.elapsed = 0.0

    @asynccontextmanager
    async def measure(self):
        loop = asyncio.get_running_loop()
        if self.active == 0:
            self.started = loop.time()
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1
            if self.active == 0:
                self.elapsed += loop.time() - self.started
                self.started = None

    def seconds(self, now: float) -> float:
        return self.elapsed + (now - self.started if self.started is not None else 0)
