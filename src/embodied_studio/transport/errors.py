"""Transport error codes shared by client and server."""

from __future__ import annotations

from enum import Enum
from typing import Any


class ErrorCode(str, Enum):  # noqa: UP042 - str() stays the member name
    INVALID_FRAME = "invalid_frame"
    UNKNOWN_MESSAGE_TYPE = "unknown_message_type"
    TIMEOUT = "timeout"
    CALL_FAILED = "call_failed"
    INTERNAL = "internal"


class TransportError(Exception):
    def __init__(self, code: ErrorCode, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class ServerRestartedError(ConnectionError):
    """The service process restarted between two connections.

    A new process holds no session state, so continuing would mix two model
    conversations. Callers fail instead of retrying.
    """
