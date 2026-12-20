"""Message types and their request/response pairing."""

from __future__ import annotations

from enum import Enum


class MessageType(str, Enum):  # noqa: UP042 - str() stays the member name
    HELLO = "hello"
    HELLO_ACK = "hello_ack"
    CALL = "call"
    CALL_RESULT = "call_result"
    CLOSE = "close"
    ERROR = "error"


REQUEST_RESPONSE_PAIRS: dict[MessageType, MessageType] = {
    MessageType.HELLO: MessageType.HELLO_ACK,
    MessageType.CALL: MessageType.CALL_RESULT,
}
