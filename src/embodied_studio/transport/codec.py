"""Frame schema and msgpack encoding for WebSocket binary messages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import msgpack
import msgpack_numpy
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from embodied_studio.transport.errors import ErrorCode, TransportError
from embodied_studio.transport.messages import MessageType

# The keys of a frame on the wire.
_WIRE_FIELDS = frozenset({"message_type", "message_id", "client_id", "payload"})


class Frame(BaseModel):
    """One WebSocket binary message."""

    model_config = ConfigDict(extra="forbid")

    message_type: MessageType
    request_id: str
    client_id: str
    payload: dict[str, Any] = Field(default_factory=dict)

    def to_wire_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json", exclude={"payload", "request_id"})
        data["message_id"] = self.request_id
        data["payload"] = self.payload
        return data

    @classmethod
    def from_wire_dict(cls, data: dict[str, Any]) -> Frame:
        unknown = ", ".join(sorted(repr(key) for key in set(data) - _WIRE_FIELDS))
        if unknown:
            raise TransportError(ErrorCode.INVALID_FRAME, f"unknown frame fields: {unknown}")
        message_type_value = data.get("message_type")
        if message_type_value is None:
            raise TransportError(ErrorCode.INVALID_FRAME, "missing message_type")
        try:
            message_type = MessageType(message_type_value)
        except ValueError as exc:
            raise TransportError(ErrorCode.INVALID_FRAME, f"unknown message_type: {message_type_value!r}") from exc
        message_id = data.get("message_id")
        if message_id is None:
            raise TransportError(ErrorCode.INVALID_FRAME, "missing message_id")
        client_id = data.get("client_id")
        if client_id is None:
            raise TransportError(ErrorCode.INVALID_FRAME, "missing client_id")
        payload = data.get("payload") or {}
        if not isinstance(payload, Mapping):
            raise TransportError(ErrorCode.INVALID_FRAME, "payload must be a map")
        return cls(
            message_type=message_type,
            request_id=str(message_id),
            client_id=str(client_id),
            payload=dict(payload),
        )


def _encode_numpy(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind == "O":
        raise TransportError(ErrorCode.INVALID_FRAME, "object dtype numpy values are not supported")
    return msgpack_numpy.encode(obj)


def _normalize_map_keys(mapping: dict[Any, Any]) -> dict[Any, Any]:
    """Deliver integer map keys as strings, the way JSON would."""
    if all(isinstance(key, str) for key in mapping):
        return mapping
    out: dict[Any, Any] = {}
    for key, value in mapping.items():
        if isinstance(key, int) and not isinstance(key, bool):
            key = str(key)
        if key in out:
            raise ValueError(f"duplicate map key after int->str normalization: {key!r}")
        out[key] = value
    return out


def _decode_numpy(obj: dict[Any, Any]) -> Any:
    if obj.get(b"nd") is True and obj.get(b"kind") == b"O":
        raise ValueError("object dtype numpy arrays are not supported")
    decoded = msgpack_numpy.decode(obj)
    if isinstance(decoded, np.ndarray) and decoded.dtype.kind == "O":
        raise ValueError("object dtype numpy arrays are not supported")
    if isinstance(decoded, dict):
        decoded = _normalize_map_keys(decoded)
    return decoded


def encode_frame(frame: Frame) -> bytes:
    wire = frame.to_wire_dict()
    try:
        return msgpack.packb(wire, default=_encode_numpy, use_bin_type=True)
    except TransportError:
        raise
    except Exception as exc:
        raise TransportError(ErrorCode.INVALID_FRAME, f"msgpack encode failed: {exc}") from exc


def decode_frame(data: bytes) -> dict[str, Any]:
    try:
        obj = msgpack.unpackb(data, raw=False, strict_map_key=False, object_hook=_decode_numpy)
    except Exception as exc:
        raise TransportError(ErrorCode.INVALID_FRAME, f"msgpack decode failed: {exc}") from exc
    if not isinstance(obj, dict):
        raise TransportError(ErrorCode.INVALID_FRAME, "frame must be a msgpack map")
    return obj


def decode_envelope(data: bytes) -> Frame:
    try:
        return Frame.from_wire_dict(decode_frame(data))
    except TransportError:
        raise
    except (TypeError, ValueError, ValidationError) as exc:
        raise TransportError(ErrorCode.INVALID_FRAME, f"invalid frame envelope: {exc}") from exc
