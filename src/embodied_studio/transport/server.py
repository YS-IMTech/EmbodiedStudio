"""WebSocket server that exposes the service methods one model-host object declares."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
import inspect
import logging
from typing import Any
from uuid import uuid4

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from embodied_studio.transport.codec import Frame, decode_envelope, decode_frame, encode_frame
from embodied_studio.transport.errors import ErrorCode, TransportError
from embodied_studio.transport.keepalive import PING_INTERVAL_S, PING_TIMEOUT_S
from embodied_studio.transport.messages import MessageType

logger = logging.getLogger(__name__)

# Responses kept for replaying a retried request (the client retries at most once).
_RESPONSE_CACHE_SIZE = 256
# Frames processed concurrently per connection before handling inline.
_MAX_INFLIGHT_RESPONSES = 128
# Bound on waiting for running calls when a connection or the server stops.
_SHUTDOWN_DRAIN_TIMEOUT_S = 30.0


@dataclass
class ServiceServerConfig:
    host: str
    port: int


@dataclass
class ServiceServer:
    host_object: Any
    config: ServiceServerConfig
    _server: Server | None = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    # Sent in HELLO_ACK; a client refuses to continue on a different process.
    _instance_id: str = field(default_factory=lambda: uuid4().hex, init=False)
    # request_id -> (request type, response) for exactly-once replay of retries.
    _response_cache: OrderedDict[str, tuple[MessageType, Frame]] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    # request_id -> (request type, running task); a retry awaits the original execution.
    _inflight: dict[str, tuple[MessageType, asyncio.Task[Frame | None]]] = field(
        default_factory=dict, init=False, repr=False
    )

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await serve(
            self._handle_connection,
            self.config.host,
            self.config.port,
            max_size=None,
            compression=None,
            ping_interval=PING_INTERVAL_S,
            ping_timeout=PING_TIMEOUT_S,
        )
        logger.info("model service listening on %s", self.url)

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None
        inflight = [task for _type, task in self._inflight.values()]
        if inflight:
            _done, still_running = await asyncio.wait(inflight, timeout=_SHUTDOWN_DRAIN_TIMEOUT_S)
            if still_running:
                logger.warning(
                    "%d call(s) still running %ss after stop(); abandoning them",
                    len(still_running),
                    _SHUTDOWN_DRAIN_TIMEOUT_S,
                )

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        try:
            await self._server.serve_forever()
        finally:
            await self.stop()

    @property
    def url(self) -> str:
        port = self.config.port
        if self._server is not None and self._server.sockets:
            port = self._server.sockets[0].getsockname()[1]
        return f"ws://{self.config.host}:{port}"

    async def _handle_connection(self, websocket: ServerConnection) -> None:
        send_lock = asyncio.Lock()
        pending: set[asyncio.Task[None]] = set()

        async def respond(frame: Frame) -> None:
            try:
                response = await self.process_frame(frame)
                if response is None:
                    await websocket.close()
                    return
                try:
                    data = encode_frame(response)
                except Exception as exc:
                    # Reply with an error instead of leaving the client to time out.
                    logger.exception("model service response is not serializable")
                    response = self._error_reply(
                        frame, ErrorCode.INTERNAL, f"response is not msgpack-serializable: {exc}"
                    )
                    self._cache_response(frame.request_id, frame.message_type, response)
                    data = encode_frame(response)
                async with send_lock:
                    await websocket.send(data)
            except asyncio.CancelledError:
                raise
            except ConnectionClosed as exc:
                logger.warning("response undeliverable, client gone: %s", exc)
            except Exception:
                logger.exception("failed to send model service response")

        try:
            async for raw in websocket:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    frame = decode_envelope(bytes(raw))
                except TransportError as exc:
                    logger.error("invalid request frame: %s", exc)
                    await self._reject_invalid_frame(websocket, send_lock, bytes(raw), exc)
                    continue
                if len(pending) >= _MAX_INFLIGHT_RESPONSES:
                    await respond(frame)
                    continue
                task = asyncio.create_task(respond(frame))
                pending.add(task)
                task.add_done_callback(pending.discard)
        except ConnectionClosed:
            logger.debug("model service client disconnected")
        finally:
            if pending:
                _done, still_running = await asyncio.wait(pending, timeout=_SHUTDOWN_DRAIN_TIMEOUT_S)
                for task in still_running:
                    task.cancel()

    async def _reject_invalid_frame(
        self, websocket: ServerConnection, send_lock: asyncio.Lock, raw: bytes, exc: TransportError
    ) -> None:
        """Answer an undecodable request when its message id is still readable."""
        try:
            wire = decode_frame(raw)
            message_id = wire.get("message_id")
            if message_id is None:
                return
            error = Frame(
                message_type=MessageType.ERROR,
                request_id=str(message_id),
                client_id=str(wire.get("client_id") or ""),
                payload={"code": exc.code.value, "message": exc.message, "details": exc.details},
            )
            data = encode_frame(error)
        except Exception:
            return
        try:
            async with send_lock:
                await websocket.send(data)
        except Exception:
            logger.debug("failed to send invalid-frame error reply", exc_info=True)

    def _cache_response(self, request_id: str, msg_type: MessageType, response: Frame) -> None:
        cache = self._response_cache
        cache[request_id] = (msg_type, response)
        cache.move_to_end(request_id)
        while len(cache) > _RESPONSE_CACHE_SIZE:
            cache.popitem(last=False)

    def _reused_id_error(self, frame: Frame, original: MessageType) -> Frame:
        logger.error(
            "request_id %s reused for %s after %s; refusing to answer",
            frame.request_id,
            frame.message_type.value,
            original.value,
        )
        return self._error_reply(
            frame,
            ErrorCode.INVALID_FRAME,
            f"request_id already used for a {original.value} request; request ids must be unique per request",
        )

    async def process_frame(self, frame: Frame) -> Frame | None:
        cached = self._response_cache.get(frame.request_id)
        if cached is not None:
            original_type, response = cached
            if original_type != frame.message_type:
                return self._reused_id_error(frame, original_type)
            self._response_cache.move_to_end(frame.request_id)
            logger.info(
                "duplicate request %s (%s); replaying cached response", frame.request_id, frame.message_type.value
            )
            return response
        return await self._execute_once(frame)

    async def _execute_once(self, frame: Frame) -> Frame | None:
        entry = self._inflight.get(frame.request_id)
        if entry is not None:
            original_type, task = entry
            if original_type != frame.message_type:
                return self._reused_id_error(frame, original_type)
            logger.info(
                "request %s (%s) already in flight; awaiting its result", frame.request_id, frame.message_type.value
            )
        else:
            task = asyncio.create_task(self._execute_frame(frame))
            self._inflight[frame.request_id] = (frame.message_type, task)
            task.add_done_callback(lambda _t, rid=frame.request_id: self._inflight.pop(rid, None))
        # Shield the shared execution from one waiter's cancellation.
        return await asyncio.shield(task)

    async def _execute_frame(self, frame: Frame) -> Frame | None:
        try:
            response = await self._dispatch_frame(frame)
        except TransportError as exc:
            logger.error(
                "model service %s request failed: %s",
                frame.message_type.value,
                exc.message,
                exc_info=exc.__cause__ is not None,
            )
            response = self._error_reply(frame, exc.code, exc.message, exc.details)
        except Exception as exc:
            logger.exception("model service request failed")
            response = self._error_reply(frame, ErrorCode.INTERNAL, str(exc))
        if response is not None:
            self._cache_response(frame.request_id, frame.message_type, response)
        return response

    def _reply(self, frame: Frame, message_type: MessageType, payload: dict[str, Any] | None = None) -> Frame:
        return Frame(
            message_type=message_type, request_id=frame.request_id, client_id=frame.client_id, payload=payload or {}
        )

    def _error_reply(self, frame: Frame, code: ErrorCode, message: str, details: dict[str, Any] | None = None) -> Frame:
        return self._reply(frame, MessageType.ERROR, {"code": code.value, "message": message, "details": details or {}})

    async def _invoke(self, method, *args: Any) -> Any:
        if inspect.iscoroutinefunction(method):
            return await method(*args)
        result = await asyncio.to_thread(method, *args)
        if inspect.isawaitable(result):
            return await result
        return result

    async def _dispatch_frame(self, frame: Frame) -> Frame | None:
        if frame.message_type == MessageType.HELLO:
            return self._reply(frame, MessageType.HELLO_ACK, {"server_instance_id": self._instance_id})
        if frame.message_type == MessageType.CALL:
            return await self._handle_call(frame)
        if frame.message_type == MessageType.CLOSE:
            return None
        raise TransportError(ErrorCode.UNKNOWN_MESSAGE_TYPE, f"unsupported request type: {frame.message_type.value}")

    async def _handle_call(self, frame: Frame) -> Frame:
        func_name = frame.payload.get("func_name")
        # Only the methods the host declares are callable; its other attributes stay private.
        if not isinstance(func_name, str) or func_name not in self.host_object.service_calls:
            raise TransportError(ErrorCode.INVALID_FRAME, f"no service method named {func_name!r}")
        method = getattr(self.host_object, func_name)
        obs = frame.payload.get("obs")
        args = () if obs is None else (obs,)
        try:
            # A host may name calls that coordinate with the call in progress themselves.
            if func_name not in getattr(self.host_object, "concurrent_calls", ()):
                async with self._lock:
                    result = await self._invoke(method, *args)
            else:
                result = await self._invoke(method, *args)
        except Exception as exc:
            raise TransportError(ErrorCode.CALL_FAILED, str(exc)) from exc
        return self._reply(frame, MessageType.CALL_RESULT, {"result": result})
