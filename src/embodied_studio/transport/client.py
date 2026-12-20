"""WebSocket client: an asyncio protocol client and a synchronous wrapper."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
import logging
import math
import sys
import threading
from typing import Any, Protocol
from uuid import uuid4

import websockets

from embodied_studio.transport.codec import Frame, decode_envelope, encode_frame
from embodied_studio.transport.errors import ErrorCode, ServerRestartedError, TransportError
from embodied_studio.transport.keepalive import PING_INTERVAL_S, PING_TIMEOUT_S
from embodied_studio.transport.messages import REQUEST_RESPONSE_PAIRS, MessageType

logger = logging.getLogger(__name__)

# HELLO never touches the model, so it gets its own short budget.
_HANDSHAKE_TIMEOUT_S = 60.0
# The pause between connect attempts, and the wall-clock cap of the whole retry loop.
_CONNECT_RETRY_DELAY_S = 5.0
_MAX_CONNECT_SECONDS = 900.0
# Bound on the websockets close handshake.
_CLOSE_TIMEOUT_S = 10.0
_MAX_ERROR_CHARS = 180


def _status(level: str, message: str) -> None:
    # Progress goes to stderr: command output on stdout stays machine-readable JSON.
    print(f"[{level}] {message}", file=sys.stderr, flush=True)


class _ClosedDuringConnect(ConnectionError):
    """close() finished while a connect attempt was still in flight."""


def _compact_exception(exc: BaseException) -> str:
    text = str(exc).replace("\n", " ").strip()
    text = f"{exc.__class__.__name__}: {text}" if text else exc.__class__.__name__
    return text if len(text) <= _MAX_ERROR_CHARS else text[: _MAX_ERROR_CHARS - 3] + "..."


class WebSocketConnection(Protocol):
    async def send(self, message: Any, text: bool | None = None) -> None: ...

    async def close(self) -> None: ...

    def __aiter__(self) -> AsyncIterator[bytes | str]: ...


@dataclass
class ProtocolClientConfig:
    url: str
    client_id: str
    connect_timeout_s: float = 30.0
    request_timeout_s: float = 120.0
    # A service that is still starting refuses connections; retry for up to 15 minutes.
    max_connect_attempts: int = 180

    def __post_init__(self) -> None:
        for name in ("connect_timeout_s", "request_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
        if self.max_connect_attempts < 1:
            raise ValueError(f"max_connect_attempts must be >= 1, got {self.max_connect_attempts!r}")


@dataclass
class ProtocolClient:
    config: ProtocolClientConfig
    _ws: WebSocketConnection | None = field(default=None, init=False)
    _recv_task: asyncio.Task[None] | None = field(default=None, init=False)
    _pending: dict[str, asyncio.Future[Frame]] = field(default_factory=dict, init=False)
    _closed: bool = field(default=False, init=False)
    _server_instance_id: str | None = field(default=None, init=False)

    async def _sleep(self, seconds: float, label: str) -> None:
        _status("RECONNECT", f"{label}; retry in {seconds:g}s")
        # Sleep in short slices so close() interrupts the wait promptly.
        remaining = seconds
        while remaining > 0 and not self._closed:
            step = min(1.0, remaining)
            await asyncio.sleep(step)
            remaining -= step

    async def _close_ws(self, ws: WebSocketConnection) -> None:
        """Close one connection; the websockets close handshake has no timeout of its own."""
        try:
            await asyncio.wait_for(ws.close(), timeout=_CLOSE_TIMEOUT_S)
        except TimeoutError:
            logger.warning("websocket close timed out after %ss; abandoning the connection", _CLOSE_TIMEOUT_S)
        except Exception:
            pass

    async def _reset_connection_state(self) -> None:
        # Detach first, so the cancelled receive task cannot clobber a newer connection.
        ws, recv_task = self._ws, self._recv_task
        self._ws = None
        self._recv_task = None
        if ws is not None:
            self._fail_pending(TransportError(ErrorCode.INTERNAL, "connection reset"))
        if recv_task is not None:
            recv_task.cancel()
        if ws is not None:
            await self._close_ws(ws)
        if recv_task is not None:
            try:
                await recv_task
            except BaseException:
                pass

    def _raise_if_closed_during_connect(self) -> None:
        if self._closed:
            raise _ClosedDuringConnect("client closed while a connect attempt was in flight")

    async def connect(self) -> Frame | None:
        if self._ws is not None:
            return None
        connect_kwargs: dict[str, Any] = {
            "max_size": None,
            "compression": None,
            "ping_interval": PING_INTERVAL_S,
            "ping_timeout": PING_TIMEOUT_S,
        }
        last_err: Exception | None = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _MAX_CONNECT_SECONDS
        attempt = 0
        while attempt < self.config.max_connect_attempts:
            attempt += 1
            if self._closed:
                raise ConnectionError("client closed; aborting connect retries")
            _status(
                "CONNECTING",
                f"model service {self.config.url} (attempt {attempt}/"
                f"{self.config.max_connect_attempts}, timeout={self.config.connect_timeout_s:g}s)",
            )
            try:
                self._ws = await asyncio.wait_for(
                    websockets.connect(self.config.url, **connect_kwargs), timeout=self.config.connect_timeout_s
                )
                self._recv_task = asyncio.create_task(self._recv_loop(self._ws))
                self._raise_if_closed_during_connect()
                _status("CONNECTED", f"model service connected: {self.config.url}")
                ack = await self.request(MessageType.HELLO, {}, timeout_s=_HANDSHAKE_TIMEOUT_S)
                self._check_server_identity(ack)
                self._raise_if_closed_during_connect()
                return ack
            except (ServerRestartedError, _ClosedDuringConnect):
                await self._reset_connection_state()
                raise
            except Exception as exc:
                last_err = exc
                await self._reset_connection_state()
                if attempt >= self.config.max_connect_attempts or loop.time() >= deadline:
                    logger.warning(
                        "final connect attempt %s/%s failed: %s",
                        attempt,
                        self.config.max_connect_attempts,
                        _compact_exception(exc),
                    )
                    break
                logger.debug("connect attempt %s failed", attempt, exc_info=True)
                _status(
                    "WAITING",
                    f"model service not ready (attempt {attempt}/"
                    f"{self.config.max_connect_attempts}): {_compact_exception(exc)}",
                )
                await self._sleep(_CONNECT_RETRY_DELAY_S, f"reconnecting to {self.config.url}")
        give_up = f"after {attempt} attempts"
        if loop.time() >= deadline:
            give_up += f" / {_MAX_CONNECT_SECONDS:g}s"
        _status("ERROR", f"failed to connect to {self.config.url} {give_up}")
        raise ConnectionError(f"failed to connect {give_up}: {last_err}") from last_err

    def _check_server_identity(self, ack: Frame) -> None:
        """A reconnect must reach the same service process that holds the session."""
        server_id = ack.payload.get("server_instance_id")
        if not isinstance(server_id, str) or not server_id:
            raise TransportError(ErrorCode.INVALID_FRAME, "service handshake has no server_instance_id")
        if self._server_instance_id is None:
            self._server_instance_id = server_id
        elif self._server_instance_id != server_id:
            raise ServerRestartedError("model service restarted; its sessions were lost, so the client stops")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ws is not None:
            try:
                await asyncio.wait_for(self.request(MessageType.CLOSE, {"reason": "client closing"}), timeout=2.0)
            except Exception:
                pass
        self._fail_pending(TransportError(ErrorCode.INTERNAL, "client closed"))
        await self._reset_connection_state()

    def _fail_pending(self, exc: BaseException) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    async def _recv_loop(self, ws: WebSocketConnection) -> None:
        close_exc: BaseException | None = None
        try:
            async for raw in ws:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    frame = decode_envelope(bytes(raw))
                except TransportError as exc:
                    logger.error("invalid frame: %s", exc)
                    continue
                self._dispatch_incoming(frame)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.error("recv loop ended: %s", exc)
            close_exc = exc
        finally:
            # Clean up only when this loop still owns the current connection.
            if self._ws is ws and not self._closed:
                self._ws = None
                self._fail_pending(close_exc or TransportError(ErrorCode.INTERNAL, "connection closed"))
                await self._close_ws(ws)

    def _dispatch_incoming(self, frame: Frame) -> None:
        fut = self._pending.pop(frame.request_id, None)
        # A future cancelled by wait_for() must not receive a result.
        if fut is None or fut.done():
            return
        if frame.message_type == MessageType.ERROR:
            err = frame.payload
            try:
                code = ErrorCode(err.get("code", ErrorCode.INTERNAL.value))
            except ValueError:
                code = ErrorCode.INTERNAL
            fut.set_exception(
                TransportError(code, str(err.get("message", "model service error")), details=err.get("details"))
            )
            return
        fut.set_result(frame)

    async def request(
        self,
        msg_type: MessageType,
        payload: dict[str, Any],
        *,
        timeout_s: float | None = None,
        _reconnect_attempted: bool = False,
        _request_id: str | None = None,
    ) -> Frame:
        expected = REQUEST_RESPONSE_PAIRS.get(msg_type)
        if expected is None and msg_type != MessageType.CLOSE:
            raise ValueError(f"no response pairing for {msg_type}")
        if self._ws is None:
            if self._closed:
                raise RuntimeError("not connected; client is closed")
            if msg_type in (MessageType.HELLO, MessageType.CLOSE):
                raise RuntimeError(f"not connected; cannot send {msg_type.value}")
            _status("RECONNECT", f"connection to {self.config.url} is closed; reconnecting before {msg_type.value}")
            await self.connect()
        # A retry reuses the request_id: the service answers a repeated id from its replay cache.
        request_id = _request_id or str(uuid4())
        frame = Frame(message_type=msg_type, request_id=request_id, client_id=self.config.client_id, payload=payload)
        # Encode first: a payload the codec rejects is a caller error, not a connection failure.
        data = encode_frame(frame)
        if expected is None:
            await self._ws.send(data)
            return frame
        fut: asyncio.Future[Frame] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = fut
        try:
            await self._ws.send(data)
        except Exception:
            self._pending.pop(request_id, None)
            if not _reconnect_attempted and not self._closed and msg_type != MessageType.HELLO:
                _status("RECONNECT", f"send failed for {msg_type.value}; reconnecting to {self.config.url}")
                await self._reset_connection_state()
                await self.connect()
                return await self.request(
                    msg_type, payload, timeout_s=timeout_s, _reconnect_attempted=True, _request_id=request_id
                )
            raise
        timeout = timeout_s if timeout_s is not None else self.config.request_timeout_s
        try:
            response = await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            self._pending.pop(request_id, None)
            # The service may still be executing it; callers treat a timeout as final.
            raise TransportError(ErrorCode.TIMEOUT, f"timeout waiting for {expected.value}") from exc
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            raise
        except Exception:
            self._pending.pop(request_id, None)
            if self._ws is None and not _reconnect_attempted and not self._closed and msg_type != MessageType.HELLO:
                _status(
                    "RECONNECT",
                    f"connection dropped while waiting for {msg_type.value}; reconnecting to {self.config.url}",
                )
                await self.connect()
                return await self.request(
                    msg_type, payload, timeout_s=timeout_s, _reconnect_attempted=True, _request_id=request_id
                )
            raise
        if response.message_type != expected:
            raise TransportError(
                ErrorCode.INVALID_FRAME, f"expected {expected.value}, got {response.message_type.value}"
            )
        return response

    async def call(self, func_name: str, obs: Any = None) -> Frame:
        payload: dict[str, Any] = {"func_name": func_name}
        if obs is not None:
            payload["obs"] = obs
        return await self.request(MessageType.CALL, payload)


class ServiceClient:
    """Synchronous client for the model service.

    The event loop runs on a background thread so keepalive pings are answered
    while the caller blocks (simulation steps, video encoding). Issue calls from
    one thread at a time.
    """

    def __init__(
        self,
        *,
        url: str,
        client_id: str,
        connect_timeout_s: float | None = None,
        request_timeout_s: float | None = None,
        max_connect_attempts: int | None = None,
    ):
        tuning = {
            "connect_timeout_s": connect_timeout_s,
            "request_timeout_s": request_timeout_s,
            "max_connect_attempts": max_connect_attempts,
        }
        self._client = ProtocolClient(
            ProtocolClientConfig(url=url, client_id=client_id, **{k: v for k, v in tuning.items() if v is not None})
        )
        # Start the loop only after validation, so a bad configuration leaks no thread.
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, name="model-service-client", daemon=True)
        self._loop_thread.start()
        try:
            self._run(self._client.connect())
        except BaseException:
            self._shutdown_loop()
            raise

    def _run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        if self._loop.is_closed() or not self._loop_thread.is_alive():
            coro.close()
            raise RuntimeError("model service client event loop is not running")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def _shutdown_loop(self) -> None:
        if self._loop.is_closed():
            return
        if self._loop_thread.is_alive():

            async def _drain() -> None:
                tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            try:
                asyncio.run_coroutine_threadsafe(_drain(), self._loop).result(timeout=5.0)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop_thread.join(timeout=5.0)
        if not self._loop_thread.is_alive():
            self._loop.close()

    def call(self, func_name: str, obs: Any = None) -> Any:
        if not isinstance(func_name, str) or not func_name or func_name.startswith("_"):
            raise ValueError(f"unsupported model service call: {func_name!r}")
        return self._run(self._client.call(func_name, obs)).payload.get("result")

    def close(self) -> None:
        if self._loop.is_closed():
            return
        try:
            if self._loop_thread.is_alive():
                self._run(self._client.close())
        finally:
            self._shutdown_loop()
