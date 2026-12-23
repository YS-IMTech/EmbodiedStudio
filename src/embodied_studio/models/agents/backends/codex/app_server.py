"""Private stdio JSON-RPC connection to a Codex app-server child process."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import signal

from embodied_studio.models.agents.runtime import AgentProtocolError
from embodied_studio.models.client_settings import client_info
from embodied_studio.models.session.image_limits import REQUEST_BODY_LIMIT


class AppServer:
    """A bounded, non-retrying JSON-RPC connection to a private child process."""

    # Seconds a request waits for its response; a session's tool call waits for its turn as long.
    request_timeout = 30
    # Notifications buffered before the reader waits for the session to take them.
    event_capacity = 2048

    def __init__(
        self,
        command: list[str],
        cwd: Path,
        *,
        environment: dict[str, str] | None = None,
        inherited_fds: tuple[int, ...] = (),
        require_code_execution: bool = False,
        upstream=None,
        relay_policy: dict | None = None,
    ):
        self.command, self.cwd, self.environment = command, Path(cwd), environment
        # The route the Studio relay forwards Codex's requests to (``metering.Upstream``); None: Codex reaches
        # it itself.
        self.upstream = upstream
        self.inherited_fds = tuple(inherited_fds)
        self.require_code_execution = require_code_execution
        # The evaluated model's policy, which the Responses relay applies.
        self.relay_policy = relay_policy
        self.process = None
        self.failure = None
        self._serial = 0
        self._pending = {}
        self._events = asyncio.Queue(maxsize=self.event_capacity)
        self._write_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._closed = False
        self._server_requests = set()
        self._reader_task = None
        self._stderr_task = None
        self.request_handler = None
        self.usage_operation = None
        self._usage_proxy = None
        # The evaluated policy's current turn, which the Responses relay checks each request against.
        self.policy_turn = None

    async def __aenter__(self):
        from embodied_studio.models.token_accounting import operation_factory

        self.usage_factory = operation_factory(self.cwd)
        if self.require_code_execution:
            from embodied_studio.models.agents.backends.codex.installation import check_installation

            await asyncio.to_thread(
                check_installation,
                self.command[0],
                environment=self.environment,
            )
        from embodied_studio.models.agents.backends.codex.metering import metered_command

        command, self._usage_proxy = metered_command(self, self.command, self.upstream, self.relay_policy)
        spawning = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *command,
                cwd=str(self.cwd),
                env=self.environment,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                pass_fds=self.inherited_fds,
                # Codex repeats a turn's input, its images included, in the events it writes.
                limit=REQUEST_BODY_LIMIT,
            )
        )
        try:
            self.process = await asyncio.shield(spawning)
        except BaseException:
            # Cancellation can arrive after fork but before asyncio returns
            # the process handle. Collect that handle before stopping it.
            try:
                self.process = await spawning
            finally:
                await self.close()
            raise
        self._reader_task = asyncio.create_task(self._read())
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        try:
            await self.request("initialize", {"clientInfo": client_info(), "capabilities": {"experimentalApi": True}})
            await self._send({"method": "initialized", "params": {}})
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, *unused):
        await self.close()

    async def _send(self, message):
        if self.failure:
            raise self.failure
        data = json.dumps(message, allow_nan=False).encode() + b"\n"
        if len(data) > REQUEST_BODY_LIMIT:
            raise AgentProtocolError("Outgoing protocol message exceeds the size limit")
        async with self._write_lock:
            try:
                self.process.stdin.write(data)
                await self.process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as error:
                raise AgentProtocolError("Codex input stream closed") from error

    async def request(self, method: str, params: dict):
        if method in ("turn/start", "thread/compact/start"):
            from embodied_studio.models.token_accounting import operation_factory

            if method == "thread/compact/start":
                from embodied_studio.models.token_accounting import usage_scope

                with usage_scope(component="native_compaction"):
                    self.usage_operation = operation_factory(self.cwd)()
            else:
                self.usage_operation = operation_factory(self.cwd)()
            self.usage_operation.thread_id = params.get("threadId")
        self._serial += 1
        serial = self._serial
        future = asyncio.get_running_loop().create_future()
        self._pending[serial] = future
        try:
            await self._send({"id": serial, "method": method, "params": params})
            try:
                result = await asyncio.wait_for(future, self.request_timeout)
                if method == "turn/start":
                    self.usage_operation.turn_id = result.get("turn", {}).get("id")
                return result
            except TimeoutError as error:
                # Retrying could create a second turn or repeat a side effect.
                raise AgentProtocolError(f"Codex request timed out: {method}") from error
        finally:
            self._pending.pop(serial, None)
            if not future.done():
                future.cancel()

    def _fail(self, error):
        self.failure = self.failure or error
        if self.usage_operation:
            # Close/error never removes usage already durably received.
            with suppress(Exception):
                self.usage_operation.ledger.finish(self.usage_operation.id, "interrupted")
        for future in self._pending.values():
            if not future.done():
                future.set_exception(self.failure)

    async def _read(self):
        try:
            while True:
                line = await self.process.stdout.readline()
                if not line:
                    raise AgentProtocolError("Codex ended its output stream")
                message = json.loads(line)
                if not isinstance(message, dict):
                    raise AgentProtocolError("Invalid Codex protocol message")
                if "method" in message and "id" in message:
                    if len(self._server_requests) >= 16:
                        raise AgentProtocolError("Too many concurrent Codex server requests")
                    task = asyncio.create_task(self._dispatch(message))
                    self._server_requests.add(task)
                    task.add_done_callback(self._server_requests.discard)
                elif "method" in message:
                    if self.usage_operation:
                        self.usage_operation.observe(message)
                    self._events.put_nowait(message)
                elif "id" in message:
                    future = self._pending.get(message["id"])
                    if future is not None and not future.done():
                        if "error" in message:
                            error = AgentProtocolError(f"Codex request rejected (code {message['error'].get('code')})")
                            # Private diagnostic for the host; never publish provider errors automatically.
                            error.protocol_error = message["error"]
                            future.set_exception(error)
                        else:
                            future.set_result(message["result"])
                else:
                    raise AgentProtocolError("Unrecognized Codex protocol message")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._fail(
                error
                if isinstance(error, AgentProtocolError)
                else AgentProtocolError("Invalid, oversized, or overflowing Codex event stream")
            )

    async def _drain_stderr(self):
        # Drain to avoid pipe deadlock. Raw provider diagnostics do not enter
        # project/job records; they can contain account or environment details.
        while await self.process.stderr.read(65536):
            pass

    async def _dispatch(self, message):
        try:
            if self.request_handler is None:
                raise AgentProtocolError("No Studio request handler is attached")
            result = await self.request_handler(message["method"], message.get("params", {}))
            await self._send({"id": message["id"], "result": result})
        except asyncio.CancelledError:
            with suppress(AgentProtocolError, BrokenPipeError, ConnectionResetError):
                await self._send(
                    {
                        "id": message["id"],
                        "error": {"code": -32800, "message": "Studio stopped this request"},
                    }
                )
            raise
        except Exception:
            with suppress(AgentProtocolError, BrokenPipeError, ConnectionResetError):
                await self._send(
                    {
                        "id": message["id"],
                        "error": {"code": -32603, "message": "Studio could not execute this request"},
                    }
                )

    async def next_event(self, timeout: float = 1):
        if self._events.empty() and self.failure:
            raise self.failure
        try:
            return await asyncio.wait_for(self._events.get(), timeout)
        except TimeoutError:
            if self.failure:
                raise self.failure
            return None

    async def stop_tools(self):
        pending = list(self._server_requests)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def close(self):
        async with self._close_lock:
            if self._closed:
                return
            try:
                await self._close_once()
            finally:
                if self._usage_proxy:
                    await asyncio.to_thread(self._usage_proxy.close)
                    self._usage_proxy = None
                self._closed = True

    async def _close_once(self):
        await self.stop_tools()
        if self.process is None:
            return
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), 5)
        except TimeoutError:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                await self.process.wait()
        # The private server can exit before ordinary coding-tool descendants.
        # Stop its remaining process group before releasing workspace ownership.
        with suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)
        for task in (self._reader_task, self._stderr_task):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self._fail(AgentProtocolError("Codex connection closed"))
