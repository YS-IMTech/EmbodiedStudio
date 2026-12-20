"""Meter a Responses route (the OpenAI API or a compatible endpoint) for the native AppServer client.

On every such route an evaluated policy's traffic omits Codex-private input items and coding tools
from the wire, and its requests are checked against its system prompt and current turn.
"""

from __future__ import annotations

from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from embodied_studio.models.authenticated_http import relay_route
from embodied_studio.models.session.context import RequestCheckFailed, check_request, request_view
from embodied_studio.models.token_accounting import numeric_usage


def public_policy_request(body, route, policy, *, compacting, turn=None):
    """Remove internal tool declarations while keeping policy history intact.

    Returns the forwarded body and, for an evaluated policy, the request's check against its system
    prompt and current ``turn``.
    """
    from embodied_studio.models.agents.backends.codex.capacity import image_count

    data = json.loads(body)
    if not isinstance(data, dict) or data.get("model") != policy["model"]:
        raise ValueError("Unselected OpenAI model")
    if isinstance(data.get("input"), list):
        items = []
        for item in data["input"]:
            if not isinstance(item, dict):
                raise ValueError("Unexpected OpenAI input item")
            if item.get("type") == "additional_tools" and item.get("role") == "developer":
                continue
            item.pop("internal_chat_message_metadata_passthrough", None)
            items.append(item)
        data["input"] = items
    data.pop("client_metadata", None)
    check = None
    if policy.get("system_prompt"):
        check = check_request(request_view(data), policy["system_prompt"], None if compacting else turn)
        if check.get("failure"):
            raise RequestCheckFailed(check)
    count = image_count(data.get("input"))
    ceiling = policy["hard_limit"]
    if ceiling is not None and count > ceiling:
        raise ValueError("OpenAI request exceeds the qualified image limit")
    threshold = policy["image_threshold"]
    if not compacting and threshold is not None and count > threshold:
        raise ValueError("Native OpenAI compaction did not release the configured image capacity")
    if not compacting and policy["effort"] != "default" and data.get("reasoning", {}).get("effort") != policy["effort"]:
        raise ValueError("Unselected OpenAI reasoning effort")
    if route == "/responses/compact":
        # Native compaction calls take a different public request schema.
        data.pop("tools", None)
        data.pop("tool_choice", None)
    else:
        data["tools"] = []
        data["tool_choice"] = "none"
    data.pop("parallel_tool_calls", None)
    return json.dumps(data, separators=(",", ":")).encode(), check


class UsageReader:
    def __init__(self, sse, update):
        self.sse, self.update, self.buffer = sse, update, b""
        self.outcome = None

    def extract(self, payload):
        try:
            value = json.loads(payload)
        except (ValueError, UnicodeError):
            return
        if not isinstance(value, dict):
            return
        response = value.get("response", value)
        if not isinstance(response, dict):
            return
        event = value.get("type", "")
        status = response.get("status")
        if status in {"completed", "failed", "incomplete", "cancelled"}:
            self.outcome = status
        elif event in {"response.completed", "response.failed", "response.incomplete"}:
            self.outcome = event.split(".")[1]
        raw = numeric_usage(response.get("usage"))
        if raw:
            self.update(raw, self.outcome or "reported")

    def feed(self, chunk):
        if len(self.buffer) + len(chunk) > 1024 * 1024:
            self.buffer = b""
            return
        self.buffer += chunk
        if self.sse:
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                if line.startswith(b"data:"):
                    self.extract(line[5:].strip())

    def finish(self):
        if not self.sse:
            self.extract(self.buffer)
        elif self.buffer.startswith(b"data:"):
            self.extract(self.buffer[5:].strip())
        self.buffer = b""


class UsageProxy:
    def __init__(self, server, upstream, *, policy=None):
        self.owner, self.upstream = server, urlsplit(upstream)
        self.policy = policy
        self.key = uuid4().hex
        self.connections = set()
        self.lock = threading.Lock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.forward()

            def do_GET(self):
                self.forward()

            def forward(self):
                route = relay_route(self.path, proxy.key)
                if route is None:
                    self.send_error(404)
                    return
                if proxy.policy is not None:
                    allowed = (
                        route in {"/responses", "/responses/compact"} if self.command == "POST" else route == "/models"
                    )
                    if not allowed:
                        self.send_error(404)
                        return
                operation = getattr(proxy.owner, "usage_operation", None)
                if self.command == "POST" and operation is None:
                    factory = getattr(proxy.owner, "usage_factory", None)
                    operation = factory() if factory else None
                if self.command != "POST":
                    operation = None  # Catalog/health reads are not inference.
                connection_type = HTTPSConnection if proxy.upstream.scheme == "https" else HTTPConnection
                connection = connection_type(proxy.upstream.hostname, proxy.upstream.port, timeout=900)
                identity = uuid4().hex
                with proxy.lock:
                    proxy.connections.add(connection)
                sent = False
                outcome = "interrupted"
                reader = None
                started = time.monotonic()
                audit = None
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if proxy.policy is not None and not 0 <= size <= 512 * 1024 * 1024:
                        self.send_error(413)
                        operation = None
                        return
                    body = self.rfile.read(size)
                    check = None
                    if proxy.policy is not None and self.command == "POST":
                        compacting = route.endswith("/compact") or bool(
                            operation and operation.labels.get("component") == "native_compaction"
                        )
                        from embodied_studio.models.agents.backends.codex.capacity import CapacityUnavailable

                        try:
                            body, check = public_policy_request(
                                body, route, proxy.policy, compacting=compacting, turn=proxy.owner.policy_turn
                            )
                        except RequestCheckFailed as error:
                            proxy.audit(
                                {
                                    "id": identity,
                                    "operation_id": operation.id if operation else None,
                                    "event": "blocked",
                                    "check": error.check,
                                    "failure": str(error),
                                }
                            )
                            operation = None
                            self.send_error(409, str(error))
                            return
                        except (CapacityUnavailable, ValueError, AttributeError, TypeError):
                            operation = None
                            self.send_error(409, "Responses request failed model, effort or capacity validation")
                            return
                    if operation:
                        operation.ledger.record(identity, operation.id, "responses_http")
                    if operation and self.command == "POST":
                        images = None
                        try:
                            from embodied_studio.models.agents.backends.codex.capacity import image_count

                            payload = json.loads(body)
                            images = image_count(payload.get("input"))
                        except (ValueError, TypeError, RuntimeError):
                            pass  # Unknown transport layout is never reported as zero.
                        audit = {
                            "id": identity,
                            "operation_id": operation.id,
                            "kind": "compaction"
                            if (
                                operation.labels.get("component") == "native_compaction"
                                or route.rstrip("/").endswith("/compact")
                            )
                            else "inference",
                            "input_images": images,
                            "body_bytes": len(body),
                            "started_at": time.time(),
                            **({"check": check} if check is not None else {}),
                        }
                        proxy.audit({**audit, "event": "submitted"})
                    ignored = {"host", "connection", "transfer-encoding"}
                    if proxy.policy is not None:
                        ignored.update({"content-length", "accept-encoding"})
                    headers = {k: v for k, v in self.headers.items() if k.lower() not in ignored}
                    connection.request(self.command, proxy.upstream.path.rstrip("/") + route, body, headers)
                    connection.usage_socket = connection.sock
                    response = connection.getresponse()
                    if audit is not None:
                        audit["http_status"] = response.status
                    self.send_response(response.status)
                    for key, value in response.getheaders():
                        if key.lower() not in {"connection", "transfer-encoding"}:
                            self.send_header(key, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    sent = True
                    outcome = "completed" if response.status < 400 else "failed"

                    def update(raw, status):
                        if operation:
                            operation.ledger.record(
                                identity,
                                operation.id,
                                "responses_http",
                                raw,
                                outcome=status,
                                complete=status in {"completed", "failed", "incomplete", "cancelled"},
                            )

                    reader = UsageReader("text/event-stream" in response.getheader("Content-Type", ""), update)
                    while chunk := response.read1(65536):
                        # Commit numeric usage before forwarding final bytes.
                        reader.feed(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    reader.finish()
                    outcome = reader.outcome or ("interrupted" if reader.sse else outcome)
                except (OSError, ValueError):
                    outcome = (reader.outcome if reader else None) or "interrupted"
                    if not sent:
                        self.send_error(502)
                finally:
                    if operation:
                        operation.ledger.record(
                            identity, operation.id, "responses_http", outcome=outcome, complete=outcome != "interrupted"
                        )
                    if audit is not None:
                        proxy.audit(
                            {
                                **audit,
                                "event": "finished",
                                "outcome": outcome,
                                "elapsed_seconds": time.monotonic() - started,
                            }
                        )
                    connection.close()
                    with proxy.lock:
                        proxy.connections.discard(connection)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = False
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def audit(self, row):
        """Record request shape and identity only; never persist auth or body."""
        path = Path(self.owner.cwd) / "native-requests.jsonl"
        data = (json.dumps(row, separators=(",", ":")) + "\n").encode()
        with self.lock:
            with path.open("ab") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())

    @property
    def url(self):
        return f"http://127.0.0.1:{self.http.server_port}/{self.key}"

    def close(self):
        self.http.shutdown()
        with self.lock:
            for connection in list(self.connections):
                stream = getattr(connection, "usage_socket", None) or connection.sock
                if stream:
                    try:
                        stream.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                connection.close()
        self.http.server_close()
        self.thread.join()


def metered_command(owner, command, policy=None):
    """Wrap a Responses endpoint (the OpenAI API or a compatible one, always HTTPS) with the proxy.

    A Responses endpoint always goes through it: Codex's TLS offers no ALPN, which some gateways
    require, while the proxy's HTTPS does. An evaluated model's ``policy``, when given, applies there.
    """
    prefix = "model_providers.openai-compatible.base_url="
    result = list(command)
    for index, arg in enumerate(result):
        if not arg.startswith(prefix):
            continue
        proxy = UsageProxy(owner, json.loads(arg[len(prefix) :]), policy=policy)
        result[index] = prefix + json.dumps(proxy.url)
        return result, proxy
    return result, None
