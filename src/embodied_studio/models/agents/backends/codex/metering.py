"""The Studio relay between Codex and a model route, which meters every request.

Codex runs every route as a Responses provider at this relay, which holds the route's credential (an API
key, a Bedrock API key or AWS SigV4) or forwards the client's ChatGPT sign-in, and records the provider's
usage. An evaluated policy's requests also omit Codex-private input items and every tool declaration, and
are checked against the policy's system prompt, current turn, image threshold and the route's image and
image-byte limits.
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
from embodied_studio.models.session.image_limits import REQUEST_BODY_LIMIT, read_rejection, request_images
from embodied_studio.models.token_accounting import numeric_usage

# Headers a relay never forwards: hop-by-hop, the length of a body it may rewrite, and compression,
# which would hide the provider's usage from the relay.
_HOP_HEADERS = {"host", "connection", "transfer-encoding", "content-length", "accept-encoding"}


class LimitExceeded(ValueError):
    """A policy request over the image threshold or a route limit; relays never forward it."""


class Upstream:
    """A route's Responses endpoint and the credential the relay adds to each request.

    ``secret`` is an API key or a Bedrock API key; ``aws`` (its region and optional profile) signs with AWS
    SigV4; ``forward`` keeps the sign-in headers the client sends.
    """

    def __init__(self, base_url, *, secret=None, aws=None, forward=False):
        self.base_url, self.secret, self.forward = base_url, secret, forward
        self.region = (aws or {}).get("region")
        self.credentials = None
        if aws is not None and secret is None:
            import botocore.session

            profile = aws.get("profile")
            session = botocore.session.Session(profile=profile) if profile else botocore.session.get_session()
            self.credentials = session.get_credentials()
            if self.credentials is None:
                raise ValueError("No AWS credentials for the selected Amazon Bedrock connection")

    def headers(self, incoming, method, url, body):
        if self.forward:
            return {k: v for k, v in incoming.items() if k.lower() not in _HOP_HEADERS}
        headers = {
            k: v
            for k, v in incoming.items()
            if k.lower() not in {*_HOP_HEADERS, "authorization"} and not k.lower().startswith("x-amz-")
        }
        if self.secret is not None:
            headers["Authorization"] = "Bearer " + self.secret
            return headers
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        request = AWSRequest(method=method, url=url, data=body, headers=headers)
        SigV4Auth(self.credentials.get_frozen_credentials(), "bedrock-mantle", self.region).add_auth(request)
        return dict(request.headers.items())


def public_policy_request(body, route, policy, *, compacting, turn=None):
    """Remove Codex-private items and every tool declaration while keeping policy history intact.

    Returns the forwarded body, the request's images and image bytes, and, for an evaluated policy, its check
    against the system prompt and current ``turn``. A request over the image threshold or a route limit
    raises ``LimitExceeded``; one without the system prompt or the complete turn raises ``RequestCheckFailed``.
    """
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
            if item.get("type") in ("function_call_output", "custom_tool_call_output"):
                # A policy never runs a tool, so its history holds no tool output.
                raise ValueError("Unexpected tool output in policy history")
            item.pop("internal_chat_message_metadata_passthrough", None)
            items.append(item)
        data["input"] = items
    data.pop("client_metadata", None)
    check = None
    if policy.get("system_prompt"):
        check = check_request(request_view(data), policy["system_prompt"], None if compacting else turn)
        if check.get("failure"):
            raise RequestCheckFailed(check)
    count, size = request_images(data.get("input"))
    if policy.get("image_limit") is not None and count > policy["image_limit"]:
        raise LimitExceeded(f"The request carries {count} images; the route takes {policy['image_limit']}")
    if policy.get("image_bytes_limit") is not None and size > policy["image_bytes_limit"]:
        raise LimitExceeded(f"The request carries {size} image bytes; the route takes {policy['image_bytes_limit']}")
    threshold = policy.get("image_threshold")
    if not compacting and threshold is not None and count > threshold:
        new = len(turn["images"]) if turn else 0
        raise LimitExceeded(
            f"Codex kept {count - new} images through compaction; set the image threshold to at least {count}"
        )
    if not compacting and policy["effort"] != "default" and data.get("reasoning", {}).get("effort") != policy["effort"]:
        raise ValueError("Unselected OpenAI reasoning effort")
    if route == "/responses/compact":
        # Native compaction calls take a different public request schema.
        for key in ("tools", "tool_choice", "parallel_tool_calls"):
            data.pop(key, None)
    else:
        # ChatGPT's Codex endpoint refuses a request that leaves parallel tool calls on.
        data.update(tools=[], tool_choice="none", parallel_tool_calls=False)
    return json.dumps(data, separators=(",", ":")).encode(), count, size, check


class UsageReader:
    def __init__(self, sse, update):
        self.sse, self.update, self.buffer = sse, update, b""
        self.outcome = None
        # A stream has ended once the blank line that closes its terminal event arrives.
        self.ended = False
        # The error message of a failed response, read for a refusal and never stored.
        self.error = None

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
        error = response.get("error") if status == "failed" else value.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            self.error = error["message"]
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
                elif not line.strip() and self.outcome is not None:
                    self.ended = True

    def finish(self):
        if not self.sse:
            self.extract(self.buffer)
        elif self.buffer.startswith(b"data:"):
            self.extract(self.buffer[5:].strip())
        self.buffer = b""


class UsageProxy:
    def __init__(self, server, upstream, *, policy=None):
        self.owner, self.upstream, self.target = server, upstream, urlsplit(upstream.base_url)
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
                connection_type = HTTPSConnection if proxy.target.scheme == "https" else HTTPConnection
                connection = connection_type(proxy.target.hostname, proxy.target.port, timeout=900)
                identity = uuid4().hex
                with proxy.lock:
                    proxy.connections.add(connection)
                sent = False
                outcome = "interrupted"
                reader = None
                started = time.monotonic()
                audit = None
                recorded = False

                def record():
                    """The request's outcome, in the ledger and the audit, once."""
                    nonlocal recorded
                    if recorded:
                        return
                    recorded = True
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

                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if proxy.policy is not None and not 0 <= size <= REQUEST_BODY_LIMIT:
                        self.send_error(413)
                        operation = None
                        return
                    body = self.rfile.read(size)
                    check = None
                    images = image_bytes = None
                    compacting = route.endswith("/compact") or bool(
                        operation and operation.labels.get("component") == "native_compaction"
                    )
                    if proxy.policy is not None and self.command == "POST":
                        try:
                            body, images, image_bytes, check = public_policy_request(
                                body, route, proxy.policy, compacting=compacting, turn=proxy.owner.policy_turn
                            )
                        except (RequestCheckFailed, LimitExceeded) as error:
                            proxy.audit(
                                {
                                    "id": identity,
                                    "operation_id": operation.id if operation else None,
                                    "thread_id": getattr(operation, "thread_id", None),
                                    "event": "blocked",
                                    **({"check": error.check} if isinstance(error, RequestCheckFailed) else {}),
                                    "failure": str(error),
                                }
                            )
                            operation = None
                            self.send_error(409, str(error))
                            return
                        except (ValueError, AttributeError, TypeError):
                            operation = None
                            self.send_error(409, "Responses request failed model, effort or capacity validation")
                            return
                    elif self.command == "POST":
                        try:
                            images, image_bytes = request_images(json.loads(body).get("input"))
                        except (ValueError, TypeError, AttributeError):
                            pass  # Unknown transport layout is never reported as zero.
                    if operation:
                        operation.ledger.record(identity, operation.id, "responses_http")
                    if operation and self.command == "POST":
                        audit = {
                            "id": identity,
                            "operation_id": operation.id,
                            "thread_id": getattr(operation, "thread_id", None),
                            "kind": "compaction" if compacting else "inference",
                            "input_images": images,
                            "image_bytes": image_bytes,
                            "body_bytes": len(body),
                            "started_at": time.time(),
                            **({"check": check} if check is not None else {}),
                        }
                        proxy.audit({**audit, "event": "submitted"})
                    url = proxy.upstream.base_url.rstrip("/") + route
                    headers = proxy.upstream.headers(dict(self.headers.items()), self.command, url, body)
                    connection.request(self.command, proxy.target.path.rstrip("/") + route, body, headers)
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

                    kind = response.getheader("Content-Type", "")
                    if not kind and response.status < 400:
                        # ChatGPT's Codex endpoint names no type for the stream the client asked for.
                        kind = self.headers.get("Accept", "")
                    reader = UsageReader("text/event-stream" in kind, update)
                    refusal = held = b""
                    while chunk := response.read1(65536):
                        # Commit numeric usage before forwarding final bytes.
                        reader.feed(chunk)
                        if response.status >= 400 and len(refusal) < 1024 * 1024:
                            refusal += chunk
                        if reader.ended:
                            # A stream ends at its terminal event, though an upstream may hold the connection open.
                            held = chunk
                            break
                        if not reader.sse:
                            # A body's last bytes wait for its outcome.
                            chunk, held = held, chunk
                        if chunk:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    reader.finish()
                    outcome = reader.outcome or ("interrupted" if reader.sse else outcome)
                    if audit is not None and (response.status >= 400 or reader.error):
                        # What a refusal says, read in Studio's own terms; the provider's text is never kept.
                        rejection = read_rejection(refusal or reader.error, response.status)
                        audit["rejection"] = read_rejection(reader.error) if rejection is None else rejection
                    # The outcome is on record before the client reads the end of the response.
                    record()
                    if held:
                        self.wfile.write(held)
                        self.wfile.flush()
                except (OSError, ValueError):
                    outcome = (reader.outcome if reader else None) or "interrupted"
                    if not sent:
                        self.send_error(502)
                finally:
                    record()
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


def metered_command(owner, command, upstream, policy=None):
    """Point Codex's Responses provider at a relay for ``upstream``; an evaluated model's ``policy`` applies there.

    Without an upstream the command runs as given.
    """
    if upstream is None:
        return list(command), None
    prefix = "model_providers.openai-compatible.base_url="
    result = list(command)
    index = next(i for i, arg in enumerate(result) if arg.startswith(prefix))
    proxy = UsageProxy(owner, upstream, policy=policy)
    result[index] = prefix + json.dumps(proxy.url)
    return result, proxy
