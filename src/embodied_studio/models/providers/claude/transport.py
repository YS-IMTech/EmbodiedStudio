"""Audited HTTP boundary for native Claude Agent SDK sessions.

The selected upstream receives unchanged request bodies. The SDK owns
conversation history and native compaction.
"""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import struct
import threading
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request
import uuid
import zlib

from embodied_studio.json_files import write_json
from embodied_studio.models.authenticated_http import (
    ANTHROPIC_VERSION,
    api_root,
    open_without_redirects,
    relay_route,
)
from embodied_studio.models.providers.claude.usage import message_usage
from embodied_studio.models.session.image_limits import REQUEST_BODY_LIMIT


class MessageEvents:
    def __init__(self, observer):
        self.buffer = b""
        self.usage = {}
        self.message_id = None
        self.terminal = False
        self.observer = observer
        self.errors = []

    def event(self, value):
        if value.get("type") == "message_start":
            message = value["message"]
            self.message_id = message["id"]
            self.usage.update(message.get("usage") or {})
        elif value.get("type") == "message_delta":
            self.usage.update(value.get("usage") or {})
        elif value.get("type") == "message_stop":
            self.terminal = True
        elif isinstance(value.get("usage"), dict):
            self.message_id = value.get("id")
            self.usage.update(value["usage"])
            self.terminal = bool(value.get("stop_reason"))
        elif value.get("type") == "error":
            self.errors.append(value.get("error", {}).get("type", "provider_error"))
        self.observer(self)

    @property
    def finished(self):
        return self.terminal and not self.buffer and not self.errors


class BedrockEvents(MessageEvents):
    """Decode AWS's CRC-protected envelope without altering its wire bytes."""

    def feed(self, data):
        self.buffer += data
        while len(self.buffer) >= 12:
            length, headers, crc = struct.unpack(">III", self.buffer[:12])
            if length > 32 * 1024 * 1024 or length < headers + 16:
                raise ValueError("Unknown Bedrock event envelope")
            if len(self.buffer) < length:
                break
            frame, self.buffer = self.buffer[:length], self.buffer[length:]
            if zlib.crc32(frame[:8]) != crc or zlib.crc32(frame[:-4]) != struct.unpack(">I", frame[-4:])[0]:
                raise ValueError("Bedrock event checksum mismatch")
            value = json.loads(frame[12 + headers : -4])
            if "bytes" in value:
                self.event(json.loads(base64.b64decode(value["bytes"])))
            else:
                self.errors.append("provider_event_exception")


class AnthropicEvents(MessageEvents):
    """Observe Messages SSE independently of network chunk boundaries."""

    def __init__(self, observer):
        super().__init__(observer)
        self.lines = []

    def feed(self, data):
        self.buffer += data
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if not line:
                if self.lines:
                    self.event(json.loads(b"\n".join(self.lines)))
                    self.lines.clear()
            elif line.startswith(b"data:"):
                self.lines.append(line[5:].lstrip(b" "))

    @property
    def finished(self):
        return self.terminal and not self.buffer and not self.lines and not self.errors


class NativeClaudeTransport:
    def __init__(self, owner):
        self.owner = owner
        self.root = owner.root / "claude-http"
        self.root.mkdir(exist_ok=True)
        self.secret = secrets.token_urlsafe(32)
        self.model = owner.config["model"]
        self.serial = threading.Lock()
        self.server = None
        self.thread = None
        self.records = {}
        self.pending = set()
        self.guard = threading.Lock()
        # Why a policy request was refused, for the turn's error.
        self.check_failure = None

    def verify_request(self, body, method):
        """Check one request: the transport envelope always, an evaluated policy's against its current turn.

        Both routes carry the Messages body: the Anthropic API directly, Bedrock inside InvokeModel.
        """
        from embodied_studio.models.providers.claude.worker import image_usage
        from embodied_studio.models.session.context import RequestCheckFailed, check_request, request_view

        data = json.loads(body)
        messages = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(messages, list):
            raise ValueError("Malformed native Messages history")
        count, size = image_usage(messages)
        limits = self.owner.config["capacity"]
        if any(
            limits[field] is not None and value > limits[field]
            for field, value in (("images", count), ("image_bytes", size))
        ):
            raise ValueError("Native Messages request exceeds the route's image limits")
        result = {"images": count, "base64_image_bytes": size}
        if self.owner.config.get("policy") and method != "count_tokens":
            check = check_request(request_view(data), self.owner.config["instructions"], self.owner.current_turn)
            result["check"] = check
            if check.get("failure"):
                self.check_failure = check["failure"]
                raise RequestCheckFailed(check)
            threshold = self.owner.config.get("image_threshold")
            if check["kind"] == "decision" and threshold is not None and count > threshold:
                raise ValueError("Native compaction did not release the configured image capacity")
        return result

    def start(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                route = relay_route(self.path, bridge.secret)
                if route is None:
                    self.send_error(404)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(400)
                    return
                if not 0 < size <= REQUEST_BODY_LIMIT:
                    self.send_error(413)
                    return
                body = self.rfile.read(size)
                try:
                    model, method, upstream_path = bridge.target(route, body)
                except (ValueError, TypeError):
                    self.send_error(400, "Malformed native request")
                    return
                record = {
                    "id": "claude-http:" + uuid.uuid4().hex,
                    "model": model,
                    "method": method,
                    "provider": bridge.provider,
                    "request_bytes": len(body),
                    "started_at": datetime.now(UTC).isoformat(),
                }
                record_file = bridge.root / (record["id"] + ".json")
                if model != bridge.model or upstream_path is None:
                    # Native startup catalog probes are not authorized session
                    # calls. Record the local rejection, never a fictitious API bill.
                    record.update(state="blocked_before_api", reason="unselected_model_or_method")
                    write_json(record_file, record)
                    data = json.dumps({"message": "Model is not selected by this session"}).encode()
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                try:
                    record.update(bridge.verify_request(body, method))
                except ValueError as error:
                    write_json(record_file, {**record, "state": "blocked_before_api", "reason": str(error)})
                    self.send_error(409, str(error))
                    return
                with bridge.serial:
                    operation = bridge.owner.operation
                    billed = method != "count_tokens"
                    if operation is None and billed:
                        write_json(
                            record_file, {**record, "state": "blocked_before_api", "reason": "no_active_request"}
                        )
                        self.send_error(409, "No active Studio request")
                        return
                    # Native initialization and context readback can count
                    # tokens between decisions without initiating inference.
                    record["operation_id"] = operation.id if operation else None
                    record["billing_request"] = billed
                    with bridge.guard:
                        bridge.pending.add(record["id"])
                    # The operation names its ledger: the session's own, or the caller's project ledger.
                    ledger = operation.ledger if operation else None
                    if billed:
                        ledger.record(record["id"], operation.id, bridge.source, complete=False, outcome="started")
                    write_json(record_file, {**record, "state": "submitted"})

                    def observed(events):
                        if billed:
                            ledger.record(
                                record["id"],
                                operation.id,
                                bridge.source,
                                message_usage(events.usage),
                                complete=False,
                                outcome="streaming",
                            )

                    events = bridge.events(observed)
                    response = None
                    try:
                        url = bridge.endpoint.rstrip("/") + upstream_path
                        request = Request(
                            url, data=body, headers=bridge.headers(self.headers, body, url), method="POST"
                        )
                        try:
                            response = open_without_redirects(request, timeout=600)
                        except HTTPError as error:
                            response = error
                        record.update(
                            http_status=response.status,
                            upstream_request_id=response.headers.get(bridge.request_id_header),
                        )
                        self.send_response(response.status)
                        for key, value in response.headers.items():
                            if key.lower() not in {
                                "connection",
                                "content-length",
                                "transfer-encoding",
                                "content-encoding",
                            }:
                                self.send_header(key, value)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        eventstream = bridge.wire_format in response.headers.get("content-type", "")
                        raw = bytearray()
                        while data := response.read1(65536):
                            if eventstream:
                                events.feed(data)
                            else:
                                raw.extend(data)
                            self.wfile.write(data)
                            self.wfile.flush()
                        if raw:
                            try:
                                events.event(json.loads(raw))
                            except (ValueError, TypeError):
                                pass
                        if response.status >= 400:
                            from embodied_studio.models.session.image_limits import read_rejection

                            record["rejection"] = read_rejection(bytes(raw), response.status)
                        if billed:
                            complete = bool(events.usage) and events.finished
                            record["state"] = "completed" if response.status == 200 and events.finished else "failed"
                            ledger.record(
                                record["id"],
                                operation.id,
                                bridge.source,
                                message_usage(events.usage),
                                complete=complete,
                                outcome=record["state"],
                            )
                        else:
                            value = json.loads(raw)
                            count = value.get("input_tokens")
                            record["state"] = "completed" if response.status == 200 and type(count) is int else "failed"
                            record["estimate_input_tokens"] = count
                    except Exception as error:
                        record.update(state="interrupted", error_type=type(error).__name__)
                        if billed:
                            ledger.record(
                                record["id"],
                                operation.id,
                                bridge.source,
                                message_usage(events.usage),
                                complete=False,
                                outcome="interrupted",
                            )
                    finally:
                        if response is not None:
                            response.close()
                        record.update(
                            api_usage=events.usage,
                            response_id=events.message_id,
                            ended_at=datetime.now(UTC).isoformat(),
                            stream_errors=events.errors,
                        )
                        write_json(record_file, record)
                        with bridge.guard:
                            bridge.pending.discard(record["id"])
                            bridge.records[record["id"]] = record
                        self.close_connection = True

        bridge.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        bridge.thread = threading.Thread(target=bridge.server.serve_forever, daemon=True)
        bridge.thread.start()
        return f"http://127.0.0.1:{bridge.server.server_port}/{bridge.secret}"

    def close(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=2)


class NativeBedrockTransport(NativeClaudeTransport):
    provider = "amazon-bedrock"
    source = "claude_bedrock_http"
    wire_format = "eventstream"
    events = BedrockEvents
    request_id_header = "x-amzn-requestid"

    def __init__(self, owner):
        super().__init__(owner)
        self.region = os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))
        self.endpoint = "https://bedrock-runtime." + self.region + ".amazonaws.com"
        self.bearer = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        self.credentials = None
        if not self.bearer:
            import botocore.session

            self.credentials = botocore.session.get_session().get_credentials()
            if self.credentials is None:
                raise ValueError("No AWS credentials for the selected Claude connection")

    def headers(self, incoming, body, url):
        headers = {
            k: v
            for k, v in incoming.items()
            if k.lower()
            not in {
                "authorization",
                "host",
                "connection",
                "content-length",
                "transfer-encoding",
                "accept-encoding",
            }
            and not k.lower().startswith("x-amz-")
        }
        if self.bearer:
            headers["Authorization"] = "Bearer " + self.bearer
        else:
            from botocore.auth import SigV4Auth
            from botocore.awsrequest import AWSRequest

            request = AWSRequest(method="POST", url=url, data=body, headers=headers)
            SigV4Auth(self.credentials.get_frozen_credentials(), "bedrock", self.region).add_auth(request)
            headers = dict(request.headers.items())
        return headers

    def target(self, route, body):
        pieces = route.split("/")
        if len(pieces) != 4 or pieces[1] != "model":
            return None, route, None
        model, method = unquote(pieces[2]), pieces[3]
        if method not in ("invoke", "invoke-with-response-stream"):
            return model, method, None
        return model, method, "/model/" + quote(model, safe=":.-") + "/" + method


class NativeAnthropicTransport(NativeClaudeTransport):
    provider = "anthropic"
    source = "claude_anthropic_http"
    wire_format = "text/event-stream"
    events = AnthropicEvents
    request_id_header = "request-id"

    def __init__(self, owner):
        super().__init__(owner)
        # A compatible endpoint may carry the /v1 other clients use; Messages paths bring their own.
        self.endpoint = api_root(os.environ["EMBODIED_STUDIO_ANTHROPIC_ROUTE_URL"])
        self.api_key = os.environ.pop("EMBODIED_STUDIO_ANTHROPIC_ROUTE_KEY")

    def target(self, route, body):
        parsed = urlsplit(route)
        methods = {"/v1/messages": "messages", "/v1/messages/count_tokens": "count_tokens"}
        if parsed.path not in methods or parsed.query not in ("", "beta=true"):
            return None, parsed.path, None
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("Invalid Messages request")
        return data.get("model"), methods[parsed.path], route

    def headers(self, incoming, body, url):
        # Forward Anthropic protocol headers, never the SDK's local placeholder.
        allowed = {"anthropic-version", "anthropic-beta", "content-type", "accept"}
        headers = {k.lower(): v for k, v in incoming.items() if k.lower() in allowed}
        headers.setdefault("anthropic-version", ANTHROPIC_VERSION)
        headers["x-api-key"] = self.api_key
        return headers
