"""Audited native CLI transport. Never constructs, truncates or summarizes history.

Every request is checked against the session's system prompt and current turn before it leaves.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request
import uuid

from embodied_studio.models.authenticated_http import api_root, open_without_redirects, relay_route
from embodied_studio.models.client_settings import client_option
from embodied_studio.models.providers.selection import family_native
from embodied_studio.models.session.context import check_request, request_view
from embodied_studio.models.session.image_limits import REQUEST_BODY_LIMIT, read_rejection, request_images
from embodied_studio.models.session.recovery import durable_json
from embodied_studio.models.token_accounting import numeric_usage

# Seconds between two wait markers while an upstream body is still arriving.
KEEPALIVE_SECONDS = 10


def guarded_response_body(response, handler, content_type, record, *, allow_sse_comments=True):
    """Keep native body deadlines alive without exposing unchecked model text."""
    marker = (
        b": transport waiting for upstream\n\n"
        if ("text/event-stream" in content_type and allow_sse_comments)
        else b"\n"
        if "application/json" in content_type
        else None
    )
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(response.read)
        delivery_open = True
        while True:
            try:
                return pending.result(timeout=KEEPALIVE_SECONDS)
            except FutureTimeout:
                if pending.done():
                    return pending.result()
                if marker is not None and delivery_open:
                    try:
                        # SSE comments / JSON whitespace carry no model content,
                        # decisions or usage. The original body is audited below.
                        handler.wfile.write(marker)
                        handler.wfile.flush()
                        record["transport_keepalives"] = record.get("transport_keepalives", 0) + 1
                    except OSError as error:
                        delivery_open = False
                        record["delivery_error_type"] = type(error).__name__


def _events(raw):
    """The JSON objects of a response body: the whole body, its top-level list, or its event-stream data lines."""
    try:
        value = json.loads(raw)
        values = value if isinstance(value, list) else [value]
    except ValueError:
        values = []
        for line in raw.decode(errors="replace").splitlines():
            if line.startswith("data:"):
                try:
                    values.append(json.loads(line[5:]))
                except ValueError:
                    pass
    return [value for value in values if isinstance(value, dict)]


def response_text(raw):
    parts = []
    response_final = []
    response_deltas = []
    for value in _events(raw):
        if value.get("type") == "response.output_text.delta":
            response_deltas.append(value.get("delta", ""))
        response = value.get("response", value)
        if response.get("object") == "response" or "output" in response:
            response_final = [
                part.get("text", "")
                for item in response.get("output", [])
                if item.get("type") == "message"
                for part in item.get("content", [])
                if part.get("type") == "output_text"
            ]
        for choice in value.get("choices", []):
            message = choice.get("delta") or choice.get("message") or {}
            if isinstance(message.get("content"), str):
                parts.append(message["content"])
        for candidate in value.get("candidates", [])[:1]:
            for part in candidate.get("content", {}).get("parts", []):
                if not part.get("thought") and isinstance(part.get("text"), str):
                    parts.append(part["text"])
    return "".join(response_final or response_deltas or parts)


def response_usage(raw):
    """One latest provider usage per HTTP attempt, never sum streamed snapshots."""
    usage = {}
    tool_call = False
    for value in _events(raw):
        response = value.get("response", value)
        if response.get("usage"):
            usage.update(numeric_usage(response["usage"]))
        tool_call |= any(
            item.get("type") in {"function_call", "web_search_call", "computer_call", "mcp_call"}
            for item in response.get("output", [])
        )
        if value.get("usageMetadata"):
            u = value["usageMetadata"]
            inp, total = u.get("promptTokenCount"), u.get("totalTokenCount")
            if type(inp) is int and type(total) is int and total >= inp:
                usage.update(input_tokens=inp, output_tokens=total - inp, total_tokens=total)
            for src, dst in [
                ("cachedContentTokenCount", "cached_input_tokens"),
                ("thoughtsTokenCount", "reasoning_tokens"),
            ]:
                if type(u.get(src)) is int:
                    usage[dst] = u[src]
        for choice in value.get("choices", []):
            msg = choice.get("delta") or choice.get("message") or {}
            tool_call |= bool(msg.get("tool_calls") or msg.get("function_call"))
        for candidate in value.get("candidates", []):
            tool_call |= any("functionCall" in p for p in candidate.get("content", {}).get("parts", []))
    return usage, tool_call


def response_failed(raw):
    """Detect provider errors carried inside a successful HTTP response."""
    for value in _events(raw):
        response = value.get("response", value)
        if value.get("error") or value.get("type") in {"error", "response.failed"}:
            return True
        if isinstance(response, dict) and (response.get("error") or response.get("status") == "failed"):
            return True
    return False


class NativeCLITransport:
    def __init__(self, owner, connection, key):
        self.owner, self.connection, self.key = owner, connection, key
        self.root = owner.workspace / "acp-http"
        self.root.mkdir(exist_ok=True)
        self.secret = secrets.token_urlsafe(32)
        self.serial = threading.Lock()
        self.active_images = 0
        self.active_image_bytes = 0
        self.records = []
        self.server = None
        self.accepting = True
        # Upstream replies being read; closing the transport cuts them so a stopped session ends at once.
        self.upstreams = {}

    def start(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= REQUEST_BODY_LIMIT:
                    self.send_error(413)
                    return
                route = relay_route(self.path, bridge.secret)
                if route is None:
                    self.send_error(403)
                    return
                path = urlsplit(route).path
                body = self.rfile.read(size)
                data = json.loads(body)
                kind = bridge.owner.family
                model = bridge.owner.settings["model"]
                operation = bridge.owner.operation
                if kind == "kimi":
                    valid = path == "/v1/chat/completions" and data.get("model") == model
                    counted = True
                elif kind == "grok":
                    valid = path == "/v1/responses" and data.get("model") == model
                    counted = True
                else:
                    valid = path in [
                        f"/v1beta/models/{model}:{method}"
                        for method in ("generateContent", "streamGenerateContent", "countTokens")
                    ]
                    counted = not path.endswith(":countTokens")
                if not valid or not bridge.accepting or operation is None:
                    # A client's own side requests (such as titles) to another model or path never leave; like the
                    # other relays, they are no policy requests and carry no request check.
                    bridge.records.append(
                        {
                            "state": "blocked_before_api",
                            "reason": "unselected_model_or_path",
                            "path": path,
                            "operation_id": getattr(operation, "id", None),
                        }
                    )
                    self.send_error(403, "Unselected model/path or no active decision")
                    return
                # Recorded before Studio removes the client's own tool declarations.
                check = check_request(request_view(data), bridge.owner.instructions, bridge.owner.current_turn)
                if kind == "grok" and "session_title" in check["tools"] and not check["system_prompt"]:
                    # Grok CLI titles each new session through its session_summary model, the robot model here (its
                    # compaction needs that). The title request quotes the first prompt, so the turn check would take
                    # it for the turn's own request and close admission. Like other side requests, it never leaves.
                    bridge.records.append(
                        {
                            "state": "blocked_before_api",
                            "reason": "client_side_request",
                            "path": path,
                            "tools": check["tools"],
                            "operation_id": operation.id,
                        }
                    )
                    self.send_error(403, "Client side request; not forwarded")
                    return
                if check.get("failure"):
                    bridge.accepting = False
                    blocked = {
                        "state": "blocked_before_api",
                        "operation_id": operation.id,
                        "reason": "request_check",
                        "failure": check["failure"],
                        "check": check,
                        "request_bytes": len(body),
                        "actual_http_requests": 0,
                    }
                    bridge.records.append(blocked)
                    durable_json(bridge.root / ("blocked-" + uuid.uuid4().hex + ".json"), blocked)
                    self.send_error(409, check["failure"])
                    return
                images, size = request_images(data)
                image_limit = bridge.connection["native_image_limit"]
                bytes_limit = bridge.connection["native_image_bytes_limit"]
                if (image_limit is not None and images > image_limit) or (
                    bytes_limit is not None and size > bytes_limit
                ):
                    blocked = {"state": "blocked_before_api", "images": images, "image_bytes": size}
                    bridge.records.append({**blocked, "reason": "image_capacity"})
                    if kind in {"grok", "gemini"}:
                        # Grok treats HTTP 413 as permission to remove images and retry;
                        # capacity failure must instead close admission.
                        bridge.accepting = False
                        durable_json(
                            bridge.root / ("blocked-" + uuid.uuid4().hex + ".json"),
                            {
                                "state": "blocked_before_api",
                                "operation_id": operation.id,
                                "reason": "image_capacity",
                                "images": images,
                                "image_bytes": size,
                                "request_bytes": len(body),
                                "actual_http_requests": 0,
                            },
                        )
                    self.send_error(
                        409 if kind in {"grok", "gemini"} else 413,
                        "Native history exceeds selected image capacity; nothing truncated",
                    )
                    return
                # The CLI owns conversation/compaction, while robot tools belong
                # exclusively to the host. Remove coding-tool offers, not images
                # or task content. Native function calls are rejected before delivery.
                data.pop("tools", None)
                data.pop("tool_choice", None)
                data.pop("toolConfig", None)
                if kind == "kimi":
                    effort = bridge.owner.settings["effort"]
                    if effort != "default":
                        data["reasoning_effort"] = effort
                    if bridge.connection.get("provider") == "moonshot":
                        data.pop("allowed_openai_params", None)
                        data.pop("thinking", None)
                    elif "reasoning_effort" in data and client_option(
                        bridge.owner.settings,
                        "reasoning_passthrough",
                        # A compatible endpoint is a gateway; LiteLLM ones drop reasoning_effort unless allowed.
                        bridge.connection.get("provider") == "openai-compatible",
                    ):
                        data["allowed_openai_params"] = ["reasoning_effort"]
                effort = bridge.owner.settings["effort"]
                if kind == "grok":
                    reasoning = data.setdefault("reasoning", {})
                    if reasoning.get("effort") != effort:
                        self.send_error(400, "Native Grok reasoning effort mismatch")
                        return
                    include = data.get("include", [])
                    if "reasoning.encrypted_content" not in include:
                        self.send_error(400, "Native Grok must preserve encrypted reasoning")
                        return
                try:
                    # The reply schema binds only the current turn's own request, never summaries.
                    structured_decision = counted and family_native(kind).bind_reply_schema(data, bridge.owner, check)
                except ValueError as error:
                    bridge.accepting = False
                    blocked = {
                        "state": "blocked_before_api",
                        "operation_id": operation.id,
                        "reason": "request_check",
                        "failure": str(error),
                        "check": check,
                        "request_bytes": len(body),
                        "actual_http_requests": 0,
                    }
                    bridge.records.append(blocked)
                    durable_json(bridge.root / ("blocked-" + uuid.uuid4().hex + ".json"), blocked)
                    self.send_error(409, str(error))
                    return
                threshold = bridge.owner.settings.get("compaction", {}).get("image_threshold")
                if check["kind"] != "auxiliary" and threshold is not None and images > threshold:
                    bridge.accepting = False
                    durable_json(
                        bridge.root / ("blocked-" + uuid.uuid4().hex + ".json"),
                        {
                            "state": "blocked_before_api",
                            "operation_id": operation.id,
                            "reason": "image_compaction_threshold",
                            "images": images,
                            "threshold": threshold,
                            "request_bytes": len(body),
                            "actual_http_requests": 0,
                        },
                    )
                    self.send_error(409, "Native compaction did not release the configured image capacity")
                    return
                forwarded = json.dumps(data).encode()
                suffix = path + ("?alt=sse" if path.endswith(":streamGenerateContent") else "")
                provider_endpoint = api_root(bridge.connection["base_url"]) + suffix
                identity = "acp-http-" + uuid.uuid4().hex
                rec = {
                    "id": identity,
                    "model": model,
                    "path": path,
                    "images": images,
                    "image_bytes": size,
                    "original_bytes": len(body),
                    "forwarded_bytes": len(forwarded),
                    "operation_id": operation.id,
                    "state": "submitted",
                    "provider": bridge.connection.get("provider"),
                    "connection": bridge.connection.get("id"),
                    "provider_endpoint": provider_endpoint,
                    "effort": effort,
                    "structured_decision": structured_decision,
                    "billing_request": counted,
                    "check": check,
                }
                with bridge.serial:
                    # A native client can queue a retry while an older request
                    # is still in flight. Closing the owner must not dispatch
                    # those queued requests after the active request drains.
                    if not bridge.accepting or bridge.owner.operation is not operation:
                        self.send_error(409, "Native owner closed before upstream submission")
                        return
                    rec["submitted_at"] = time.time()
                    if counted:
                        # countTokens can contain only the pending observation.
                        # It is not authoritative about retained native history.
                        if kind != "grok" or check["kind"] != "auxiliary" or images > bridge.active_images:
                            # A Grok summary request (its two-pass compaction sends one ahead of the swap) carries
                            # fewer images than the history Grok keeps, so it never lowers the count the image
                            # threshold reads.
                            bridge.active_images, bridge.active_image_bytes = images, size
                        durable_json(
                            bridge.owner.workspace / "acp-capacity.json",
                            {
                                "session_id": bridge.owner.persistent_thread_id,
                                "model": model,
                                "images": bridge.active_images,
                                "image_bytes": bridge.active_image_bytes,
                                "http_request_id": identity,
                            },
                        )
                    bridge.records.append(rec)
                    durable_json(bridge.root / (identity + ".json"), rec)
                    (bridge.root / (identity + "-request.json")).write_bytes(body)
                    (bridge.root / (identity + "-forwarded.json")).write_bytes(forwarded)
                    op = operation
                    if counted:
                        bridge.owner.ledger.record(identity, op.id, "native_cli_http", outcome="started")
                    status, raw, usage, tools = 502, b"", {}, False
                    headers_sent = False
                    body_complete = False
                    response = None
                    try:
                        headers = {"Content-Type": "application/json"}
                        if bridge.connection.get("auth_type") == "google-api-key":
                            headers["x-goog-api-key"] = bridge.key
                        else:
                            headers["Authorization"] = "Bearer " + bridge.key
                        # Explicit proxy option; never alter model generation settings.
                        # An outer ingress timeout can still be shorter than this.
                        if client_option(bridge.owner.settings, "litellm_timeout", False):
                            seconds = str(client_option(bridge.owner.settings, "http_timeout"))
                            rec["proxy_timeout_seconds"] = client_option(bridge.owner.settings, "http_timeout")
                            headers.update({"x-litellm-timeout": seconds, "x-litellm-stream-timeout": seconds})
                        request = Request(provider_endpoint, data=forwarded, headers=headers)
                        try:
                            timeout = client_option(bridge.owner.settings, "http_timeout")
                            response = open_without_redirects(request, timeout=timeout)
                        except HTTPError as error:
                            response = error
                        bridge.upstreams[id(response)] = response
                        status = response.code
                        rec["http_status"] = status
                        rec["headers_received_at"] = time.time()
                        durable_json(bridge.root / (identity + ".json"), rec)
                        content_type = response.headers.get("Content-Type", "application/json")
                        # Native clients have a header deadline distinct from
                        # their body deadline. Do not hide received upstream
                        # headers while a long generation is still completing.
                        # Content stays buffered until tool/usage validation.
                        self.send_response(status)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True
                        # Antigravity's stream parser takes every SSE line that is not
                        # data as an error, so its streams get no comment frames; its
                        # own body timeout covers this wait. JSON whitespace still works.
                        raw = guarded_response_body(
                            response, self, content_type, rec, allow_sse_comments=kind != "gemini"
                        )
                        body_complete = True
                        response.close()
                        usage, tools = response_usage(raw)
                        rec["response_text"] = response_text(raw)
                        provider_failed = response_failed(raw)
                        if status >= 400 or provider_failed:
                            rec["rejection"] = read_rejection(raw, status if status >= 400 else None)
                        if provider_failed:
                            # HTTP 200 may contain an SSE error with no usage.
                            # Preserve the original body for the native client;
                            # never invent zero Tokens or report this as success.
                            rec["error_type"] = "ProviderResponseError"
                        if tools:
                            raise ValueError("Native coding-tool response forbidden during robot evaluation")
                        delivered = raw
                        if kind == "gemini" and status < 400 and not provider_failed:
                            # Only the client's copy may change; the record, ledger and saved reply stay as received.
                            delivered = family_native(kind).delivered_response(raw, bridge.owner, rec)
                        self.wfile.write(delivered)
                        rec.update(
                            state="completed" if status < 400 and not provider_failed else "failed", http_status=status
                        )
                    except Exception as error:
                        partial = getattr(error, "partial", b"")
                        if isinstance(partial, bytes):
                            raw += partial
                        if raw and not usage:
                            usage, _ = response_usage(raw)
                        rec.update(state="failed", error_type=type(error).__name__)
                        try:
                            if not headers_sent:
                                self.send_error(502, "Native transport failed; original evidence retained")
                            else:
                                self.close_connection = True
                        except OSError:
                            pass
                    finally:
                        bridge.upstreams.pop(id(response), None)
                        rec["finished_at"] = time.time()
                        rec["response_bytes"] = len(raw)
                        (bridge.root / (identity + "-response.txt")).write_bytes(raw)
                        if counted:
                            complete = body_complete and status < 400 and "total_tokens" in usage
                            bridge.owner.ledger.record(
                                identity, op.id, "native_cli_http", usage, outcome=rec["state"], complete=complete
                            )
                        durable_json(bridge.root / (identity + ".json"), rec)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/{self.secret}"

    def cut_upstreams(self):
        """Stop reading every upstream reply in flight; each stays failed, with its usage unknown."""
        for response in list(self.upstreams.values()):
            try:
                response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
            except (AttributeError, OSError):
                pass

    def close(self):
        self.stop_admission()
        self.cut_upstreams()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(5)

    def stop_admission(self):
        self.accepting = False

    def drain(self):
        # The CLI may have exited while a billed upstream request is finishing.
        # Keep that outcome/usage in the same operation before sealing it.
        with self.serial:
            pass
