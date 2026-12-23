"""Native ACP sessions (Kimi Code, Grok and Antigravity CLIs) for the shared robot contract."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import uuid

from embodied_studio.models.client_settings import (
    ClientCheckFailed,
    agent_clients,
    client_command,
    client_info,
    client_name,
    command_version,
)
from embodied_studio.models.providers.registry import OFFICIAL_ROUTES, family_efforts
from embodied_studio.models.providers.selection import ACP_FAMILIES, family_native, selection
from embodied_studio.models.session.context import CHECK_FAILED, turn_signature
from embodied_studio.models.session.image_limits import EndpointRejection, error_text, read_rejection, refused
from embodied_studio.models.session.native_conversation import IMAGE_TYPES
from embodied_studio.models.session.recovery import durable_json
from embodied_studio.models.token_accounting import UsageLedger

# The arguments after each ACP client's command that start its ACP server on stdio.
ACP_ARGUMENTS = {"kimi": ["acp"], "grok": ["agent", "stdio"], "gemini": ["acp"]}
# The ACP family whose official API each route is.
OFFICIAL_FAMILIES = {OFFICIAL_ROUTES[family]: family for family in ACP_FAMILIES}


def family(model):
    chosen = selection(model if isinstance(model, dict) else {"model": model})["model_family"]
    return chosen if chosen in ACP_FAMILIES else None


def require_compatible_route(connection):
    """Native ACP clients send OpenAI-compatible requests; Bedrock needs its compatible endpoint and API key."""
    if connection["provider"] in OFFICIAL_FAMILIES or ("base_url" in connection and "env_key" in connection):
        return connection
    if connection["provider"] == "amazon-bedrock":
        raise ValueError(
            "Kimi and Grok reach Bedrock through its OpenAI-compatible endpoint. Create a Bedrock "
            "connection with --base-url (the Bedrock runtime OpenAI endpoint of your region) and --env-key "
            "(the variable holding a Bedrock API key), then select it"
        )
    raise ValueError("Select a connection with a compatible endpoint and credential variable")


def validate(settings):
    """Check the family, effort, client argv and options; fill option defaults in ``client``."""
    from embodied_studio.models.client_settings import client_options, with_client

    kind = family(settings)
    provider = settings.get("provider")
    # A remote model host binds the route; option defaults below are route-independent.
    remote_route = provider is None and "endpoint" in settings
    if (
        not remote_route
        and provider not in {"openai-compatible", "amazon-bedrock"}
        and (provider not in OFFICIAL_FAMILIES or OFFICIAL_FAMILIES[provider] != kind)
    ):
        raise ValueError("Native ACP requires a connection for the selected model family")
    if provider == "amazon-bedrock" and kind == "gemini":
        # The Gemini client speaks generateContent, which neither Bedrock endpoint serves.
        raise ValueError(
            f"{client_name('gemini')} does not run on Amazon Bedrock; select a Google API or compatible endpoint"
        )
    if provider == "amazon-bedrock" and "endpoint" not in settings and settings.get("connection"):
        from embodied_studio.models.connections import ConnectionStore

        require_compatible_route(ConnectionStore().get(settings["connection"]))
    # The client's own effort vocabulary on this route; the same levels the catalogue offers.
    if kind is None or settings["effort"] not in family_efforts(kind, provider):
        raise ValueError("Explicit native model effort is unsupported; no silent remapping")
    options = dict(client_options(settings))
    if set(options) - {
        "http_timeout",
        "context_window",
        "reasoning_passthrough",
        "litellm_timeout",
        "reserved_context_size",
        "inference_idle_timeout_seconds",
    }:
        raise ValueError("Unsupported client option for a native ACP client")
    idle = options.get("inference_idle_timeout_seconds")
    if idle is not None and (kind != "grok" or type(idle) is not int or idle < 1):
        raise ValueError("Grok native idle timeout must be a positive integer")
    command = client_command(settings)
    if command is None and "endpoint" not in settings:
        command = [agent_clients()[kind]["command"], *ACP_ARGUMENTS[kind]]
    if "endpoint" not in settings and (
        not isinstance(command, list)
        or not command
        or any(not isinstance(v, str) or not v for v in command)
        or shutil.which(command[0]) is None
    ):
        raise ValueError("Configure client.command as an executable argv list on the model host")
    options.setdefault("http_timeout", 600 if kind in ("gemini", "grok") else 180)
    if kind == "grok":
        # The proxy delivers a reply once it is complete, and Grok's replies on Bedrock can take 5 to 15 minutes:
        # the CLI's idle limit must cover a whole reply, or it abandons and retries the request.
        options.setdefault("inference_idle_timeout_seconds", 1800)
    options.setdefault("context_window", 131072)
    if type(options["http_timeout"]) not in (int, float) or not 1 <= options["http_timeout"] <= 600:
        raise ValueError("Invalid ACP HTTP timeout")
    if type(options["context_window"]) is not int or options["context_window"] < 8192:
        raise ValueError("Invalid native context window")
    reserve = options.get("reserved_context_size")
    if reserve is not None and (
        kind != "kimi" or type(reserve) is not int or not 0 < reserve < options["context_window"]
    ):
        raise ValueError("Invalid Kimi native compaction reserve")
    if type(options.get("reasoning_passthrough", False)) is not bool:
        raise ValueError("Invalid reasoning passthrough setting")
    if type(options.get("litellm_timeout", False)) is not bool:
        raise ValueError("Invalid LiteLLM timeout header setting")
    settings.update(with_client(settings, command=command if "endpoint" not in settings else None, options=options))


def prompt_parts(text, items):
    """ACP prompt content of one turn: the text, then text and image items in order."""
    parts = [{"type": "text", "text": text}] if text else []
    for item in items:
        if item["type"] == "text":
            parts.append({"type": "text", "text": item["text"]})
        elif item["type"] == "image":
            mime = next((kind for prefix, kind in IMAGE_TYPES.items() if item["url"].startswith(prefix)), None)
            if mime is None:
                raise ValueError("Unsupported native observation image")
            parts.append({"type": "image", "mimeType": mime, "data": item["url"].partition(";base64,")[2]})
        else:
            raise ValueError("Unsupported native observation content")
    return parts


def carried(capacity):
    """The images and image bytes a turn's request carried by the capacity it started with: the images the session
    held and the turn's own; None where one is unknown."""

    def total(*values):
        return sum(values) if all(type(value) is int for value in values) else None

    return (
        total(capacity.get("active_images"), capacity.get("pending_images")),
        total(capacity.get("active_image_bytes"), capacity.get("pending_image_bytes")),
    )


async def slash_compact(owner):
    """Compact with the client's public /compact command, as Kimi Code CLI and Grok CLI do; the compaction is
    complete once the relay delivered the client's summary reply."""
    start = len(owner.transport.records)
    images, image_bytes = owner.transport.active_images, owner.transport.active_image_bytes
    result, _ = await owner.rpc(
        "session/prompt", {"sessionId": owner.persistent_thread_id, "prompt": [{"type": "text", "text": "/compact"}]}
    )
    if result.get("stopReason") != "end_turn":
        raise RuntimeError("Native compaction command was not accepted")
    summary = await owner.compaction_reply(start)
    durable_json(
        owner.workspace / f"compaction-{owner.operation.id}.json",
        {"session_id": owner.persistent_thread_id, "native_command": "/compact", "summary_request": summary["id"]},
    )
    return {"method": "/compact", "before_images": images, "before_image_bytes": image_bytes, "after_images": None}


def rate_limit_wait(records):
    """Seconds between each rate-limited request and the client's next one."""
    ordered = [r for r in records if "submitted_at" in r]
    return sum(
        max(0.0, later["submitted_at"] - record["finished_at"])
        for record, later in zip(ordered, ordered[1:])
        if record.get("http_status") == 429 and "finished_at" in record
    )


class ACPPolicySession:
    """One native ACP conversation under the caller's system prompt; each decision returns the reply text."""

    def __init__(self, settings, workspace, *, instructions, resume_thread_id=None):
        validate(settings)
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("A native ACP session needs its system prompt")
        self.settings, self.workspace = settings, Path(workspace).absolute()
        self.instructions = instructions
        self.family = family(settings)
        # The client's name as a label, e.g. antigravity_cli; saved, and compared on resume.
        self.backend = client_name(self.family).lower().replace(" ", "_")
        self.persistent_thread_id = resume_thread_id
        self.resume = bool(resume_thread_id)
        self.last_diagnostic = None
        self.operation = None
        self.process = None
        self.transport = None
        self.client_version = None
        # The turn the relay checks each request against, while one is in flight.
        self.current_turn = None
        # Set once the client has been told to compact at its next prompt, which must then carry no observation.
        self.compaction_due = False
        self._running = False
        self.rpc_id = 0

    async def __aenter__(self):
        from embodied_studio.models.clients.acp.transport import NativeCLITransport
        from embodied_studio.models.connections import ConnectionStore
        from embodied_studio.models.session.compaction import route_limits

        connection = require_compatible_route(ConnectionStore().resolve(self.settings))
        # The session and its relay read one per-request image limit and one image-byte limit (see route_limits).
        limits = route_limits(self.settings, connection=connection)
        self.connection = {
            **connection,
            "native_image_limit": limits["images"],
            "native_image_bytes_limit": limits["image_bytes"],
        }
        from embodied_studio.models.connections import connection_secret

        key = connection_secret(self.connection)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.binding = self.workspace / "acp-owner.json"
        # The owning settings themselves (they hold no credential); a resume must bring the same ones.
        self.identity = {"settings": self.settings, "backend": self.backend}
        if self.resume:
            expected = {**self.identity, "session_id": self.persistent_thread_id}
            if not self.binding.is_file() or json.loads(self.binding.read_text()) != expected:
                raise ValueError("ACP resume requires the same owning settings/workspace/session")
        elif self.binding.exists():
            raise ValueError("Native workspace is already owned by another session")
        self.ledger = UsageLedger(self.workspace / "acp-usage.sqlite3")
        self.transport = NativeCLITransport(self, self.connection, key)
        if self.resume:
            capacity = json.loads((self.workspace / "acp-capacity.json").read_text())
            if (
                capacity.get("session_id") != self.persistent_thread_id
                or capacity.get("model") != self.settings["model"]
                or type(capacity.get("images")) is not int
                or type(capacity.get("image_bytes")) is not int
            ):
                raise ValueError("Missing or incompatible native capacity checkpoint")
            self.transport.active_images = capacity["images"]
            self.transport.active_image_bytes = capacity["image_bytes"]
        self.endpoint = self.transport.start()
        self.stderr = (self.workspace / "acp-stderr.log").open("ab")
        self.transcript = (self.workspace / "acp-events.jsonl").open("a")
        self.env = self.configure()
        return self

    @property
    def native_home(self):
        return self.workspace / "native-home"

    def configure(self):
        command = client_command(self.settings)[0]
        self.client_version = command_version(shutil.which(command) or command)
        home = self.native_home
        home.mkdir(exist_ok=True)
        # Neither provider keys nor unrelated account credentials reach the CLI.
        env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "SYSTEMROOT")
        }
        env.update(NO_COLOR="1", NODE_NO_WARNINGS="1")
        return family_native(self.family).configure(self, home, env, self.instructions)

    async def rpc(self, method, params):
        self.rpc_id += 1
        ident = self.rpc_id

        async def send(value):
            self.transcript.write(json.dumps({"direction": "out", "value": value}) + "\n")
            self.transcript.flush()
            self.process.stdin.write((json.dumps(value) + "\n").encode())
            await self.process.stdin.drain()

        await send({"jsonrpc": "2.0", "id": ident, "method": method, "params": params})
        chunks = []
        prompt_chunks = {}
        while True:
            line = await self.process.stdout.readline()
            if not line:
                raise RuntimeError("Native ACP process exited; see retained stderr")
            value = json.loads(line)
            self.transcript.write(json.dumps({"direction": "in", "value": value}) + "\n")
            self.transcript.flush()
            if "id" in value and "method" in value:
                if value["method"] == "session/request_permission":
                    await send({"jsonrpc": "2.0", "id": value["id"], "result": {"outcome": {"outcome": "cancelled"}}})
                else:
                    await send(
                        {
                            "jsonrpc": "2.0",
                            "id": value["id"],
                            "error": {"code": -32601, "message": "Host tools unavailable"},
                        }
                    )
            elif value.get("id") == ident:
                if "error" in value:
                    error = RuntimeError(json.dumps(value["error"]))
                    error.client_error = value["error"]
                    raise error
                result = value.get("result", {})
                if (
                    self.family == "grok"
                    and method == "session/prompt"
                    and params.get("prompt") != [{"type": "text", "text": "/compact"}]
                ):
                    prompt_id = result.get("_meta", {}).get("promptId")
                    if not prompt_id or prompt_id not in prompt_chunks:
                        raise ValueError("Grok response lacks matching native prompt attribution")
                    return result, "".join(prompt_chunks[prompt_id])
                return result, "".join(chunks)
            elif value.get("method") == "session/update":
                p = value.get("params", {})
                if self.persistent_thread_id and p.get("sessionId") != self.persistent_thread_id:
                    raise ValueError("Foreign ACP session notification")
                update = p.get("update", {})
                if update.get("sessionUpdate") == "agent_message_chunk":
                    text = update.get("content", {}).get("text", "")
                    chunks.append(text)
                    prompt_id = p.get("_meta", {}).get("promptId")
                    if prompt_id:
                        prompt_chunks.setdefault(prompt_id, []).append(text)

    async def start(self):
        if self.transport is not None and not self.transport.accepting:
            raise RuntimeError("Native transport is terminally closed")
        if self.process is not None:
            if self.process.returncode is not None:
                raise RuntimeError("Native ACP process exited; explicit restore required")
            return
        self.process = await asyncio.create_subprocess_exec(
            *getattr(self, "native_command", client_command(self.settings)),
            cwd=self.workspace,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self.stderr,
            start_new_session=os.name == "posix",
            limit=16 * 1024 * 1024,
        )
        result, _ = await self.rpc(
            "initialize",
            {"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": client_info()},
        )
        if not result.get("agentCapabilities", {}).get("promptCapabilities", {}).get("image"):
            raise ClientCheckFailed(
                "Native CLI does not advertise image input", family=self.family, model=self.settings["model"]
            )
        self.capabilities = result
        if self.resume:
            result, _ = await self.rpc(
                "session/load", {"sessionId": self.persistent_thread_id, "cwd": str(self.workspace), "mcpServers": []}
            )
        else:
            params = {"cwd": str(self.workspace), "mcpServers": []}
            if self.family == "grok":
                # Grok CLI's agent mode takes the session's system prompt from session/new; it ignores the
                # --system-prompt-override flag, so its requests would carry its own coding-agent prompt.
                params["_meta"] = {"systemPromptOverride": self.instructions}
            result, _ = await self.rpc("session/new", params)
            self.persistent_thread_id = result["sessionId"]
            durable_json(self.binding, {**self.identity, "session_id": self.persistent_thread_id})
        if self.family == "gemini":
            await family_native(self.family).select_model(self, result)

    async def compaction_reply(self, start, timeout=300):
        """The relay record of the client's compaction reply, once the relay delivered it to the client.

        It is the first completed request after record ``start`` of this operation that answers no turn and
        has text; a failed one fails the compaction.
        """
        until = asyncio.get_running_loop().time() + timeout
        while True:
            for record in self.transport.records[start:]:
                if record.get("operation_id") != self.operation.id:
                    continue
                if record.get("check", {}).get("kind") != "auxiliary":
                    continue
                if record.get("state") == "failed":
                    raise RuntimeError("Native compaction request failed")
                if record.get("state") == "completed" and (record.get("response_text") or "").strip():
                    return record
            if self.process.returncode is not None:
                raise RuntimeError("Native process exited during compaction")
            if asyncio.get_running_loop().time() >= until:
                raise RuntimeError("Native compaction reply did not arrive")
            await asyncio.sleep(0.1)

    def _unanswered(self, start, message, answer=None, sent=None):
        """The error for a turn with no successful response: a refusal explained (``_refusal``), or ``message``."""
        return self._refusal(start, answer, sent) or RuntimeError(message)

    def _refusal(self, start, text=None, sent=None):
        """The endpoint's last refusal of this operation since record ``start``, else the client's own refusal of
        the turn in ``text``, its answer or error (``sent``: what the request carried, see ``carried``), explained;
        or None.
        """
        refusals = [
            r
            for r in self.transport.records[start:]
            if r.get("operation_id") == self.operation.id and r.get("rejection")
        ]
        if refusals:
            last = refusals[-1]
            rejection, images, size = last["rejection"], last.get("images"), last.get("image_bytes")
        elif rejection := read_rejection(text):
            images, size = sent or (None, None)
        else:
            return None
        connection, model = self.settings.get("connection"), self.settings.get("model")
        return refused(connection, model, self.family, rejection, images=images, image_bytes=size)

    async def decide(self, text, image_paths, schema, *, timeout, content_items=None, after_compaction=None):
        """One decision turn of ``content_items`` (text and image data URLs). ``after_compaction`` is the same
        turn with the task references, sent instead when the session compacts first."""
        if self._running:
            raise ValueError("Serialize native CLI decisions")
        if content_items is None:
            raise ValueError("A native ACP decision takes its turn as content items")
        if self.family == "gemini":
            jpeg = family_native(self.family).jpeg_items
            content_items = jpeg(content_items)
            after_compaction = None if after_compaction is None else jpeg(after_compaction)
        self._running = True
        ident = uuid.uuid4().hex
        diagnostic = {
            "backend": self.backend,
            "model": self.settings["model"],
            "effort": self.settings["effort"],
            "connection": self.connection["id"],
            "auth": self.settings["provider"],
            "inference_request_id": ident,
            "turn_id": ident,
            "outcome": "started",
        }
        self.last_diagnostic = None
        self.operation = self.ledger.begin(
            {
                "component": "vlm_native",
                "model": self.settings["model"],
                "backend": self.backend,
                "stage": "evaluation",
            }
        )
        checks = {"compactions": [], "requests": [], "rate_limit_wait_seconds": 0.0}
        operation_start = len(self.transport.records)

        async def run():
            from embodied_studio.models.session.compaction import (
                exceeds_image_bytes,
                exceeds_image_limit,
                image_threshold,
            )

            await self.start()
            items, parts = content_items, prompt_parts(text, content_items)
            later = None if after_compaction is None else prompt_parts(text, after_compaction)
            images = sum(p["type"] == "image" for p in parts)
            pending_bytes = sum(len(p["data"]) for p in parts if p["type"] == "image")
            ceiling = self.connection["native_image_limit"]
            byte_ceiling = self.connection["native_image_bytes_limit"]
            threshold = image_threshold(self.settings, ceiling)
            active, active_bytes = self.transport.active_images, self.transport.active_image_bytes
            diagnostic["native_capacity"] = {
                "active_images": active,
                "active_image_bytes": active_bytes,
                "pending_images": images,
                "pending_image_bytes": pending_bytes,
                "image_threshold": threshold,
                "request_image_limit": ceiling,
                "request_image_bytes_limit": byte_ceiling,
            }
            largest = max(images, sum(p["type"] == "image" for p in later or ()))
            largest_bytes = max(pending_bytes, sum(len(p["data"]) for p in later or () if p["type"] == "image"))
            if (
                exceeds_image_limit(0, largest, ceiling)
                or exceeds_image_limit(0, largest, threshold)
                or exceeds_image_bytes(0, largest_bytes, byte_ceiling)
            ):
                raise ValueError("Single observation exceeds configured image limit")
            over_bytes = exceeds_image_bytes(active_bytes, pending_bytes, byte_ceiling)
            if over_bytes and threshold is None:
                raise ValueError(
                    "Projected request exceeds the route's image limit; configure an image compaction threshold"
                )
            compaction = None
            if self.compaction_due or over_bytes or exceeds_image_limit(active, images, threshold):
                # The client's own compaction; its later requests still pass the relay's image checks.
                compaction = await family_native(self.family).compact(self)
                checks["compactions"].append(compaction)
                if later is not None:
                    items, parts = after_compaction, later
                    checks["references_after_compaction"] = True
            decision_start = len(self.transport.records)
            sent = ([{"type": "text", "text": text}] if text else []) + list(items)
            self.current_turn = {"kind": "decision", **turn_signature(sent), "schema": schema}
            result, answer = await self.rpc("session/prompt", {"sessionId": self.persistent_thread_id, "prompt": parts})
            if result.get("stopReason") != "end_turn":
                raise RuntimeError("Native decision did not end normally")
            await asyncio.to_thread(self.transport.drain)
            turn_records = [
                r for r in self.transport.records[decision_start:] if r.get("operation_id") == self.operation.id
            ]
            records = [
                r
                for r in turn_records
                if r.get("billing_request")
                and r.get("state") == "completed"
                and r.get("check", {}).get("kind") == "decision"
                and r["check"].get("current_turn")
            ]
            if not records or not self.transport.accepting:
                # A turn the relay closed is not answered, even when one of its requests completed before the
                # refusal (agy's retry after an empty reply, for one).
                raise self._unanswered(
                    decision_start,
                    "No successful model request carried the current turn",
                    answer,
                    carried(diagnostic["native_capacity"]),
                )
            # ACP session/load may replay old answer notifications after its RPC
            # response. Use the current operation's last actual model response,
            # never that replay, as the decision text.
            if self.family == "grok":
                matching = [r for r in records if r.get("response_text") == answer]
                if not matching:
                    raise ValueError("Grok native prompt answer has no matching actual HTTP response")
                diagnostic["decision_http_request_id"] = matching[-1]["id"]
                diagnostic["native_prompt_id"] = result["_meta"]["promptId"]
            else:
                answer = records[-1].get("response_text", "")
            diagnostic["reply"] = answer
            diagnostic["native_capacity"]["decision_request_images"] = records[-1].get("images")
            if compaction is not None and compaction.get("after_images") is None:
                # What the compaction kept: the decision request's images other than this turn's own.
                compaction["after_images"] = records[-1]["images"] - sum(p["type"] == "image" for p in parts)
                compaction["after_image_bytes"] = records[-1]["image_bytes"] - sum(
                    len(p["data"]) for p in parts if p["type"] == "image"
                )
            native = family_native(self.family)
            if hasattr(native, "turn_compactions"):
                # The client's own compactions within the turn, at its token limit.
                checks["compactions"] += native.turn_compactions(self, turn_records, diagnostic["native_capacity"])

        try:
            await asyncio.wait_for(run(), timeout)
            diagnostic.update(outcome="turn_completed", thread_id=self.persistent_thread_id)
            self.ledger.finish(self.operation.id, "completed")
            return diagnostic
        except BaseException as error:
            diagnostic.update(
                outcome="turn_failed",
                thread_id=self.persistent_thread_id,
                error_type=type(error).__name__,
                error_message=str(error),
            )
            # A failed turn is never replayed into the same conversation.
            if isinstance(error, (asyncio.CancelledError, InterruptedError)):
                # A stopped session does not wait out its reply in flight.
                self.transport.cut_upstreams()
            await self.stop_process()
            await asyncio.to_thread(self.transport.drain)
            failed = [
                r
                for r in self.transport.records[operation_start:]
                if r.get("operation_id") == self.operation.id and type(r.get("http_status")) is int
            ]
            if failed and failed[-1]["http_status"] >= 400:
                # The endpoint's last answer, for the caller's rate-limit and retry classification.
                diagnostic["turn_error"] = {"http_status": failed[-1]["http_status"]}
            if isinstance(error, Exception) and not isinstance(error, EndpointRejection):
                # A refusal decides the failure: the endpoint's, also when the client reports it as its own error or
                # answers it with a request the relay blocks, or the client's own refusal of the request's size.
                sent = carried(diagnostic.get("native_capacity") or {})
                refusal = self._refusal(operation_start, error_text(getattr(error, "client_error", None)), sent)
                blocked = next(
                    (r["failure"] for r in self.transport.records[operation_start:] if r.get("failure")), None
                )
                error = refusal or (RuntimeError(CHECK_FAILED + blocked) if blocked else error)
                diagnostic.update(error_type=type(error).__name__, error_message=str(error))
            submitted = any(
                row["source"] == "native_cli_http" for row in self.ledger.rows(operation_id=self.operation.id)
            )
            self.ledger.finish(self.operation.id, "failed" if submitted else "not_submitted")
            if not submitted:
                error.model_request_state = "not_submitted"
                diagnostic["model_request_state"] = "not_submitted"
            error.inference_terminal = {
                "owner_closed": True,
                "thread_id": self.persistent_thread_id,
                "reason": type(error).__name__,
            }
            raise error
        finally:
            records = [
                r for r in self.transport.records[operation_start:] if r.get("operation_id") == self.operation.id
            ]
            checks.update(
                client=client_name(self.family),
                client_version=self.client_version,
                image_threshold=diagnostic.get("native_capacity", {}).get("image_threshold"),
                image_limit=self.connection["native_image_limit"],
                image_bytes_limit=self.connection["native_image_bytes_limit"],
                request_checks="relay",
                reply_schema_binding=family_native(self.family).schema_binding(self),
                requests=[r["check"] for r in records if r.get("check")],
                rate_limit_wait_seconds=rate_limit_wait(records),
            )
            diagnostic["native_checks"] = checks
            self.current_turn = None
            diagnostic["token_accounting"] = self.operation.document()
            durable_json(self.workspace / ("acp-decision-" + ident + ".json"), diagnostic)
            self.last_diagnostic = diagnostic
            self.operation = None
            self._running = False

    async def stop_process(self):
        if self.transport:
            self.transport.stop_admission()
        if self.process and self.process.returncode is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except TimeoutError:
                os.killpg(self.process.pid, signal.SIGKILL)
                await self.process.wait()

    async def __aexit__(self, *args):
        await self.stop_process()
        if self.family == "grok":
            from embodied_studio.models.providers.grok.native import release_lock_records

            release_lock_records(self.native_home)
        if self.transport:
            await asyncio.to_thread(self.transport.close)
        for name in ("stderr", "transcript"):
            stream = getattr(self, name, None)
            if stream:
                stream.close()
