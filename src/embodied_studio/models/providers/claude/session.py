"""Claude Agent SDK policy and critic sessions."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import uuid

from embodied_studio.models.client_settings import (
    ClientCheckFailed,
    UnsupportedClient,
    agent_clients,
    client,
    client_executable,
    client_name,
    install_command,
)
from embodied_studio.models.session.context import CHECK_FAILED

# Routes that speak the Anthropic Messages API: the official API, or a compatible endpoint chosen for Claude.
MESSAGES_ROUTES = ("anthropic", "openai-compatible")
WORKER = "embodied_studio.models.providers.claude.worker"


def studio_environment():
    """The environment the installer put the Claude Agent SDK in, found from any process that imports Studio.

    An evaluation runs the model's session inside the simulator, under the simulator's interpreter, so the
    environment beside the installed package and the checkout's default one are looked at too.
    """
    from embodied_studio.resources.paths import PACKAGE_ROOT, resource_root

    candidates = [Path(sys.prefix)]
    if len(PACKAGE_ROOT.parents) > 3:
        candidates.append(PACKAGE_ROOT.parents[3])  # <environment>/lib/pythonX.Y/site-packages/embodied_studio
    try:
        candidates.append(resource_root() / "runtime" / "control-env")
    except FileNotFoundError:
        pass
    return next((p for p in candidates if (p / "client-sdk/claude/claude_agent_sdk/__init__.py").is_file()), None)


def sdk_path(settings):
    explicit = client(settings).get("sdk_path")
    environment = None if explicit else studio_environment()
    return explicit or (str(environment / "client-sdk" / "claude") if environment else None)


def worker_python(settings):
    """The worker's interpreter: the configured one, else the one the SDK was installed for."""
    configured = client(settings).get("python")
    environment = None if configured or client(settings).get("sdk_path") else studio_environment()
    installed = environment / "bin" / "python" if environment else None
    return configured or (str(installed) if installed and installed.is_file() else sys.executable)


def sdk_package(settings):
    """The installed Claude Agent SDK package's metadata; nothing is started.

    It is the package in the SDK directory (``sdk_path``), else the one this interpreter imports; None when
    none is installed.
    """
    from importlib import metadata

    name = agent_clients()["claude"]["package"]
    sdk = sdk_path(settings)
    found = metadata.distributions(name=name, path=[sdk]) if sdk else metadata.distributions(name=name)
    return next(iter(found), None)


def sdk_version(settings):
    """The installed Claude Agent SDK release (``sdk_package``), or None when none is installed."""
    package = sdk_package(settings)
    return package.version if package else None


def is_claude(model):
    return isinstance(model, str) and ("anthropic.claude-" in model or model.startswith("claude-"))


def claude_capacity(settings):
    """The images and image bytes one request may carry on the selected route (``route_limits``); None where
    none is known."""
    from embodied_studio.models.session.compaction import route_limits

    limits = route_limits(settings, bind_connection=True)
    return {"images": limits["images"], "image_bytes": limits["image_bytes"]}


def validate_claude(settings):
    from embodied_studio.models.connections import known_provider
    from embodied_studio.models.providers.registry import family_efforts

    provider = known_provider(settings)
    if provider is None and "endpoint" in settings:
        # The remote model host binds the route and checks the model and capacity there.
        if settings["effort"] not in family_efforts("claude"):
            raise ValueError("Select a Claude native reasoning effort")
        return
    # Any model of the route's Anthropic catalogue: Bedrock IDs keep their provider namespace and
    # version suffix (``anthropic.claude-x-v1:0``); Anthropic API IDs never carry an AWS namespace.
    bedrock_style = r"(?:[a-z0-9-]+\.)?anthropic\.[A-Za-z0-9][A-Za-z0-9_.:-]{0,250}"
    model = settings["model"]
    messages_style = (
        isinstance(model, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,255}", model)
        and not re.match(r"(?:[a-z0-9-]+\.)?anthropic\.", model)
    )
    valid = {
        "amazon-bedrock": isinstance(model, str) and re.fullmatch(bedrock_style, model),
        "anthropic": messages_style,
        # A compatible endpoint serves the Anthropic Messages API under its own model IDs.
        "openai-compatible": messages_style,
    }
    if not valid.get(provider):
        raise ValueError("Select a Claude model ID for the chosen Bedrock, Anthropic or compatible connection")
    if settings["effort"] not in family_efforts("claude"):
        raise ValueError("Select a Claude native reasoning effort")


def worker_path(settings):
    """The worker's import path. The SDK's own dependency directory comes first, as the installer checks it: its
    MCP stack may need a newer pydantic than the one installed beside Studio."""
    from embodied_studio.resources.paths import PACKAGE_ROOT

    paths = [str(PACKAGE_ROOT.parent)]
    sdk = sdk_path(settings)
    if sdk:
        directory = Path(sdk).absolute()
        if not (directory / "claude_agent_sdk" / "__init__.py").is_file():
            raise ValueError("Configured Claude SDK dependency directory is unavailable")
        paths.insert(0, str(directory))
    return os.pathsep.join(paths)


def worker_environment(settings, workspace):
    """Pass only the selected host authentication to the native transport worker."""
    from embodied_studio.models.connections import AWS_CREDENTIALS, AWS_REGION, ConnectionStore, connection_region

    connection = ConnectionStore().resolve(settings)
    allowed = {
        "PATH",
        "LANG",
        "LC_ALL",
        "SYSTEMROOT",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_PROFILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_ROLE_ARN",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
    }
    environment = {k: v for k, v in os.environ.items() if k in allowed}
    region = connection_region(connection, environment)
    if region and not re.fullmatch(AWS_REGION, region):
        raise ValueError("Configure a valid AWS region")
    if region:
        environment["AWS_REGION"] = region
    if connection.get("aws_profile"):
        # An explicitly chosen profile must not silently use an ambient bearer account.
        for key in AWS_CREDENTIALS:
            environment.pop(key, None)
        environment["AWS_PROFILE"] = connection["aws_profile"]
    direct = connection["provider"] in MESSAGES_ROUTES
    if direct:
        from embodied_studio.models.connections import connection_secret

        environment = {k: v for k, v in environment.items() if not k.startswith("AWS_")}
        environment.update(
            EMBODIED_STUDIO_ANTHROPIC_ROUTE_KEY=connection_secret(connection),
            EMBODIED_STUDIO_ANTHROPIC_ROUTE_URL=connection["base_url"],
        )
    else:
        environment["CLAUDE_CODE_USE_BEDROCK"] = "1"
    environment.update(
        {
            "PYTHONPATH": worker_path(settings),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CLAUDE_CONFIG_DIR": str(workspace / ".claude-native"),
            "ANTHROPIC_DEFAULT_OPUS_MODEL": settings["model"],
            "ANTHROPIC_DEFAULT_SONNET_MODEL": settings["model"],
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": settings["model"],
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK": "1",
        }
    )
    return environment


def require_sdk(settings):
    """The worker's interpreter and the Claude Agent SDK release it imports (``sdk_version``), once one is installed."""
    python = worker_python(settings)
    if not Path(python).is_file():
        raise ValueError("Configure a Python executable with the Claude Agent SDK")
    version = sdk_version(settings)
    if version is None:
        raise UnsupportedClient(
            f"{client_name('claude')} is not installed. Install it with: {install_command('claude')}"
        )
    return python, version


async def write_line(process, value):
    process.stdin.write((json.dumps(value) + "\n").encode())
    await process.stdin.drain()


async def read_line(process):
    value = await process.stdout.readline()
    if not value:
        raise RuntimeError("Claude SDK owner process exited; see the retained worker diagnostic")
    return json.loads(value)


async def spawn_worker(python, settings, root, config, *, module=WORKER, inherited_fds=()):
    """Start an SDK owner process (``python`` from ``require_sdk``) for ``root``; wait until it owns its session.

    ``-P`` keeps the working directory, which a model may write, off the worker's import path.
    """
    with (root / "claude-worker-stderr.log").open("ab") as stderr:
        process = await asyncio.create_subprocess_exec(
            python,
            "-P",
            "-m",
            module,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr,
            env=worker_environment(settings, root),
            cwd=root,
            start_new_session=os.name == "posix",
            limit=8 * 1024 * 1024,
            pass_fds=inherited_fds,
        )
    try:
        await write_line(process, config)
        reply = await asyncio.wait_for(read_line(process), 60)
        if reply.get("start_check"):
            raise ClientCheckFailed(reply["start_check"], family="claude", model=settings["model"])
        if reply.get("ready") is not True or reply.get("thread_id") != config["session_id"]:
            raise RuntimeError("Claude SDK did not establish the owned session")
    except BaseException:
        await stop_worker(process)
        raise
    return process, reply


def _signal(process, number):
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, number)
    elif number == signal.SIGTERM:
        process.terminate()
    else:
        process.kill()


async def stop_worker(process):
    """Close the owner, then end its process group: the CLI and any tool it started."""
    if process is None:
        return
    if process.returncode is None:
        try:
            await write_line(process, {"operation": "close"})
            await asyncio.wait_for(process.wait(), 5)
        except (Exception, asyncio.CancelledError):
            _signal(process, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                _signal(process, signal.SIGKILL)
                await process.wait()
    if os.name == "posix":
        _signal(process, signal.SIGKILL)


class ClaudePolicySession:
    """One owned Claude conversation that returns one structured decision per call.

    ``instructions`` are its system prompt. A critic's decision is returned as the schema-validated
    JSON; an evaluated policy's (``policy``) is the reply as given, with each model request checked
    against its system prompt and current turn. ``usage`` creates the token-accounting operation of
    each decision in the caller's ledger.
    """

    def __init__(self, settings, workspace, *, instructions, resume_thread_id=None, usage=None, policy=False):
        validate_claude(settings)
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("A Claude session needs its system prompt")
        self.settings, self.workspace = settings, Path(workspace).absolute()
        self.persistent_thread_id = resume_thread_id or str(uuid.uuid4())
        self.resume = bool(resume_thread_id)
        self.instructions, self.usage, self.policy = instructions, usage, policy
        self.last_diagnostic = None
        self.process = None
        self._running = False

    async def __aenter__(self):
        from embodied_studio.models.connections import ConnectionStore
        from embodied_studio.models.session.recovery import durable_json

        selected = ConnectionStore().resolve(self.settings)
        self.connection, self.provider = selected["id"], selected["provider"]
        self.workspace.mkdir(parents=True, exist_ok=True)
        binding_path = self.workspace / "claude-owner.json"
        identity = {
            "session_id": self.persistent_thread_id,
            "settings": self.settings,
            "backend": "claude_agent_sdk",
        }
        if self.resume:
            if not binding_path.is_file() or json.loads(binding_path.read_text()) != identity:
                raise ValueError("Claude resume requires its original owning account/settings/workspace")
        elif binding_path.exists():
            raise ValueError("Claude native workspace already has an owner")
        else:
            durable_json(binding_path, identity)
        self._schema = None
        return self

    async def start(self, schema):
        """Start the native owner with the real robot schema before its first call."""
        if self.process is not None:
            if self._schema == schema:
                return
            # Tools can change only at an already completed decision boundary.
            # Resume the same SDK session with its new output format.
            if not self.last_diagnostic or self.last_diagnostic.get("outcome") != "turn_completed":
                raise ValueError("Claude tool schema changed outside a completed boundary")
            await self.__aexit__()
            self.process = None
            self.resume = True
        self._schema = schema
        python, _ = require_sdk(self.settings)
        from embodied_studio.models.session.compaction import image_threshold

        # Settings errors (e.g. an image threshold above this model's capacity) must surface before a worker
        # starts; a worker whose first message is the close request has no configuration to report.
        capacity = claude_capacity(self.settings)
        config = {
            "image_threshold": image_threshold(self.settings, capacity["images"]),
            "workspace": str(self.workspace),
            "session_id": self.persistent_thread_id,
            "resume": self.resume,
            "model": self.settings["model"],
            "effort": self.settings["effort"],
            "connection": self.connection,
            "provider": self.provider,
            "cli_path": client_executable(self.settings),
            "capacity": capacity,
            "decision_schema": schema,
            "instructions": self.instructions,
            "policy": self.policy,
        }
        self.process, reply = await spawn_worker(python, self.settings, self.workspace, config)
        self.capabilities = reply["capabilities"]
        return self

    async def decide(self, text, image_paths, schema, *, timeout, content_items=None, after_compaction=None):
        """One decision. ``content_items`` (text and image data URLs) follow ``text``; ``after_compaction``
        is the same turn with the task references, sent instead when the session compacts first."""
        if self._running:
            raise ValueError("Serialize native Claude decisions")
        self._running = True
        identity = uuid.uuid4().hex
        dispatched = False
        operation = None
        contents = [{"type": "text", "text": text}] if text else []
        contents.extend(
            content_items
            if content_items is not None
            else [{"type": "localImage", "path": str(Path(p).absolute())} for p in image_paths]
        )
        try:
            await self.start(schema)
            self.last_diagnostic = None
            request = {"operation": "decide", "id": identity, "contents": contents, "schema": schema}
            if after_compaction is not None:
                request["after_compaction"] = ([{"type": "text", "text": text}] if text else []) + after_compaction
            if self.usage is not None:
                operation = self.usage()
                request["usage"] = {"ledger": str(operation.ledger.path), "operation_id": operation.id}
            await write_line(self.process, request)
            dispatched = True
            response = await asyncio.wait_for(read_line(self.process), timeout)
            if response.get("id") != identity:
                raise ValueError("Claude response belongs to a different decision")
            self.last_diagnostic = response.get("result") or response.get("diagnostic")
            if "error" in response:
                failure = (self.last_diagnostic or {}).get("request_check_failure")
                if failure:
                    raise RuntimeError(CHECK_FAILED + failure)
                rejection = (self.last_diagnostic or {}).get("rejection")
                if rejection:
                    from embodied_studio.models.session.image_limits import refused

                    raise refused(
                        self.connection,
                        self.settings["model"],
                        "claude",
                        rejection,
                        images=rejection.get("images"),
                        image_bytes=rejection.get("image_bytes"),
                    )
                raise RuntimeError("Claude native decision failed; original evidence retained")
            return response["result"]
        except BaseException:
            # Stop the same owned turn before reading its durable usage. Never
            # substitute the previous decision's successful diagnostic.
            await self.__aexit__()
            state_path = self.workspace / "claude-decisions" / (identity + ".json")
            state = json.loads(state_path.read_text()) if state_path.is_file() else {}
            if state.get("state") == "finished":
                self.last_diagnostic = state["diagnostic"]
            else:
                from embodied_studio.models.token_accounting import UsageLedger, summarize

                ledger = operation.ledger if operation else UsageLedger(self.workspace / "claude-usage.sqlite3")
                rows = ledger.rows(operation_id=state.get("operation_id")) if state.get("operation_id") else []
                self.last_diagnostic = {
                    "backend": "claude_agent_sdk",
                    "thread_id": self.persistent_thread_id,
                    "connection": self.connection,
                    "auth": self.provider,
                    "model": self.settings["model"],
                    "effort": self.settings["effort"],
                    "inference_request_id": identity,
                    "outcome": "turn_failed",
                    "model_request_state": "not_submitted"
                    if not dispatched or state.get("state") == "validating"
                    else "unknown",
                    "token_accounting": (
                        {
                            "schema_version": 1,
                            "operation_id": state["operation_id"],
                            "requests": rows,
                            "total": summarize(rows),
                        }
                        if rows
                        else None
                    ),
                }
            raise
        finally:
            self._running = False

    async def __aexit__(self, *args):
        await stop_worker(self.process)
        if not self.policy:
            # A critic's conversation is never resumed: its Claude Code home (transcripts) has no later reader.
            shutil.rmtree(self.workspace / ".claude-native", ignore_errors=True)
