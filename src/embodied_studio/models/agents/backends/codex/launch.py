"""Codex app-server command, environment and upstream for one model connection.

Codex runs every route as a Responses provider at the Studio relay (``metering``), which holds the
route's credential: the connection's API key, a Bedrock API key or the AWS credential chain. Codex
itself holds only a loopback key, except a ChatGPT sign-in, which lives in the connection's private
state directory and which the relay forwards. No tokens are written into commands or task records,
and no credential or provider fallback is applied.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from embodied_studio.models.connections import AWS_REGION, ConnectionStore, connection_region

# The Codex provider every relayed route runs as, its name, and the loopback key Codex sends to the relay.
# The name is fixed: Codex takes a provider whose name mentions Bedrock for its own Bedrock route and signs there.
RELAY_PROVIDER = "openai-compatible"
RELAY_NAME = "Embodied Studio relay"
RELAY_KEY = "EMBODIED_STUDIO_RELAY_KEY"
# ChatGPT's Responses endpoint for Codex, where the relay forwards a ChatGPT sign-in's requests.
CHATGPT_RESPONSES = "https://chatgpt.com/backend-api/codex"
CLIENT_FEATURES_OFF = (
    "features.plugins",
    "features.apps",
    "skills.bundled.enabled",
    "skills.include_instructions",
    "cloud.skills.enabled",
)


def _base_command(binary, workspace, *, model, effort, options=(), validate_aws=True):
    """Return an argv/environment pair, never mutating the caller's environment."""
    # Provider diagnostics may repeat malformed regions. Validate the field
    # without echoing its value; a misconfigured field can contain a credential.
    for key in ("AWS_REGION", "AWS_DEFAULT_REGION") if validate_aws else ():
        value = os.environ.get(key)
        if value and (len(value) > 64 or not re.fullmatch(AWS_REGION, value)):
            raise ValueError(f"Invalid {key} format; configure an AWS region name in the process environment")
    binary = Path(binary).resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("Configure an executable Codex binary")
    workspace = Path(workspace).resolve(strict=True)
    home = workspace / ".model-runtime"
    if home.is_symlink():
        raise ValueError("Model runtime must stay inside its project workspace")
    home.mkdir(mode=0o700, exist_ok=True)
    for name in ("tmp", "cache"):
        path = home / name
        if path.is_symlink():
            raise ValueError("Model cache must stay inside its project workspace")
        path.mkdir(mode=0o700, exist_ok=True)
    if not isinstance(model, str) or not model.strip() or not isinstance(effort, str) or not effort.strip():
        raise ValueError("Select an explicit model and reasoning effort")
    command = [
        str(binary),
        "-c",
        "model_provider=" + json.dumps(RELAY_PROVIDER),
        "-c",
        "model=" + json.dumps(model),
        *(["-c", "model_reasoning_effort=" + json.dumps(effort)] if effort != "default" else []),
        "-c",
        "project_doc_max_bytes=0",
        # Studio's sessions use no Codex plugins, apps or skills. Off from process start, Codex neither syncs
        # its plugin marketplace into the home nor lists its bundled skills in the developer text.
        *(item for key in CLIENT_FEATURES_OFF for item in ("-c", key + "=false")),
        *options,
        "app-server",
    ]
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "CODEX_HOME",
            "CODEX_MODEL_PROVIDER",
            "OPENAI_BASE_URL",
            "CHATGPT_BASE_URL",
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "CODEX_ACCESS_TOKEN",
        }
    }
    environment.update(
        {
            "CODEX_HOME": str(home),
            "TMPDIR": str(home / "tmp"),
            "XDG_CACHE_HOME": str(home / "cache"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return command, environment


def route_upstream(selected, environment):
    """The Responses endpoint of a route and the credential the relay adds or forwards there."""
    from embodied_studio.models.agents.backends.codex.metering import Upstream
    from embodied_studio.models.connections import connection_secret

    if selected["provider"] == "chatgpt":
        # The relay forwards Codex's own ChatGPT sign-in to ChatGPT's Codex endpoint.
        return Upstream(CHATGPT_RESPONSES, forward=True)
    if selected["provider"] == "amazon-bedrock":
        region = connection_region(selected, environment) or "us-east-1"
        if not re.fullmatch(AWS_REGION, region):
            raise ValueError("Invalid AWS region format; configure an AWS region name")
        base_url = f"https://bedrock-mantle.{region}.api.aws/openai/v1"
        profile = selected.get("aws_profile")
        # An explicitly selected AWS profile does not lose to a Bedrock API key in the environment.
        secret = None if profile else environment.get("AWS_BEARER_TOKEN_BEDROCK")
        return Upstream(base_url, secret=secret, aws={"region": region, "profile": profile})
    return Upstream(selected["base_url"], secret=connection_secret(selected))


def app_server_settings(binary, workspace, *, model, effort, options=(), connection=None, provider=None, store=None):
    """The Codex command, its environment and the upstream its relay reaches."""
    settings = {k: v for k, v in {"connection": connection, "provider": provider}.items() if v is not None}
    store = store or ConnectionStore()
    selected = store.resolve(settings)
    command, environment = _base_command(
        binary,
        workspace,
        model=model,
        effort=effort,
        options=options,
        validate_aws=selected["provider"] == "amazon-bedrock",
    )
    # Codex and every tool it runs get no AWS setting or credential; the relay holds the route's.
    for key in list(environment):
        if key.startswith("AWS_"):
            environment.pop(key)
    upstream = route_upstream(selected, os.environ)
    config = {
        "name": RELAY_NAME,
        "base_url": upstream.base_url,
        "wire_api": "responses",
        "requires_openai_auth": upstream.forward,
        "supports_websockets": False,
        "request_max_retries": 0,
        "stream_max_retries": 0,
    }
    if upstream.forward:
        # Codex signs each request with the connection's ChatGPT sign-in, kept in its private state directory.
        command[-1:-1] = [
            "-c",
            'cli_auth_credentials_store="file"',
            "-c",
            'forced_login_method="chatgpt"',
            "-c",
            'chatgpt_base_url="https://chatgpt.com/backend-api/"',
        ]
        environment["CODEX_HOME"] = str(store.home(selected["id"], "codex"))
    else:
        # The relay holds the route's credential; Codex and the tools it runs get only the loopback key.
        if selected.get("env_key"):
            environment.pop(selected["env_key"], None)
        environment[RELAY_KEY] = "loopback-only"
        config["env_key"] = RELAY_KEY
    for key, value in config.items():
        command[-1:-1] = ["-c", "model_providers.openai-compatible." + key + "=" + json.dumps(value)]
    return command, environment, upstream
