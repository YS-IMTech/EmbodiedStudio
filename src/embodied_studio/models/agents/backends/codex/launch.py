"""Codex app-server command and environment for one model connection.

Authentication stays in the server environment, the normal AWS credential chain
or the connection's private state directory. No tokens are written into
commands or task records, and no credential or provider fallback is applied.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from embodied_studio.models.connections import AWS_CREDENTIALS, AWS_REGION, ConnectionStore

BEDROCK_PROVIDER = "amazon-bedrock"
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
        "model_provider=" + json.dumps(BEDROCK_PROVIDER),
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


def app_server_settings(binary, workspace, *, model, effort, options=(), connection=None, provider=None, store=None):
    from embodied_studio.models.client_versions import require_command_version

    require_command_version("gpt", str(binary))
    settings = {k: v for k, v in {"connection": connection, "provider": provider}.items() if v is not None}
    store = store or ConnectionStore()
    selected = store.resolve(settings)
    # Bedrock routes validate the AWS environment and isolate its credentials.
    command, environment = _base_command(
        binary,
        workspace,
        model=model,
        effort=effort,
        options=options,
        validate_aws=selected["provider"] == "amazon-bedrock",
    )
    if selected["provider"] == "amazon-bedrock":
        if selected.get("aws_profile"):
            # An explicitly selected AWS profile must not lose to env credentials.
            for key in AWS_CREDENTIALS:
                environment.pop(key, None)
            environment["AWS_PROFILE"] = selected["aws_profile"]
        if selected.get("region"):
            environment.update(AWS_REGION=selected["region"], AWS_DEFAULT_REGION=selected["region"])
        return command, environment
    if selected["provider"] in {"openai", "openai-compatible"}:
        secret_name = selected["env_key"]
        if selected["provider"] == "openai":
            from embodied_studio.models.connections import connection_secret

            secret_name = "EMBODIED_STUDIO_OPENAI_ROUTE_KEY"
            environment[secret_name] = connection_secret(selected)
        if not environment.get(secret_name):
            raise ValueError("Selected compatible-provider credential is unavailable")
        command[command.index('model_provider="amazon-bedrock"')] = 'model_provider="openai-compatible"'
        config = {
            "name": selected["label"],
            "base_url": selected["base_url"],
            "env_key": secret_name,
            "wire_api": "responses",
            "requires_openai_auth": False,
            "supports_websockets": False,
            "request_max_retries": 0,
            "stream_max_retries": 0,
        }
        for key, value in config.items():
            command[-1:-1] = ["-c", "model_providers.openai-compatible." + key + "=" + json.dumps(value)]
        for key in list(environment):
            if key.startswith("AWS_"):
                environment.pop(key)
        return command, environment
    command[command.index('model_provider="amazon-bedrock"')] = 'model_provider="openai"'
    command[-1:-1] = [
        "-c",
        'cli_auth_credentials_store="file"',
        "-c",
        'forced_login_method="chatgpt"',
        "-c",
        'chatgpt_base_url="https://chatgpt.com/backend-api/"',
    ]
    environment["CODEX_HOME"] = str(store.home(selected["id"], "codex"))
    # Bedrock credentials are irrelevant to an account-backed model process.
    for key in list(environment):
        if key.startswith("AWS_"):
            environment.pop(key)
    return command, environment
