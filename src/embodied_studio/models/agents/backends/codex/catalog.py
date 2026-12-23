"""The model catalogue a Codex app-server reports for one connection."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from embodied_studio.models.agents.backends.codex.accounts import SIGN_IN_PROVIDER, require_chatgpt_account
from embodied_studio.models.agents.backends.codex.app_server import AppServer
from embodied_studio.models.agents.backends.codex.launch import app_server_settings
from embodied_studio.models.agents.runtime import AgentProtocolError
from embodied_studio.models.providers.registry import DEFAULT_EFFORT


async def read_catalog(server):
    models, seen, excluded = {}, set(), []
    raw_count = 0
    cursor = None
    while True:
        page = await server.request("model/list", {"cursor": cursor, "limit": 100, "includeHidden": True})
        for entry in page["data"]:
            raw_count += 1
            model = entry["model"]
            # Hidden entries are catalog metadata, not additional account grants.
            if entry.get("hidden", False):
                excluded.append({"model": model, "reason": "hidden_by_provider"})
                continue
            modalities = entry.get("inputModalities")
            efforts = [item["reasoningEffort"] for item in entry.get("supportedReasoningEfforts", [])]
            # "default" is a platform sentinel: omit effort in the Codex request.
            # A vision model without adjustable reasoning remains selectable.
            # Studio's Thinking level where the model offers it, as on every other client; else Codex's own.
            default = DEFAULT_EFFORT if DEFAULT_EFFORT in efforts else entry.get("defaultReasoningEffort")
            models[model] = {
                "model": model,
                "display_name": entry["displayName"],
                "model_family": "gpt",
                "efforts": efforts or ["default"],
                "default_effort": default if default in efforts else (efforts[0] if efforts else "default"),
                "reasoning_configurable": bool(efforts),
                # A model without image input stays listed and cannot be selected for camera observations.
                "image_input": "image" in modalities if isinstance(modalities, list) else None,
            }
        cursor = page.get("nextCursor")
        if cursor is None:
            return {
                "models": list(models.values()),
                "catalog": {
                    "source": "codex/model/list",
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "raw_count": raw_count,
                    "excluded": excluded,
                    "access_verified": False,
                },
            }
        if cursor in seen:
            raise AgentProtocolError("Model catalog pagination repeated a cursor")
        seen.add(cursor)


async def read_models(server):
    return (await read_catalog(server))["models"]


async def discover_catalog(executable, workspace, *, model, effort, connection=None, provider=None):
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    command, environment, upstream = app_server_settings(
        executable,
        workspace,
        model=model,
        effort=effort,
        connection=connection,
        provider=provider,
    )
    async with AppServer(command, workspace, environment=environment, upstream=upstream) as server:
        if provider == SIGN_IN_PROVIDER:
            await require_chatgpt_account(server)
        return await read_catalog(server)
