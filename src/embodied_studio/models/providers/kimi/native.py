"""Kimi Code CLI as an evaluated policy's client: its configuration, compaction and reply schema.

Studio reads nothing Kimi writes for itself: the relay checks each request in the shared way (text Kimi
adds to a turn, such as its date notes, is allowed and recorded), and a compaction is complete once the
relay delivered Kimi's summary reply.
"""

from __future__ import annotations

import json

from embodied_studio.models.client_settings import client_option
from embodied_studio.models.clients.acp.session import slash_compact


def supports_structured_decision(settings):
    """Moonshot's API, and Kimi on Amazon Bedrock under any regional profile or none, bind a reply schema."""
    from embodied_studio.models.providers.selection import bedrock_family

    return settings.get("provider") == "moonshot" or bedrock_family(model_id=settings["model"]) == "kimi"


def configure(owner, home, environment, prompt):
    """Configure only this model family’s native client and private home."""
    env = environment
    env.update(KIMI_CODE_HOME=str(home), EMBODIED_ACP_KEY="loopback-only")
    (home / "SYSTEM.md").write_text(prompt)
    q = json.dumps
    (home / "config.toml").write_text(
        'default_model = "robot"\ntelemetry = false\n[providers.robot]\ntype = "openai"\n'
        f'base_url = {q(owner.endpoint + "/v1")}\napi_key_env = "EMBODIED_ACP_KEY"\n'
        f'[models.robot]\nprovider = "robot"\nmodel = {q(owner.settings["model"])}\n'
        f"max_context_size = {client_option(owner.settings, 'context_window')}\ncapabilities "
        f'= ["image_in", "tool_use", "thinking"]\n'
        + (
            f"\n[loop_control]\nreserved_context_size = {client_option(owner.settings, 'reserved_context_size')}\n"
            if client_option(owner.settings, "reserved_context_size") is not None
            else ""
        )
    )
    return env


async def compact(owner):
    """Compact with Kimi's public /compact command; Kimi acknowledges it at once and summarizes in the background."""
    return await slash_compact(owner)


def bind_reply_schema(data, owner, check):
    """Bind the reply schema to the current turn's own request, where the route supports it."""
    if check["kind"] != "decision" or not supports_structured_decision(owner.settings):
        return False
    data["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "robot_decision", "strict": True, "schema": owner.current_turn["schema"]},
    }
    return True


def schema_binding(owner):
    return "response_format" if supports_structured_decision(owner.settings) else "none"
