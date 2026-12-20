"""Antigravity CLI (agy) for Gemini models: setup, JPEG observations and native compaction on a checkpoint turn."""

import asyncio
import base64
from io import BytesIO
import json

from embodied_studio.models.client_settings import client_command
from embodied_studio.models.client_versions import client_name
from embodied_studio.models.session.compaction import image_threshold
from embodied_studio.models.session.recovery import durable_json

AGENT = "studio-policy"
# Antigravity CLI 1.5.25 ends its summary request with this instruction, and puts the summary it gets back
# at the start of the first request after it, in place of the history.
SUMMARY_REQUEST = "Write a continuation summary"
CONTEXT_SUMMARY = "<CONTEXT_SUMMARY>"
# A prompt size past agy's compaction point for every Gemini model it serves: agy compacts at its next prompt.
# Larger reports make it drop the images from its summary request.
COMPACTION_PROMPT_TOKENS = 600000
# After a reply with no output, an endpoint's cut stream included, agy adds this user message and sends the turn
# again, at once and with no limit.
RETRY_NOTICE = (
    "Error: model output error: model output must contain either output text or tool calls, these cannot both be "
    "empty, please try again"
)
CHECKPOINT = (
    "Context checkpoint before the next observation. This message carries no new observation, and no robot "
    "action is executed for it. Reply with {}."
)


def configure(owner, home, environment, prompt):
    """agy's private home, and the agent whose body is the session's system prompt."""
    durable_json(home / ".gemini/antigravity-cli/settings.json", {"modelProvider": "gemini"})
    agent = owner.workspace / ".agents/agents" / (AGENT + ".md")
    agent.parent.mkdir(parents=True, exist_ok=True)
    # No tools and none of agy's default components: the body reaches each request as its system instruction.
    agent.write_text(
        f"---\nname: {AGENT}\ndescription: Embodied Studio robot policy.\nmainAgent: true\nsubagent: false\n"
        "tools: []\nexcludeDefaultComponents: true\n---\n" + prompt + "\n"
    )
    environment.update(
        HOME=str(home),
        GEMINI_API_KEY="loopback-only",
        GOOGLE_GEMINI_BASE_URL=owner.endpoint,
        AGY_CLI_DISABLE_AUTO_UPDATE="1",
    )
    owner.native_command = [
        *client_command(owner.settings),
        "--agent",
        AGENT,
        "--disable-telemetry",
        "--include-default-customizations=false",
    ]
    return environment


async def select_model(owner, result):
    """agy names each model and effort pair as one model ID, chosen after every session/new or session/load."""
    model = f"{owner.settings['model']}-{owner.settings['effort']}"
    offered = [entry.get("modelId") for entry in (result.get("models") or {}).get("availableModels", [])]
    if model not in offered:
        raise ValueError(f"{client_name('gemini')} does not offer {model}")
    await owner.rpc("session/set_model", {"sessionId": owner.persistent_thread_id, "modelId": model})


def jpeg_items(items):
    """The turn's items with each PNG image as JPEG; other items unchanged, JPEGs not encoded again.

    Antigravity CLI 1.5.25 re-encodes a PNG as JPEG before it sends it, so the relay's byte check of the
    current turn would fail; a JPEG it forwards unchanged. The encoding is that of every live camera frame.
    """
    import numpy as np
    from PIL import Image

    from embodied_studio.policies.decisions.prompt import jpeg_data_uri

    png = "data:image/png;base64,"
    result = []
    for item in items:
        if item.get("type") == "image" and item["url"].startswith(png):
            with Image.open(BytesIO(base64.b64decode(item["url"][len(png) :], validate=True))) as image:
                item = {**item, "url": jpeg_data_uri(np.asarray(image.convert("RGB")))}
        result.append(item)
    return result


def _user_texts(data):
    return [
        "".join(
            part["text"]
            for part in item.get("parts", [])
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        for item in data.get("contents", [])
        if isinstance(item, dict) and item.get("role") == "user"
    ]


def bind_reply_schema(data, owner, check):
    """Bind the reply schema to the current turn's request; note agy's summary request and the one after it, and
    refuse agy's retry after a reply with no output."""
    texts = _user_texts(data)
    if RETRY_NOTICE in texts:
        # A reply the episode cannot score: the retry would also put agy's notice into the conversation.
        raise ValueError("The reply to this turn had no output: the endpoint cut it, or it was empty")
    if texts and SUMMARY_REQUEST in texts[-1]:
        check["summary_request"] = True
    if texts and CONTEXT_SUMMARY in texts[-1]:
        check["after_summary"] = True
    if check["kind"] == "auxiliary":
        return False
    thinking = data.get("generationConfig", {}).get("thinkingConfig", {})
    if thinking.get("thinkingLevel") != owner.settings["effort"].upper():
        raise ValueError("The native Gemini request does not use the selected effort")
    if check["kind"] != "decision":
        return False
    config = data.setdefault("generationConfig", {})
    config.update(responseMimeType="application/json", responseJsonSchema=owner.current_turn["schema"])
    return True


def schema_binding(owner):
    return "responseJsonSchema"


def delivered_response(raw, owner, record):
    """agy's copy of a reply. When the next observation would cross the image threshold, its usage reports
    a prompt past agy's compaction point, so agy compacts at its next prompt: the checkpoint turn."""
    check = record["check"]
    if check["kind"] == "auxiliary":
        return raw
    threshold = image_threshold(owner.settings, owner.connection["native_image_limit"])
    if threshold is None:
        return raw
    if check["kind"] == "checkpoint":
        due = not check.get("after_summary")
    else:
        due = record["images"] + len(owner.current_turn["images"]) > threshold
    if not due:
        return raw
    lines = raw.split(b"\n")
    for index, line in enumerate(lines):
        # agy streams every request, one JSON chunk per data line.
        try:
            value = json.loads(line[5:]) if line.startswith(b"data:") else None
        except ValueError:
            continue
        usage = value.get("usageMetadata") if isinstance(value, dict) else None
        if isinstance(usage, dict):
            output = max(0, usage.get("totalTokenCount", 0) - usage.get("promptTokenCount", 0))
            usage.update(promptTokenCount=COMPACTION_PROMPT_TOKENS, totalTokenCount=COMPACTION_PROMPT_TOKENS + output)
            lines[index] = b"data: " + json.dumps(value).encode() + (b"\r" if line.endswith(b"\r") else b"")
            # A reply without a usage report cannot arm agy; the relay's threshold check then stops the episode.
            owner.compaction_due = True
            record["delivered_prompt_tokens"] = COMPACTION_PROMPT_TOKENS
    return b"\n".join(lines)


async def _checkpoint(owner):
    owner.current_turn = {"kind": "checkpoint", "texts": [CHECKPOINT], "images": []}
    result, _ = await owner.rpc(
        "session/prompt", {"sessionId": owner.persistent_thread_id, "prompt": [{"type": "text", "text": CHECKPOINT}]}
    )
    if result.get("stopReason") != "end_turn":
        raise RuntimeError("The native checkpoint turn did not end normally")
    await asyncio.to_thread(owner.transport.drain)


async def compact(owner):
    """Compact natively on a checkpoint turn without an observation, so no current image can be summarized away."""
    before = owner.transport.active_images
    if not owner.compaction_due:
        # The first checkpoint's reply tells agy to compact at the next one.
        await _checkpoint(owner)
    start = len(owner.transport.records)
    await _checkpoint(owner)
    records = [
        r
        for r in owner.transport.records[start:]
        if r.get("operation_id") == owner.operation.id and r.get("state") == "completed"
    ]
    final = next((r for r in reversed(records) if r["check"]["kind"] == "checkpoint"), None)
    threshold = image_threshold(owner.settings, owner.connection["native_image_limit"])
    failures = [
        failure
        for failure, passed in (
            ("agy sent no summary request", any(r["check"].get("summary_request") for r in records)),
            ("the checkpoint request lacks agy's summary", final is not None and final["check"].get("after_summary")),
            ("the compacted request exceeds the image threshold", final is not None and final["images"] <= threshold),
            ("the checkpoint request lacks the checkpoint turn", final is not None and final["check"]["current_turn"]),
        )
        if not passed
    ]
    if failures:
        raise RuntimeError("Native compaction failed (infrastructure): " + "; ".join(failures))
    owner.compaction_due = False
    return {"method": "checkpoint", "before_images": before, "after_images": final["images"]}


def turn_compactions(owner, records):
    """Compactions agy ran on its own inside a decision turn."""
    found = []
    for index, record in enumerate(records):
        if record.get("state") == "completed" and record.get("check", {}).get("summary_request"):
            after = next((r["images"] for r in records[index + 1 :] if r.get("check", {}).get("after_summary")), None)
            found.append({"method": "auto", "before_images": record["images"], "after_images": after})
    if found:
        owner.compaction_due = False
    return found
