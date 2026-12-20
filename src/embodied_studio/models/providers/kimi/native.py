"""Verify Kimi-owned compaction without altering its messages or saved history."""

from __future__ import annotations

import asyncio
import base64
from datetime import date
import json
import re
import time

from embodied_studio.models.client_settings import client_option
from embodied_studio.models.session.context import MISSING_SYSTEM_PROMPT
from embodied_studio.models.session.recovery import durable_json

_COMPLETE = (
    "<system-reminder>\nContext compaction is complete — continue the work "
    "that was in progress when it began.\n</system-reminder>"
)
# Kimi Code 2.5 and later name the client's timezone after the date.
_ZONE = r"(?:, in the local client machine's timezone \(([^()\n]+)\))?"
_DATE = re.compile(
    r"<system-reminder>\nToday's date is (\d{4}-\d{2}-\d{2})" + _ZONE + r"\. The current date is restated "
    r"in a reminder whenever it changes; rely on the latest such reminder for the current date\. "
    r"DO NOT mention this to the user explicitly\.\n</system-reminder>"
)
_DATE_CHANGE = re.compile(
    r"<system-reminder>\nThe date has changed\. Today's date is now (\d{4}-\d{2}-\d{2})" + _ZONE + r"\. "
    r"Rely on this reminder over any earlier date statement for the current date\. "
    r"DO NOT mention this to the user explicitly\.\n</system-reminder>"
)
PROOF_TIMEOUT_SECONDS = 2.0


def supports_structured_decision(settings):
    """Moonshot's API, and Kimi on Amazon Bedrock under any regional profile or none, bind a reply schema."""
    from embodied_studio.models.providers.selection import bedrock_family

    return settings.get("provider") == "moonshot" or bedrock_family(model_id=settings["model"]) == "kimi"


def _wire(owner):
    sid = owner.persistent_thread_id
    if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sid):
        return None
    root = (owner.workspace / "native-home/sessions").resolve()
    paths = list(root.glob(f"*/{sid}/agents/main/wire.jsonl"))
    if len(paths) != 1 or not paths[0].resolve().is_relative_to(root):
        return None
    return paths[0]


def begin_prompt(owner, parts):
    """Record this operation's boundary, before the official client sees it."""
    prompts = 0
    transcript = owner.workspace / "acp-events.jsonl"
    if transcript.exists():
        for line in transcript.read_text().splitlines():
            event = json.loads(line)
            value = event.get("value", {})
            params = value.get("params", {})
            if (
                event.get("direction") == "out"
                and value.get("method") == "session/prompt"
                and params.get("sessionId") == owner.persistent_thread_id
                and params.get("prompt") != [{"type": "text", "text": "/compact"}]
            ):
                prompts += 1
    owner.kimi_prompt_boundary = {
        "operation_id": owner.operation.id,
        "session_id": owner.persistent_thread_id,
        "native_prompt_ordinal": prompts + 1,
        "parts": _signature(parts),
    }


def _signature(parts):
    result = []
    for part in parts:
        kind = part.get("type")
        if kind == "text":
            result.append(("text", part["text"]))
        elif kind == "image":
            result.append(("image", base64.b64decode(part["data"], validate=True)))
        elif kind == "image_url":
            url = part.get("imageUrl", part.get("image_url", {})).get("url", "")
            if not url.startswith("data:image/") or ";base64," not in url:
                raise ValueError("Unsupported native Kimi prompt image")
            result.append(("image", base64.b64decode(url.split(";base64,", 1)[1], validate=True)))
        else:
            raise ValueError("Unsupported native Kimi prompt part")
    return result


def _repeated_text_tail(parts, count, applied):
    """Reproduce only the qualified native CLI's all-text repeated tail.

    Its 20,000-token user-input allowance reserves 2,000 for the head.
    These are native history selection constants, not model/task budgets.
    Require enough consecutive, independently appended native turns to fill
    that tail, and require the native application record to confirm its size.
    Other repeated/multimodal shapes remain fail-closed.
    """
    if not parts or any(kind != "text" for kind, _ in parts):
        return None

    def estimate(text):
        ascii_count = sum(ord(char) <= 127 for char in text)
        return (ascii_count + 3) // 4 + len(text) - ascii_count

    prompt = "".join(value for _, value in parts)
    cost = estimate("user") + sum(estimate(value) for _, value in parts)
    if not prompt or count * cost <= 20000:
        return None
    whole, remaining = divmod(18000, cost)
    if whole < 2 or count <= whole:
        return None
    tail = [prompt] * whole
    if remaining:
        ascii_count = non_ascii_count = length = 0
        for char in reversed(prompt):
            if ord(char) <= 127:
                ascii_count += 1
            else:
                non_ascii_count += 1
            if (ascii_count + 3) // 4 + non_ascii_count > remaining:
                break
            length += 1
        if not length:
            return None
        tail.insert(0, prompt[-length:])
    total = applied.get("keptUserMessageCount")
    head = applied.get("keptHeadUserMessageCount")
    if type(total) is not int or type(head) is not int or head < 1 or total - head != len(tail):
        return None
    return "\n\n".join(tail)


def _compaction_state(owner, boundary):
    """Use the actual current native prompt, not an asynchronously flushed file offset."""
    path = _wire(owner)
    if path is None:
        return None
    ordinal = 0
    current, started, applied, completed = None, False, None, False
    repeated, matching_prompt, prompt_appended = 0, False, False
    repeated_tail = None
    state = None
    date_change = None
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            event = json.loads(line)
            if event.get("agentId") != "main":
                continue
            kind = event.get("type")
            if kind == "turn.prompt":
                ordinal += 1
                native_input = event.get("input", [])
                matching_prompt = (
                    isinstance(native_input, list)
                    and all(part.get("type") == "text" for part in native_input)
                    and [("text", part["text"]) for part in native_input] == boundary["parts"]
                )
                prompt_appended = False
                if not matching_prompt:
                    repeated = 0
                if ordinal > boundary["native_prompt_ordinal"]:
                    raise ValueError("Unexpected concurrent Kimi native prompt")
                if ordinal == boundary["native_prompt_ordinal"]:
                    if (
                        _signature(event.get("input", [])) != boundary["parts"]
                        or not isinstance(event.get("promptId"), str)
                        or type(event.get("turnId")) is not int
                    ):
                        raise ValueError("Native Kimi turn differs from complete supplied observation")
                    current = {"prompt_id": event["promptId"], "turn_id": event["turnId"]}
                continue
            if kind == "context.append_message":
                message = event.get("message", {})
                if message.get("role") == "user":
                    content = message.get("content", [])
                    if (
                        matching_prompt
                        and not prompt_appended
                        and message.get("origin", {}).get("kind") == "user"
                        and not message.get("toolCalls")
                        and all(part.get("type") == "text" for part in content)
                        and _signature(content) == boundary["parts"]
                    ):
                        repeated += 1
                        prompt_appended = True
                    else:
                        repeated = 0
            elif kind.startswith("context.") and kind not in {"context.append_loop_event", "context.apply_compaction"}:
                # Unknown memory edits cannot establish consecutive history.
                repeated = 0
            if kind == "context.apply_compaction":
                repeated_tail = _repeated_text_tail(boundary["parts"], repeated, event)
                repeated = 0
            if current is None:
                continue
            if kind == "full_compaction.begin":
                started = event.get("source") == "auto"
                applied, completed, state = None, False, None
                date_change = None
                repeated_tail = None
            elif kind == "full_compaction.cancel":
                raise ValueError("Current Kimi native compaction was cancelled")
            elif kind == "context.apply_compaction" and started:
                applied = event
                state = None
            elif kind == "full_compaction.complete" and started and applied is not None:
                completed = True
                state = None
            elif kind == "context.append_message" and completed:
                message = event.get("message", {})
                origin = message.get("origin", {})
                if origin.get("kind") == "injection" and origin.get("variant") == "date_change":
                    content = message.get("content")
                    disclosure = origin.get("disclosure", {})
                    if (
                        date_change is not None
                        or state is not None
                        or message.get("role") != "user"
                        or message.get("toolCalls") != []
                        or not isinstance(content, list)
                        or len(content) != 1
                        or not isinstance(content[0], dict)
                        or set(content[0]) != {"type", "text"}
                        or content[0]["type"] != "text"
                        or not isinstance(content[0]["text"], str)
                    ):
                        raise ValueError("Invalid native Kimi date-change injection")
                    match = _DATE_CHANGE.fullmatch(content[0]["text"]) or _DATE.fullmatch(content[0]["text"])
                    if (
                        match is None
                        or disclosure.get("kind") != "date"
                        or disclosure.get("renderGeneration") != 1
                        or disclosure.get("localDate") != match.group(1)
                        or not isinstance(disclosure.get("timeZone"), str)
                        or not disclosure["timeZone"]
                        or match.group(2) not in (None, disclosure["timeZone"])
                    ):
                        raise ValueError("Unproven native Kimi date-change reminder")
                    date.fromisoformat(match.group(1))
                    date_change = content[0]["text"]
            elif kind == "llm.request":
                if event.get("kind") == "compaction" and started and not completed:
                    state = {"phase": "native_compaction_request", **current}
                elif event.get("kind") == "loop" and completed:
                    summary = applied.get("contextSummary")
                    if not isinstance(summary, str) or not summary:
                        raise ValueError("Native Kimi compaction has no exact context summary")
                    state = {
                        "phase": "native_compaction_continuation",
                        "summary": summary,
                        "repeated_text_tail": repeated_tail,
                        "date_change_reminder": date_change,
                        **current,
                    }
    return state


def _applied_compaction(owner, *, compaction_request):
    boundary = getattr(owner, "kimi_prompt_boundary", None)
    if not boundary:
        return None
    operation = getattr(owner, "operation", None)
    if operation is None:
        raise ValueError("Kimi operation closed while verifying native proof")
    if boundary["operation_id"] != operation.id or boundary["session_id"] != owner.persistent_thread_id:
        # The existing explicit image-capacity /compact command precedes this
        # operation's begin_prompt and remains a separate native request.
        return None
    deadline = time.monotonic() + PROOF_TIMEOUT_SECONDS
    while True:
        if (
            getattr(getattr(owner, "operation", None), "id", None) != boundary["operation_id"]
            or owner.persistent_thread_id != boundary["session_id"]
        ):
            raise ValueError("Kimi operation changed while verifying native proof")
        state = _compaction_state(owner, boundary)
        wanted = "native_compaction_request" if compaction_request else "native_compaction_continuation"
        if state is not None and state["phase"] == wanted:
            owner.kimi_verified_native_turn = state
            return state.get("summary")
        if time.monotonic() >= deadline:
            raise ValueError("Current Kimi native compaction proof did not commit in time")
        # The native CLI's asynchronous append/flush is independent of this
        # HTTP handler. No native-writer or transport serial lock is held here.
        time.sleep(0.02)


def _content(item):
    value = item.get("content", "")
    if isinstance(value, str):
        return value, []
    if not isinstance(value, list):
        raise ValueError("Unsupported Kimi message content")
    text, images = [], []
    for part in value:
        if not isinstance(part, dict):
            raise ValueError("Unsupported Kimi message part")
        kind = part.get("type")
        if kind == "text":
            text.append(part.get("text", ""))
        elif kind == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else None
            if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
                raise ValueError("Compacted Kimi current images must remain inline")
            images.append(base64.b64decode(url.split(";base64,", 1)[1], validate=True))
        else:
            raise ValueError("Unsupported compacted Kimi message part")
    return "\n".join(text), images


def verify_current_parts(owner, item):
    """Verify the complete ordinary current input when its operation is active."""
    boundary = getattr(owner, "kimi_prompt_boundary", None)
    if not boundary:
        return
    operation = getattr(owner, "operation", None)
    if operation is None:
        raise ValueError("Kimi operation closed while verifying current input")
    if boundary["operation_id"] != operation.id:
        return
    content = item.get("content")
    if isinstance(content, str):
        # Kimi sends a text-only turn (an unchanged observation, an invalid reply's notice) as one string.
        content = [{"type": "text", "text": content}]
    if not isinstance(content, list) or _signature(content) != boundary["parts"]:
        raise ValueError("Native Kimi changed the complete current text/feedback/image sequence")


def _last_user_message(data):
    """The last user message other than client reminders: the one a turn request ends with."""
    for item in reversed(data.get("messages", [])):
        if isinstance(item, dict) and item.get("role") == "user":
            text = _content(item)[0].strip()
            if not (text.startswith("<system-reminder>") and text.endswith("</system-reminder>")):
                return item
    return None


def bind_compacted_current(data, owner):
    """Accept only a proven native merge with exact current text and final images."""
    last = _last_user_message(data)
    last_text = _content(last)[0] if last else ""
    summary = _applied_compaction(
        owner,
        compaction_request=last_text.startswith(
            "You are about to run out of context. Create a handoff summary for the\nmodel"
        ),
    )
    if summary is None:
        return False
    supplied = owner.kimi_prompt_boundary["parts"]
    # Official Kimi compaction extractText/merge serialization concatenates
    # preserved text parts without separators, then emits retained images.
    # The original interleaving is independently verified by turn.prompt.
    prompt = "".join(value for kind, value in supplied if kind == "text")
    expected = owner.current_turn["images"]
    messages = data.get("messages", [])
    if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
        raise ValueError("Unsupported compacted Kimi message list")
    matches = []
    for index, item in enumerate(messages):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        text, images = _content(item)
        if prompt in text:
            if text.count(prompt) != 1:
                proven_tail = getattr(owner, "kimi_verified_native_turn", {}).get("repeated_text_tail")
                if images or expected or not proven_tail or text != proven_tail:
                    raise ValueError("Ambiguous current Kimi prompt")
            matches.append((index, text, images))
    if len(matches) != 1:
        raise ValueError("Native Kimi compaction changed or duplicated the current prompt")
    index, text, images = matches[0]
    if not text.endswith(prompt):
        raise ValueError("Unknown trailing text in compacted Kimi current prompt")
    if expected:
        if len(images) < len(expected) or images[-len(expected) :] != expected:
            raise ValueError("Native Kimi compaction changed current image bytes or order")
    trailing = messages[index + 1 :]
    if not trailing or trailing[0].get("role") != "user" or trailing[0].get("content") != summary:
        raise ValueError("Kimi current merge lacks its exact native compaction suffix")
    seen_complete, seen_date = False, False
    for item in trailing[1:]:
        if item.get("role") != "user":
            raise ValueError("Unexpected message after compacted Kimi current prompt")
        text = item.get("content")
        if text == _COMPLETE and not seen_complete and not seen_date:
            seen_complete = True
        elif isinstance(text, str) and _DATE.fullmatch(text) and seen_complete and not seen_date:
            seen_date = True
        elif (
            isinstance(text, str)
            and seen_complete
            and not seen_date
            and text == getattr(owner, "kimi_verified_native_turn", {}).get("date_change_reminder")
        ):
            seen_date = True
        else:
            raise ValueError("Unknown trailing user content after Kimi compaction")
    if not seen_complete:
        raise ValueError("Missing native Kimi compaction completion reminder")
    return True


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
    """Wait for native background compaction; an ACP ack is not completion."""
    before = owner.transport.active_images
    session_id = owner.persistent_thread_id
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
        raise ValueError("Unsupported native session identifier")
    paths = list((owner.workspace / "native-home" / "sessions").glob(f"*/{session_id}/agents/main/wire.jsonl"))
    if len(paths) != 1:
        raise ValueError("Cannot verify the owning native compaction event log")
    path = paths[0]
    position = path.stat().st_size
    result, _ = await owner.rpc(
        "session/prompt", {"sessionId": session_id, "prompt": [{"type": "text", "text": "/compact"}]}
    )
    if result.get("stopReason") != "end_turn":
        raise RuntimeError("Native compaction command was not accepted")
    applied = False
    pending = b""
    while True:
        with path.open("rb") as stream:
            stream.seek(position)
            chunk = stream.read()
            position = stream.tell()
        pending += chunk
        lines = pending.split(b"\n")
        pending = lines.pop()
        for line in lines:
            event = json.loads(line)
            if event.get("agentId") != "main":
                continue
            kind = event.get("type")
            if kind == "context.apply_compaction":
                applied = True
            elif kind == "full_compaction.cancel":
                raise RuntimeError("Native compaction was cancelled")
            elif kind == "full_compaction.complete":
                if not applied:
                    raise RuntimeError("Native compaction completed without an applied context")
                durable_json(
                    owner.workspace / f"compaction-{owner.operation.id}.json",
                    {
                        "session_id": session_id,
                        "native_event_log": str(path),
                        "native_context_applied": True,
                        "event_offset": position,
                    },
                )
                return {"method": "/compact", "before_images": before, "after_images": None}
        if owner.process.returncode is not None:
            raise RuntimeError("Native process exited during compaction")
        await asyncio.sleep(0.1)


def bind_reply_schema(data, owner, check):
    """Bind the reply schema to the current turn's request, or to the current turn Kimi merged into its summary."""
    if check["kind"] == "auxiliary":
        if not bind_compacted_current(data, owner):
            return False
        if not check["system_prompt"]:
            raise ValueError(MISSING_SYSTEM_PROMPT)
        check.update(kind="decision", current_turn=True)
    elif check["kind"] == "decision":
        verify_current_parts(owner, _last_user_message(data))
    if check["kind"] != "decision" or not supports_structured_decision(owner.settings):
        return False
    data["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "robot_decision", "strict": True, "schema": owner.current_turn["schema"]},
    }
    return True


def schema_binding(owner):
    return "response_format" if supports_structured_decision(owner.settings) else "none"
