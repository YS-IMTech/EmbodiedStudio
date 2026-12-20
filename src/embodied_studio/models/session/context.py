"""Append-only model transport, independent of the immutable execution trace, and the checks of its requests."""

import base64
import binascii
from copy import deepcopy

from embodied_studio.json_files import json_text

NATIVE = "native_session"
# A conversation boundary: the deltas (turns) and the messages sent so far.
EMPTY = {"turns": 0, "messages": 0}
# A turn whose model requests fail their check is an infrastructure failure, never a policy outcome.
CHECK_FAILED = "Model request check failed (infrastructure): "
MISSING_SYSTEM_PROMPT = "The native request lacks the exact system prompt"


def advance(cursor, messages):
    """The boundary after one more delta of ``messages``."""
    return {"turns": cursor["turns"] + 1, "messages": cursor["messages"] + len(messages)}


def message_texts(messages):
    """The canonical text of each message, as the history check compares what was already sent."""
    return [json_text(message, canonical=True, ensure_ascii=False) for message in messages]


def delta(messages, cursor=None, sent=()):
    """Check that the history before the boundary is the text already ``sent``, then transport only the suffix."""
    cursor = cursor or EMPTY
    if not isinstance(messages, list) or len(messages) < cursor["messages"]:
        raise ValueError("Native conversation history was shortened")
    if message_texts(messages[: cursor["messages"]]) != list(sent):
        raise ValueError("Native conversation history was modified")
    suffix = deepcopy(messages[cursor["messages"] :])
    if not suffix:
        raise ValueError("A new native decision needs new observation or feedback")
    return {"schema": NATIVE, "before": dict(cursor), "after": advance(cursor, suffix), "messages": suffix}


def receive(value, cursor=None, sent=()):
    cursor = cursor or EMPTY
    if isinstance(value, list):
        value = delta(value, cursor, sent)
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "before", "after", "messages"}
        or value["schema"] != NATIVE
        or value["before"] != cursor
        or not isinstance(value["messages"], list)
        or not value["messages"]
        or any(
            not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool")
            for m in value["messages"]
        )
        or advance(cursor, value["messages"]) != value["after"]
    ):
        raise ValueError("Native delta does not match the owned conversation boundary")
    return value


def turn_signature(items):
    """The texts and decoded image bytes of one native user turn, in order, as the request checks expect them."""
    texts, images = [], []
    for item in items:
        if item["type"] == "text":
            texts.append(item["text"])
        else:
            images.append(_image_bytes(item["url"].partition(";base64,")[2]))
    return {"texts": [text for text in texts if text], "images": images}


def _image_bytes(data):
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, TypeError, ValueError):
        return None


def _parts(content):
    """``(kind, value)`` of one message's content: ``("text", text)`` or ``("image", bytes or None)``."""
    if isinstance(content, str):
        return [("text", content)]
    result = []
    for part in content if isinstance(content, list) else ():
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in (None, "text", "input_text") and isinstance(part.get("text"), str):
            if not part.get("thought"):
                result.append(("text", part["text"]))
        elif kind in ("image_url", "input_image"):
            url = part.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            data = url.partition(";base64,")[2] if isinstance(url, str) and url.startswith("data:") else None
            result.append(("image", _image_bytes(data)))
        elif kind == "image":
            source = part.get("source") if isinstance(part.get("source"), dict) else {}
            result.append(("image", _image_bytes(source.get("data") if source.get("type") == "base64" else None)))
        elif isinstance(part.get("inlineData", part.get("inline_data")), dict):
            result.append(("image", _image_bytes(part.get("inlineData", part.get("inline_data")).get("data"))))
    return result


def _tool_names(tools):
    names = []
    for tool in tools if isinstance(tools, list) else ():
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get("functionDeclarations"), list):
            names += [entry.get("name") for entry in tool["functionDeclarations"] if isinstance(entry, dict)]
        elif isinstance(tool.get("function"), dict):
            names.append(tool["function"].get("name"))
        else:
            names.append(tool.get("name") or tool.get("type") or next(iter(tool), None))
    return [str(name) for name in names if name]


def request_view(data):
    """System texts, messages and declared tool names of one native model request.

    One reader serves every client wire by its fields: ``instructions``/``input`` (Responses),
    ``system``/``messages`` (Messages), system-role ``messages`` (Chat Completions) and
    ``systemInstruction``/``contents`` (generateContent).
    """
    system, messages = [], []
    if "contents" in data or "systemInstruction" in data:
        instruction = data.get("systemInstruction") or {}
        system = [value for kind, value in _parts(instruction.get("parts")) if kind == "text"]
        for item in data.get("contents") or []:
            if isinstance(item, dict):
                role = "assistant" if item.get("role") == "model" else item.get("role", "user")
                messages.append((role, _parts(item.get("parts"))))
    else:
        if isinstance(data.get("instructions"), str) and data["instructions"]:
            system.append(data["instructions"])
        if data.get("system") is not None:
            system += [value for kind, value in _parts(data["system"]) if kind == "text"]
        items = data.get("input") if isinstance(data.get("input"), list) else data.get("messages")
        for item in items if isinstance(items, list) else ():
            if not isinstance(item, dict) or item.get("type") not in (None, "message"):
                continue
            parts = _parts(item.get("content"))
            if item.get("role") in ("system", "developer"):
                system += [value for kind, value in parts if kind == "text"]
            else:
                messages.append((item.get("role"), parts))
    images = sum(kind == "image" for _, parts in messages for kind, _ in parts)
    return {"system": system, "messages": messages, "images": images, "tools": _tool_names(data.get("tools"))}


def _reminder(parts):
    texts = [value.strip() for kind, value in parts if kind == "text"]
    return (
        bool(texts)
        and all(kind == "text" for kind, _ in parts)
        and all(text.startswith("<system-reminder>") and text.endswith("</system-reminder>") for text in texts)
    )


def without_trailing_notes(view, notes):
    """``view`` without the text-only user messages after the turn that are client notes or reminders, or None.

    A note is a message whose first text starts with one of ``notes``. Messages are left out only while each is a
    note or a reminder, and only when a note is among them; they hold no images, so the view's image count stays.
    """
    messages = list(view["messages"])
    noted = False
    while messages and messages[-1][0] == "user":
        parts = messages[-1][1]
        texts = [value.strip() for kind, value in parts if kind == "text"]
        note = bool(texts) and len(texts) == len(parts) and texts[0].startswith(notes)
        if not (note or _reminder(parts)):
            break
        noted = noted or note
        messages.pop()
    return {**view, "messages": messages} if noted else None


class RequestCheckFailed(ValueError):
    """A request of the current turn without its system prompt or the complete turn; relays never forward it."""

    def __init__(self, check):
        super().__init__(check["failure"])
        self.check = check


def check_request(view, prompt, turn):
    """Classify one native request against the registered current turn and check it.

    The request answering the turn is the one whose last user message (client reminders aside) carries the
    turn's first text. It must carry the exact system prompt and the complete turn: every text in order and
    the turn's images last. Other requests (titles, summaries) are auxiliary: recorded, never failed here.
    Returns the record entry; ``failure`` names what a turn request lacks.
    """
    entry = {
        "kind": "auxiliary",
        "system_prompt": bool(prompt) and any(prompt in text for text in view["system"]),
        "images": view["images"],
        "tools": view["tools"],
    }
    user = next((parts for role, parts in reversed(view["messages"]) if role == "user" and not _reminder(parts)), None)
    text = "".join(value for kind, value in user or () if kind == "text")
    if turn is None or user is None or not turn["texts"] or turn["texts"][0] not in text:
        return entry
    position, complete = 0, True
    for value in turn["texts"]:
        found = text.find(value, position)
        if found < 0:
            complete = False
            break
        position = found + len(value)
    images = [value for kind, value in user if kind == "image"]
    expected = turn["images"]
    complete = complete and images[len(images) - len(expected) :] == expected
    entry.update(kind=turn["kind"], current_turn=complete)
    if not entry["system_prompt"]:
        entry["failure"] = MISSING_SYSTEM_PROMPT
    elif not complete:
        entry["failure"] = "The native request does not carry the complete current turn"
    return entry
