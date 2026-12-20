"""Native conversation adapter: the system prompt once, then one native user turn per decision.

No robot commands or task-private state live here.
"""

import base64
import binascii
from copy import deepcopy

from embodied_studio.models.session.context import NATIVE, message_texts, receive

# The embedded images a native policy turn may carry, by data-URL prefix.
IMAGE_TYPES = {
    "data:image/png;base64,": "image/png",
    "data:image/jpeg;base64,": "image/jpeg",
    "data:image/webp;base64,": "image/webp",
}


def native_delta(messages, *, first):
    """The system prompt (first decision only) and the one user message of a native delta.

    The first delta is the system message and one user message; each later one is the model's own replies
    and exactly one user message.
    """
    if first:
        if [m.get("role") for m in messages] != ["system", "user"]:
            raise ValueError("A native session starts with one system message and one user message")
        system = messages[0].get("content")
        if not isinstance(system, str) or not system.strip():
            raise ValueError("The native system prompt must be non-empty text")
        return system, messages[1]
    *replies, user = messages
    if user.get("role") != "user" or any(m.get("role") != "assistant" for m in replies):
        raise ValueError("Each native decision appends model replies and exactly one user message")
    return None, user


def turn_items(content, *, references):
    """One native user turn: text and image items in order; reference blocks expand only with ``references``.

    Returns the items and whether a reference block was expanded.
    """
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    if not isinstance(parts, list) or not parts:
        raise ValueError("A native user message needs text or image parts")
    items, expanded = [], False
    for part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "reference_images" and isinstance(part.get("parts"), list):
            if references:
                nested = turn_items(part["parts"], references=False)
                items += nested[0]
                expanded = True
        elif kind == "text" and isinstance(part.get("text"), str):
            items.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            url = (part.get("image_url") or {}).get("url")
            if not isinstance(url, str) or not url.startswith(tuple(IMAGE_TYPES)):
                raise ValueError("Native policy accepts embedded PNG, JPEG or WebP images only")
            try:
                base64.b64decode(url.partition(",")[2], validate=True)
            except binascii.Error:
                raise ValueError("Native policy image is not valid base64") from None
            items.append({"type": "image", "url": url})
        else:
            raise ValueError("Unsupported native policy content")
    if not any(item["type"] == "text" and item["text"] for item in items):
        raise ValueError("A native user turn needs text")
    return items, expanded


def new_receipt(settings, system_prompt):
    return {
        "schema": "embodied-studio-model-receipt",
        "client": None,
        "client_version": None,
        "model": settings["model"],
        "effort": settings["effort"],
        "connection": settings.get("connection"),
        "system_prompt_characters": len(system_prompt),
        "reply_schema_binding": None,
        "image_threshold": None,
        "request_checks": None,
        "decisions": 0,
        "requests": {
            kind: {"count": 0, "system_prompt": 0, "current_turn": 0}
            for kind in ("decision", "checkpoint", "auxiliary")
        },
        "declared_tools": [],
        "max_request_images": 0,
        "compactions": [],
        "rate_limit_wait_seconds": 0.0,
    }


def add_to_receipt(receipt, checks, decision):
    """Fold one decision's native checks into the session receipt."""
    for key in ("client", "client_version", "image_threshold", "request_checks", "reply_schema_binding"):
        if checks.get(key) is not None:
            receipt[key] = checks[key]
    for request in checks.get("requests", []):
        counts = receipt["requests"][request["kind"]]
        counts["count"] += 1
        counts["system_prompt"] += bool(request.get("system_prompt"))
        counts["current_turn"] += bool(request.get("current_turn"))
        if type(request.get("images")) is int:
            receipt["max_request_images"] = max(receipt["max_request_images"], request["images"])
        tools = request.get("tools", [])
        # None: a request Studio did not relay may have carried tools nobody saw.
        if tools is None or receipt["declared_tools"] is None:
            receipt["declared_tools"] = None
        else:
            receipt["declared_tools"] = sorted(set(receipt["declared_tools"]) | set(tools))
    receipt["compactions"] += [{**compaction, "turn": decision} for compaction in checks.get("compactions", [])]
    receipt["rate_limit_wait_seconds"] = round(
        receipt["rate_limit_wait_seconds"] + checks.get("rate_limit_wait_seconds", 0.0), 3
    )
    receipt["decisions"] = decision


class NativeConversationMixin:
    def _complete_native(self, messages, schema):
        from embodied_studio.models.session.recovery import durable_json

        self._native_request_started = False
        if self._native_poisoned:
            raise ValueError("Native pending outcome requires resolution before another decision")
        packet = receive(messages, self._native_cursor, self._native_sent)
        first = packet["before"]["messages"] == 0
        system, user = native_delta(packet["messages"], first=first)
        if first:
            self._system_prompt, self._reply_schema = system, deepcopy(schema)
            self._receipt = new_receipt(self.settings, system)
        elif schema != self._reply_schema:
            raise ValueError("The reply schema is fixed for a native session")
        # Task reference images go with the first turn, and again once a compaction may have removed them.
        compactions = len(self._receipt["compactions"])
        references = first or compactions != self._reference_compactions
        contents, expanded = turn_items(user["content"], references=references)
        after_compaction = None if references else turn_items(user["content"], references=True)
        if after_compaction is not None and not after_compaction[1]:
            after_compaction = None
        self._start_session()
        directory = self.workspace / f"call-{self.calls:04d}"
        directory.mkdir()
        audit = {
            "mode": NATIVE,
            "cursor_before": packet["before"],
            "cursor_after": packet["after"],
            "new_messages": len(packet["messages"]),
            "system_prompt_sent": first,
            "items": [
                {"type": "text", "characters": len(item["text"])}
                if item["type"] == "text"
                else {"type": "image", "bytes": len(base64.b64decode(item["url"].partition(",")[2]))}
                for item in contents
            ],
            "reference_images": "expanded" if expanded else "dropped" if after_compaction else "none",
            "full_trace_modified": False,
        }
        durable_json(directory / "context-input.json", audit)
        try:
            self._native_request_started = True
            record = self._decide_once(
                contents, schema, directory, after_compaction=after_compaction and after_compaction[0]
            )
        except BaseException as error:
            from embodied_studio.models.session.failure import TransientInferenceError

            if not isinstance(error, TransientInferenceError):
                self._native_poisoned = True
            raise
        self.calls += 1
        self._native_cursor = dict(packet["after"])
        self.sent = self._native_cursor["messages"]
        if isinstance(messages, list):
            # A local caller sends its whole history each time; the next delta checks it against this text.
            self._native_sent = message_texts(messages)
        checks = record.get("native_checks", {})
        add_to_receipt(self._receipt, checks, self.calls)
        if expanded or checks.get("references_after_compaction"):
            self._reference_compactions = len(self._receipt["compactions"])
        if checks.get("references_after_compaction"):
            audit["reference_images"] = "expanded_after_compaction"
            durable_json(directory / "context-input.json", audit)
        record["input_history"] = {
            "mode": NATIVE,
            "fresh_inference_context": False,
            "message_count": self.sent,
            "cursor": dict(self._native_cursor),
            "thread_id": self.session.persistent_thread_id,
            "completed_turn_id": record["turn_id"],
            "model_decision_index": self.calls,
            "context": audit,
        }
        record["receipt"] = deepcopy(self._receipt)
        durable_json(directory / "decision.json", record)
        durable_json(self.workspace / "receipt.json", self._receipt)
        return {"inference": record, "id": record["turn_id"], "model": record["model"], "reply": record["reply"]}
