"""Normalize native Claude meters without billing cached input twice."""

from __future__ import annotations


def canonical_model(model):
    return model.split(".anthropic.", 1)[-1].removeprefix("anthropic.")


def message_usage(raw):
    """Partial HTTP stream usage; an absent counter remains unknown."""
    result = {}
    names = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    if all(type(raw.get(key)) is int and raw[key] >= 0 for key in names):
        result["input_tokens"] = sum(raw[key] for key in names)
        result["cached_input_tokens"] = raw["cache_read_input_tokens"]
        result["cache_creation_input_tokens"] = raw["cache_creation_input_tokens"]
    if type(raw.get("output_tokens")) is int and raw["output_tokens"] >= 0:
        result["output_tokens"] = raw["output_tokens"]
    details = raw.get("output_tokens_details") or {}
    thinking = details.get("thinking_tokens") if isinstance(details, dict) else None
    if type(thinking) is int and 0 <= thinking <= result.get("output_tokens", -1):
        result["reasoning_tokens"] = thinking
    return result
