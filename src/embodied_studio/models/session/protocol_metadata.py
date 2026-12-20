"""Bounded model-protocol metadata, without response text or provider messages."""

from __future__ import annotations

import json
import re

from jsonschema import ValidationError, validate

ERROR_CODES = frozenset(
    name.casefold()
    for name in (
        "ContextWindowExceeded",
        "UsageLimitExceeded",
        "HttpConnectionFailed",
        "ResponseStreamConnectionFailed",
        "ResponseStreamDisconnected",
        "ResponseStreamLost",
        "ResponseTooManyFailedAttempts",
        "BadRequest",
        "Unauthorized",
        "InternalServerError",
        "SandboxError",
        "Other",
    )
)
ERROR_SIGNALS = {
    "rate_limit": r"throttl|rate.?limit|too many requests",
    "quota": r"quota|usage limit",
    "credential_expired": r"(?:credential|token).{0,50}expir|expired.{0,50}(?:credential|token)",
    "unauthorized": r"unauthori[sz]ed|access.?denied|forbidden",
    "context_limit": r"context.{0,50}(?:exceed|limit)|maximum.{0,50}(?:context|tokens)",
    "image_limit": r"too many images|(?:image|images).{0,70}(?:exceed|limit|maximum|at "
    r"most)|(?:maximum|at most|up to).{0,40}images",
    "timeout": r"timed? ?out|timeout",
    "connection": r"connection|connectivity",
    "stream": r"\bstream",
    "invalid_request": r"invalid.{0,30}(?:request|input|schema)|validationexception",
    "unavailable": r"unavailable|overload|capacity",
    "incomplete_response": r"incomplete|missing.{0,30}(?:response|output)",
    "turn_limit": r"too many.{0,30}turn|turn.{0,30}limit",
}


def error_metadata(error):
    """Allowlisted categories only; never serialize an arbitrary error object."""
    if not isinstance(error, dict):
        return {"present": error is not None}
    result = {"present": True}
    # Bedrock can map provider failures to `other`. Retain only fixed labels
    # inferred from its prose, never the prose or arbitrary matched values.
    text = "\n".join(value for key in ("message", "additionalDetails") if isinstance(value := error.get(key), str))
    result["signals"] = [name for name, pattern in ERROR_SIGNALS.items() if re.search(pattern, text, re.IGNORECASE)]
    result["message_length"] = len(text)
    status = re.search(r"\b(?:HTTP(?: status)?|status(?: code)?)[ :=]+([45][0-9]{2})\b", text, re.IGNORECASE)
    if status:
        result["http_status"] = int(status.group(1))
    info = error.get("codexErrorInfo")
    if isinstance(info, str):
        result["category"] = info.casefold() if info.casefold() in ERROR_CODES else "unknown"
    elif isinstance(info, dict):
        result["category"] = "unknown"
        for key, value in info.items():
            if key.casefold() in ERROR_CODES:
                result["category"] = key.casefold()
                if isinstance(value, dict):
                    status = value.get("httpStatusCode")
                    if type(status) is int and 100 <= status <= 599:
                        result["http_status"] = status
                break
    code = error.get("code")
    if type(code) is int and -32768 <= code <= 32767:
        result["rpc_code"] = code
    return result


def parse_decision(text, schema):
    def reject_constant(unused):
        raise ValueError("Non-finite JSON")

    value = json.loads(text, parse_constant=reject_constant)
    validate(value, schema)
    return value


def message_metadata(item, schema):
    phase = item.get("phase")
    result = {"phase": phase if phase in (None, "commentary", "final_answer") else "unknown"}
    text = item.get("text")
    result["text_present"] = isinstance(text, str)
    if isinstance(text, str):
        result.update(text_length=len(text))
        try:
            value = parse_decision(text, schema)
            result["validation"] = "valid_object" if isinstance(value, dict) else "not_object"
        except (ValueError, TypeError):
            result["validation"] = "invalid_json"
        except ValidationError:
            result["validation"] = "invalid_schema"
    return result
