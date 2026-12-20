"""Per-request image limits of a connection's models, and endpoint refusals read the same way.

How many images one request may carry depends on the service behind a connection, not only on the
model family: GPT takes 100 on Amazon Bedrock and 50 through a gateway to Azure OpenAI. The lowest
known limit applies: the family's, the connection's own setting, or the one measured when the model
was verified or learned when the endpoint refused a request. A refusal is explained in Studio's own
words for every client; the provider's text is never kept.
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request

from embodied_studio.models.agents.runtime import AgentProtocolError
from embodied_studio.models.authenticated_http import ANTHROPIC_VERSION, api_root, open_without_redirects

# Refusals that name the limit, most specific first.
_NAMED_LIMIT = (
    re.compile(r"maximum number of images \((\d+)\)", re.I),
    re.compile(r"too many images(?: and documents)?:\s*\d+\s*\+\s*\d+\s*>\s*(\d+)", re.I),
    re.compile(r"(?:at most|up to|maximum of|no more than|limit of)\s+(\d+)\s+images", re.I),
    re.compile(r"more than (\d+) images", re.I),
    re.compile(r"image[^.\n]{0,60}?(?:supports|allows|accepts) (?:at most|up to) (\d+)", re.I),
    re.compile(r"number of images[^.\n]{0,40}?(?:limit|maximum)(?: of| is)?\s+(\d+)", re.I),
    re.compile(r"too many images\D{0,20}?(\d+)", re.I),
)
_IMAGE_COUNT = re.compile(r"too many images|number of images|image count", re.I)
_PAYLOAD = re.compile(
    r"(?:request|payload|entity|body) (?:is )?too large|exceeds the maximum (?:request|payload) size", re.I
)
_CONTEXT = re.compile(
    r"context (?:length|window)|maximum context|prompt is too long|input is too long|too many tokens", re.I
)
_PARAMETER = re.compile(
    r"UnsupportedParamsError|does not support parameters?|unsupported parameter|unrecognized request argument", re.I
)
# Refusals that mean "fewer images" while a limit is measured.
TOO_MANY = ("image_count", "payload_size", "context_length")


class EndpointRejection(AgentProtocolError):
    """An endpoint refused a request for a reason Studio explains; ``rejection`` keeps its kind and limit."""

    def __init__(self, message, rejection):
        super().__init__(message)
        self.rejection = rejection


def read_rejection(text, status=None):
    """What a refusal says: its kind and any image limit it names, or None for another failure."""
    if status is not None and status < 400:
        return None
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", "replace")
    if not isinstance(text, str):
        return None
    for pattern in _NAMED_LIMIT:
        match = pattern.search(text)
        if match and int(match.group(1)) > 0:
            return {"kind": "image_count", "limit": int(match.group(1))}
    if _IMAGE_COUNT.search(text):
        return {"kind": "image_count", "limit": None}
    if status == 413 or _PAYLOAD.search(text):
        return {"kind": "payload_size", "limit": None}
    if _CONTEXT.search(text):
        return {"kind": "context_length", "limit": None}
    if _PARAMETER.search(text):
        return {"kind": "parameter", "limit": None}
    return None


def error_text(error):
    """The text of a client's error object, for reading a refusal; it is never stored."""
    if isinstance(error, dict):
        return "\n".join(value for key in ("message", "additionalDetails") if isinstance(value := error.get(key), str))
    return error if isinstance(error, str) else ""


def explain(rejection, *, images=None, recorded=False):
    """Studio's wording of a refusal, the same for every client."""
    kind, limit = rejection["kind"], rejection.get("limit")
    if kind == "image_count" and limit is not None:
        later = "; later sessions on this connection compact before reaching it" if recorded else ""
        return f"The endpoint accepts at most {limit} images per request{later}"
    if kind == "image_count":
        sent = f"{images} images" if images else "this many images"
        return (
            f"The endpoint refused {sent} in one request; Verify model measures its limit, "
            "or set the connection's image limit per request"
        )
    if kind == "payload_size":
        return "The endpoint refused the request size; lower the image threshold or the connection's image limit"
    if kind == "context_length":
        return "The request exceeds the endpoint's context window; lower the image threshold"
    return "The endpoint refused a parameter that the client sent for this model"


def refused(connection, model, family, rejection, *, images=None):
    """Keep the limit a refusal names for this connection's model; return the error to raise."""
    recorded = False
    if rejection["kind"] == "image_count" and rejection.get("limit") and connection and isinstance(model, str):
        from embodied_studio.models.connections import ConnectionStore

        try:
            ConnectionStore().record_image_limit(
                connection, model, family=family, images=rejection["limit"], source="refused"
            )
            recorded = True
        except (OSError, ValueError):
            pass  # A read-only host still explains the refusal.
    return EndpointRejection(explain(rejection, images=images, recorded=recorded), rejection)


def _tiny_image():
    from PIL import Image

    capture = BytesIO()
    Image.new("RGB", (16, 16), (56, 119, 173)).save(capture, format="PNG")
    return base64.b64encode(capture.getvalue()).decode("ascii")


def _sender(connection, family, model):
    """A function sending one request with ``n`` tiny images in the family client's own API, if Studio can."""
    from embodied_studio.models.connections import ENDPOINT_PROVIDERS, connection_secret

    provider = connection.get("provider")
    if provider not in ENDPOINT_PROVIDERS:
        return None  # Bedrock and ChatGPT keep the family limits measured on them.
    root = api_root(connection["base_url"])
    key = connection_secret(connection)
    image = _tiny_image()
    prompt = "Reply with the number of images."
    if family in ("gpt", "grok"):
        url, headers = root + "/v1/responses", {"Authorization": "Bearer " + key}

        def body(n):
            parts = [{"type": "input_image", "image_url": "data:image/png;base64," + image}] * n
            content = [{"type": "input_text", "text": prompt}, *parts]
            return {"model": model, "max_output_tokens": 16, "input": [{"role": "user", "content": content}]}
    elif family == "kimi":
        url, headers = root + "/v1/chat/completions", {"Authorization": "Bearer " + key}

        def body(n):
            parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}}] * n
            content = [{"type": "text", "text": prompt}, *parts]
            return {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": content}]}
    elif family == "claude":
        url, headers = root + "/v1/messages", {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}

        def body(n):
            parts = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}}] * n
            content = [{"type": "text", "text": prompt}, *parts]
            return {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": content}]}
    elif family == "gemini":
        url = root + f"/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": key} if provider == "google" else {"Authorization": "Bearer " + key}

        def body(n):
            parts = [{"text": prompt}, *[{"inlineData": {"mimeType": "image/png", "data": image}}] * n]
            return {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"maxOutputTokens": 16}}
    else:
        return None

    def send(n):
        data = json.dumps(body(n)).encode()
        request = Request(url, data=data, headers={**headers, "Content-Type": "application/json"}, method="POST")
        try:
            with open_without_redirects(request, timeout=120) as response:
                response.read()
            return True
        except HTTPError as error:
            with error:
                rejection = read_rejection(error.read(), error.code)
            return rejection if rejection and rejection["kind"] in TOO_MANY else None
        except (URLError, OSError, ValueError):
            return None

    return send


def measure_image_limit(connection, family, model, ceiling):
    """The most images one request to ``model`` takes, up to ``ceiling``, found with tiny images.

    Most routes take the family's limit, so this is usually one request. None when the route is not
    measured here, or a request fails for another reason (credential, rate limit, outage).
    """
    send = _sender(connection, family, model) if ceiling else None
    if send is None:
        return None
    outcome = send(ceiling)
    if outcome is True or outcome is None:
        return ceiling if outcome else None
    named = outcome.get("limit")
    if named and named < ceiling and send(named) is True:
        return named
    low, high = 1, ceiling - 1  # The verified decision already sent an image.
    while low < high:
        middle = (low + high + 1) // 2
        outcome = send(middle)
        if outcome is None:
            return None
        low, high = (middle, high) if outcome is True else (low, middle - 1)
    return low
