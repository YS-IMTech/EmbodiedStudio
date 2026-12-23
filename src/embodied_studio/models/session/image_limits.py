"""Per-request image limits of a connection's models, measured through their clients, and refusals read the same way.

How many images one request may carry, and how many image bytes, depends on the service behind a
connection and on the model, not on the model family. Qualification measures both through the family's
own client, counted where the Studio relay forwards the requests: the count with small images and the
bytes with camera frames encoded as an evaluation encodes them. Probing stops at the same ceilings on
every route; a route that refuses nothing up to a ceiling takes at least that much. The lowest known
value applies (see ``compaction.route_limits``). A refusal is explained in Studio's own words for every
client; the provider's text is never kept.
"""

from __future__ import annotations

import base64
from io import BytesIO
import re

from embodied_studio.models.agents.runtime import AgentProtocolError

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
    r"(?:request|payload|entity|body|message)[ _](?:is )?too[ _]large"
    r"|exceeds the maximum (?:allowed |request |payload |message )?size"
    r"|(?:request|payload|message) size exceeds|media (?:inputs )?exceeds?|media budget",
    re.I,
)
_CONTEXT = re.compile(
    r"context (?:length|window|token budget)|maximum context|prompt is too long|input is too long|too many tokens",
    re.I,
)
_PARAMETER = re.compile(
    r"UnsupportedParamsError|does not support parameters?|unsupported parameter|unrecognized request argument", re.I
)
# Refusals that mean "fewer images" while a limit is measured.
TOO_MANY = ("image_count", "payload_size", "context_length")
# The ceilings of a measurement, the same for every route: images per request, and image bytes per request.
PROBE_IMAGES = 600
PROBE_IMAGE_BYTES = 64 * 1024 * 1024
# The largest request a Studio relay or client pipe carries: a measurement's image bytes and room for its text.
REQUEST_BODY_LIMIT = PROBE_IMAGE_BYTES + 32 * 1024 * 1024
# The size of the images a count measurement sends: some clients drop smaller images.
PROBE_IMAGE_SIDE = 64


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
        later = "; later sessions on this connection compact before reaching it" if recorded else ""
        return f"The endpoint refused the size of the request's images{later}"
    if kind == "context_length":
        return "The request exceeds the endpoint's context window; lower the image threshold"
    return "The endpoint refused a parameter that the client sent for this model"


def refused(connection, model, family, rejection, *, images=None, image_bytes=None):
    """Keep the lower limit a refusal shows for this connection's model; return the error to raise.

    A refused image count keeps the limit the refusal names; a refused size keeps the refused request's
    image bytes as a bound the next requests stay below.
    """
    from embodied_studio.models.connections import ConnectionStore

    recorded = False
    limits = {}
    if rejection["kind"] == "image_count" and rejection.get("limit"):
        limits["images"] = rejection["limit"]
    elif rejection["kind"] == "payload_size" and type(image_bytes) is int and image_bytes > 1:
        limits["image_bytes"] = image_bytes - 1
    if limits and connection and isinstance(model, str):
        try:
            ConnectionStore().record_limits(connection, model, family=family, source="refused", **limits)
            recorded = True
        except (OSError, ValueError):
            pass  # A read-only host still explains the refusal.
    return EndpointRejection(explain(rejection, images=images, recorded=recorded), rejection)


def probe_image(index=0):
    """A small image data URI for measuring a route's image count; each ``index`` below 1,024 has its own colour."""
    from PIL import Image

    capture = BytesIO()
    colour = (index % 256, (119 + 37 * (index // 256)) % 256, 173)
    Image.new("RGB", (PROBE_IMAGE_SIDE, PROBE_IMAGE_SIDE), colour).save(capture, format="PNG")
    return "data:image/png;base64," + base64.b64encode(capture.getvalue()).decode("ascii")


def probe_frame(seed):
    """A camera frame for measuring a route's image bytes: a lit scene with texture and sensor noise, at the
    default camera resolution and encoded as an evaluation encodes its camera images."""
    import numpy as np

    from embodied_studio.policies.decisions.prompt import jpeg_data_uri

    random = np.random.default_rng(seed)
    height, width = 480, 640
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    scene = np.stack([90 + 60 * np.sin(x / 97 + seed), 110 + 50 * np.cos(y / 71), 130 + 40 * np.sin((x + y) / 53)], -1)
    for _ in range(12):
        top, left = random.integers(0, height - 60), random.integers(0, width - 60)
        scene[top : top + random.integers(30, 160), left : left + random.integers(30, 200)] = random.integers(0, 255, 3)
    scene += random.normal(0, 9, scene.shape)
    return jpeg_data_uri(np.clip(scene, 0, 255).astype(np.uint8))


def data_uri_bytes(uri):
    """The base64 bytes of an image data URI: the image bytes a request carries for it."""
    return len(uri) - uri.index(",") - 1 if isinstance(uri, str) and "," in uri else 0


def request_images(value):
    """The images of a request in any client wire and their base64 bytes: image parts with a data URL or inline
    base64 data, wherever the request holds them; data URLs inside text are not images."""
    if isinstance(value, list):
        counts = [request_images(item) for item in value]
        return sum(count for count, _ in counts), sum(size for _, size in counts)
    if isinstance(value, dict):
        if "inlineData" in value or "inline_data" in value:
            inline = value.get("inlineData", value.get("inline_data"))
            return 1, len(inline.get("data") or "") if isinstance(inline, dict) else 0
        if value.get("type") in ("image_url", "image", "input_image"):
            url = value.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            source = value.get("source") if isinstance(value.get("source"), dict) else {}
            return 1, data_uri_bytes(url) if isinstance(url, str) else len(source.get("data") or "")
        return request_images(list(value.values()))
    return 0, 0


def measure_limit(send, ceiling, *, named=True):
    """The largest ``n`` up to ``ceiling`` that ``send(n)`` accepts, and whether the route takes at least that.

    ``send(n)`` returns True when the route accepted a request of size ``n``, a refusal (``read_rejection``)
    when it turned the request down for its size, or None when the request failed for another reason
    (credential, rate limit, outage); the measurement then has no result. With ``named``, an image count a
    refusal names is tried first. A route that accepts ``ceiling``, or refuses only for its context window,
    takes at least the result. Returns ``(n, at_least)``, or None.
    """
    outcome = send(ceiling)
    if outcome is None:
        return None
    if outcome is True:
        return ceiling, True
    kinds = {outcome["kind"]}
    limit = outcome.get("limit")
    if named and limit and limit < ceiling:
        outcome = send(limit)
        if outcome is None:
            return None
        if outcome is True:
            return limit, False
        kinds.add(outcome["kind"])
        ceiling = limit
    low, high = 0, ceiling - 1
    while low < high:
        middle = (low + high + 1) // 2
        outcome = send(middle)
        if outcome is None:
            return None
        if outcome is True:
            low = middle
        else:
            high = middle - 1
            kinds.add(outcome["kind"])
    return (low, kinds == {"context_length"}) if low else None
