"""HTTP that carries a model credential: it follows no redirect, and loopback relays check their secret route."""

from __future__ import annotations

import hmac
from urllib.request import HTTPRedirectHandler, build_opener

# The Anthropic Messages API version that Studio's own requests and the Claude relay send.
ANTHROPIC_VERSION = "2023-06-01"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = build_opener(_NoRedirect())


def api_root(base_url):
    """A provider endpoint without its trailing slash or ``/v1``; each API path brings its own version."""
    return base_url.rstrip("/").removesuffix("/v1")


def open_without_redirects(request, timeout):
    """Open ``request``; a redirect comes back as its ``HTTPError``, so the credential never reaches another URL."""
    return _OPENER.open(request, timeout=timeout)


def relay_route(path, secret):
    """The route after a relay's ``/<secret>/`` prefix, query kept; None unless the path starts with the secret."""
    parts = path.split("/", 2)
    if len(parts) != 3 or parts[0] or not parts[1].isascii() or not hmac.compare_digest(parts[1], secret):
        return None
    return "/" + parts[2]
