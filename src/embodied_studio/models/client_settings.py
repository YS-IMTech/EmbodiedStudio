"""Native client settings of the evaluated model, shared by every model family.

``client`` holds host-local locations (``executable``, ``command``, ``python``,
``sdk_path``), which never leave the model host, and family tuning ``options``,
which are part of the public service settings. The family adapter decides which
of these it uses.
"""

from __future__ import annotations

from copy import deepcopy

LOCAL_FIELDS = ("executable", "command", "python", "sdk_path")
# Shown when a family that runs a native client finds none, e.g. in a shell without scripts/activate.sh.
MISSING_CLIENT = (
    "The required native model client is missing on the inference host: "
    "activate the installation first (source scripts/activate.sh) or set client.executable"
)
OPTION_NAMES = {
    "capacity",
    "http_timeout",
    "context_window",
    "reasoning_passthrough",
    "litellm_timeout",
    "reserved_context_size",
    "inference_idle_timeout_seconds",
}


class UnsupportedClient(ValueError):
    """The installed native client is a version this release does not run; the message says which one it needs."""


def client(settings: dict) -> dict:
    value = settings.get("client")
    return value if isinstance(value, dict) else {}


def client_executable(settings: dict):
    return client(settings).get("executable")


def client_command(settings: dict):
    return client(settings).get("command")


def client_options(settings: dict) -> dict:
    value = client(settings).get("options")
    return value if isinstance(value, dict) else {}


def client_option(settings: dict, name: str, default=None):
    return client_options(settings).get(name, default)


def with_client(settings: dict, **fields) -> dict:
    """Return settings with the given client fields replaced; ``None`` removes a field."""
    result = dict(settings)
    value = deepcopy(client(settings))
    for key, item in fields.items():
        if item is None:
            value.pop(key, None)
        else:
            value[key] = item
    if value:
        result["client"] = value
    else:
        result.pop("client", None)
    return result


def remote_client(settings: dict) -> dict:
    """Settings for a remote model service: host-local client locations stay on that host."""
    return with_client(settings, **{field: None for field in LOCAL_FIELDS})


def validate_client(settings: dict) -> dict:
    """Check the shape only; the family adapter validates values on the model host."""
    if "client" not in settings:
        return settings
    value = settings["client"]
    if not isinstance(value, dict) or set(value) - {*LOCAL_FIELDS, "options"}:
        raise ValueError("client accepts executable, command, python, sdk_path and options")
    for key in ("executable", "python", "sdk_path"):
        if key in value and value[key] is not None and (not isinstance(value[key], str) or not value[key].strip()):
            raise ValueError(f"client.{key} must be a nonempty path or null")
    command = value.get("command")
    if command is not None and (
        not isinstance(command, list) or not command or any(not isinstance(item, str) or not item for item in command)
    ):
        raise ValueError("client.command must be a nonempty argv list")
    options = value.get("options", {})
    if not isinstance(options, dict) or set(options) - OPTION_NAMES:
        raise ValueError("client.options accepts: " + ", ".join(sorted(OPTION_NAMES)))
    return {**settings, "client": deepcopy(value)}


def public_client(settings: dict) -> dict | None:
    """The part of ``client`` that identifies a model service; host paths are excluded."""
    options = client_options(settings)
    return {"options": deepcopy(options)} if options else None
