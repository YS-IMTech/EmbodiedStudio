"""Agent client versions this release runs, from ``configs/agent-clients.json``.

A session checks its family's client before it starts: a version outside the verified range stops with the
command that installs a supported one, instead of failing in the middle of an evaluation.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess

from embodied_studio.models.client_settings import UnsupportedClient


@lru_cache(maxsize=1)
def verified_clients():
    from embodied_studio.resources.paths import resource_root

    return json.loads((resource_root() / "configs/agent-clients.json").read_text(encoding="utf-8"))["clients"]


def client_name(family):
    """The name of ``family``'s agent client, as configs/agent-clients.json gives it."""
    return verified_clients()[family]["client"]


def client_info():
    """How Studio introduces itself to an agent client: its package name and version."""
    from embodied_studio import __version__

    return {"name": "embodied_studio", "version": __version__}


def version_tuple(text):
    found = re.search(r"\b(\d+)\.(\d+)\.(\d+)\b", text or "")
    return tuple(int(part) for part in found.groups()) if found else None


def supported_range(family):
    entry = verified_clients()[family]
    return version_tuple(entry["minimum"]), version_tuple(entry["maximum"])


def install_hint(family):
    entry = verified_clients()[family]
    if entry["install"] == "npm":
        return f'npm install -g "{entry["package"]}@>={entry["minimum"]} <={entry["maximum"]}"'
    if entry["install"] == "download":
        return (
            f"the {entry['member']} binary of your platform's archive in configs/agent-clients.json, "
            f"on PATH as {entry['command']}"
        )
    return "bash scripts/install_studio.sh"


def require_version(family, reported):
    """Refuse a reported version outside the family's verified range, and return the version.

    A client that reports none is left to run, unless the release pins one version of it.
    """
    version = version_tuple(reported)
    low, high = supported_range(family)
    if version is None and low != high:
        return None
    if version is None or not low <= version <= high:
        entry = verified_clients()[family]
        found = "reports no version" if version is None else ".".join(map(str, version)) + " is not supported"
        raise UnsupportedClient(
            f"{entry['client']} {found}; this release runs {entry['minimum']} to {entry['maximum']}. "
            f"Install one with: {install_hint(family)}"
        )
    return ".".join(map(str, version))


def require_command_version(family, executable):
    """Check ``executable --version`` and return the version; a custom command is checked only for a pinned client."""
    entry = verified_clients()[family]
    if Path(executable).name != entry["command"] and entry["minimum"] != entry["maximum"]:
        return None
    try:
        reported = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        reported = ""
    return require_version(family, reported)
