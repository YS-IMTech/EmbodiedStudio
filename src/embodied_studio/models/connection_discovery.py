"""Model connections found on this host, without saving any credential.

An official API key in the process environment shows that provider's
connection under a fixed identifier, and an AWS credential source with a region
shows ``bedrock``. Discovery reads only variable names, profile names and
region settings; key values stay where the operator put them and nothing is
written to disk. Compatible endpoints and named Bedrock profiles are still
created explicitly.
"""

from __future__ import annotations

import configparser
import os
from pathlib import Path
import re

from embodied_studio.models.connections import AWS_REGION, OFFICIAL_PRESETS

AWS_CONNECTION = "bedrock"
# Profile settings that let the AWS default chain resolve credentials without a network call here.
_PROFILE_SOURCES = (
    "aws_access_key_id",
    "credential_process",
    "sso_session",
    "sso_start_url",
    "role_arn",
    "credential_source",
    "web_identity_token_file",
    "login_session",
)


def official_connection_ids():
    return tuple(preset["provider"] for preset in OFFICIAL_PRESETS.values())


def discovered_ids():
    """Identifiers reserved for discovered connections."""
    return (*official_connection_ids(), AWS_CONNECTION)


def _profile_sections(path, *, config):
    parser = configparser.RawConfigParser()
    try:
        parser.read(path, encoding="utf-8")
    except (OSError, configparser.Error):
        return {}
    sections = {}
    for name in parser.sections():
        profile = name[len("profile ") :] if config and name.startswith("profile ") else name
        sections[profile.strip()] = dict(parser.items(name))
    return sections


def aws_files():
    """The AWS shared credentials and config files that the Bedrock route reads."""
    home = Path.home()
    return (
        Path(os.environ.get("AWS_SHARED_CREDENTIALS_FILE") or home / ".aws" / "credentials"),
        Path(os.environ.get("AWS_CONFIG_FILE") or home / ".aws" / "config"),
    )


def aws_route():
    """``{"region": ...}`` when an AWS credential source and region are configured, else None."""
    credential_file, config_file = aws_files()
    credentials = _profile_sections(credential_file, config=False)
    config = _profile_sections(config_file, config=True)
    profile = os.environ.get("AWS_PROFILE") or "default"
    settings = {**config.get(profile, {}), **credentials.get(profile, {})}
    source = bool(os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"))
    source |= bool(os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE"))
    source |= any(settings.get(key) for key in _PROFILE_SOURCES)
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or settings.get("region")
    if not source or not isinstance(region, str) or not re.fullmatch(AWS_REGION, region.strip()):
        return None
    return {"region": region.strip()}


def discovered_connections():
    """Connections usable on this host right now, in a stable order."""
    result = []
    for family, preset in OFFICIAL_PRESETS.items():
        if str(os.environ.get(preset["env_key"], "")).strip():
            result.append(
                {
                    "id": preset["provider"],
                    "label": preset["label"] + " API",
                    "provider": preset["provider"],
                    "base_url": preset["base_url"],
                    "env_key": preset["env_key"],
                    "auth_type": preset["auth_type"],
                    "preset": family,
                    "discovered": True,
                }
            )
    route = aws_route()
    if route is not None:
        result.append(
            {"id": AWS_CONNECTION, "label": "Amazon Bedrock", "provider": "amazon-bedrock", **route, "discovered": True}
        )
    return result


def discovered_connection(identity):
    return next((value for value in discovered_connections() if value["id"] == identity), None)
