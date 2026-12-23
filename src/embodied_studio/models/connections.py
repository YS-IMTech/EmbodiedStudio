"""Model connections shared by CLI, Studio and model services.

Only connection identifiers enter task/evaluation configuration. Connections
are either discovered on the host (official API keys in the environment, an AWS
credential source with a region) or created explicitly. ChatGPT sign-in runs
on Codex, whichever runtime authoring uses; it keeps tokens in a private
per-connection directory outside task assets. A compatible endpoint names the
client family that uses it. Model verification results stay in the same private
directory, without credentials, and apply only while the connection keeps its
definition.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading

from embodied_studio.json_files import write_json
from embodied_studio.resources.paths import runtime_root

OFFICIAL_PRESETS = {
    "gpt": {
        "provider": "openai",
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "auth_type": "bearer",
    },
    "claude": {
        "provider": "anthropic",
        "label": "Anthropic",
        "base_url": "https://api.anthropic.com",
        "env_key": "ANTHROPIC_API_KEY",
        "auth_type": "anthropic-api-key",
    },
    "gemini": {
        "provider": "google",
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com",
        "env_key": "GEMINI_API_KEY",
        "auth_type": "google-api-key",
    },
    "kimi": {
        "provider": "moonshot",
        "label": "Moonshot AI",
        "base_url": "https://api.moonshot.ai/v1",
        "env_key": "MOONSHOT_API_KEY",
        "auth_type": "bearer",
    },
    "grok": {
        "provider": "xai",
        "label": "xAI",
        "base_url": "https://api.x.ai/v1",
        "env_key": "XAI_API_KEY",
        "auth_type": "bearer",
    },
}
OFFICIAL_PROVIDERS = frozenset(p["provider"] for p in OFFICIAL_PRESETS.values())
# Providers reached with an API key at a base URL: the official APIs and compatible endpoints.
ENDPOINT_PROVIDERS = OFFICIAL_PROVIDERS | {"openai-compatible"}
PROVIDERS = ("amazon-bedrock", "chatgpt", "openai-compatible", *sorted(OFFICIAL_PROVIDERS))
# The route of a new connection that names none.
DEFAULT_PROVIDER = "chatgpt"
# The system credential storage service that holds saved API keys.
KEYRING_SERVICE = "Embodied Studio"
# An AWS region name such as us-east-1.
AWS_REGION = r"[a-z]{2,8}(?:-[a-z0-9]+)+-[0-9]+"
# Static AWS credentials in the environment; an explicitly selected AWS profile never loses to them.
AWS_CREDENTIALS = ("AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")


def connection_presets():
    return [{"id": family, **value} for family, value in OFFICIAL_PRESETS.items()]


def _system_keyring():
    try:
        import keyring

        backend = keyring.get_keyring()
    except Exception:
        raise ValueError("System credential storage is unavailable; use an environment variable reference") from None
    if not type(backend).__module__.startswith(
        (
            "keyring.backends.macOS",
            "keyring.backends.SecretService",
            "keyring.backends.kwallet",
            "keyring.backends.Windows",
        )
    ):
        raise ValueError("System credential storage is unavailable; use an environment variable reference")
    return backend


def connection_secret(connection):
    """Resolve a credential on the inference host; never include its value in errors."""
    if connection.get("credential_store") == "system":
        try:
            value = _system_keyring().get_password(KEYRING_SERVICE, connection["id"])
        except Exception:
            raise ValueError("Cannot read the selected connection from system credential storage") from None
    else:
        value = os.environ.get(connection.get("env_key", ""))
    if not value:
        raise ValueError("Credential is missing on the inference host; configure the connection's credential reference")
    if any(ch in value for ch in "\r\n"):
        raise ValueError("The selected credential contains an invalid line break")
    return value


NO_CONNECTION = (
    "Select a model connection; `embodied-studio models connections list` shows the connections available on this host"
)
_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")


def connection_region(connection, environment):
    """A connection's AWS region: its own, else AWS_REGION, else AWS_DEFAULT_REGION in ``environment``; or None."""
    return connection.get("region") or environment.get("AWS_REGION") or environment.get("AWS_DEFAULT_REGION")


def connection_label(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 80:
        raise ValueError("Provide a connection label up to 80 characters")
    return value.strip()


def validate_identity(connection=None, provider=None):
    if connection is not None and (not isinstance(connection, str) or not _ID.fullmatch(connection)):
        raise ValueError("Use a connection name containing lowercase letters, digits, - or _")
    if provider is not None and provider not in PROVIDERS:
        raise ValueError("Choose a supported API, Bedrock or ChatGPT connection")
    if provider == "chatgpt" and connection is None:
        raise ValueError("Select a saved ChatGPT account connection")
    if provider in ENDPOINT_PROVIDERS and connection is None:
        raise ValueError("Select a saved connection for this provider")


def known_provider(settings):
    """The route when this host knows it: explicit, or a local connection's; None for a remote model host."""
    validate_identity(settings.get("connection"), settings.get("provider"))
    if settings.get("provider") is not None:
        return settings["provider"]
    if settings.get("connection") is not None and "endpoint" not in settings:
        return ConnectionStore().get(settings["connection"])["provider"]
    return None


def provider_for(settings):
    """The route of the selected connection; no route is assumed."""
    validate_identity(settings.get("connection"), settings.get("provider"))
    if settings.get("provider") is not None:
        return settings["provider"]
    if settings.get("connection") is not None:
        return ConnectionStore().get(settings["connection"])["provider"]
    raise ValueError(NO_CONNECTION)


def validate_compatible_connection(value):
    from urllib.parse import urlsplit

    base = value.get("base_url")
    if not isinstance(base, str):
        raise ValueError("Compatible provider requires an explicit HTTPS base URL")
    url = urlsplit(base)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or any(c.isspace() for c in value["base_url"])
    ):
        raise ValueError("Compatible provider requires an explicit HTTPS base URL without credentials")
    secret = value.get("env_key")
    if not isinstance(secret, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]{0,99}", secret):
        raise ValueError("Compatible provider requires a secret environment variable name")
    limit = value.get("native_image_limit")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("native_image_limit must be a positive number of images")
    if "model_family" in value or value.get("provider") == "openai-compatible":
        from embodied_studio.models.providers.selection import COMPATIBLE_ENDPOINT_FAMILIES

        if (
            value.get("provider") != "openai-compatible"
            or value.get("model_family") not in COMPATIBLE_ENDPOINT_FAMILIES
        ):
            raise ValueError(
                "Choose the client family of the compatible endpoint: " + ", ".join(COMPATIBLE_ENDPOINT_FAMILIES)
            )


def connection_family(connection, model=None):
    """The client family a connection determines, or None where each model names its own.

    Official APIs and ChatGPT determine one family; a compatible endpoint names the family chosen
    when it was created; Amazon Bedrock models belong to the family of their provider.
    """
    from embodied_studio.models.providers.registry import route_family

    if connection.get("provider") == "openai-compatible":
        return connection.get("model_family")
    return route_family(connection.get("provider"), model)


# Connection fields that name a connection: where requests go and which credential reference they use.
# Recorded checks keep these values and are compared with them as they are.
_IDENTITY_FIELDS = (
    "id",
    "provider",
    "base_url",
    "env_key",
    "auth_type",
    "preset",
    "region",
    "aws_profile",
    "credential_store",
    "model_family",
    "discovered",
)
# The fields a connection shows: its identity, its display label and its image limit.
_PUBLIC_FIELDS = (*_IDENTITY_FIELDS, "label", "native_image_limit")
# The optional fields of a new connection, beside its id, label, provider, AWS profile and region.
_CREATE_OPTIONS = ("base_url", "env_key", "native_image_limit", "preset", "api_key", "model_family")
MODEL_CHECKS = "model-checks.json"
# Where a recorded per-model limit comes from: a measurement at qualification, or a refusal.
LIMIT_SOURCES = ("measured", "refused")
# The recorded per-model limits: images per request and image bytes per request.
LIMIT_FIELDS = ("images", "image_bytes")
_CHECKS_LOCK = threading.Lock()


def recorded_qualification(settings):
    """The qualification a local selection runs under: the client release that passed it and when, the images
    the client kept through its compaction and the model's limits; None where this host records none."""
    if settings.get("connection") is None or "endpoint" in settings or not isinstance(settings.get("model"), str):
        return None
    try:
        store = ConnectionStore()
        check = store.checks_for(store.resolve(settings)).get(settings["model"])
    except (OSError, ValueError):
        return None
    fields = ("client", "checked_at", "kept_after_compaction", *(field + "_limit" for field in LIMIT_FIELDS))
    return {key: check[key] for key in fields if check.get(key) is not None} if check else None


def connection_identity(connection):
    """A connection's public definition; it never includes a credential value."""
    return {key: connection.get(key) for key in _IDENTITY_FIELDS}


class ConnectionStore:
    def __init__(self, root=None):
        self.root = Path(
            root
            or os.environ.get(
                "EMBODIED_STUDIO_CONNECTIONS",
                str(runtime_root() / "connections"),
            )
        ).absolute()

    def directory(self):
        if self.root != self.root.resolve():
            raise ValueError("Connections directory must not contain symlinks")
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.root.chmod(0o700)
        return self.root

    def _label_path(self, identity):
        path = self.root / identity / "display-name"
        if path != path.resolve():
            raise ValueError("Invalid connection label path")
        return path

    def _display_label(self, identity, original):
        try:
            return self._label_path(identity).read_text(encoding="utf-8")
        except FileNotFoundError:
            return original

    def rename(self, identity, label):
        if identity is None:
            raise ValueError("Provide a connection id")
        label = connection_label(label)
        self.get(identity)
        self.directory()
        path = self._label_path(identity)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_text(label, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return self.get(identity)

    def get(self, identity):
        if identity is None:
            raise ValueError(NO_CONNECTION)
        validate_identity(identity)
        from embodied_studio.models.connection_discovery import discovered_connection, discovered_ids

        if identity in discovered_ids():
            value = discovered_connection(identity)
            if value is None:
                raise ValueError(
                    f"No credential for the {identity} connection was found on this host; "
                    "set it in the environment of the inference host"
                )
            return {
                **value,
                "label": self._display_label(identity, value["label"]),
                "enabled": self.is_enabled(identity),
            }
        path = self.root / identity / "connection.json"
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Invalid connection directory")
        if not path.is_file():
            raise ValueError("Unknown model connection; create it on this inference host first")
        value = json.loads(path.read_text())
        validate_identity(value.get("id"), value.get("provider"))
        if value.get("id") != identity:
            raise ValueError("Connection identity mismatch")
        if value["provider"] in OFFICIAL_PROVIDERS:
            preset = OFFICIAL_PRESETS.get(value.get("preset"))
            if not preset or any(value.get(k) != preset[k] for k in ("provider", "base_url", "auth_type")):
                raise ValueError("Saved official connection is inconsistent with its API preset")
            validate_compatible_connection(value)
        elif value["provider"] == "openai-compatible" or "base_url" in value:
            validate_compatible_connection(value)
        value["label"] = self._display_label(identity, value["label"])
        return {**{key: value[key] for key in _PUBLIC_FIELDS if key in value}, "enabled": self.is_enabled(identity)}

    def is_enabled(self, identity):
        validate_identity(identity)
        path = self.root / identity / "disabled"
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Invalid connection state path")
        return not path.exists()

    def set_enabled(self, identity, enabled):
        self.get(identity)
        directory = self.directory() / identity
        directory.mkdir(mode=0o700, exist_ok=True)
        path = directory / "disabled"
        if enabled:
            path.unlink(missing_ok=True)
        else:
            path.touch(mode=0o600)
        return self.get(identity)

    def list(self):
        from embodied_studio.models.connection_discovery import discovered_connections

        found = [
            {
                **value,
                "label": self._display_label(value["id"], value["label"]),
                "enabled": self.is_enabled(value["id"]),
            }
            for value in discovered_connections()
        ]
        return [*found, *[self.get(path.parent.name) for path in sorted(self.root.glob("*/connection.json"))]]

    def create(
        self,
        identity,
        label,
        provider=DEFAULT_PROVIDER,
        aws_profile=None,
        region=None,
        *,
        base_url=None,
        env_key=None,
        native_image_limit=None,
        preset=None,
        api_key=None,
        model_family=None,
    ):
        if identity is None:
            raise ValueError("Provide a connection id")
        official = None
        if preset is not None:
            if not isinstance(preset, str) or preset not in OFFICIAL_PRESETS:
                raise ValueError("Choose an official API preset")
            official = OFFICIAL_PRESETS[preset]
            if base_url is not None and base_url != official["base_url"]:
                raise ValueError("Use the official endpoint or create a custom connection")
            provider = official["provider"]
            base_url = official["base_url"]
            env_key = env_key or official["env_key"]
        elif provider in OFFICIAL_PROVIDERS:
            raise ValueError("Create official API connections using a preset")
        if api_key is not None and (
            official is None
            or not isinstance(api_key, str)
            or not api_key.strip()
            or any(ch in api_key for ch in "\r\n")
        ):
            raise ValueError("Provide a valid official API key or use a credential reference")
        validate_identity(identity, provider)
        from embodied_studio.models.connection_discovery import discovered_ids

        if identity in discovered_ids():
            raise ValueError("This identifier is reserved for a discovered connection; choose another")
        label = connection_label(label)
        if aws_profile is not None and (
            provider != "amazon-bedrock"
            or not isinstance(aws_profile, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", aws_profile)
        ):
            raise ValueError("Provide an AWS profile name, not credentials")
        if region is not None and (
            provider != "amazon-bedrock" or not isinstance(region, str) or not re.fullmatch(AWS_REGION, region)
        ):
            raise ValueError("Provide an AWS region name")
        value = {"id": identity, "label": label, "provider": provider}
        value.update({k: v for k, v in {"aws_profile": aws_profile, "region": region}.items() if v})
        compatible = {"base_url": base_url, "env_key": env_key, "native_image_limit": native_image_limit}
        if official is not None:
            value.update(compatible, preset=preset, auth_type=official["auth_type"])
            validate_compatible_connection(value)
            if api_key is not None:
                value["credential_store"] = "system"
        elif provider == "openai-compatible" or (
            provider == "amazon-bedrock" and any(v is not None for v in compatible.values())
        ):
            value.update(compatible)
            if provider == "openai-compatible":
                from embodied_studio.models.providers.selection import COMPATIBLE_ENDPOINT_FAMILIES

                if model_family is None:
                    raise ValueError(
                        "Choose the client family that uses this compatible endpoint: "
                        + ", ".join(COMPATIBLE_ENDPOINT_FAMILIES)
                    )
                value["model_family"] = model_family
            validate_compatible_connection(value)
        elif any(v is not None for v in compatible.values()):
            raise ValueError("Compatible-provider fields require openai-compatible")
        if model_family is not None and value.get("model_family") != model_family:
            raise ValueError("Only a compatible endpoint names a client family; other connections determine it")
        directory = self.directory() / identity
        directory.mkdir(mode=0o700)
        backend = None
        stored = False
        try:
            if api_key is not None:
                try:
                    backend = _system_keyring()
                    backend.set_password(KEYRING_SERVICE, identity, api_key)
                    stored = True
                except Exception:
                    raise ValueError(
                        "Cannot save the key in system credential storage; use a credential reference"
                    ) from None
            write_json(directory / "connection.json", value, durable=True, private=True)
        except BaseException:
            if stored:
                from contextlib import suppress

                with suppress(Exception):
                    backend.delete_password(KEYRING_SERVICE, identity)
            (directory / "connection.json").unlink(missing_ok=True)
            directory.rmdir()
            raise
        return value

    def resolve(self, settings):
        value = self.get(settings.get("connection"))
        if value["provider"] != provider_for(settings):
            raise ValueError("Connection/provider mismatch; refresh the connection selection")
        if not value["enabled"]:
            raise ValueError("This model connection is disabled; connect it before use")
        return value

    def home(self, identity, backend):
        """Private agent-runtime state for one connection (for example a signed-in account)."""
        self.get(identity)
        directory = self.directory() / identity / "agent-state" / backend
        if directory != directory.resolve():
            raise ValueError("Account state must not contain symlinks")
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        directory.chmod(0o700)
        return directory

    def _checks_path(self, identity):
        path = self.root / identity / MODEL_CHECKS
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Model verification records must stay inside the connection directory")
        return path

    def checks_for(self, connection):
        """Qualification results recorded for this resolved connection definition.

        Per model: its family, whether it takes image input, the client release whose qualification passed
        and the Thinking levels it passed with, the releases that passed earlier, the images the client kept
        through the qualification's compaction, and the model's limits (images and image bytes per request).
        """
        try:
            value = json.loads(self._checks_path(connection["id"]).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if (
            not isinstance(value, dict)
            or value.get("schema_version") != 1
            or value.get("connection") != connection_identity(connection)
            or not isinstance(value.get("models"), dict)
        ):
            # Another definition under the same id: earlier results describe a different route.
            return {}
        checks = {}
        for model, entry in value["models"].items():
            if not isinstance(entry, dict):
                continue
            efforts = entry.get("verified_efforts")
            if not (
                isinstance(model, str)
                and isinstance(entry.get("model_family"), str)
                and isinstance(efforts, list)
                and all(isinstance(e, str) for e in efforts)
                and type(entry.get("image_input")) is bool
            ):
                continue
            check = {key: entry.get(key) for key in ("model_family", "verified_efforts", "image_input", "checked_at")}
            client = entry.get("client")
            if isinstance(client, dict) and all(isinstance(client.get(k), str) for k in ("name", "version")):
                check["client"] = {"name": client["name"], "version": client["version"]}
            passed = entry.get("passed")
            if isinstance(passed, dict):
                check["passed"] = {k: v for k, v in passed.items() if isinstance(k, str) and isinstance(v, str)}
            if type(entry.get("kept_after_compaction")) is int:
                check["kept_after_compaction"] = entry["kept_after_compaction"]
            for field in LIMIT_FIELDS:
                limit = entry.get(field + "_limit")
                if (
                    isinstance(limit, dict)
                    and type(limit.get(field)) is int
                    and limit[field] > 0
                    and limit.get("source") in LIMIT_SOURCES
                    and type(limit.get("at_least", False)) is bool
                ):
                    check[field + "_limit"] = {
                        k: limit.get(k) for k in (field, "source", "at_least", "client_version", "recorded_at")
                    }
            checks[model] = check
        return checks

    def record_model_check(
        self, identity, model, *, family, effort=None, image_input=True, client_version=None, kept=None
    ):
        """Record one qualification: ``effort`` passed with ``client_version``, or the model takes no image input.

        Thinking levels that passed with another client release no longer count; the releases that passed
        stay listed, so that a failing release can name the last one that passed.
        """
        connection = self.get(identity)
        if not isinstance(model, str) or not model or not isinstance(family, str):
            raise ValueError("Record a verified model ID and its client family")
        with _CHECKS_LOCK:
            checks = self.checks_for(connection)
            entry = checks.get(model)
            if entry is None or entry["model_family"] != family:
                entry = {"model_family": family, "verified_efforts": [], "image_input": True}
            checked_at = datetime.now(UTC).isoformat()
            if image_input is False:
                entry = {**entry, "verified_efforts": [], "image_input": False}
            else:
                same = (entry.get("client") or {}).get("version") == client_version
                efforts = [e for e in entry["verified_efforts"] if e != effort] if same else []
                entry = {
                    **entry,
                    "image_input": True,
                    "verified_efforts": [*efforts, effort] if effort is not None else efforts,
                }
                if client_version is not None:
                    from embodied_studio.models.client_settings import client_name

                    entry["client"] = {"name": client_name(family), "version": client_version}
                    entry["passed"] = {**entry.get("passed", {}), client_version: checked_at}
                if kept is not None:
                    entry["kept_after_compaction"] = kept
            entry["checked_at"] = checked_at
            checks[model] = entry
            self._save_checks(identity, connection, checks)
        return entry

    def record_limits(self, identity, model, *, family, source, at_least=False, client_version=None, **limits):
        """Keep a model's limits, ``images`` and ``image_bytes`` per request: measured at qualification, or shown
        by a refusal.

        A measurement replaces the earlier value; a refusal only lowers it and stays with the client release
        that measured it.
        """
        if not isinstance(model, str) or not model or not limits or set(limits) - set(LIMIT_FIELDS):
            raise ValueError("Record a model ID and its images or image bytes per request")
        if any(type(value) is not int or value < 1 for value in limits.values()):
            raise ValueError("A limit is a positive whole number")
        if source not in LIMIT_SOURCES:
            raise ValueError("A limit is measured or refused")
        connection = self.get(identity)
        with _CHECKS_LOCK:
            checks = self.checks_for(connection)
            entry = checks.get(model)
            if entry is None or entry["model_family"] != family:
                entry = {"model_family": family, "verified_efforts": [], "image_input": True}
            recorded_at = datetime.now(UTC).isoformat()
            for field, value in limits.items():
                known = entry.get(field + "_limit") or {}
                if source == "refused" and known.get(field) is not None and known[field] <= value:
                    continue
                entry = {
                    **entry,
                    field + "_limit": {
                        field: value,
                        "source": source,
                        "at_least": at_least and source == "measured",
                        "client_version": known.get("client_version") if source == "refused" else client_version,
                        "recorded_at": recorded_at,
                    },
                }
            checks[model] = entry
            self._save_checks(identity, connection, checks)
        return entry

    def forget_limits(self, identity, model):
        """Drop a model's recorded limits, so that qualification measures them again unhindered."""
        connection = self.get(identity)
        with _CHECKS_LOCK:
            checks = self.checks_for(connection)
            entry = checks.get(model)
            if entry is None or not any(field + "_limit" in entry for field in LIMIT_FIELDS):
                return
            checks[model] = {key: value for key, value in entry.items() if not key.endswith("_limit")}
            self._save_checks(identity, connection, checks)

    def _save_checks(self, identity, connection, checks):
        directory = self.directory() / identity
        directory.mkdir(mode=0o700, exist_ok=True)
        path = self._checks_path(identity)
        document = {"schema_version": 1, "connection": connection_identity(connection), "models": checks}
        write_json(path, document, durable=True, private=True)

    def clear_model_checks(self, identity):
        """Forget all verification results, for example after the account behind a connection changes."""
        validate_identity(identity)
        with _CHECKS_LOCK:
            self._checks_path(identity).unlink(missing_ok=True)


class ConnectionManager:
    """Connection operations for CLI and Studio on one background loop.

    ChatGPT sign-in, sign-out and account status run on Codex, whichever runtime
    authoring uses; browser or device authorization stays alive on this loop until it completes.
    """

    def __init__(self, executable, store=None):
        from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_backend

        self.store = store or ConnectionStore()
        self.backend = agent_backend(ACCOUNT_BACKEND)
        self.accounts = self.backend.accounts(executable, self.store)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="model-login")
        self.thread.start()

    def call(self, operation, payload=None):
        return asyncio.run_coroutine_threadsafe(self._call(operation, payload or {}), self.loop).result(90)

    def models(self, identity):
        return asyncio.run_coroutine_threadsafe(self.accounts.models(identity), self.loop).result(90)

    async def _call(self, operation, payload):
        if operation == "list":
            return {
                "connections": self.store.list(),
                "presets": connection_presets(),
                "imports": self.backend.login_imports(),
            }
        if operation == "create":
            if set(payload) - {"id", "label", "provider", "aws_profile", "region", *_CREATE_OPTIONS}:
                raise ValueError("Unknown connection field")
            return self.store.create(
                payload.get("id"),
                payload.get("label"),
                payload.get("provider", DEFAULT_PROVIDER),
                payload.get("aws_profile"),
                payload.get("region"),
                **{k: payload.get(k) for k in _CREATE_OPTIONS},
            )
        if operation == "rename":
            if set(payload) != {"id", "label"}:
                raise ValueError("Renaming requires only the connection id and label")
            return self.store.rename(payload["id"], payload["label"])
        if operation == "import_login":
            if set(payload) - {"id", "label", "confirmed"} or payload.get("confirmed") is not True:
                raise ValueError("Importing a local sign-in requires the user's explicit confirmation")
            imported = self.backend.import_login(self.store, payload.get("id"), label=payload.get("label"))
            self.store.clear_model_checks(imported["id"])
            return imported
        if set(payload) - {"id", "method"}:
            raise ValueError("Unknown account action field")
        identity = payload.get("id")
        value = self.store.get(identity)
        signs_in = self.backend.owns_sign_in(value["provider"])
        # Refreshing, disconnecting or changing the account makes earlier verification results stale.
        if operation == "refresh_models":
            self.store.clear_model_checks(identity)
            self.backend.invalidate_catalog(self.store, identity)
            return {"state": "catalog_invalidated"}
        if operation == "enable":
            if signs_in:
                raise ValueError("Use Sign in to reconnect this account")
            value = self.store.set_enabled(identity, True)
            return {**value, "state": "server_credentials", "verified": False}
        if operation == "disable":
            await self.accounts.stop(identity)
            if signs_in and value["enabled"]:
                await self.accounts.sign_out(identity)
            self.backend.invalidate_catalog(self.store, identity)
            self.store.clear_model_checks(identity)
            value = self.store.set_enabled(identity, False)
            return {**value, "state": "disabled", "verified": False}
        if operation == "login":
            if not signs_in:
                raise ValueError("This provider uses the inference host's configured credentials")
            self.store.clear_model_checks(identity)
            return await self.accounts.login(identity, payload.get("method", "device"))
        if operation not in ("status", "cancel", "logout"):
            raise ValueError("Unknown connection action")
        if operation == "cancel":
            return await self.accounts.cancel(identity)
        if not value["enabled"]:
            return {**value, "state": "disabled", "verified": False}
        if operation == "logout":
            self.store.clear_model_checks(identity)
        if not signs_in:
            if operation == "logout":
                value = self.store.set_enabled(identity, False)
                return {**value, "state": "disabled", "verified": False}
            return {**value, "state": "server_credentials", "verified": False}
        if operation == "logout":
            return await self.accounts.sign_out(identity)
        return {**value, **await self.accounts.status(identity)}

    def close(self):
        async def shutdown():
            await self.accounts.close()
            pending = asyncio.all_tasks(self.loop) - {asyncio.current_task()}
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
        if not self.thread.is_alive():
            self.loop.close()


def _confirm_import(found, identity):
    print(
        f"Copy the {found['label']} from {found['location']} into the private state of connection "
        f"'{identity}'? Tokens are copied, never printed. [y/N] ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    return sys.stdin.readline().strip().lower() in ("y", "yes")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="embodied-studio models connections",
        description="Create, sign in to and manage model connections",
        epilog=__doc__,
    )
    parser.add_argument(
        "--agent-executable",
        type=Path,
        help="Agent runtime executable for account sign-in (default: deployment profile or PATH)",
    )
    parser.add_argument(
        "--directory",
        type=Path,
        help="Saved connections directory (default: EMBODIED_STUDIO_CONNECTIONS or runtime/connections)",
    )
    sub = parser.add_subparsers(dest="operation", required=True)

    def add_command(name, summary):
        return sub.add_parser(name, help=summary, description=summary)

    add_command("list", "List saved and discovered connections")
    create = add_command("create", "Save a new model connection; nothing is signed in yet")
    create.add_argument("id", help="Connection ID used by Studio and the CLI")
    create.add_argument("--label", required=True, help="Name shown in Studio")
    create.add_argument(
        "--preset", choices=OFFICIAL_PRESETS, help="Official API preset that sets provider, base URL and key variable"
    )
    create.add_argument(
        "--provider",
        choices=PROVIDERS,
        default=DEFAULT_PROVIDER,
        help="Connection route; use --preset for official APIs (default: chatgpt)",
    )
    create.add_argument("--aws-profile", help="AWS profile name for an Amazon Bedrock connection")
    create.add_argument("--region", help="AWS region for an Amazon Bedrock connection")
    create.add_argument("--base-url", help="HTTPS base URL of a compatible endpoint")
    create.add_argument("--env-key", help="Environment variable that holds the API key")
    create.add_argument(
        "--native-image-limit",
        type=int,
        help="Lower image limit per request for this endpoint (default: the measured one)",
    )
    from embodied_studio.models.client_settings import client_name
    from embodied_studio.models.providers.selection import COMPATIBLE_ENDPOINT_FAMILIES

    create.add_argument(
        "--model-family",
        choices=COMPATIBLE_ENDPOINT_FAMILIES,
        help="Client family that uses a compatible endpoint (required with openai-compatible): "
        + ", ".join(f"{family} ({client_name(family)})" for family in COMPATIBLE_ENDPOINT_FAMILIES),
    )
    imported = add_command("import-login", "Copy this host's existing sign-in into a connection after confirming")
    imported.add_argument(
        "id",
        nargs="?",
        default="chatgpt",
        help="Connection that receives the sign-in; created if missing (default: chatgpt)",
    )
    imported.add_argument("--label", help="Name shown in Studio for a new connection")
    imported.add_argument("--yes", action="store_true", help="Confirm the copy without an interactive prompt")
    for operation, summary in (
        ("login", "Sign in an account connection and wait until it finishes"),
        ("status", "Show a connection's sign-in or credential state"),
        ("logout", "Sign out an account connection, or disable a credential one"),
        ("cancel", "Cancel a pending sign-in"),
        ("models", "List the models a connection offers"),
        ("enable", "Enable a disabled connection that uses host credentials"),
        ("disable", "Disable a connection and sign out its account"),
        ("refresh-models", "Clear a connection's cached model list and model verification results"),
    ):
        command = add_command(operation, summary)
        command.add_argument("id", help="Connection ID")
        if operation == "login":
            command.add_argument(
                "--method",
                choices=("device", "browser"),
                default="device",
                help="Sign-in method: a device code or a browser page (default: device)",
            )
    args = parser.parse_args(argv)
    from embodied_studio.cli.arguments import ERROR_PREFIX
    from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_executable

    manager = ConnectionManager(
        agent_executable(args.agent_executable, backend=ACCOUNT_BACKEND), ConnectionStore(args.directory)
    )
    try:
        payload = {
            k: v
            for k, v in vars(args).items()
            if k not in ("agent_executable", "directory", "operation", "yes") and v is not None
        }
        if args.operation == "import-login":
            found = manager.backend.login_imports()
            if not found:
                raise SystemExit(ERROR_PREFIX + "no existing sign-in was found on this host")
            if not (args.yes or _confirm_import(found[0], args.id)):
                raise SystemExit(ERROR_PREFIX + "import cancelled; nothing was copied")
            result = manager.call("import_login", {**payload, "confirmed": True})
        elif args.operation == "models" and not manager.backend.owns_sign_in(manager.store.get(args.id)["provider"]):
            # Only account connections list through the sign-in runtime; every other route lists its own catalogue.
            from embodied_studio.models.service.catalog import connection_capabilities

            result = connection_capabilities(
                args.id, store=manager.store, verify=False, workspace=runtime_root() / "model-catalog"
            )
        elif args.operation == "models":
            result = manager.models(args.id)
        else:
            # CLI names are hyphenated; the connection API that Studio also calls keeps refresh_models.
            result = manager.call({"refresh-models": "refresh_models"}.get(args.operation, args.operation), payload)
        print(json.dumps(result, indent=2), flush=True)
        if args.operation == "login":
            import time

            print("Waiting for the sign-in to finish; press Ctrl+C to cancel it.", file=sys.stderr, flush=True)
            try:
                while result.get("state") in ("pending", "signed_out"):
                    time.sleep(2)
                    result = manager.call("status", {"id": args.id})
            except KeyboardInterrupt:
                print(json.dumps(manager.call("cancel", {"id": args.id}), indent=2), flush=True)
                raise SystemExit(130) from None
            print(json.dumps(result, indent=2))
    finally:
        manager.close()
