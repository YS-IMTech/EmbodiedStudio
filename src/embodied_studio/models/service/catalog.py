"""Read model capabilities from the configured inference host, never a static menu.

A model is selectable when its connection's catalogue lists it; it belongs to the family of
the client that reaches it through that connection. Its Thinking levels come from the vendor's
metadata when that states them, otherwise from the family client's vocabulary. Qualification
(``qualify``) settles the rest for the installed client release: a decision with images at the
chosen Thinking level, a compaction, and the model's image limits measured through the client.
Its result is kept per connection and model and counts only for the release that passed it.
Each model carries one status: ``verified``, ``unverified`` (Not yet verified) or
``no_image_input``; only the last cannot be selected, because policies observe camera images.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
import uuid

from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_backend
from embodied_studio.models.agents.runtime import AgentProtocolError
from embodied_studio.models.client_settings import (
    MISSING_CLIENT,
    ClientCheckFailed,
    UnsupportedClient,
    client_executable,
    client_name,
    with_client,
)
from embodied_studio.models.providers.registry import family_efforts
from embodied_studio.models.providers.selection import ACP_FAMILIES, selection
from embodied_studio.models.session.context import CHECK_FAILED
from embodied_studio.models.session.image_limits import EndpointRejection

VERIFIED = "verified"
UNVERIFIED = "unverified"
NO_IMAGE_INPUT = "no_image_input"
STATUS_LABELS = {VERIFIED: "Verified", UNVERIFIED: "Not yet verified", NO_IMAGE_INPUT: "No image input"}
NO_IMAGE_DETAIL = "This model does not accept image input"
NOT_ON_HOST = "MLLM model is not available on this host"
CREDENTIAL_REJECTED = "The selected API credential was rejected"
INVALID_DIRECTORY = "Provider returned an invalid model directory"
# ``verify`` values: always qualify, never, or only a selection the installed client release has not passed.
AUTO = "auto"
# The model-service protocol: each session opens with the system prompt and each observation carries the reply schema.
PROTOCOL_VERSION = 1
SERVICE_UPDATE = f"Update the model service: this release needs model-service protocol {PROTOCOL_VERSION}"


class ImageInputRejected(ValueError):
    """The verification request established that the model does not accept image input."""


def catalog_entry(models, model):
    """The catalog row of an exact ID, or of a registry selector on this catalog's single route."""
    entry = next((entry for entry in models if entry["model"] == model), None)
    from embodied_studio.models.providers.selection import is_model_selector

    if entry is not None or not is_model_selector(model):
        return entry
    from embodied_studio.models.providers.registry import resolve_model

    try:
        wanted = resolve_model(model).id
    except ValueError:
        return None
    suffix = model.partition("/")[2]
    for row in models:
        try:
            same = resolve_model(row["model"], family=row.get("model_family")).id == wanted
        except ValueError:
            same = row["model"] == suffix
        if same:
            return row
    return None


def validate_selection(models, model, effort, *, compaction=None):
    entry = catalog_entry(models, model)
    if entry is None:
        raise ValueError(f"{NOT_ON_HOST}: {model}")
    status = entry.get("validation_status")
    blocked = status == NO_IMAGE_INPUT or entry.get("image_input") is False
    if status != VERIFIED and blocked:
        raise ValueError(entry.get("validation_detail") or f"{NO_IMAGE_DETAIL}: {model}")
    if effort not in entry["efforts"]:
        raise ValueError(f"Unsupported reasoning effort for {model}: {effort}; choose {', '.join(entry['efforts'])}")

    if compaction is not None:
        from embodied_studio.models.session.compaction import image_threshold, validate_compaction

        validate_compaction(compaction, entry.get("model_family"))
        image_threshold({"compaction": compaction}, entry.get("image_capacity"))


def is_verified(row, effort):
    """Whether the installed client release already passed qualification with this model and Thinking level."""
    return row.get("validation_status") == VERIFIED and effort in (row.get("verified_efforts") or ())


def _vendor_metadata(entry):
    """Image input and Thinking levels a vendor's model entry states; None where it states nothing."""
    declared = entry.get("input_modalities") or entry.get("inputModalities")
    capability = entry.get("capabilities")
    if not isinstance(capability, dict):
        capability = {}
    image_input = capability.get("image_input")
    if isinstance(image_input, dict):
        image_input = image_input.get("supported")
    if isinstance(declared, list):
        image_input = "image" in {str(item).lower() for item in declared}
    if not isinstance(image_input, bool):
        image_input = None
    effort = capability.get("effort")
    if isinstance(effort, dict):
        levels = [
            name
            for name in family_efforts("claude")
            if isinstance(effort.get(name), dict) and effort[name].get("supported") is True
        ]
    else:
        levels = entry.get("reasoning_efforts")
        if not isinstance(levels, list) or not all(isinstance(x, str) for x in levels):
            levels = None
    return image_input, levels or None


def _capability_row(model, family, provider, *, image_input=None, levels=None, display_name=None, detail=None):
    """One catalogue row: vendor-stated Thinking levels, else the family client's vocabulary."""
    from embodied_studio.models.providers.registry import DEFAULT_EFFORT, family_efforts, known_model

    known = known_model(model, provider=provider, family=family)
    efforts = list(levels) if levels else list(family_efforts(family, provider))
    if image_input is False:
        detail = detail or NO_IMAGE_DETAIL
    return {
        "model": model,
        "display_name": known.display_name if known else (display_name or model),
        "model_family": family,
        "efforts": efforts,
        "default_effort": DEFAULT_EFFORT if DEFAULT_EFFORT in efforts else None,
        "reasoning_configurable": len(efforts) > 1,
        "efforts_source": "catalogue" if levels else "family",
        "validation_status": NO_IMAGE_INPUT if image_input is False else UNVERIFIED,
        "validation_detail": detail,
        "image_input": image_input,
    }


async def _discover(settings, workspace):
    from embodied_studio.models.connections import OFFICIAL_PROVIDERS, ConnectionStore, connection_family, provider_for

    if provider_for(settings) in OFFICIAL_PROVIDERS:
        connection = ConnectionStore().resolve(settings)
        return await asyncio.to_thread(_official_catalog, connection)
    from embodied_studio.models.providers.claude import catalog as claude_catalog

    chosen = selection(settings)["model_family"]
    # A compatible endpoint names its client family; Bedrock and ChatGPT follow the selected model.
    compatible = provider_for(settings) == "openai-compatible"
    route = connection_family(ConnectionStore().resolve(settings)) if compatible else None
    family_id = route or chosen
    directory = await asyncio.to_thread(_route_directory, settings)
    if family_id == "claude":
        try:
            models = await claude_catalog.discover(settings, workspace)
        except (OSError, ValueError):
            if not directory["models"]:
                raise
            models = []
        return _merge_route_directory(
            {
                "models": models,
                "catalog": {
                    "source": claude_catalog.SOURCE,
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "access_verified": False,
                },
            },
            directory,
        )
    from embodied_studio.models.clients.acp.session import validate as validate_acp

    if family_id in ACP_FAMILIES:
        if chosen != family_id:
            # Listing only: no model of this family is configured to start its client.
            return _merge_route_directory(
                {
                    "models": [],
                    "catalog": {
                        "source": "route-directory",
                        "access_verified": False,
                        "retrieved_at": datetime.now(UTC).isoformat(),
                    },
                },
                directory,
            )
        validate_acp(settings)
        return _merge_route_directory(_configured_acp_catalog(settings), directory)
    backend = agent_backend(ACCOUNT_BACKEND)
    runtime_family = backend.model_family
    try:
        if not client_executable(settings):
            raise ValueError(MISSING_CLIENT)
        result = await backend.discover_catalog(
            client_executable(settings),
            workspace,
            model=settings["model"],
            effort=settings["effort"],
            connection=settings.get("connection"),
            provider=settings.get("provider"),
        )
        # The agent runtime lists the models of the one family its client runs.
        result["models"] = [{"model_family": runtime_family, **row} for row in result["models"]]
    except (OSError, ValueError, AgentProtocolError) as error:
        if not directory["models"]:
            raise
        result = {
            "models": [],
            "catalog": {
                "source": "route-control-plane",
                "access_verified": False,
                "catalog_unavailable": {runtime_family: type(error).__name__},
            },
        }
    if settings.get("provider", "amazon-bedrock") == "amazon-bedrock" and claude_catalog.configured(settings):
        try:
            result["models"].extend(await claude_catalog.discover(settings, workspace))
            result["catalog"]["additional_source"] = claude_catalog.SOURCE
        except Exception as error:
            # An unavailable optional backend must not remove working GPT models.
            result["catalog"].setdefault("catalog_unavailable", {})["claude"] = type(error).__name__
    return _merge_route_directory(result, directory)


def _configured_acp_catalog(settings):
    """The model configured for a native ACP client, with its family's Thinking vocabulary."""
    row = _capability_row(settings["model"], selection(settings)["model_family"], settings.get("provider"))
    return {
        "models": [row],
        "catalog": {
            "source": "configured-native-cli",
            "access_verified": False,
            "retrieved_at": datetime.now(UTC).isoformat(),
        },
    }


def _route_directory_rows(foundation, profiles):
    """Bedrock directory rows; each model belongs to the family of its ``providerName``."""
    from embodied_studio.models.providers.selection import bedrock_family

    result = {}
    bases = {row["modelId"]: row for row in foundation if isinstance(row, dict) and isinstance(row.get("modelId"), str)}
    options = []
    for model, record in bases.items():
        family = bedrock_family(record.get("providerName"), model)
        # The Claude client calls a profile-only model through one of its inference profiles, listed below.
        if family == "claude" and "ON_DEMAND" not in record.get("inferenceTypesSupported", ["ON_DEMAND"]):
            continue
        options.append((model, record, family))
    for entry in profiles:
        if not isinstance(entry, dict) or entry.get("status") != "ACTIVE":
            continue
        identity = entry.get("inferenceProfileId")
        if not isinstance(identity, str):
            continue
        sources = [
            link.get("modelArn", "").rsplit("/", 1)[-1] for link in entry.get("models", ()) if isinstance(link, dict)
        ]
        base = next((bases[key] for key in sources if key in bases), {})
        # Without its foundation record, the profile's model ARN still names the provider.
        family = bedrock_family(base.get("providerName"), next((s for s in sources if s), identity))
        options.append((identity, base, family))
    for identity, base, family in options:
        if family is None:
            # No agent client exists for this provider.
            continue
        modalities = base.get("inputModalities")
        image_input = "IMAGE" in {str(item).upper() for item in modalities} if isinstance(modalities, list) else None
        result[identity] = _capability_row(
            identity, family, "amazon-bedrock", image_input=image_input, display_name=base.get("modelName")
        )
    return list(result.values())


def _route_directory(settings):
    """The model directory of the selected route (Bedrock's control plane or a compatible endpoint)."""
    import os
    import re

    from embodied_studio.models.connections import AWS_REGION, ConnectionStore, connection_region, provider_for

    provider = provider_for(settings)
    if provider == "openai-compatible":
        return _compatible_directory(ConnectionStore().resolve(settings))
    if provider != "amazon-bedrock":
        return {"models": [], "limitation": None}
    connection = ConnectionStore().resolve(settings)
    region = connection_region(connection, os.environ)
    # The connection's own key variable when it names one, else the host's Bedrock bearer token.
    variable = connection.get("env_key") or "AWS_BEARER_TOKEN_BEDROCK"
    bearer = None if connection.get("aws_profile") else os.environ.get(variable)
    if not bearer or not region or not re.fullmatch(AWS_REGION, region):
        return {"models": [], "limitation": "AWS bearer catalogue unavailable; using native client discovery"}
    suffix = "amazonaws.com.cn" if region.startswith("cn-") else "amazonaws.com"
    route = {"base_url": f"https://bedrock.{region}.{suffix}"}
    headers = {"Authorization": f"Bearer {bearer}"}
    foundation, profiles = [], []
    limitations = []
    try:
        foundation = _catalog_page(route, "/foundation-models", headers, {}).get("modelSummaries", [])
    except ValueError as error:
        limitations.append(str(error))
    cursor = None
    seen = set()
    try:
        for _ in range(50):
            query = {"maxResults": 100}
            if cursor is not None:
                query["nextToken"] = cursor
            data = _catalog_page(route, "/inference-profiles", headers, query)
            profiles.extend(data.get("inferenceProfileSummaries", []))
            cursor = data.get("nextToken")
            if not cursor:
                break
            if cursor in seen:
                raise ValueError("AWS inference profile catalogue repeated a cursor")
            seen.add(cursor)
        else:
            raise ValueError("AWS inference profile catalogue exceeded its page limit")
    except ValueError as error:
        limitations.append(str(error))
    rows = _route_directory_rows(foundation, profiles)
    source = "ListFoundationModels / ListInferenceProfiles"
    served = None
    if not region.startswith("cn-") and any(row["model_family"] == "gpt" for row in rows):
        # Codex reaches Bedrock through its OpenAI-compatible endpoint, which serves fewer GPT models
        # than the control plane lists; a GPT model it does not serve cannot run in Codex.
        try:
            page = _catalog_page({"base_url": f"https://bedrock-mantle.{region}.api.aws"}, "/v1/models", headers, {})
        except ValueError as error:
            limitations.append(f"OpenAI-compatible endpoint: {error}")
        else:
            served = {
                entry["id"]
                for entry in page.get("data", ())
                if isinstance(entry, dict) and isinstance(entry.get("id"), str)
            }
            rows = [row for row in rows if row["model_family"] != "gpt" or row["model"] in served]
            source += " / OpenAI-compatible models"
    return {
        "models": rows,
        "source": source,
        "compatible_endpoint_models": served,
        "limitation": "; ".join(dict.fromkeys(limitations)) or None,
    }


def _compatible_directory(connection):
    """Every model a compatible endpoint's ``/models`` lists, in the client family it was created for."""
    from embodied_studio.models.connections import connection_family, connection_secret

    try:
        headers = {"Authorization": f"Bearer {connection_secret(connection)}"}
        page = _catalog_page(connection, "/models", headers, {})
    except ValueError as error:
        return {"models": [], "limitation": str(error)}
    entries = page.get("data", [])
    if not isinstance(entries, list):
        return {"models": [], "limitation": "The endpoint returned an invalid model directory"}
    family = connection_family(connection)
    rows = {}
    for entry in entries:
        name = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip():
            continue
        image_input, levels = _vendor_metadata(entry)
        rows[name] = _capability_row(
            name,
            family,
            "openai-compatible",
            image_input=image_input,
            levels=levels,
            display_name=entry.get("display_name") or entry.get("name"),
        )
    return {"models": list(rows.values()), "source": "openai-compatible/models", "limitation": None}


def _merge_route_directory(discovered, directory):
    from embodied_studio.models.providers.registry import known_model

    entries = {entry["model"]: entry for entry in directory["models"]}
    for entry in discovered["models"]:
        listed = entries.get(entry["model"])
        merged = {**(listed or {}), **entry}
        if listed is not None:
            # The route's directory names the provider; the client's own list adds its Thinking levels.
            merged["model_family"] = listed.get("model_family") or entry.get("model_family")
            if entry.get("image_input") is None:
                merged["image_input"] = listed.get("image_input")
            if entry.get("display_name") == entry["model"]:
                # A client row named only by its ID keeps the name the route's directory gives.
                merged["display_name"] = listed.get("display_name") or entry["model"]
        entries[entry["model"]] = merged
    served = directory.get("compatible_endpoint_models")
    if served is not None:
        # Codex's own list names models its Bedrock endpoint may not serve; the endpoint decides.
        entries = {
            model: entry for model, entry in entries.items() if entry.get("model_family") != "gpt" or model in served
        }
    for model, entry in entries.items():
        # The native client and the route name models differently; Studio shows a known model's name.
        spec = known_model(model, family=entry.get("model_family"))
        if spec is not None and entry.get("display_name") != spec.display_name:
            entries[model] = {**entry, "display_name": spec.display_name}
    info = discovered["catalog"]
    if directory["models"]:
        info["route_directory_source"] = directory.get("source") or "route directory"
    if directory["limitation"]:
        info["route_directory_limitation"] = directory["limitation"]
    return {**discovered, "models": list(entries.values())}


def discover_models(settings, workspace):
    return asyncio.run(_discover(settings, workspace))["models"]


def capabilities(settings, workspace, *, explicit=False):
    if "endpoint" in settings:
        from embodied_studio.transport.client import ServiceClient

        identity = uuid.uuid4().hex
        client = ServiceClient(
            url=settings["endpoint"],
            client_id=identity,
            request_timeout_s=QUALIFICATION_WAIT if settings.get("verify") else 45,
            max_connect_attempts=1,
        )
        try:
            keys = (
                ("connection", "provider", "model", "effort", "model_family", "compaction", "verify")
                if explicit
                else ("connection", "provider")
            )
            selection = {k: settings[k] for k in keys if settings.get(k) is not None}
            result = client.call("capabilities", selection) if selection else client.call("capabilities")
        finally:
            client.close()
        if not isinstance(result, dict) or result.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(SERVICE_UPDATE)
        return result
    discovered = asyncio.run(_discover(settings, workspace))
    from embodied_studio.models.connections import ConnectionStore

    connection = ConnectionStore().resolve(settings)
    return build_connection_catalog(
        {
            **discovered,
            "defaults": {key: settings[key] for key in ("model", "effort")},
        },
        settings,
        connection,
    )


def _official_headers(connection):
    from embodied_studio.models.connections import connection_secret

    key = connection_secret(connection)
    if connection["auth_type"] == "anthropic-api-key":
        from embodied_studio.models.authenticated_http import ANTHROPIC_VERSION

        return {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
    if connection["auth_type"] == "google-api-key":
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"}


def _catalog_page(connection, path, headers, query):
    import json
    from urllib.error import HTTPError, URLError
    from urllib.parse import urlencode
    from urllib.request import Request

    from embodied_studio.models.authenticated_http import open_without_redirects

    url = connection["base_url"].rstrip("/") + path
    if query:
        url += "?" + urlencode(query)
    try:
        with open_without_redirects(Request(url, headers=headers), timeout=12) as reply:
            body = reply.read(4 * 1024 * 1024 + 1)
        if len(body) > 4 * 1024 * 1024:
            raise ValueError("Model catalog response exceeds its size limit")
        result = json.loads(body)
        if not isinstance(result, dict):
            raise ValueError("Provider returned an invalid model catalog")
        return result
    except HTTPError as error:
        reasons = {
            401: CREDENTIAL_REJECTED,
            403: "The selected account does not have model directory permission",
            404: "The provider has no model directory at this endpoint",
        }
        raise CatalogHTTPError(error.code, reasons.get(error.code, f"Model directory HTTP {error.code}")) from None
    except URLError:
        raise ValueError("Cannot reach the selected model directory") from None
    except json.JSONDecodeError:
        raise ValueError(INVALID_DIRECTORY) from None


class CatalogHTTPError(ValueError):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status


def _official_row(connection, model, entry=None, detail=None):
    """A model of an official API; the connection's preset names the family of every model it lists."""
    entry = entry or {}
    image_input, levels = _vendor_metadata(entry)
    return _capability_row(
        model,
        connection["preset"],
        connection["provider"],
        image_input=image_input,
        levels=levels,
        display_name=entry.get("display_name") or entry.get("displayName"),
        detail=detail,
    )


def _recorded_official_ids(connection):
    """Native IDs of known models on this official route, listed only when its directory is closed."""
    from embodied_studio.models.providers.registry import known_models

    natives = (dict(spec.native_ids).get(connection["provider"]) for spec in known_models(family=connection["preset"]))
    return [native for native in natives if native]


def _official_catalog(connection):
    provider = connection["provider"]
    headers = _official_headers(connection)
    path = {"anthropic": "/v1/models", "google": "/v1beta/models"}.get(provider, "/models")
    cursor = None
    rows = {}
    seen = set()
    detail = None
    try:
        while True:
            key = {"anthropic": "after_id", "google": "pageToken"}.get(provider)
            page = _catalog_page(connection, path, headers, {key: cursor} if cursor else {})
            entries = page.get("models" if provider == "google" else "data", [])
            if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
                raise ValueError(INVALID_DIRECTORY)
            for entry in entries:
                name = entry.get("name" if provider == "google" else "id")
                if not isinstance(name, str) or not name.strip():
                    continue
                name = name.removeprefix("models/") if provider == "google" else name
                methods = entry.get("supportedGenerationMethods")
                if methods is not None and "generateContent" not in methods:
                    # The vendor states this model cannot generate content (for example an embedding model).
                    continue
                rows[name] = _official_row(connection, name, entry)
            if provider == "google":
                cursor = page.get("nextPageToken")
            else:
                cursor = page.get("last_id") if page.get("has_more") and provider == "anthropic" else None
            if not cursor:
                break
            if cursor in seen or len(seen) >= 50:
                raise ValueError("Provider model directory did not terminate pagination")
            seen.add(cursor)
    except CatalogHTTPError as error:
        if error.status not in {403, 404}:
            raise
        detail = str(error)
    if detail is not None:
        rows.update(
            {
                name: _official_row(connection, name, detail=detail)
                for name in _recorded_official_ids(connection)
                if name not in rows
            }
        )
    return {
        "models": list(rows.values()),
        "catalog": {
            "source": f"{provider}/models",
            "access_verified": False,
            "limitation": detail,
        },
    }


def _row_status(row):
    # Native clients list their models without a status: a listed model is not yet verified.
    status = row.get("validation_status") or UNVERIFIED
    if row.get("image_input") is False and status != VERIFIED:
        status = NO_IMAGE_INPUT
    return status


def _catalog_row(row, settings, connection, check, installed=None):
    """Attach the route's image limits and this connection's qualification result to one row.

    ``installed(family)`` is the release of the family's client on this host: a qualification counts only for
    the release that passed it.
    """
    from embodied_studio.models.connections import connection_family
    from embodied_studio.models.providers.selection import model_family
    from embodied_studio.models.service.settings import DEFAULT_EVALUATION_IMAGE_THRESHOLD
    from embodied_studio.models.session.compaction import compaction_options, route_limits

    wire_model = row["model"]
    family = (
        row.get("model_family")
        or connection_family(connection, wire_model)
        or model_family(wire_model)
        or settings.get("model_family")
        or "gpt"
    )
    # The menu shows the route's admissible range for a new selection.
    # A saved submission applies its own threshold at startup.
    proposal = {
        **settings,
        "model": wire_model,
        "model_family": family,
        "compaction": {"image_threshold": DEFAULT_EVALUATION_IMAGE_THRESHOLD},
    }
    options = compaction_options(family)
    limits = route_limits(proposal, connection=connection)
    result = {
        **row,
        "model_family": family,
        **_limit_fields(limits, check),
        "compaction_options": {**options, "min_images": 1, "max_images": limits["images"]},
    }
    status = _row_status(row)
    detail = row.get("validation_detail")
    if family in {"kimi", "grok"} and connection.get("provider") == "amazon-bedrock" and not detail:
        # Still offered: the check names what the connection needs before this client can run.
        from embodied_studio.models.clients.acp.session import require_compatible_route

        try:
            require_compatible_route(connection)
        except ValueError as error:
            detail = str(error)
    if check is not None and check["model_family"] == family:
        if check["image_input"] is False:
            status, detail = NO_IMAGE_INPUT, "Verification found that this model does not accept image input"
            result["image_input"] = False
        elif check["verified_efforts"]:
            qualified = (check.get("client") or {}).get("version")
            current = (installed or (lambda family: installed_client_version(settings, family)))(family)
            if qualified is not None and qualified == current:
                status, detail = VERIFIED, None
                result.update(image_input=True, access_verified=True, verified_efforts=list(check["verified_efforts"]))
            elif qualified is not None and not detail:
                now = f"{current} is" if current else "client is"
                detail = f"Qualified with {client_name(family)} {qualified}; the installed {now} not yet qualified"
            result["qualified_client"] = check.get("client")
        result["checked_at"] = check.get("checked_at")
    if status == NO_IMAGE_INPUT and not detail:
        detail = NO_IMAGE_DETAIL
    result.update(validation_status=status, validation_detail=detail, status=STATUS_LABELS[status])
    return result


def build_connection_catalog(result, settings, connection, *, store=None):
    """Attach the selected route's limits and verification results without publishing private host settings.

    Models verified through Enter a Model ID stay listed on their connection even when its
    catalogue does not name them.
    """
    from embodied_studio.models.connections import ConnectionStore, provider_for

    try:
        checks = (store or ConnectionStore()).checks_for(connection)
    except (OSError, ValueError):
        checks = {}
    rows = {row["model"]: row for row in result["models"]}
    for model, check in checks.items():
        if model not in rows:
            rows[model] = {**_capability_row(model, check["model_family"], connection.get("provider")), "listed": False}
    releases = {}

    def installed(family):
        if family not in releases:
            releases[family] = installed_client_version(settings, family)
        return releases[family]

    models = [_catalog_row(row, settings, connection, checks.get(model), installed) for model, row in rows.items()]
    return {
        **result,
        "protocol_version": PROTOCOL_VERSION,
        "models": models,
        "connection": connection["id"],
        "provider": provider_for(settings),
    }


def selection_family(connection, model, settings=None):
    """The family of a requested model: its settings', or the one its connection determines."""
    from embodied_studio.models.connections import connection_family
    from embodied_studio.models.providers.selection import is_model_selector

    if is_model_selector(model):
        return None
    if settings and settings.get("model") == model and settings.get("model_family"):
        return settings["model_family"]
    return connection_family(connection, model)


def select_model(catalog, settings, connection, workspace, *, verify=AUTO, store=None):
    """The catalogue for one bound selection; qualify it (``qualify``) when ``verify`` asks.

    ``verify=True`` always qualifies; ``AUTO`` qualifies a model and Thinking level the installed client release
    has not passed on this connection (a model the catalogue does not list is added for the check); ``False``
    never does.
    """
    model, effort = settings["model"], settings["effort"]
    family = selection(settings)["model_family"]
    row = catalog_entry(catalog["models"], model)
    if row is not None and row.get("model_family") not in (None, family):
        raise ValueError(
            f"{model} runs with {client_name(row['model_family'])} on this connection; "
            "select it from the connection's catalogue"
        )
    if row is None:
        if verify is False:
            return catalog
        manual = {**_capability_row(model, family, connection.get("provider")), "listed": False}
        try:
            check = (store or _store()).checks_for(connection).get(model)
        except (OSError, ValueError):
            check = None
        row = _catalog_row(manual, settings, connection, check)
        catalog = {**catalog, "models": [*catalog["models"], row]}
    if verify is False or verify == AUTO and is_verified(row, effort):
        return catalog
    if verify == AUTO and row["validation_status"] == NO_IMAGE_INPUT:
        raise ValueError(row.get("validation_detail") or NO_IMAGE_DETAIL)
    try:
        return verify_connection_selection(catalog, settings, workspace, store=store, connection=connection)
    except ValueError as error:
        if row.get("listed") is not False:
            raise
        raise ValueError(f"{str(error).rstrip('.')}. {_unlisted_model(model, catalog, connection, settings)}") from None


def _unlisted_model(model, catalog, connection, settings):
    """Where to find the right ID when a model the connection does not list fails its check."""
    from difflib import get_close_matches

    identity = connection.get("id") or settings.get("connection")
    listed = [entry["model"] for entry in catalog["models"] if entry.get("listed") is not False]
    close = get_close_matches(model, listed, n=3, cutoff=0.5)
    text = f"{model} is not in the catalogue of connection {identity}"
    if close:
        text += "; the closest listed models are " + ", ".join(close)
    return text + f". List them with: embodied-studio models list --vlm-connection {identity}"


def _store():
    from embodied_studio.models.connections import ConnectionStore

    return ConnectionStore()


def connection_capabilities(
    connection,
    *,
    provider=None,
    settings=None,
    workspace,
    model=None,
    effort=None,
    store=None,
    verify=AUTO,
    family=None,
):
    """Read the connection's catalogue; with ``model``, bind that one model and verify it per ``verify``.

    ``family`` is the model's family as its catalogue row states it; without one the connection
    determines it (an official API, ChatGPT, a compatible endpoint's client, a Bedrock provider).
    """
    from embodied_studio.models.connections import OFFICIAL_PROVIDERS, ConnectionStore
    from embodied_studio.models.providers.registry import validate_model_selection
    from embodied_studio.models.service.settings import rebind_model_settings

    if not (type(verify) is bool or verify == AUTO):
        raise ValueError("verify must be true, false or auto")
    selected = dict(settings or {})
    selected.update(connection=connection or selected.get("connection"))
    workspace = Path(workspace)
    if selected.get("endpoint"):
        selected.pop("provider", None)
        if provider is not None:
            selected["provider"] = provider
        if model is not None:
            if model != selected.get("model"):
                # Another model than the configured one: its own family, never the configured model's.
                selected.pop("model_family", None)
            if family is not None:
                selected["model_family"] = family
            # Resolve on the owning host, using its saved connection.
            selected.update(model=model, effort=effort, verify=verify)
        return capabilities(selected, workspace, explicit=model is not None)
    store = store or ConnectionStore()
    owned = store.get(selected["connection"])
    selected.update(provider=provider or owned["provider"])
    if owned["provider"] != selected["provider"] or not owned["enabled"]:
        raise ValueError("Selected model connection is disabled or does not match the provider")
    if model is not None:
        from embodied_studio.models.providers.registry import DEFAULT_EFFORT

        effort = effort if effort is not None else DEFAULT_EFFORT
        family = family or selection_family(owned, model, selected)
        choice = validate_model_selection(model, effort, provider=selected["provider"], family=family)
        selected = rebind_model_settings(selected, choice) if selected.get("model") else {**selected, **choice}
    elif selected["provider"] not in OFFICIAL_PROVIDERS:
        # Listing a catalogue needs some model to start the client; use the configured default on this route.
        from embodied_studio.models.agents.registry import agent_defaults, bind_agent_model

        defaults = agent_defaults()
        selected.setdefault(
            "model",
            bind_agent_model(defaults["model"], connection=selected["connection"], provider=selected["provider"]),
        )
        selected.setdefault("effort", defaults["effort"])
    if selected["provider"] not in OFFICIAL_PROVIDERS and not client_executable(selected):
        from embodied_studio.models.providers.selection import default_client_executable

        selected = with_client(selected, executable=default_client_executable(selected) or None)
    if selected["provider"] in OFFICIAL_PROVIDERS:
        result = _official_catalog(owned)
    else:
        try:
            result = asyncio.run(_discover(selected, workspace))
        except ClientCheckFailed as failure:
            # A client that reads its catalogue from a session it starts fails qualification there already.
            passed = ((store.checks_for(owned).get(failure.model) or {}).get("passed")) or {}
            version = installed_client_version(selected, failure.family)
            rule = _RuleFailed("decision", str(failure))
            raise UnsupportedClient(_unsupported(failure.family, version, failure.model, rule, passed)) from None
    catalog = build_connection_catalog(
        {
            **result,
            "defaults": {
                "model": selected.get("model"),
                "effort": selected.get("effort"),
            },
        },
        selected,
        owned,
        store=store,
    )
    if model is None:
        return catalog
    return select_model(catalog, selected, owned, workspace, verify=verify, store=store)


def verify_connection_selection(catalog, settings, workspace, *, store=None, connection=None):
    """Qualify the installed client with one exact model and effort (``qualify``); record and return the result."""
    from embodied_studio.models.service.settings import evaluation_selection
    from embodied_studio.models.session.compaction import route_limits, validate_policy_compaction

    model, effort = settings["model"], settings["effort"]
    compact = evaluation_selection(compaction=settings.get("compaction"))["vlm_compaction"]
    row = catalog_entry(catalog["models"], model)
    if row is None:
        raise ValueError(f"{NOT_ON_HOST}: {model}")
    capacity = row.get("image_capacity")
    if settings.get("compaction") is None and type(capacity) is int and compact["image_threshold"] > capacity:
        # Only the default threshold follows the route's capacity; a chosen one is checked as given.
        compact = {**compact, "image_threshold": capacity}
    # An explicit check may overturn an earlier "No image input"; Thinking and compaction still apply.
    validate_selection(
        [{**row, "validation_status": UNVERIFIED, "image_input": None}], row["model"], effort, compaction=compact
    )
    settings = {**settings, "compaction": compact}
    validate_policy_compaction(settings)
    family = selection(settings)["model_family"]
    store = store or _store()
    identity = (connection or {}).get("id") or settings.get("connection")
    try:
        entry = qualify(settings, workspace, store=store, identity=identity)
    except ImageInputRejected as error:
        _record(store, identity, model, family=family, image_input=False)
        checked = {
            **row,
            "validation_status": NO_IMAGE_INPUT,
            "validation_detail": str(error),
            "status": STATUS_LABELS[NO_IMAGE_INPUT],
            "image_input": False,
            "verified_efforts": [],
        }
        return {**catalog, "models": [checked], "catalog": {**catalog.get("catalog", {}), "access_verified": False}}
    chosen = {
        **row,
        "validation_status": VERIFIED,
        "validation_detail": None,
        "status": STATUS_LABELS[VERIFIED],
        "access_verified": True,
        "image_input": True,
        "verified_efforts": entry.get("verified_efforts") or [effort],
        "qualified_client": entry.get("client"),
    }
    if entry.get("checked_at"):
        chosen["checked_at"] = entry["checked_at"]
    try:
        limits = route_limits({"model": model}, connection=store.get(identity), store=store) if identity else None
    except (OSError, ValueError):
        limits = None
    if limits is not None:
        options = {**(row.get("compaction_options") or {}), "max_images": limits["images"]}
        chosen.update(_limit_fields(limits, entry), compaction_options=options)
    return {**catalog, "models": [chosen], "catalog": {**catalog.get("catalog", {}), "access_verified": True}}


def _limit_fields(limits, check):
    """A catalogue row's image limits: the count and bytes per request, where each comes from and whether the
    route took at least that much."""
    check = check or {}
    return {
        "image_capacity": limits["images"],
        "image_capacity_source": limits["images_source"],
        "image_capacity_at_least": limits["images_source"] == "measured"
        and bool((check.get("images_limit") or {}).get("at_least")),
        "image_bytes_limit": limits["image_bytes"],
        "image_bytes_limit_source": limits["image_bytes_source"],
        "image_bytes_limit_at_least": limits["image_bytes_source"] == "measured"
        and bool((check.get("image_bytes_limit") or {}).get("at_least")),
    }


def _record(store, identity, model, **result):
    """Keep a verification result with its connection; a read-only host still returns the result."""
    try:
        return store.record_model_check(identity, model, **result)
    except OSError:
        return None


# Qualification sends distinct images over turns until the next turn passes this threshold, so the client
# compacts before its last turn.
COMPACTION_THRESHOLD = 32
COMPACTION_IMAGES = 4
COMPACTION_TURNS = COMPACTION_THRESHOLD // COMPACTION_IMAGES + 1
QUALIFICATION_TIMEOUT = 300
# How long a caller waits for a model service's qualification: the first one of a client release, with its limit
# probes, takes minutes.
QUALIFICATION_WAIT = 900
_CHECK_TEXT = 'Connection check. For r1, choose the tool wait with arguments_json "{\\"steps\\": 1}".'
# Failures in Studio's own words, which a qualification message may show; other error text is never shown.
_STUDIO_WORDS = (
    CHECK_FAILED,
    "Native compaction",
    "Native decision",
    "Codex kept",
    "Single observation",
    "Current observation",
    "Projected request",
)


class _RuleFailed(Exception):
    """The installed client failed one qualification rule."""

    def __init__(self, rule, detail):
        super().__init__(detail)
        self.rule, self.detail = rule, detail


class _Refused(ValueError):
    """The endpoint refused a qualification request for its images; ``rejection`` keeps the kind and limit."""

    def __init__(self, message, rejection):
        super().__init__(message)
        self.rejection = rejection


def installed_client_version(settings, family=None):
    """The release of ``family``'s client that this selection runs on this host, or None when none is installed."""
    import shutil

    from embodied_studio.models.client_settings import agent_clients, client_command, command_version

    family = family or selection(settings)["model_family"]
    own = settings.get("model_family") in (None, family)
    scoped = settings if own else {key: value for key, value in settings.items() if key != "client"}
    if family == "claude":
        from embodied_studio.models.providers.claude.session import sdk_version

        return sdk_version(scoped)
    if family in ACP_FAMILIES:
        command = (client_command(scoped) or [agent_clients()[family]["command"]])[0]
        return command_version(shutil.which(command) or command)
    from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_executable

    # Codex: the selection's own, else the one default_client_executable names; a listing has no model to select.
    executable = client_executable(scoped) or agent_executable(backend=ACCOUNT_BACKEND)
    return command_version(executable) if executable else None


def qualify(settings, workspace, *, store, identity):
    """Qualify the installed client release with this model and Thinking level; record and return the result.

    One conversation decides and then compacts: ``COMPACTION_IMAGES`` distinct images per turn pass the
    threshold of ``COMPACTION_THRESHOLD`` images before turn ``COMPACTION_TURNS``, so the client compacts and its
    next request must carry room for the turn. Once per client release and model, the images and image bytes
    one request may carry are then measured through the client where the Studio relay forwards its requests.
    Raises ``ImageInputRejected``, ``ValueError`` in Studio's words when the route itself fails, and
    ``UnsupportedClient`` naming the failed rule and the release to install when the client fails one.
    """
    from embodied_studio.models.connections import LIMIT_FIELDS

    model, effort = settings["model"], settings["effort"]
    family = selection(settings)["model_family"]
    version = installed_client_version(settings, family)
    if version is None:
        raise ValueError(MISSING_CLIENT)
    connection = store.get(identity) if identity else None
    check = (store.checks_for(connection).get(model) or {}) if connection else {}
    try:
        kept = _decide_and_compact(settings, workspace)
        measured = {(check.get(field + "_limit") or {}).get("client_version") for field in LIMIT_FIELDS}
        if connection is not None and measured != {version}:
            _measure_limits(settings, workspace, store, identity, connection, family, version)
    except _RuleFailed as failure:
        raise UnsupportedClient(_unsupported(family, version, model, failure, check.get("passed") or {})) from None
    return _record(store, identity, model, family=family, effort=effort, client_version=version, kept=kept) or {}


def _unsupported(family, version, model, failure, passed):
    """Why a client release fails qualification, and the install command for the last release that passed here."""
    from embodied_studio.models.client_settings import install_command

    text = f"{client_name(family)} {version} did not pass qualification with {model}: {failure.rule} ({failure.detail})"
    earlier = sorted(((at, release) for release, at in passed.items() if release != version), reverse=True)
    if earlier:
        return f"{text}. Install the last release that passed on this connection: " + install_command(
            family, earlier[0][1]
        )
    return f"{text}. No release has passed on this connection yet; install another one: " + install_command(
        family, "<version>"
    )


def _decide_and_compact(settings, workspace):
    """The decision and forced compaction of a qualification; returns the images the client kept through it."""
    from embodied_studio.models.session.image_limits import probe_image

    with _Conversation(settings, workspace, COMPACTION_THRESHOLD) as conversation:
        for turn in range(COMPACTION_TURNS):
            rule = "decision" if turn < COMPACTION_TURNS - 1 else "compaction"
            first = turn * COMPACTION_IMAGES
            result = conversation.turn([probe_image(first + i) for i in range(COMPACTION_IMAGES)], rule)
            if not _waits(result):
                raise ValueError("The selected model did not return a supported robot action")
    compactions = result["inference"]["receipt"]["compactions"]
    if not compactions:
        raise _RuleFailed("compaction", f"the client did not compact before turn {COMPACTION_TURNS}")
    # What the client kept through the compaction Studio started; a client's own compactions show no count.
    kept = next((c["after_images"] for c in reversed(compactions) if type(c.get("after_images")) is int), None)
    if kept is None:
        raise _RuleFailed("compaction", "Studio could not see the images the client kept through compaction")
    if kept + COMPACTION_IMAGES > COMPACTION_THRESHOLD:
        raise _RuleFailed("compaction", f"the client kept {kept} of {COMPACTION_THRESHOLD} images through compaction")
    return kept


def _waits(result):
    import json

    try:
        reply = json.loads(result["reply"])["r1"]
        return reply["tool"] == "wait" and json.loads(reply["arguments_json"]) == {"steps": 1}
    except (KeyError, TypeError, ValueError):
        return False


def _measure_limits(settings, workspace, store, identity, connection, family, version):
    """Measure through the client the images and image bytes one request may carry, and record both.

    Each probe is a new conversation of one turn; a probe's refusal belongs to the measurement, so the
    recorded limits are cleared before each one and Studio's own checks do not hold the probes back.
    """
    from embodied_studio.models.session.image_limits import (
        PROBE_IMAGE_BYTES,
        PROBE_IMAGES,
        TOO_MANY,
        data_uri_bytes,
        measure_limit,
        probe_frame,
        probe_image,
    )

    model = settings["model"]

    def send(images, rule):
        store.forget_limits(identity, model)
        try:
            with _Conversation(settings, workspace, len(images)) as conversation:
                conversation.turn(images, rule)
        except _Refused as refusal:
            return refusal.rejection if refusal.rejection["kind"] in TOO_MANY else None
        return True

    own = connection.get("native_image_limit")
    ceiling = min(PROBE_IMAGES, own) if own else PROBE_IMAGES
    count = measure_limit(lambda n: send([probe_image(i) for i in range(n)], "image count"), ceiling)
    if count is None:
        raise _RuleFailed("image count", "the endpoint refused every request size the client sent")
    largest = max(1, min(count[0], PROBE_IMAGE_BYTES // data_uri_bytes(probe_frame(0))))
    frames = [probe_frame(seed) for seed in range(largest)]
    size = measure_limit(lambda k: send(frames[:k], "image bytes"), largest, named=False)
    if size is None:
        raise _RuleFailed("image bytes", "the endpoint refused every request size the client sent")
    store.forget_limits(identity, model)
    measured = {"family": family, "source": "measured", "client_version": version}
    store.record_limits(identity, model, **measured, at_least=count[1], images=count[0])
    total = sum(data_uri_bytes(frame) for frame in frames[: size[0]])
    store.record_limits(identity, model, **measured, at_least=size[1], image_bytes=total)


class _Conversation:
    """One qualification conversation through the selection's own client, in a scratch folder of the workspace."""

    def __init__(self, settings, workspace, threshold):
        from embodied_studio.models.service.settings import build_settings
        from embodied_studio.policies.decisions.prompt import encoded, reply_schema

        self.prepared = build_settings(
            settings["model"],
            effort=settings["effort"],
            family=selection(settings)["model_family"],
            connection=settings.get("connection"),
            provider=settings.get("provider"),
            overrides={
                **settings,
                "compaction": {"image_threshold": threshold},
                "timeout_seconds": QUALIFICATION_TIMEOUT,
                "request_recovery": False,
            },
        )
        self.prepared.pop("verify", None)
        self.workspace = Path(workspace)
        self.schema = reply_schema({"r1": [{"name": "wait"}]})
        # Some routes bind no reply schema at the API, so the prompt states it, as an evaluation's prompt does.
        self.messages = [
            {
                "role": "system",
                "content": "You check a robot policy connection. Reply with one JSON object that matches this JSON "
                "schema, giving the tool's arguments as a JSON-encoded string in arguments_json:\n"
                + encoded(self.schema),
            }
        ]
        self.client = self.folder = None

    def __enter__(self):
        import tempfile

        from embodied_studio.policies.decisions.vlm import VLMClient

        # The service owns this workspace. The check does not create a task or episode.
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(prefix="connection-check-", dir=self.workspace)
        try:
            self.client = VLMClient(self.prepared, Path(self.folder.name) / "decision")
        except BaseException:
            self.folder.cleanup()
            raise
        return self

    def __exit__(self, *unused):
        try:
            self.client.close()
        finally:
            self.folder.cleanup()

    def turn(self, images, rule):
        """One user turn of the check text and ``images``; a failure raises in Studio's words."""
        content = [{"type": "text", "text": _CHECK_TEXT}]
        content += [{"type": "image_url", "image_url": {"url": url}} for url in images]
        self.messages.append({"role": "user", "content": content})
        try:
            result = self.client.complete_one_attempt(self.messages, self.schema)
        except Exception as error:
            raise _failure(error, self.client, rule) from None
        self.messages.append({"role": "assistant", "content": result["reply"]})
        return result


def _failure(error, client, rule):
    """A qualification turn's failure: the route's own (``ValueError`` in Studio's words, ``ImageInputRejected``,
    ``_Refused``), or the client failing ``rule``. Native failures may carry response content, so credential
    values and upstream diagnostic bodies never reach the UI or CLI."""
    from embodied_studio.models.session.failure import TransientInferenceError
    from embodied_studio.models.session.image_limits import explain

    status = getattr(error, "http_status", None)
    if status is None:
        # Native clients keep the terminal HTTP status in their host-side diagnostic.
        diagnostic = getattr(getattr(client, "session", None), "last_diagnostic", None) or {}
        for key in ("turn_error", "request_error"):
            terminal = diagnostic.get(key)
            if isinstance(terminal, dict) and type(terminal.get("http_status")) is int:
                status = terminal["http_status"]
                break
    cause = error
    while cause is not None and not isinstance(cause, EndpointRejection):
        cause = cause.__cause__ or cause.__context__
    if cause is not None and cause.rejection["kind"] != "parameter":
        return _Refused(explain(cause.rejection), cause.rejection)
    message = str(error).lower()
    if isinstance(error, ClientCheckFailed):
        return _RuleFailed(rule, str(error))
    if isinstance(error, UnsupportedClient):
        return error
    # A reported HTTP status decides; status digits in the message count only without one.
    if status == 401 or (status is None and "401" in message) or "invalid api key" in message:
        return ValueError(CREDENTIAL_REJECTED)
    if status == 403 or (status is None and "403" in message) or "accessdenied" in message:
        return ValueError("The selected account cannot invoke this model")
    if status == 404 or (status is None and "404" in message) or "model not found" in message:
        return ValueError("The selected model was not found at this endpoint")
    if "image" in message and any(
        term in message
        for term in (
            "unsupported",
            "not support",
            "only supported",
            "not accept",
            "cannot accept",
            "invalid content type",
        )
    ):
        return ImageInputRejected("The selected model does not accept image input")
    if "effort" in message and ("unsupported" in message or "not support" in message):
        return ValueError("The selected model does not support this Thinking level")
    if isinstance(error, FileNotFoundError) or "executable" in message or "not installed" in message:
        return ValueError(MISSING_CLIENT)
    if "catalog" in message and ("model" in message or "reasoning" in message):
        return ValueError("The installed native client's model catalog rejected this model or Thinking level")
    if status == 429 or (status is None and "429" in message):
        return ValueError("The selected account is rate limited")
    if isinstance(error, TransientInferenceError) or (type(status) is int and status >= 500):
        return ValueError("The endpoint failed the check's request; verify the model again later")
    if isinstance(error, TimeoutError):
        return ValueError(f"The check's request did not finish within {QUALIFICATION_TIMEOUT} seconds")
    if cause is not None:
        return _RuleFailed(rule, explain(cause.rejection))
    words = str(error)
    if not words.startswith(_STUDIO_WORDS):
        words = f"the turn ended with {type(error).__name__}"
    return _RuleFailed(rule, words)
