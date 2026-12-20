"""Build portable policy settings for the CLI and Studio.

Policy files name the model with a route-agnostic registry selector such as
``gpt/gpt-6-astra``. The host that owns the connection binds the selector to
that route's native model ID; a remote model service binds its own.
"""

from copy import deepcopy
import json

from embodied_studio.models.providers.registry import DEFAULT_EFFORT, validate_model_selection

DEFAULT_EVALUATION_IMAGE_THRESHOLD = 100
# Public settings a session or client profile may choose; every other one must equal the model service's own.
SELECTABLE_SETTINGS = frozenset(
    {
        "max_motion_seconds",
        "max_calls",
        "purpose",
        "model",
        "effort",
        "model_family",
        "disable_give_up",
        "connection",
        "provider",
        "compaction",
    }
)


def selectable_settings(selection, service):
    """The public settings ``selection`` may choose on a model service whose own settings are ``service``.

    Client options tune one family's client: a session of another family than the service's brings its own.
    """
    from embodied_studio.models.providers.selection import selection as resolve_family

    choices = set(SELECTABLE_SETTINGS)
    if isinstance(selection, dict) and "client" in selection and "model" in selection and "model" in service:
        if resolve_family(selection)["model_family"] != resolve_family(service)["model_family"]:
            choices.add("client")
    return choices


def evaluation_selection(*, model=None, effort=None, compaction=None):
    """Resolve submission defaults once for a new evaluation."""
    choice = DEFAULT_EFFORT if effort is None else effort
    threshold = {"image_threshold": DEFAULT_EVALUATION_IMAGE_THRESHOLD, **(compaction or {})}
    return {"vlm_model": model, "vlm_effort": choice, "vlm_compaction": threshold}


def policy_template(family):
    """The shipped ``configs/policies/<family>.json`` defaults of one model family."""
    from embodied_studio.models.providers.selection import ADAPTERS
    from embodied_studio.resources.paths import resource_root

    if family not in ADAPTERS:
        raise ValueError(f"Unknown model family: {family}")
    return json.loads((resource_root() / "configs/policies" / f"{family}.json").read_text(encoding="utf-8"))


def rebind_model_settings(base, choice):
    """Apply a model choice; a client executable and its options belong to one family."""
    from embodied_studio.models.providers.selection import selection

    selected = {**base, **choice}
    current = selection(base)["model_family"]
    new = selection(selected)["model_family"]
    if current != new and "client" not in choice:
        selected.pop("client", None)
    return selected


def route_model_family(settings, model):
    """The client family the selected connection determines for ``model``, when this host can tell.

    Official APIs and ChatGPT determine one family, a compatible endpoint names its own, and a
    Bedrock model belongs to its provider. A registry selector or a remote connection names none here.
    """
    from embodied_studio.models.connections import ConnectionStore, connection_family
    from embodied_studio.models.providers.registry import route_family
    from embodied_studio.models.providers.selection import is_model_selector

    if not isinstance(model, str) or is_model_selector(model):
        return None
    provider = settings.get("provider")
    local = settings.get("connection") is not None and "endpoint" not in settings
    if local and provider in (None, "openai-compatible"):
        try:
            return connection_family(ConnectionStore().get(settings["connection"]), model)
        except (OSError, ValueError):
            return None
    return route_family(provider, model)


def bind_model_route(settings, *, require_connection=True):
    """Bind local settings to their connection's route: its provider, the selector's native ID and the family.

    Remote settings keep an unknown route; the model service binds it to its own connection.
    Without ``require_connection``, settings that name no connection stay unbound: a model
    service started without a default connection binds each request to the connection it names.
    """
    from embodied_studio.models.connections import NO_CONNECTION, known_provider
    from embodied_studio.models.providers.selection import is_model_selector

    settings = dict(settings)
    provider = known_provider(settings)
    if provider is not None:
        settings["provider"] = provider
    if is_model_selector(settings.get("model")):
        if provider is None:
            if "endpoint" in settings or not require_connection:
                return settings
            raise ValueError(NO_CONNECTION)
        choice = validate_model_selection(settings["model"], settings.get("effort"), provider=provider)
        settings = rebind_model_settings(settings, choice)
    elif settings.get("model_family") is None:
        # A wire ID runs with the client of the family its connection determines.
        family = route_model_family(settings, settings.get("model"))
        if family is not None:
            settings["model_family"] = family
    return settings


def with_local_client(settings):
    """Discover the family's client executable on this host when local settings name none."""
    from embodied_studio.models.client_settings import client_executable, with_client
    from embodied_studio.models.providers.selection import default_client_executable

    if "endpoint" in settings or client_executable(settings):
        return settings
    executable = default_client_executable(settings)
    return with_client(settings, executable=executable) if executable else settings


def build_settings(
    identifier, *, effort=None, connection=None, provider=None, endpoint=None, overrides=None, family=None
):
    """Create settings without connecting to a model or changing task budgets.

    The family's policy template supplies the defaults. A supplied saved
    connection determines its provider and, for a wire ID, the client family;
    ``family`` states it explicitly (from the connection's catalogue). Executables
    and native capabilities are checked on the actual model host by
    ``validate_settings``. Explicit overrides retain advanced native settings
    from an existing file.
    """
    values = deepcopy(overrides or {})
    connection = connection if connection is not None else values.get("connection")
    provider = provider if provider is not None else values.get("provider")
    remote = endpoint is not None or bool(values.get("endpoint"))
    if connection is not None and provider is None and not remote:
        from embodied_studio.models.connections import ConnectionStore

        provider = ConnectionStore().get(connection)["provider"]
    if family is None:
        route = {"connection": connection, "provider": provider, **({"endpoint": True} if remote else {})}
        family = route_model_family(route, identifier)
    selected = validate_model_selection(
        identifier, values.get("effort") if effort is None else effort, provider=provider, family=family
    )
    template = {
        key: value for key, value in policy_template(selected["model_family"]).items() if key not in ("model", "effort")
    }
    settings = {**template, **values, **selected}
    if connection is not None:
        settings["connection"] = connection
    if provider is not None:
        settings["provider"] = provider
    if endpoint is not None:
        settings["endpoint"] = endpoint
    if "endpoint" in settings:
        from embodied_studio.models.client_settings import remote_client

        return remote_client(settings)
    return with_local_client(settings)


def bind_service_selection(selection, service):
    """A session's selection, bound on the model service that owns the route.

    An unselected connection is the service's own, and a registry selector is
    bound to that connection's native model ID. The service replies with the
    bound selection; the client accepts only these differences.
    """
    if not isinstance(selection, dict):
        return selection
    from embodied_studio.models.connections import provider_for
    from embodied_studio.models.providers.selection import is_model_selector

    bound = dict(selection)
    if "connection" not in bound and "provider" not in bound:
        bound.update({key: service[key] for key in ("connection", "provider") if key in service})
    if "connection" in bound and "provider" not in bound:
        bound["provider"] = provider_for(bound)
    if is_model_selector(bound.get("model")):
        choice = validate_model_selection(bound["model"], bound.get("effort"), provider=provider_for(bound))
        bound.update({key: choice[key] for key in ("model", "model_family")})
    return bound


def accepts_service_binding(requested, bound):
    """Whether ``bound`` differs from ``requested`` only by the service's route binding."""
    from embodied_studio.models.providers.registry import resolve_model
    from embodied_studio.models.providers.selection import is_model_selector

    if not isinstance(requested, dict) or not isinstance(bound, dict):
        return False
    changed = {key for key in requested.keys() | bound.keys() if requested.get(key) != bound.get(key)}
    selector = is_model_selector(requested.get("model"))
    for key in changed:
        if key in ("connection", "provider"):
            if key in requested:
                return False
        elif key not in ("model", "model_family") or not selector:
            return False
    if "model" in changed:
        # Only a selector reaches here; its prefix names the family.
        family = requested["model"].partition("/")[0].lower()
        if is_model_selector(bound.get("model")) or bound.get("model_family", family) != family:
            return False
        try:
            same = (
                resolve_model(bound["model"], provider=bound.get("provider"), family=family).id
                == resolve_model(requested["model"]).id
            )
        except ValueError:
            same = False
        return same or requested["model"].partition("/")[2] == bound["model"]
    return True


def cap_default_image_threshold(settings, *, connection=None, provider=None):
    """Keep a default image threshold within the selected route's per-request image capacity.

    Only defaults are capped; an explicitly chosen threshold is validated as given.
    A remote model service applies its own route's limit.
    """
    from embodied_studio.models.providers.selection import selection
    from embodied_studio.models.session.compaction import image_capacity

    threshold = (settings.get("compaction") or {}).get("image_threshold")
    if threshold is None or "endpoint" in settings:
        return settings
    route = {key: value for key, value in (("connection", connection), ("provider", provider)) if value is not None}
    bound = bind_model_route({**settings, **route})
    capacity = image_capacity(bound, selection(bound)["model_family"], bind_connection=True)
    if capacity is None or threshold <= capacity:
        return settings
    return {**settings, "compaction": {**settings["compaction"], "image_threshold": capacity}}
