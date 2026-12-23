"""Shared evaluation compaction settings and image admission rules."""


def compaction_options(family):
    return {"images": True, "tokens": "count" if family == "gpt" else None}


def validate_compaction(value, family=None):
    if not isinstance(value, dict) or set(value) - {"image_threshold", "token_threshold"}:
        raise ValueError("Compaction must be an object with image_threshold and/or token_threshold")
    if "image_threshold" in value:
        images = value["image_threshold"]
        if images is not None and (type(images) is not int or images < 1):
            raise ValueError("Image compaction threshold must be a positive integer")
    if "token_threshold" in value:
        if family is not None and compaction_options(family)["tokens"] is None:
            raise ValueError(f"Explicit token compaction threshold is not supported for {family}")
        if type(value["token_threshold"]) is not int or value["token_threshold"] <= 0:
            raise ValueError("Use a positive GPT token count")
    return dict(value)


def policy_compaction(settings):
    """Policy settings with the evaluation's default image threshold when they choose no compaction.

    Critics and other structured sessions keep compacting at the route's own limit.
    """
    if "compaction" in settings:
        return settings
    from embodied_studio.models.service.settings import DEFAULT_EVALUATION_IMAGE_THRESHOLD

    return {**settings, "compaction": {"image_threshold": DEFAULT_EVALUATION_IMAGE_THRESHOLD}}


def validate_policy_compaction(settings):
    if "compaction" not in settings:
        return
    from embodied_studio.models.providers.selection import selection

    # Any positive threshold is valid: sessions compact at the route's limit when one is known.
    validate_compaction(settings["compaction"], selection(settings)["model_family"])


# The share of an image byte limit a session fills before it compacts: room for what a client adds.
IMAGE_BYTES_MARGIN = 0.95


def image_capacity(settings, *, bind_connection=False, connection=None):
    """Images one request may carry on the selected route; see ``route_limits``."""
    return route_limits(settings, bind_connection=bind_connection, connection=connection)["images"]


def route_limits(settings, *, bind_connection=False, connection=None, store=None):
    """The images and image bytes one request may carry on the selected route, and where each comes from.

    The lowest known value applies: the connection's own image setting (``connection``) and, for the selected
    model on that connection, the value qualification measured through the client (``measured``, also when the
    route took at least that much) or a refusal showed (``refused``). None: no known limit. A remote model host
    holds its own connection and applies its limits there.
    """
    from embodied_studio.models.connections import LIMIT_FIELDS, ConnectionStore

    store = store or ConnectionStore()
    local = settings.get("connection") is not None and "endpoint" not in settings
    if connection is None and bind_connection and local:
        connection = store.resolve(settings)
    known = {"images": [], "image_bytes": []}
    if connection:
        known["images"].append((connection.get("native_image_limit"), "connection"))
        model = settings.get("model")
        check = store.checks_for(connection).get(model, {}) if model else {}
        for field in LIMIT_FIELDS:
            if recorded := check.get(field + "_limit"):
                known[field].append((recorded[field], recorded["source"]))
    limits = {}
    for field, values in known.items():
        value, source = min(((v, s) for v, s in values if v is not None), default=(None, None))
        limits.update({field: value, field + "_source": source})
    return limits


def image_threshold(settings, hard_limit):
    """The image count a session compacts at: the setting, but never more than the route accepts per request.

    Without a compaction setting the route's limit applies; an empty object uses native auto. Any positive
    setting is accepted; one above the limit compacts at the limit.
    """
    if "compaction" not in settings:
        return hard_limit
    value = settings["compaction"].get("image_threshold")
    return min(value, hard_limit) if value is not None and hard_limit is not None else value


def exceeds_image_limit(active, incoming, limit):
    return limit is not None and active + incoming > limit


def exceeds_image_bytes(active, incoming, limit):
    """Whether a request of ``active`` + ``incoming`` image bytes passes the share of ``limit`` a session fills."""
    return limit is not None and active + incoming > limit * IMAGE_BYTES_MARGIN
