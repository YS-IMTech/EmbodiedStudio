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


def image_capacity(settings, family, *, bind_connection=False, connection=None):
    """Images one request may carry on the selected route; see ``image_limit``."""
    return image_limit(settings, family, bind_connection=bind_connection, connection=connection)[0]


def image_limit(settings, family, *, bind_connection=False, connection=None, store=None):
    """The images one request may carry, and where that number comes from.

    The lowest known limit applies: the family's (``family``), the connection's own setting
    (``connection``), or the one recorded for the selected model on that connection, ``measured``
    when it was verified or ``refused`` when its endpoint turned a request down.
    """
    from embodied_studio.models.connections import ConnectionStore
    from embodied_studio.models.providers.registry import FAMILY_IMAGE_LIMITS

    # A remote model host holds its own connection and applies that connection's limit there.
    store = store or ConnectionStore()
    local = settings.get("connection") is not None and "endpoint" not in settings
    if connection is None and bind_connection and local:
        connection = store.resolve(settings)
    known = [(FAMILY_IMAGE_LIMITS.get(family), "family")]
    if connection:
        known.append((connection.get("native_image_limit"), "connection"))
        model = settings.get("model")
        recorded = store.checks_for(connection).get(model, {}).get("image_limit") if model else None
        if recorded:
            known.append((recorded["images"], recorded["source"]))
    return min(((limit, source) for limit, source in known if limit is not None), default=(None, None))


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
