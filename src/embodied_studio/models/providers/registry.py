"""Defaults for known models, separate from saved connections.

The entries below are the models Studio knows by name. They supply friendly
selectors (``gpt/gpt-6-astra``), display names and native IDs. They never decide
availability or limits: a connection's catalogue lists what it offers, every listed
model belongs to the family of the connection's client, and qualification establishes
image input, Thinking and the image limits through that client. No network request
occurs when reading these defaults.
"""

from dataclasses import dataclass
import re

from embodied_studio.models.client_settings import client_name
from embodied_studio.models.providers.selection import (
    ADAPTERS,
    BEDROCK_NAMESPACES,
    REGION_PREFIXES,
    bedrock_family,
    is_model_selector,
    model_family,
)

# The Thinking default of every model: a selection, policy or model service that names no effort uses it.
DEFAULT_EFFORT = "high"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str
    display_name: str
    efforts: tuple[str, ...]
    routes: tuple[str, ...]
    native_ids: tuple[tuple[str, str], ...]

    def wire_model(self, provider=None):
        """The native ID on an explicitly selected route; without a route, the registry selector.

        A route is a connection type, never an account. The model host binds a
        selector to its connection's route before any native client starts.
        """
        if provider is not None and provider not in self.routes:
            raise ValueError(
                f"{self.display_name} does not implement {provider} access; choose {', '.join(self.routes)}"
            )
        if provider is None:
            return self.id
        variants = dict(self.native_ids)
        if provider not in variants and "*" not in variants:
            raise ValueError("Select an exact native model ID discovered for this connection")
        return variants.get(provider, variants.get("*"))

    def document(self):
        return {
            "id": self.id,
            "family": self.family,
            "client": client_name(self.family),
            "display_name": self.display_name,
            "default_effort": DEFAULT_EFFORT,
            "efforts": list(self.efforts),
            "routes": list(self.routes),
            "native_ids": dict(self.native_ids),
            "access_verified": False,
        }


_API = ("amazon-bedrock", "openai-compatible")
_GPT = (*_API, "chatgpt", "openai")
_CLAUDE = ("amazon-bedrock", "anthropic", "openai-compatible")
# Each family's official API route.
OFFICIAL_ROUTES = {"gpt": "openai", "claude": "anthropic", "gemini": "google", "kimi": "moonshot", "grok": "xai"}
# How Studio names each model family, in the order it lists them.
FAMILY_NAMES = {"gpt": "GPT", "claude": "Claude", "kimi": "Kimi", "grok": "Grok", "gemini": "Gemini"}
# How Studio names each connection provider. These are connection types, not the official API
# presets, which keep their own names in models/connections.py.
PROVIDER_LABELS = {
    "chatgpt": "ChatGPT account",
    "amazon-bedrock": "Amazon Bedrock",
    "openai-compatible": "Compatible API",
    "openai": "OpenAI API",
    "anthropic": "Anthropic API",
    "google": "Google API",
    "xai": "xAI API",
    "moonshot": "Moonshot API",
}
# Effort vocabularies of each family's client: the candidate Thinking levels of any model of
# that family until its vendor states narrower ones. The host rejects unavailable efforts.
_GPT_EFFORTS = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
_CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_KIMI_EFFORTS = ("default", "none", "low", "medium", "high", "xhigh", "max")
_MOONSHOT_KIMI_EFFORTS = ("default", "low", "high", "max")
_GROK_EFFORTS = ("low", "medium", "high", "xhigh")
_GEMINI_EFFORTS = ("low", "medium", "high", "xhigh")
_FAMILY_EFFORTS = {
    "gpt": _GPT_EFFORTS,
    "claude": _CLAUDE_EFFORTS,
    "kimi": _KIMI_EFFORTS,
    "grok": _GROK_EFFORTS,
    "gemini": _GEMINI_EFFORTS,
}
# Antigravity CLI speaks Gemini's generateContent API, which Amazon Bedrock does not serve.
_GEMINI = ("openai-compatible", "google")
# Connection routes each family's client reaches.
FAMILY_ROUTES = {
    "gpt": _GPT,
    "claude": _CLAUDE,
    "kimi": (*_API, "moonshot"),
    "grok": (*_API, "xai"),
    "gemini": _GEMINI,
}
# The start of an Amazon Bedrock model ID: a cross-region profile or a provider namespace.
_BEDROCK_STYLE = (*REGION_PREFIXES, *BEDROCK_NAMESPACES)

_MODELS = (
    ModelSpec(
        "gpt/gpt-6-astra",
        "gpt",
        "GPT-6 Astra",
        _GPT_EFFORTS,
        _GPT,
        (
            ("amazon-bedrock", "openai.gpt-6-astra"),
            ("openai-compatible", "gpt-6-astra"),
            ("chatgpt", "gpt-6-astra"),
            ("openai", "gpt-6-astra"),
        ),
    ),
    ModelSpec(
        "gpt/gpt-6.1-sol",
        "gpt",
        "GPT-6.1 Sol",
        _GPT_EFFORTS,
        _GPT,
        (
            ("amazon-bedrock", "openai.gpt-6.1-sol"),
            ("openai-compatible", "gpt-6.1-sol"),
            ("chatgpt", "gpt-6.1-sol"),
            ("openai", "gpt-6.1-sol"),
        ),
    ),
    ModelSpec(
        "claude/fable-5.2",
        "claude",
        "Claude Fable 5.2",
        _CLAUDE_EFFORTS,
        _CLAUDE,
        (
            ("amazon-bedrock", "us.anthropic.claude-fable-5-2"),
            ("anthropic", "claude-fable-5-2"),
            ("openai-compatible", "claude-fable-5.2"),
        ),
    ),
    ModelSpec(
        "claude/fable-5.1",
        "claude",
        "Claude Fable 5.1",
        _CLAUDE_EFFORTS,
        _CLAUDE,
        (
            ("amazon-bedrock", "us.anthropic.claude-fable-5-1"),
            ("anthropic", "claude-fable-5-1"),
            ("openai-compatible", "claude-fable-5.1"),
        ),
    ),
    ModelSpec(
        "claude/opus-5.6",
        "claude",
        "Claude Opus 5.6",
        _CLAUDE_EFFORTS,
        _CLAUDE,
        (
            ("amazon-bedrock", "us.anthropic.claude-opus-5-6"),
            ("anthropic", "claude-opus-5-6"),
            ("openai-compatible", "claude-opus-5.6"),
        ),
    ),
    ModelSpec(
        "claude/opus-5.5",
        "claude",
        "Claude Opus 5.5",
        _CLAUDE_EFFORTS,
        _CLAUDE,
        (
            ("amazon-bedrock", "us.anthropic.claude-opus-5-5"),
            ("anthropic", "claude-opus-5-5"),
            ("openai-compatible", "claude-opus-5.5"),
        ),
    ),
    ModelSpec(
        "claude/opus-4.8",
        "claude",
        "Claude Opus 4.8",
        _CLAUDE_EFFORTS,
        _CLAUDE,
        (
            ("amazon-bedrock", "us.anthropic.claude-opus-4-8"),
            ("anthropic", "claude-opus-4-8"),
            ("openai-compatible", "claude-opus-4.8"),
        ),
    ),
    ModelSpec(
        "claude/sonnet-5.5",
        "claude",
        "Claude Sonnet 5.5",
        _CLAUDE_EFFORTS,
        _CLAUDE,
        (
            ("amazon-bedrock", "us.anthropic.claude-sonnet-5-5"),
            ("anthropic", "claude-sonnet-5-5"),
            ("openai-compatible", "claude-sonnet-5.5"),
        ),
    ),
    # No Anthropic API ID is recorded; on Anthropic choose the ID the catalogue lists.
    ModelSpec(
        "claude/haiku-5.5",
        "claude",
        "Claude Haiku 5.5",
        _CLAUDE_EFFORTS,
        _CLAUDE,
        (("amazon-bedrock", "us.anthropic.claude-haiku-5-5"), ("openai-compatible", "claude-haiku-5.5")),
    ),
    # No Moonshot API ID is recorded; on Moonshot choose the ID the catalogue lists.
    ModelSpec(
        "kimi/kimi-k3",
        "kimi",
        "Kimi K3",
        _KIMI_EFFORTS,
        FAMILY_ROUTES["kimi"],
        (("amazon-bedrock", "us.moonshotai.kimi-k3"), ("openai-compatible", "Kimi-K3")),
    ),
    ModelSpec(
        "grok/grok-4.7",
        "grok",
        "Grok 4.7",
        _GROK_EFFORTS,
        (*_API, "xai"),
        (("amazon-bedrock", "us.xai.grok-4.7"), ("openai-compatible", "grok-4.7"), ("xai", "grok-4.7")),
    ),
    ModelSpec(
        "gemini/gemini-4-carbon",
        "gemini",
        "Gemini 4 Carbon",
        ("low", "medium", "high"),
        _GEMINI,
        (("*", "gemini-4-carbon"), ("google", "gemini-4-carbon")),
    ),
    ModelSpec(
        "gemini/gemini-4-neon",
        "gemini",
        "Gemini 4 Neon",
        _GEMINI_EFFORTS,
        _GEMINI,
        (("*", "gemini-4-neon"), ("google", "gemini-4-neon")),
    ),
)


def family_efforts(family, provider=None):
    """Candidate Thinking levels of any model of ``family`` on a connection route."""
    if family not in ADAPTERS:
        raise ValueError(f"Unknown model family: {family}")
    if family == "kimi" and provider == "moonshot":
        return _MOONSHOT_KIMI_EFFORTS
    return _FAMILY_EFFORTS[family]


def route_family(provider, model=None):
    """The family a route itself determines: an official API's, ChatGPT's, or a Bedrock model's provider."""
    official = {route: family for family, route in OFFICIAL_ROUTES.items()}
    if provider in official:
        return official[provider]
    if provider == "chatgpt":
        return "gpt"
    if provider == "amazon-bedrock":
        return bedrock_family(model_id=model)
    return None


def known_models(*, family=None):
    if family is not None and family not in ADAPTERS:
        raise ValueError(f"Unknown model family: {family}")
    return tuple(spec for spec in _MODELS if family is None or spec.family == family)


def _underlying(value):
    for prefix in REGION_PREFIXES:
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


def known_model(identifier, *, provider=None, family=None):
    """The known-model defaults an identifier names, or None; never a reason to hide a model."""
    if not isinstance(identifier, str) or not identifier.strip():
        return None
    name = identifier.strip().lower()
    prefix, _, suffix = name.partition("/")
    for spec in _MODELS:
        if family is not None and spec.family != family:
            continue
        official = provider is not None and provider == OFFICIAL_ROUTES.get(spec.family)
        natives = {native.lower() for route, native in spec.native_ids if not official or route in (provider, "*")}
        matches = name == spec.id or name in natives or prefix == spec.family and suffix in natives
        if not official:
            # Regional inference profiles of a recorded Bedrock model keep their own wire IDs. Official
            # routes accept only their own exact catalog IDs, never an AWS profile ID.
            matches |= "." in name and any(
                _underlying(name) == _underlying(native) for native in natives if "." in native
            )
        if matches:
            return spec
    return None


def resolve_model(identifier, *, provider=None, family=None):
    """Known-model defaults, or the defaults of ``family``'s client for any other exact ID.

    ``family`` comes from the connection or its catalogue. Without one, a registry selector's
    prefix, the route (an official API, ChatGPT, a Bedrock provider namespace) and finally the
    ID's own naming decide.
    """
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("Select a model using family/model or an explicit native model ID")
    raw = identifier.strip()
    selector = is_model_selector(raw)
    prefix = raw.partition("/")[0].lower() if selector else None
    if family is not None and family not in ADAPTERS:
        raise ValueError(f"Unknown model family: {family}")
    if selector and family is not None and prefix != family:
        raise ValueError("Model selector conflicts with the selected model family")
    spec = known_model(raw, provider=provider, family=prefix or family)
    if spec is not None:
        spec.wire_model(provider)
        return spec
    # An explicit ID uses its family's client with the original provider ID, recorded here or not.
    wire = raw.partition("/")[2] if selector else raw
    chosen = prefix or family or route_family(provider, wire) or model_family(wire)
    if chosen is None:
        raise ValueError(
            f"Choose the client family of {identifier}: prefix it with gpt/, claude/, kimi/, "
            "grok/ or gemini/, or select it from the connection's catalogue"
        )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,255}", wire):
        raise ValueError(f"Invalid model ID: {identifier}")
    official = OFFICIAL_ROUTES[chosen]
    if provider == official and "." in wire and wire.lower().startswith(_BEDROCK_STYLE):
        raise ValueError("Use the exact model ID for the official API connection")
    # The host catalog validates model-specific efforts before submission.
    # These defaults describe only the client's parameter vocabulary.
    spec = ModelSpec(
        f"{chosen}/{wire}",
        chosen,
        wire,
        family_efforts(chosen, provider),
        FAMILY_ROUTES[chosen],
        (("*", wire), (official, wire)),
    )
    spec.wire_model(provider)
    return spec


def validate_model_selection(identifier, effort=None, *, provider=None, family=None):
    """Bind a model choice to its client: the exact wire ID, family and effort.

    With ``family`` (from the connection or its catalogue) a plain identifier is an exact wire ID
    and the family's client vocabulary bounds the effort. Registry selectors keep their recorded
    defaults.
    """
    spec = resolve_model(identifier, provider=provider, family=family)
    chosen = DEFAULT_EFFORT if effort is None else effort
    name = identifier.strip()
    catalogued = family is not None and not is_model_selector(name)
    efforts = family_efforts(spec.family, provider) if catalogued else spec.efforts
    if chosen not in efforts:
        raise ValueError(f"Unsupported effort for {spec.id}: {chosen}; choose " + ", ".join(efforts))
    # Fully qualified native identifiers and native catalog IDs are deliberate.
    # Only friendly selectors are mapped to a connection-specific wire name.
    exact = (
        catalogued
        or "/" not in name
        and (name.startswith(_BEDROCK_STYLE) or name in {native for _, native in spec.native_ids})
    )
    return {
        "model": name if exact else spec.wire_model(provider),
        "model_family": spec.family,
        "effort": chosen,
    }


def critic_image_bytes(native_id):
    """Image bytes one task-critic request may carry: 8 MiB on the Amazon Bedrock route of GPT-6 Astra, else 4 MiB."""
    return 8 * 1024**2 if native_id == "openai.gpt-6-astra" else 4 * 1024**2
