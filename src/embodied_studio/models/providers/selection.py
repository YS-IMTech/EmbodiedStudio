"""Select a native client independently from the API service connection."""

from importlib import import_module
from pathlib import Path

ADAPTERS = {
    "gpt": "codex",
    "claude": "claude_sdk",
    "kimi": "kimi_acp",
    "gemini": "gemini_acp",
    "grok": "grok_acp",
}
# Families whose client speaks ACP (Kimi Code, Grok and Antigravity CLIs).
ACP_FAMILIES = tuple(family for family, adapter in ADAPTERS.items() if adapter.endswith("_acp"))
# Families a compatible endpoint can serve; it must speak the client's own API: Responses (Codex, Grok),
# Chat Completions (Kimi), Anthropic Messages (Claude) or generateContent (Gemini).
COMPATIBLE_ENDPOINT_FAMILIES = ("gpt", "claude", "kimi", "grok", "gemini")
# Amazon Bedrock ``providerName`` (normalized) and model-ID namespace of each family with a client.
# Providers without a client here are not offered. Antigravity CLI speaks Gemini's generateContent API,
# which neither Bedrock nor its OpenAI-compatible endpoint serves, so Google models are not offered.
_BEDROCK_PROVIDERS = {
    "anthropic": "claude",
    "openai": "gpt",
    "moonshot": "kimi",
    "moonshotai": "kimi",
    "xai": "grok",
}
# The model-ID namespaces of those providers, e.g. ``anthropic.`` in ``us.anthropic.claude-opus-5-5``.
BEDROCK_NAMESPACES = tuple(name + "." for name in _BEDROCK_PROVIDERS)
# Amazon Bedrock cross-region inference profile prefixes of a model ID.
REGION_PREFIXES = ("us.", "eu.", "apac.", "global.", "in.", "jp.", "au.", "ca.", "us-gov.")


def is_model_selector(model):
    """A route-agnostic registry selector such as ``gpt/gpt-6-astra``."""
    return isinstance(model, str) and model.partition("/")[0].lower() in ADAPTERS and "/" in model


def bedrock_family(provider_name=None, model_id=None):
    """The family of an Amazon Bedrock model from its ``providerName``, else its model-ID namespace.

    Bedrock IDs are ``[region.]<provider>.<model>``; the namespace names the provider, never the family.
    """
    if isinstance(provider_name, str) and provider_name.strip():
        key = "".join(ch for ch in provider_name.lower() if ch.isalnum())
        return _BEDROCK_PROVIDERS.get(key)
    if not isinstance(model_id, str) or "." not in model_id:
        return None
    value = model_id.rsplit("/", 1)[-1].lower()
    for prefix in REGION_PREFIXES:
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    namespace, dot, _ = value.partition(".")
    return _BEDROCK_PROVIDERS.get(namespace) if dot else None


def model_family(model):
    """Infer a family from an ID's own naming, for an ID entered without a family on a route that names none.

    Catalogue rows and connections carry their family explicitly; prefer those everywhere.
    """
    value = str(model).lower()
    if is_model_selector(value):
        return value.partition("/")[0]
    for prefix in REGION_PREFIXES:
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    # Bedrock's provider namespaces, and Google's, which Bedrock lists without a client here.
    for prefix in (*BEDROCK_NAMESPACES, "google."):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    for family in ADAPTERS:
        if value.startswith(family + "-"):
            return family
    return None


def selection(settings):
    """Do not mutate saved settings or substitute a model, effort, or provider.

    An explicit ``model_family`` (from the connection or its catalogue) decides the client. Without
    one, a registry selector names its family and otherwise the settings' route determines it (an
    official API, ChatGPT, a Bedrock provider namespace); a model ID's naming is not consulted.
    """
    explicit = settings.get("model_family")
    if explicit is not None and explicit not in ADAPTERS:
        raise ValueError("Unknown model_family")
    model = settings["model"]
    if explicit is None:
        if is_model_selector(model):
            family = model.partition("/")[0].lower()
        else:
            from embodied_studio.models.providers.registry import route_family

            family = route_family(settings.get("provider"), model)
    elif is_model_selector(model) and model.partition("/")[0].lower() != explicit:
        raise ValueError("Model selector conflicts with the selected model family")
    elif settings.get("provider") == "amazon-bedrock" and bedrock_family(model_id=model) not in (None, explicit):
        # On Bedrock the model's provider decides its family.
        raise ValueError("Model ID conflicts with the selected model family")
    else:
        family = explicit
    if family is None:
        # Settings that name no family and no route run on Codex, the default client.
        family = "gpt"
    return {"model_family": family, "model": settings["model"]}


def validate_family_settings(settings):
    """Family adapter checks on the model host; mutates only option defaults inside ``client``."""
    family = selection(settings)["model_family"]
    if family == "claude":
        from embodied_studio.models.providers.claude.session import validate_claude

        validate_claude(settings)
    elif family in ACP_FAMILIES:
        from embodied_studio.models.clients.acp.session import validate as validate_acp

        validate_acp(settings)


def family_session(settings, workspace, *, resume_thread_id=None, instructions):
    """The native policy session of the selected family; ``instructions`` is its one system prompt."""
    family = selection(settings)["model_family"]
    if family == "claude":
        from embodied_studio.models.providers.claude.session import ClaudePolicySession

        return ClaudePolicySession(
            settings, workspace, resume_thread_id=resume_thread_id, instructions=instructions, policy=True
        )
    if family in ACP_FAMILIES:
        from embodied_studio.models.clients.acp.session import ACPPolicySession

        return ACPPolicySession(settings, workspace, resume_thread_id=resume_thread_id, instructions=instructions)
    from embodied_studio.models.agents.structured import StructuredSession
    from embodied_studio.models.client_settings import MISSING_CLIENT, client_executable

    executable = client_executable(settings)
    if not executable:
        raise FileNotFoundError(MISSING_CLIENT)
    return StructuredSession(
        Path(executable),
        workspace,
        model=settings["model"],
        effort=settings["effort"],
        connection=settings.get("connection"),
        provider=settings.get("provider"),
        resume_thread_id=resume_thread_id,
        compaction=settings.get("compaction"),
        instructions=instructions,
        policy=True,
    )


def needs_client_executable(settings):
    """Structured-session families run a local client executable on the model host."""
    return selection(settings)["model_family"] == "gpt"


def default_client_executable(settings):
    """The client of a structured-session family on this host, or None.

    That client is Codex, whichever runtime authoring uses: the agent executable
    (``EMBODIED_STUDIO_AGENT_EXECUTABLE`` or the deployment profile) when the
    deployment's agent runs on Codex, else ``codex`` on ``PATH``.
    """
    if not needs_client_executable(settings):
        return None
    from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_executable

    found = agent_executable(backend=ACCOUNT_BACKEND)
    return str(found) if found else None


def family_native(family):
    """The native-client hooks of one family adapter (``providers/<family>/native.py``)."""
    if family not in ADAPTERS:
        raise ValueError(f"Unknown model family: {family}")
    return import_module(f"embodied_studio.models.providers.{family}.native")
