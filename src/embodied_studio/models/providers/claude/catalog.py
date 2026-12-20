"""Read supported reasoning modes from the installed native Claude harness."""

import importlib.util
from pathlib import Path
import tempfile

from embodied_studio.models.client_settings import client
from embodied_studio.models.providers.claude.session import ClaudePolicySession, is_claude, sdk_path
from embodied_studio.models.providers.registry import DEFAULT_EFFORT, family_efforts, known_models

# The route of a connection; everything else in settings belongs to the family the caller selected.
ROUTE_FIELDS = ("connection", "provider", "endpoint")
# The catalog source of the models listed here: the native server's model list.
SOURCE = "claude-agent-sdk/native-server-info"


def _selects_claude(settings):
    """Whether the settings select a model of this family: explicitly, or by its Claude ID."""
    from embodied_studio.models.providers.selection import selection

    if settings.get("model_family"):
        return selection(settings)["model_family"] == "claude"
    return is_claude(settings["model"])


def configured(settings):
    return (
        _selects_claude(settings)
        or sdk_path(settings)
        or client(settings).get("python")
        or importlib.util.find_spec("claude_agent_sdk") is not None
    )


async def discover(settings, workspace):
    from embodied_studio.models.connections import known_provider

    models = []
    selected = settings["model"]
    chosen = _selects_claude(settings)
    # Beside another family's model, the registered Claude models on Bedrock, by their names.
    names = {spec.wire_model("amazon-bedrock"): spec.display_name for spec in known_models(family="claude")}
    models_to_discover = (selected,) if chosen else names
    # Listing Claude beside another family's model keeps only the connection: that family's client
    # executable and compaction limits would start the wrong program or exceed Claude's image capacity.
    base = settings if chosen else {key: settings[key] for key in ROUTE_FIELDS if key in settings}
    Path(workspace).mkdir(parents=True, exist_ok=True)
    for model in models_to_discover:
        current = {**base, "model": model, "effort": DEFAULT_EFFORT}
        # The catalogue reads the native server's model list; no request is sent and no workspace is kept.
        with tempfile.TemporaryDirectory(prefix="claude-catalog-", dir=workspace) as folder:
            instructions = "Report this model's capabilities."
            async with ClaudePolicySession(current, Path(folder) / "session", instructions=instructions) as session:
                await session.start({"type": "object"})
                entries = session.capabilities.get("models", [])
            match = next((entry for entry in entries if entry.get("resolvedModel") == model), None)
            if not match or not match.get("supportsAdaptiveThinking"):
                raise ValueError("Installed Claude harness cannot declare the selected model's capabilities")
            efforts = match.get("supportedEffortLevels", [])
            if not efforts or any(e not in family_efforts("claude") for e in efforts):
                raise ValueError("Unknown Claude reasoning capability format")
            models.append(
                {
                    "model": model,
                    "display_name": names.get(model, model),
                    "model_family": "claude",
                    "efforts": efforts,
                    "default_effort": DEFAULT_EFFORT,
                    "reasoning_configurable": True,
                    "backend": "claude_agent_sdk",
                    "provider": known_provider(base) or "amazon-bedrock",
                    "catalog_source": SOURCE,
                    "access_verified": False,
                }
            )
    return models
