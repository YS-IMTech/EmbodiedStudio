"""Agent runtime backends available to authoring and the critics."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
import json
import os
from pathlib import Path

# Backend name -> module exposing ``BACKEND``. Adding a runtime adds one entry here.
AGENT_BACKENDS = {
    "codex": "embodied_studio.models.agents.backends.codex",
    "claude": "embodied_studio.models.agents.backends.claude",
}
# ChatGPT sign-in and the GPT catalogue run on Codex, whichever runtime authoring uses.
ACCOUNT_BACKEND = "codex"


@lru_cache(maxsize=1)
def agent_defaults():
    """Default backend, model and effort from ``configs/agent.json``; none is fixed in code."""
    from embodied_studio.resources.paths import resource_root

    value = json.loads((resource_root() / "configs/agent.json").read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != 1
        or set(value) != {"schema_version", "purpose", "backend", "model", "effort"}
        or value["backend"] not in AGENT_BACKENDS
        or any(not isinstance(value[key], str) or not value[key].strip() for key in ("model", "effort"))
    ):
        raise ValueError("configs/agent.json must name a registered backend, a model and an effort")
    return {key: value[key] for key in ("backend", "model", "effort")}


def agent_backend(name: str | None = None):
    selected = name or agent_defaults()["backend"]
    if selected not in AGENT_BACKENDS:
        raise ValueError("Choose a registered agent runtime backend: " + ", ".join(sorted(AGENT_BACKENDS)))
    return import_module(AGENT_BACKENDS[selected]).BACKEND


def deployment_agent():
    """The agent runtime named by the deployment profile in ``STUDIO_DEPLOY``, if any."""
    directory = os.environ.get("STUDIO_DEPLOY")
    if not directory:
        return {}
    path = Path(directory) / "profiles.json"
    try:
        authoring = json.loads(path.read_text(encoding="utf-8")).get("authoring") or {}
    except (OSError, ValueError):
        return {}
    agent = authoring.get("agent") if isinstance(authoring, dict) else None
    return {k: agent[k] for k in ("backend", "executable") if isinstance(agent, dict) and agent.get(k)}


def agent_executable(explicit=None, *, backend=None):
    """Explicit option, then ``EMBODIED_STUDIO_AGENT_EXECUTABLE``, the deployment profile, and PATH.

    The deployment's executable belongs to the runtime it was written for; another runtime uses its own.
    """
    if explicit is not None:
        return Path(explicit)
    deployed = deployment_agent()
    if backend in (None, deployed.get("backend", agent_defaults()["backend"])):
        for value in (os.environ.get("EMBODIED_STUDIO_AGENT_EXECUTABLE"), deployed.get("executable")):
            if value:
                return Path(value)
    found = agent_backend(backend).default_executable()
    return Path(found) if found else None


def family_runtimes():
    """Each model family's runtime: authoring and the critics run a model with its family's runtime."""
    return {backend.model_family: backend for backend in map(agent_backend, AGENT_BACKENDS)}


def runtime_names():
    """The families authoring runs and their runtimes, as messages name them."""
    return ", ".join(f"{family} on {backend.display_name}" for family, backend in family_runtimes().items())


def bind_agent_model(model, *, connection=None, provider=None):
    """The native model ID of a registry selector on the agent's connection route; other IDs verbatim."""
    from embodied_studio.models.providers.selection import is_model_selector

    if not is_model_selector(model):
        return model
    from embodied_studio.models.connections import provider_for
    from embodied_studio.models.providers.registry import resolve_model

    route = provider_for(
        {key: value for key, value in (("connection", connection), ("provider", provider)) if value is not None}
    )
    return resolve_model(model, provider=route).wire_model(route)
