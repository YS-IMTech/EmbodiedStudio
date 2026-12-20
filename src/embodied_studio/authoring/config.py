"""Shared construction configuration for Python, CLI and Studio.

``agent`` selects the authoring agent runtime: its backend, the executable on
this host, the model and effort, and the model connection. ``critics`` may
choose another model or effort for both critics; a missing value follows the
agent. Defaults come from ``configs/agent.json``. A build runs on the runtime
of its model's family (``with_model_runtime``), and the critics follow it.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path

from embodied_studio.authoring.tools.native import NativeSettings
from embodied_studio.simulation.physics.physics import positive

AGENT_FIELDS = ("backend", "executable", "model", "effort", "connection", "provider")
CRITIC_FIELDS = ("model", "effort")
# Studio and CLI selection names mapped onto the nested configuration.
SELECTION_FIELDS = {
    "model": ("agent", "model"),
    "effort": ("agent", "effort"),
    "connection": ("agent", "connection"),
    "provider": ("agent", "provider"),
    "critic_model": ("critics", "model"),
    "critic_effort": ("critics", "effort"),
}


@dataclass(frozen=True)
class AuthoringConfig:
    agent: dict
    blender_binary: str
    sim_python: str
    timeout: float
    build_timeout: float
    native_timeout: float
    gpu: str
    critics: dict = field(default_factory=dict)

    def __post_init__(self):
        from embodied_studio.models.agents.registry import agent_backend, agent_defaults
        from embodied_studio.models.connections import validate_identity

        if not isinstance(self.agent, dict) or set(self.agent) - set(AGENT_FIELDS):
            raise ValueError("authoring.agent accepts " + ", ".join(AGENT_FIELDS))
        if not isinstance(self.critics, dict) or set(self.critics) - set(CRITIC_FIELDS):
            raise ValueError("authoring.critics accepts model and effort")
        defaults = agent_defaults()
        agent = {key: self.agent.get(key) for key in AGENT_FIELDS}
        for key in ("backend", "model", "effort"):
            if agent[key] is None:
                agent[key] = defaults[key]
        backend = agent_backend(agent["backend"])
        if agent["executable"] is None:
            agent["executable"] = backend.default_executable()
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "critics", {k: v for k, v in self.critics.items() if v is not None})
        validate_identity(agent["connection"], agent["provider"])
        for name, value in (
            ("agent.executable", agent["executable"]),
            ("blender_binary", self.blender_binary),
            ("sim_python", self.sim_python),
        ):
            path = Path(value) if isinstance(value, str) and value else None
            if path is None or not path.is_absolute() or not path.is_file():
                raise ValueError(f"Configure an absolute executable path for {name}")
        for name in ("timeout", "build_timeout", "native_timeout"):
            positive(getattr(self, name), name)
        self.native_settings()
        for key in ("model", "effort"):
            if not isinstance(agent[key], str) or not agent[key].strip():
                raise ValueError("Select an authoring model and effort")
            value = self.critics.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"Select a nonempty critic {key}, or omit it to follow the agent")

    @property
    def backend(self):
        return self.agent["backend"]

    @property
    def executable(self):
        return self.agent["executable"]

    @property
    def model(self):
        return self.agent["model"]

    @property
    def effort(self):
        return self.agent["effort"]

    @property
    def connection(self):
        return self.agent["connection"]

    @property
    def provider(self):
        return self.agent["provider"]

    @property
    def critic_model(self):
        return self.critics.get("model") or self.model

    @property
    def critic_effort(self):
        return self.critics.get("effort") or self.effort

    def with_selection(self, **selection):
        """Apply Studio/CLI selection names (model, effort, connection, provider, critic_model, critic_effort)."""
        unknown = set(selection) - set(SELECTION_FIELDS)
        if unknown:
            raise ValueError("Unknown authoring selection: " + ", ".join(sorted(unknown)))
        nested = {"agent": dict(self.agent), "critics": dict(self.critics)}
        for name, value in selection.items():
            group, key = SELECTION_FIELDS[name]
            nested[group][key] = value
        if "connection" in selection and "provider" not in selection:
            nested["agent"]["provider"] = None
        return replace(self, **nested)

    def with_model_runtime(self):
        """This configuration on the runtime that runs its model's family; the critics follow it.

        A deployment names one runtime and its executable. A model of another family runs on
        that family's runtime with that runtime's own executable.
        """
        from embodied_studio.models.agents.registry import (
            agent_backend,
            agent_executable,
            family_runtimes,
            runtime_names,
        )
        from embodied_studio.models.client_settings import MISSING_CLIENT
        from embodied_studio.models.providers.selection import selection
        from embodied_studio.models.service.settings import bind_model_route

        route = {key: self.agent[key] for key in ("connection", "provider") if self.agent[key] is not None}

        def family(model):
            return selection(bind_model_route({**route, "model": model}, require_connection=False))["model_family"]

        chosen = family(self.model)
        if family(self.critic_model) != chosen:
            raise ValueError("The critics run on the authoring agent's runtime; choose a critic model of its family")
        if agent_backend(self.backend).model_family == chosen:
            return self
        backend = family_runtimes().get(chosen)
        if backend is None:
            raise ValueError(f"Build runs these model families: {runtime_names()}. Choose one of their models")
        executable = agent_executable(backend=backend.name)
        if executable is None:
            raise ValueError(MISSING_CLIENT)
        return replace(self, agent={**self.agent, "backend": backend.name, "executable": str(executable)})

    def catalog_settings(self):
        """Model-catalog settings of the agent runtime on its selected connection."""
        from embodied_studio.models.agents.registry import bind_agent_model

        route = {key: self.agent[key] for key in ("connection", "provider") if self.agent[key] is not None}
        return {
            **route,
            "model": bind_agent_model(self.model, **route),
            "effort": self.effort,
            "client": {"executable": self.executable},
        }

    def native_settings(self):
        return NativeSettings(Path(self.sim_python), self.native_timeout, self.gpu)
