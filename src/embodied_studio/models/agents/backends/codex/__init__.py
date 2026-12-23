"""Codex agent runtime backend (codex app-server)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path


class CodexBackend:
    name = "codex"
    # Codex runs GPT-family models; authoring lists a connection's GPT-family catalogue.
    model_family = "gpt"

    @property
    def display_name(self):
        """The runtime's client name, as configs/agent-clients.json gives it."""
        from embodied_studio.models.client_settings import client_name

        return client_name(self.model_family)

    def default_executable(self):
        """The ``codex`` executable on this host's PATH, or None."""
        import shutil

        return shutil.which("codex")

    def owns_sign_in(self, provider):
        """Whether this runtime signs in accounts of the given connection route."""
        from embodied_studio.models.agents.backends.codex.accounts import SIGN_IN_PROVIDER

        return provider == SIGN_IN_PROVIDER

    def account_home(self):
        """This host's own Codex home, which holds the sign-in Studio may import."""
        from embodied_studio.models.agents.backends.codex.accounts import codex_home

        return codex_home()

    def accounts(self, executable, store):
        from embodied_studio.models.agents.backends.codex.accounts import CodexAccounts

        return CodexAccounts(executable, store)

    def login_imports(self):
        """Local sign-ins the user may import into a connection after confirming."""
        from embodied_studio.models.agents.backends.codex.accounts import SIGN_IN_PROVIDER, existing_login

        found = existing_login()
        if found is None:
            return []
        home = str(Path.home())
        location = found["path"]
        location = "~" + location[len(home) :] if location.startswith(home + "/") else location
        return [
            {
                "backend": self.name,
                "kind": found["kind"],
                "provider": SIGN_IN_PROVIDER,
                "location": location,
                "label": "Codex ChatGPT sign-in",
            }
        ]

    def import_login(self, store, identity, *, label=None):
        from embodied_studio.models.agents.backends.codex.accounts import import_login

        return import_login(store, identity, label=label)

    def invalidate_catalog(self, store, identity):
        from embodied_studio.models.agents.backends.codex.accounts import invalidate_catalog

        invalidate_catalog(store, identity)

    def check_installation(self, executable):
        from embodied_studio.models.agents.backends.codex.installation import check_installation

        return check_installation(executable)

    def check_distribution(self, executable):
        from embodied_studio.models.agents.backends.codex.installation import check_distribution

        return check_distribution(Path(executable))

    def launch(self, executable, workspace, *, model, effort, connection=None, provider=None):
        from embodied_studio.models.agents.backends.codex.launch import app_server_settings

        return app_server_settings(
            executable, workspace, model=model, effort=effort, connection=connection, provider=provider
        )

    def server(self, command, workspace, *, environment=None, upstream=None, inherited_fds=()):
        from embodied_studio.models.agents.backends.codex.app_server import AppServer

        return AppServer(
            command,
            workspace,
            environment=environment,
            upstream=upstream,
            inherited_fds=inherited_fds,
            require_code_execution=True,
        )

    @asynccontextmanager
    async def authoring_session(
        self,
        executable,
        workspace,
        *,
        model,
        effort,
        tools,
        connection=None,
        provider=None,
        inherited_fds=(),
    ):
        from embodied_studio.models.agents.backends.codex.launch import RELAY_PROVIDER
        from embodied_studio.models.agents.backends.codex.session import CodexAuthoringSession

        command, environment, upstream = self.launch(
            executable, workspace, model=model, effort=effort, connection=connection, provider=provider
        )
        async with self.server(
            command, workspace, environment=environment, upstream=upstream, inherited_fds=inherited_fds
        ) as server:
            yield CodexAuthoringSession(server, tools, provider=RELAY_PROVIDER)

    def structured_session(
        self,
        executable,
        workspace,
        *,
        instructions,
        model,
        effort,
        connection=None,
        provider=None,
        resume_thread_id=None,
        compaction=None,
        policy=False,
    ):
        from embodied_studio.models.agents.backends.codex.structured import CodexStructuredSession

        return CodexStructuredSession(
            Path(executable),
            Path(workspace),
            instructions=instructions,
            model=model,
            effort=effort,
            connection=connection,
            provider=provider,
            resume_thread_id=resume_thread_id,
            compaction=compaction,
            policy=policy,
        )

    async def discover_catalog(self, executable, workspace, *, model, effort, connection=None, provider=None):
        from embodied_studio.models.agents.backends.codex.catalog import discover_catalog

        return await discover_catalog(
            executable, workspace, model=model, effort=effort, connection=connection, provider=provider
        )


BACKEND = CodexBackend()
