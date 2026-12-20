"""Claude Agent SDK agent runtime backend: Claude Code in a private worker process."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path


class ClaudeBackend:
    name = "claude"
    # The Claude Agent SDK runs Claude-family models; authoring lists a connection's Claude catalogue.
    model_family = "claude"

    @property
    def display_name(self):
        """The runtime's client name, as configs/agent-clients.json gives it."""
        from embodied_studio.models.client_versions import client_name

        return client_name(self.model_family)

    def default_executable(self):
        """The Claude Code CLI bundled with the installed SDK, or None."""
        from embodied_studio.models.providers.claude.session import sdk_path

        sdk = sdk_path({})
        cli = Path(sdk) / "claude_agent_sdk" / "_bundled" / "claude" if sdk else None
        return str(cli) if cli is not None and cli.is_file() else None

    def owns_sign_in(self, provider):
        """Claude routes use host credentials; no account signs in through this runtime."""
        return False

    def check_installation(self, executable):
        """The SDK within its verified version range and its CLI starting; no model is called."""
        import subprocess

        from embodied_studio.models.agents.runtime import AgentRuntimeError
        from embodied_studio.models.providers.claude.session import require_sdk

        require_sdk({})
        try:
            done = subprocess.run([str(executable), "--version"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as error:
            raise AgentRuntimeError("The Claude Code CLI of the Claude Agent SDK did not start") from error
        if done.returncode != 0:
            raise AgentRuntimeError("The Claude Code CLI of the Claude Agent SDK did not start")
        return "Claude Agent SDK with " + done.stdout.strip()

    def check_distribution(self, executable):
        """The installation check without a sign-in or a model request."""
        return {
            "binary": str(executable),
            "protocol": self.check_installation(executable),
            "model_requests": 0,
            "authentication_used": False,
        }

    def launch(self, executable, workspace, *, model, effort, connection=None, provider=None):
        """The session settings of a selection, validated before any turn is requested."""
        from embodied_studio.models.providers.claude.session import validate_claude, worker_environment

        settings = {"model": model, "effort": effort, "client": {"executable": str(executable)}}
        settings.update({key: value for key, value in (("connection", connection), ("provider", provider)) if value})
        validate_claude(settings)
        # The route and its credential must resolve on this host.
        worker_environment(settings, Path(workspace))
        return settings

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
        from embodied_studio.models.agents.backends.claude.session import ClaudeAuthoringSession

        settings = self.launch(
            executable, workspace, model=model, effort=effort, connection=connection, provider=provider
        )
        session = ClaudeAuthoringSession(settings, workspace, tools, inherited_fds=inherited_fds)
        try:
            yield session
        finally:
            await session.close()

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
    ):
        from embodied_studio.models.providers.claude.session import ClaudePolicySession
        from embodied_studio.models.token_accounting import operation_factory

        settings = self.launch(
            executable, workspace, model=model, effort=effort, connection=connection, provider=provider
        )
        if compaction is not None:
            settings["compaction"] = compaction
        return ClaudePolicySession(
            settings,
            workspace,
            resume_thread_id=resume_thread_id,
            instructions=instructions,
            usage=lambda: operation_factory(workspace)(),
        )


BACKEND = ClaudeBackend()
