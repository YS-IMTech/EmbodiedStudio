"""A read-only multimodal session that returns one JSON decision per turn.

The evaluated GPT policy and both critics share this session: the selected
backend owns capacity admission, compaction, metering and cancellation. A
policy session returns its reply text unvalidated and checks every request.
"""

from __future__ import annotations

from pathlib import Path

from embodied_studio.models.agents.registry import agent_backend


class StructuredSession:
    instructions = ""

    def __init__(
        self,
        executable: Path,
        workspace: Path,
        *,
        model: str,
        effort: str,
        connection=None,
        provider=None,
        resume_thread_id=None,
        compaction=None,
        instructions=None,
        backend=None,
        policy=False,
    ):
        # The evaluated GPT policy always runs on Codex, whatever runtime authoring uses; only Codex runs
        # policy sessions.
        options = {"policy": True} if policy else {}
        self._session = agent_backend("codex" if policy else backend).structured_session(
            executable,
            workspace,
            instructions=instructions or self.instructions,
            model=model,
            effort=effort,
            connection=connection,
            provider=provider,
            resume_thread_id=resume_thread_id,
            compaction=compaction,
            **options,
        )

    async def __aenter__(self):
        await self._session.__aenter__()
        return self

    async def __aexit__(self, *details):
        return await self._session.__aexit__(*details)

    async def decide(
        self,
        text: str,
        image_paths: list[Path],
        schema: dict,
        *,
        timeout: float | None,
        content_items=None,
        after_compaction=None,
    ) -> dict:
        return await self._session.decide(
            text, image_paths, schema, timeout=timeout, content_items=content_items, after_compaction=after_compaction
        )

    def __getattr__(self, name):
        # Session state (thread_id, last_diagnostic, persistent_thread_id, ...) lives on the backend session.
        if name == "_session":
            raise AttributeError(name)
        return getattr(self._session, name)
