"""Stopping an interrupted episode with a diagnostic record, never with a fresh restart."""

from datetime import UTC, datetime
from pathlib import Path

from embodied_studio.json_files import write_json


class EpisodeContinuationRequired(BaseException):
    """Do not let a generic per-layout handler initialize another episode."""


def stop_without_reset(env, reason):
    """Retain an honest diagnostic and stop; no fresh process/seed/reset."""
    guard = getattr(env, "_episode_budget_guard", None)
    counts = getattr(env, "take_action_cnt", None)
    counters = (
        counts.tolist() if hasattr(counts, "tolist") else list(counts) if isinstance(counts, (list, tuple)) else None
    )
    evidence = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "run_id": getattr(env, "run_id", None),
        "status": "owner_required_no_proven_episode_checkpoint",
        "reason": str(reason),
        "executed_action_counters": counters,
        "episode_budget": guard.report() if guard is not None else None,
        "limitation": "Diagnostic counters do not restore physics, policy, scoring or pending actions.",
    }
    write_json(Path(env.save_dir) / "continuation-required.json", evidence, canonical=True, durable=True)
    raise EpisodeContinuationRequired(str(reason))
