"""Grok CLI setup for Grok models, and its native compaction."""

import json
import os
from pathlib import Path

from embodied_studio.models.client_settings import client_command, client_option
from embodied_studio.models.clients.acp.session import slash_compact
from embodied_studio.models.providers.registry import family_efforts
from embodied_studio.models.session.context import check_request, request_view, without_trailing_notes

# The user messages Grok CLI puts after the turn it compacted in on its own: its summary, then a list of the
# images attached earlier in the session.
COMPACTION_NOTES = (
    "This session is being continued from a previous conversation",
    "<image_files>\nImages the user attached earlier in this session",
)
# The shared folder of Grok CLI's file-lock records.
LOCK_RECORDS = "/tmp/grok-file-lock-{uid}"


def configure(owner, home, environment, prompt):
    q = json.dumps
    # The session's validate() has checked the option.
    idle = client_option(owner.settings, "inference_idle_timeout_seconds")
    idle_setting = "" if idle is None else f"inference_idle_timeout_secs = {idle}\n"
    # Official Grok defaults to preserving user input verbatim across /compact,
    # including old images. Let native compaction summarize that input instead.
    environment.update(
        GROK_HOME=str(home),
        EMBODIED_ACP_KEY="loopback-only",
        GROK_TITLE_REFRESH="0",
        GROK_TURN_SUMMARY="0",
        GROK_PROMPT_SUGGESTIONS="0",
        GROK_COMPACTION_VERBATIM_INPUT="0",
    )
    (home / "config.toml").write_text(
        '[models]\ndefault = "robot"\nsession_summary = "robot"\n'
        f"default_reasoning_effort = {q(owner.settings['effort'])}\n" + idle_setting + "[model.robot]\n"
        f"model = {q(owner.settings['model'])}\n"
        f"base_url = {q(owner.endpoint + '/v1')}\n"
        'env_key = "EMBODIED_ACP_KEY"\napi_backend = "responses"\n'
        'reasoning_summary = "none"\n'
        f"reasoning_efforts = {q(family_efforts('grok'))}\n"
        f"context_window = {client_option(owner.settings, 'context_window')}\n"
        + idle_setting
        + '[features]\ntelemetry = "off"\ntitle_refresh = false\nturn_summary = false\n'
        "compaction_verbatim_input = false\n"
        "[telemetry]\ntrace_upload = false\notel_enabled = false\n"
        '[permission]\ndeny = ["*"]\n'
    )
    owner.native_command = [
        client_command(owner.settings)[0],
        "--tools",
        "",
        "--disable-web-search",
        "--system-prompt-override",
        prompt,
        "--reasoning-effort",
        owner.settings["effort"],
        *client_command(owner.settings)[1:],
    ]
    return environment


def release_lock_records(home):
    """Remove the file-lock records a stopped Grok CLI leaves for the files in its home.

    Grok CLI records each lock it holds in one shared folder, whatever TMPDIR says, and keeps the record after
    the process stops. Each record names the locked file, so only this session's are removed.
    """
    prefixes = tuple({str(Path(home).absolute()) + os.sep, str(Path(home).resolve()) + os.sep})
    for record in Path(LOCK_RECORDS.format(uid=os.getuid())).glob("*.slot"):
        try:
            if any(line.startswith(prefixes) for line in record.read_text(errors="replace").splitlines()):
                record.unlink()
        except OSError:
            pass


def bind_reply_schema(data, owner, check):
    """Bind the reply schema to the current turn's request only, never to Grok's own summaries.

    When Grok compacts on its own within a turn, its next request carries the turn's user message first and its
    compaction notes after it, so the turn check takes it for an auxiliary request. Without those notes, it is the
    turn's request only if it carries the system prompt and the complete current turn.
    """
    if check["kind"] == "auxiliary":
        view = without_trailing_notes(request_view(data), COMPACTION_NOTES)
        turn = None if view is None else check_request(view, owner.instructions, owner.current_turn)
        if turn is not None and turn.get("current_turn") and not turn.get("failure"):
            check.update(kind=turn["kind"], current_turn=True, after_client_compaction=True)
    if check["kind"] != "decision":
        return False
    data.setdefault("text", {})["format"] = {
        "type": "json_schema",
        "name": "robot_decision",
        "strict": True,
        "schema": owner.current_turn["schema"],
    }
    return True


def turn_compactions(owner, records, capacity):
    """Compactions Grok CLI ran on its own inside a decision turn, at its context limit.

    Each shows as the turn's request that follows it, which bind_reply_schema marks; a retry of that request belongs
    to the same compaction. Grok's summary request carries only part of its history, so the images before are those
    the turn started with.
    """
    found, following = [], False
    for record in records:
        if record.get("state") != "completed":
            continue
        marked = bool(record.get("check", {}).get("after_client_compaction"))
        if marked and not following:
            found.append(
                {
                    "method": "auto",
                    "before_images": capacity["active_images"],
                    "before_image_bytes": capacity["active_image_bytes"],
                    "after_images": record["images"],
                    "after_image_bytes": record["image_bytes"],
                }
            )
        following = marked
    return found


def schema_binding(owner):
    return "text.format"


async def compact(owner):
    """Compact with Grok's public /compact command, which it acknowledges after its summary request."""
    return await slash_compact(owner)
