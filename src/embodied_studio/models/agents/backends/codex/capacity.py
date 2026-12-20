"""Read-only capacity observations from the owned Codex rollout.

Never constructs, truncates or injects model history. A completed native
compaction's replacement_history is authoritative; the archived prefix is not
the active context. Unknown formats fail closed rather than guessing zero.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

# Each owned rollout must match this structural reader profile; configs/agent-clients.json names the Codex
# releases verified with it.
ROLLOUT_PROFILE = "responses-items-native-replacement-history"


class CapacityUnavailable(RuntimeError):
    pass


def _verified(cli_version):
    from embodied_studio.models.client_versions import supported_range, version_tuple

    low, high = supported_range("gpt")
    version = version_tuple(cli_version)
    return version is not None and low <= version <= high


def image_count(items, *, omit_codex_tool_declarations=False):
    """Count protocol image blocks, without counting data URLs inside text."""
    if isinstance(items, str):
        return 0  # Responses permits plain text input/message content.
    if not isinstance(items, list):
        raise CapacityUnavailable("Native history is not a list")
    total = 0
    for item in items:
        if not isinstance(item, dict):
            raise CapacityUnavailable("Unknown native history item")
        kind = item.get("type")
        if kind in ("input_image", "output_image", "localImage", "image"):
            total += 1
        elif kind == "image_url":
            total += 1
        elif kind == "message" or (kind is None and item.get("role") in ("user", "assistant", "system", "developer")):
            total += image_count(item.get("content", []), omit_codex_tool_declarations=omit_codex_tool_declarations)
        elif omit_codex_tool_declarations and kind == "additional_tools" and item.get("role") == "developer":
            # The public Responses policy relay omits this private declaration.
            continue
        elif kind in ("function_call_output", "custom_tool_call_output"):
            # Policy sessions cannot execute tools; a tool-bearing restored
            # context needs explicit qualification, not a guessed image count.
            raise CapacityUnavailable("Unexpected tool output in policy history")
        elif kind not in (
            "input_text",
            "output_text",
            "text",
            "reasoning",
            "compaction",
            "function_call",
            "custom_tool_call",
        ):
            raise CapacityUnavailable("Unrecognized native history block")
    return total


class NativeCapacity:
    def __init__(self, home, thread_id, *, limit=100, rollout_path=None, omit_codex_tool_declarations=False):
        self.home = Path(home).resolve()
        self.thread_id = thread_id
        self.limit = limit
        self.omit_codex_tool_declarations = omit_codex_tool_declarations
        self.path = Path(rollout_path) if rollout_path else None
        self.last_turn = None
        self.offset = 0
        self.images = 0
        self.compactions = 0
        self.identity = None
        self.open_turn = None
        self.completed_turn = None
        self.initialized = False
        self.cli_version = None
        # What the owned thread itself recorded: its base instructions, latest user message and the images
        # each compaction kept. A route without a Studio relay is checked from these.
        self.base_instructions = None
        self.last_user_message = None
        self.kept_after_compaction = []

    def _path(self):
        if self.path is None:
            paths = list((self.home / "sessions").glob(f"**/*-{self.thread_id}.jsonl"))
            if len(paths) != 1:
                raise CapacityUnavailable("Owned native rollout is not available")
            self.path = paths[0]
        resolved = self.path.resolve(strict=True)
        if not resolved.is_relative_to(self.home / "sessions") or self.path.is_symlink():
            raise CapacityUnavailable("Native rollout is outside the owned session home")
        return resolved

    def snapshot(self, *, expected_turn=None, fresh=False):
        if fresh and self.last_turn is None and not self.initialized:
            # Only the newly-created, never-submitted thread may start at zero.
            return {"active_images": 0, "compactions": 0, "source": "new_empty_thread"}
        path = self._path()
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if self.identity is not None and (identity != self.identity or stat.st_size < self.offset):
            raise CapacityUnavailable("Native rollout was replaced or shortened")
        self.identity = identity
        with path.open("rb") as stream:
            stream.seek(self.offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    # The native writer may still be flushing its final event.
                    stream.seek(start)
                    break
                event = json.loads(line)
                if not isinstance(event, dict) or not isinstance(event.get("payload"), dict):
                    raise CapacityUnavailable("Unknown native rollout record shape")
                kind, payload = event.get("type"), event.get("payload", {})
                if kind == "session_meta":
                    if payload.get("id") != self.thread_id:
                        raise CapacityUnavailable("Native rollout identity does not match its owner")
                    version = payload.get("cli_version")
                    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][^\s]+)?", version):
                        raise CapacityUnavailable("Native rollout lacks a valid CLI identity")
                    self.cli_version = payload["cli_version"]
                    instructions = payload.get("base_instructions")
                    if isinstance(instructions, dict) and isinstance(instructions.get("text"), str):
                        self.base_instructions = instructions["text"]
                    self.initialized = True
                elif kind == "response_item":
                    self.images += image_count(
                        [payload], omit_codex_tool_declarations=self.omit_codex_tool_declarations
                    )
                    if payload.get("type") == "message" and payload.get("role") == "user":
                        self.last_user_message = payload
                elif kind == "compacted":
                    self.images = image_count(
                        payload.get("replacement_history"),
                        omit_codex_tool_declarations=self.omit_codex_tool_declarations,
                    )
                    self.compactions += 1
                    self.kept_after_compaction.append(self.images)
                elif kind == "event_msg":
                    if payload.get("type") == "task_started":
                        self.open_turn = payload.get("turn_id")
                    elif payload.get("type") == "task_complete":
                        self.completed_turn = payload.get("turn_id")
                        self.open_turn = None
                    elif payload.get("type") == "thread_rolled_back":
                        raise CapacityUnavailable("Rolled-back policy history is not qualified")
                elif kind not in ("world_state", "turn_context", "token_usage_record"):
                    raise CapacityUnavailable("Unrecognized native rollout record")
                self.offset = stream.tell()
        if not self.initialized or self.open_turn is not None:
            raise CapacityUnavailable("Native history is not at a completed boundary")
        if expected_turn and self.completed_turn != expected_turn:
            raise CapacityUnavailable("Native completion has not reached the rollout")
        self.last_turn = self.completed_turn
        return {
            "active_images": self.images,
            "compactions": self.compactions,
            "completed_turn": self.completed_turn,
            "source": "native_rollout",
            "rollout_bytes_read": self.offset,
            "image_limit": self.limit,
            "cli_version": self.cli_version,
            "reader_profile": ROLLOUT_PROFILE,
            "verified_client": _verified(self.cli_version),
        }
