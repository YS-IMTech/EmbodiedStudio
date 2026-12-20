"""Bounded optional appearance work after the required construction checks.

This controller schedules the existing author, not another agent. A retained
candidate is selected explicitly; a visual judgment is never physics evidence.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

from embodied_studio.json_files import write_json
from embodied_studio.models.agents.tools import Tool, ToolResult
from embodied_studio.tasks.core import inventory

# Limits of a refinement request.
MIN_ROUNDS, MAX_ROUNDS = 0, 5
MIN_SECONDS, MAX_SECONDS = 1, 7200
MAX_FOCUS, MAX_FOCUS_CHARS = 16, 500


@dataclass(frozen=True)
class AppearanceOptions:
    rounds: int = 3
    focus: tuple[str, ...] = ()
    max_seconds: int = 600
    allow_early_finish: bool = True

    @classmethod
    def parse(cls, value=None):
        value = {} if value is None else value
        if not isinstance(value, dict) or set(value) - {"rounds", "focus", "max_seconds", "allow_early_finish"}:
            raise ValueError("appearance_refinement accepts rounds, focus, max_seconds and allow_early_finish")
        value = {**cls().document(), **value}  # The field defaults fill omitted keys.
        rounds, seconds, focus, early = (value[k] for k in ("rounds", "max_seconds", "focus", "allow_early_finish"))
        if type(early) is not bool:
            raise ValueError("appearance_refinement.allow_early_finish must be a boolean")
        if type(rounds) is not int or not MIN_ROUNDS <= rounds <= MAX_ROUNDS:
            raise ValueError(f"appearance_refinement.rounds must be an integer from {MIN_ROUNDS} to {MAX_ROUNDS}")
        if type(seconds) is not int or not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise ValueError(
                f"appearance_refinement.max_seconds must be an integer from {MIN_SECONDS} to {MAX_SECONDS}"
            )
        if (
            not isinstance(focus, list)
            or len(focus) > MAX_FOCUS
            or any(not isinstance(v, str) or not v.strip() or len(v) > MAX_FOCUS_CHARS for v in focus)
        ):
            raise ValueError(f"appearance_refinement.focus must list up to {MAX_FOCUS} short descriptions")
        return cls(rounds, tuple(focus), seconds, early)

    def document(self):
        return {**asdict(self), "focus": list(self.focus)}

    def instructions(self):
        if not self.rounds:
            return ""
        return """
Optional reference-guided appearance refinement is enabled. Read
construction_library/guides/construction/appearance-refinement.md. Meet the original main appearance and all required
physical checks first. The host then schedules bounded extra rounds in THIS same
conversation. For each round compare the reference and native object/scene views
under fixed camera and lighting; retain a short, specific discrepancy list.
Use arbitrary Blender code, shaders, UVs, baking or custom textures; library
examples are optional knowledge, never a whitelist of available appearances.
Repair selected objects locally. Do not disguise openings or other geometry
defects with textures, or change task meaning, scoring or policy inputs.
After checking the changed candidate with studio_finish_construction and the
existing Critic, explicitly keep or revert it with studio_appearance_decision.
If a complete reference/current-image comparison identifies no useful edit,
choose reviewed with concrete evidence and remaining differences. This records a
review without pretending an edit occurred. A passed required-appearance check
alone is not a sufficient optional comparison. Complete one decision per host
round, then end your turn so the host can schedule the next review in this same
conversation. Early finish is available only when allow_early_finish is true.
Budget exhaustion selects the last checked candidate and reports omissions; it
never waives an unmet mandatory requirement.
Requested options: """ + json.dumps(self.document(), ensure_ascii=False)


def resolve_refinement(previous=None, package=None, override=None, *, new_scene_edit=False):
    """Resolve per-edit options without rewriting retained requests or budgets."""
    inherited = (
        AppearanceOptions.parse(previous["appearance_refinement"])
        if previous is not None
        else AppearanceOptions.parse(package)
        if package is not None
        else None
    )
    selected = AppearanceOptions.parse(override) if override is not None else inherited
    if override is not None and inherited is not None and selected != inherited and not new_scene_edit:
        raise ValueError("Appearance options cannot change within a resumed request; submit a new scene edit")
    return selected.document() if selected is not None else None


class AppearanceRefinement:
    """Checkpoint optional edits without overwriting checked build artifacts."""

    def __init__(self, completion, options: AppearanceOptions):
        self.completion = completion
        self.options = options
        self.phase = "waiting_for_base" if options.rounds else "disabled"
        self.started = None
        self.used = 0
        self.modified = 0
        self.accepted = 0
        self.end_reason = "disabled" if not options.rounds else None
        self.selected = None
        self.events = []
        self.root = completion.workspace.root / "evidence" / f"appearance-{uuid4().hex}"
        self.tools = [
            Tool(
                "studio_appearance_decision",
                "Keep a newly checked optional appearance candidate, revert to the last checked "
                "source/candidate, record an unchanged review, or finish early with the last checked "
                "candidate when early finish is allowed. Keep requires completed native checks and the "
                "existing Critic. Supply a concrete reference comparison and remaining differences; never "
                "invent a similarity score. Revert is allowed for a failed or unhelpful attempt.",
                {
                    "type": "object",
                    "properties": {
                        "decision": {
                            "type": "string",
                            "enum": ["keep", "revert", "reviewed", "finish"],
                        },
                        "comparison": {"type": "string", "minLength": 1},
                        "remaining_differences": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["decision", "comparison", "remaining_differences"],
                    "additionalProperties": False,
                },
                self.decide,
            )
        ]

    def snapshot(self):
        return {
            "options": self.options.document(),
            "phase": self.phase,
            "review_rounds_completed": self.used,
            "modified_rounds": self.modified,
            "accepted_candidates": self.accepted,
            "end_reason": self.end_reason,
            "requested_rounds_completed": self.used >= self.options.rounds,
            "elapsed_seconds": 0 if self.started is None else round(time.monotonic() - self.started, 3),
            "selected_candidate": None if self.selected is None else self.selected["delivery"]["candidate_id"],
            "events": copy.deepcopy(self.events),
            "checkpoint": copy.deepcopy(self.selected),
            "directory": str(self.root),
            "scope": "optional author visual comparison; checked construction, not task or policy acceptance",
        }

    def restore_progress(self, snapshot):
        """Resume budgets/checkpoints without spending time while the job was stopped."""
        if AppearanceOptions.parse(snapshot["options"]) != self.options:
            raise ValueError("Resumed appearance options changed")
        root = Path(snapshot["directory"]).resolve()
        evidence = self.completion.workspace.root / "evidence"
        if root.parent != evidence or not root.name.startswith("appearance-"):
            raise ValueError("Appearance progress must belong to this workspace")
        self.root = root
        self.phase = snapshot["phase"]
        self.used = snapshot["review_rounds_completed"]
        self.modified = snapshot["modified_rounds"]
        self.accepted = snapshot["accepted_candidates"]
        self.end_reason = snapshot["end_reason"]
        self.selected = copy.deepcopy(snapshot["checkpoint"])
        self.events = copy.deepcopy(snapshot["events"])
        if self.selected is not None:
            path = Path(self.selected["path"])
            if path.resolve().parent != root or inventory(path) != self.selected["sources"]:
                raise ValueError("Resumed appearance checkpoint sources changed")
            self.started = time.monotonic() - snapshot["elapsed_seconds"]
            # An interrupted agent may have partial edits; keep them until its
            # next decision. Complete selections are restored and rechecked.
            if self.phase == "complete":
                self._restore("Resume selected completed appearance candidate")
            elif self.phase != "between_rounds":
                self.phase = "editing"

    def _persist(self):
        self.root.mkdir(parents=True, exist_ok=True)
        write_json(self.root / "refinement.json", self.snapshot())

    def _checkpoint(self):
        c = self.completion
        if c.recheck() != "ready_for_review":
            raise ValueError("Checkpoint requires an unchanged checked candidate")
        target = self.root / f"selected-{len(self.events):03d}"
        source = c.workspace.root / "authoring"
        expected = inventory(source)
        shutil.copytree(source, target)
        if inventory(target) != expected or inventory(source) != expected:
            raise ValueError("Sources changed during appearance checkpoint")
        self.selected = {
            "path": str(target),
            "sources": expected,
            "plan": copy.deepcopy(c.plan),
            "delivery": copy.deepcopy(c.delivery),
            "verified": copy.deepcopy(c.verified),
            "critic_review": copy.deepcopy(c.critic_review),
        }

    def _restore(self, reason):
        if self.selected is None:
            raise ValueError("No checked appearance checkpoint exists")
        c, saved = self.completion, self.selected
        if inventory(Path(saved["path"])) != saved["sources"]:
            raise ValueError("Appearance checkpoint sources changed")
        source = c.workspace.root / "authoring"
        # Retain the unsuccessful editable attempt too; never silently discard it.
        retained = self.root / f"reverted-{uuid4().hex}"
        source.rename(retained)
        try:
            shutil.copytree(saved["path"], source)
        except BaseException:
            if source.exists():
                shutil.rmtree(source)
            retained.rename(source)
            raise
        c.delivery = copy.deepcopy(saved["delivery"])
        c.plan = copy.deepcopy(saved["plan"])
        c.reference_structure = copy.deepcopy(c.plan.get("reference_structure"))
        c.verified = copy.deepcopy(saved["verified"])
        c.critic_review = copy.deepcopy(saved["critic_review"])
        c.source_snapshot = copy.deepcopy(saved["sources"])
        c.state, c.feedback = "ready_for_review", []
        if c.recheck() != "ready_for_review":
            raise ValueError("Selected candidate evidence changed; required repair cannot be skipped")
        self.events.append({"decision": "revert", "reason": reason, "retained_attempt": str(retained)})

    def _next_round(self):
        self.phase = "editing"
        self.completion.state = "working"
        self.completion.feedback = [
            f"Optional appearance round {self.used + 1}/{self.options.rounds}. "
            "Compare reference and native views, edit only concrete mismatches, submit/check the "
            "candidate, then use studio_appearance_decision. Review geometry/proportions, visible "
            "openings/connections, material/color and layout against the reference. A required-check "
            "pass does not by itself establish that optional refinement has no value. Use reviewed "
            "only after a concrete comparison finds no useful edit; never invent an edit just to "
            "consume a round. Submit exactly one decision and end this turn. "
            + (
                "Early finish is allowed with a concrete reason. "
                if self.options.allow_early_finish
                else "Early finish is disabled: all requested review rounds must be completed within the time budget. "
            )
            + "Focus: "
            + "; ".join(self.options.focus)
        ]

    def advance(self):
        """Called after a turn/Critic. True means a checked result may be returned."""
        c = self.completion
        if self.phase in {"disabled", "complete"}:
            return c.state == "ready_for_review"
        if c.question is not None:
            return False
        if self.phase == "waiting_for_base":
            if c.state != "ready_for_review":
                return False
            self.root.mkdir(parents=True)
            self._checkpoint()
            self.started = time.monotonic()
            self.events.append({"decision": "base", "candidate": c.delivery["candidate_id"]})
            self._next_round()
        elif time.monotonic() - self.started >= self.options.max_seconds:
            self._restore("Optional appearance time budget exhausted")
            self.phase = "complete"
            self.end_reason = "time_budget_exhausted"
        elif self.phase == "between_rounds":
            self._next_round()
        elif c.state == "ready_for_review":
            self.phase = "awaiting_decision"
            c.feedback = [
                "The optional candidate passed required checks. Compare before/after native images, "
                "then call studio_appearance_decision to keep or revert the changed candidate. "
                "Use reviewed only for an unchanged checked candidate."
            ]
        self._persist()
        return self.phase == "complete" and c.state == "ready_for_review"

    async def decide(self, value):
        try:
            if (
                not isinstance(value, dict)
                or set(value) != {"decision", "comparison", "remaining_differences"}
                or value["decision"] not in {"keep", "revert", "reviewed", "finish"}
                or not isinstance(value["comparison"], str)
                or not value["comparison"].strip()
                or not isinstance(value["remaining_differences"], list)
                or any(not isinstance(v, str) for v in value["remaining_differences"])
            ):
                raise ValueError("Provide a decision, concrete comparison and remaining differences")
            if self.completion.question is not None:
                raise ValueError("Wait for the pending user decision")
            if self.phase not in {"editing", "awaiting_decision"}:
                raise ValueError("No optional appearance round is active")
            if value["decision"] == "finish" and not self.options.allow_early_finish:
                raise ValueError("Early finish is disabled. Complete this review with keep, revert or reviewed.")
            if time.monotonic() - self.started >= self.options.max_seconds:
                self.advance()
                return ToolResult.text(self.snapshot())
            changed = (
                inventory(self.completion.workspace.root / "authoring") != self.selected["sources"]
                or self.completion.delivery != self.selected["delivery"]
            )
            decision = value["decision"]
            if decision == "keep":
                if self.completion.delivery == self.selected["delivery"]:
                    raise ValueError("Keep requires a changed candidate")
                self._checkpoint()
                self.accepted += 1
            elif decision == "reviewed":
                if changed:
                    raise ValueError(
                        "An unchanged review cannot discard edits. Check and keep them, or explicitly revert."
                    )
                self.completion.state = "ready_for_review"
                self.completion.feedback = []
                if self.completion.recheck() != "ready_for_review":
                    raise ValueError("Unchanged review still requires valid construction evidence")
            else:
                self._restore(value["comparison"])
            self.events.append(
                {
                    **copy.deepcopy(value),
                    "round": self.used + 1,
                    "changed_attempt": changed,
                    "selected_candidate": self.selected["delivery"]["candidate_id"],
                }
            )
            # An early-exit request is not a completed refinement round.
            if decision != "finish":
                self.used += 1
                self.modified += int(changed)
            if decision == "finish" or self.used >= self.options.rounds:
                self.phase = "complete"
                self.end_reason = "early_finish" if decision == "finish" else "rounds_completed"
            else:
                self.phase = "between_rounds"
                self.completion.state = "working"
                self.completion.feedback = [
                    f"Review round {self.used}/{self.options.rounds} recorded. End this turn now. "
                    "The host will schedule the next distinct review in the same conversation."
                ]
            self._persist()
            return ToolResult.text(self.snapshot())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return ToolResult.text({"error": str(exc)}, success=False)
