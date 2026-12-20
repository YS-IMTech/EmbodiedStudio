"""Durable limits for optional task-quality repair, AFTER basic qualification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

from embodied_studio.json_files import write_json

BASIC_VALIDATION = "basic"
PHYSICAL_VALIDATION_MODES = (BASIC_VALIDATION, "core", "custom")
# Limits of a custom physical check list.
MAX_PHYSICAL_CHECKS, MAX_CHECK_CHARS = 16, 500
# The fewest repair rounds, review seconds and validation rounds a review accepts.
MIN_REPAIR_ROUNDS, MIN_SECONDS, MIN_VALIDATION_ROUNDS = 0, 1, 0


@dataclass(frozen=True)
class QualityOptions:
    enabled: bool = True
    max_repair_rounds: int | None = 3
    max_seconds: float = 7200
    max_evidence_supplements: int | None = None
    physical_validation: str = BASIC_VALIDATION
    physical_checks: tuple[str, ...] = ()
    max_validation_rounds: int = 1

    @classmethod
    def parse(cls, value=None):
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ValueError("Unknown task quality review option")
        if set(value) - set(cls.__dataclass_fields__):
            raise ValueError("Unknown task quality review option")
        value = dict(value)
        checks = value.get("physical_checks", ())
        if (
            not isinstance(checks, (list, tuple))
            or len(checks) > MAX_PHYSICAL_CHECKS
            or any(not isinstance(x, str) or not x.strip() or len(x) > MAX_CHECK_CHARS for x in checks)
            or len(set(checks)) != len(checks)
        ):
            raise ValueError(f"physical_checks must contain up to {MAX_PHYSICAL_CHECKS} distinct nonempty checks")
        value["physical_checks"] = tuple(x.strip() for x in checks)
        if len(set(value["physical_checks"])) != len(checks):
            raise ValueError("physical_checks must be distinct after trimming whitespace")
        options = cls(**value)
        if (
            not isinstance(options.physical_validation, str)
            or options.physical_validation not in PHYSICAL_VALIDATION_MODES
        ):
            *others, last = PHYSICAL_VALIDATION_MODES
            raise ValueError(f"physical_validation must be {', '.join(others)} or {last}")
        if bool(options.physical_checks) != (options.physical_validation == "custom"):
            raise ValueError("Only custom physical validation requires physical_checks")
        if type(options.enabled) is not bool:
            raise ValueError("quality_review.enabled must be boolean")
        for name, fewest in (
            ("max_repair_rounds", MIN_REPAIR_ROUNDS),
            ("max_evidence_supplements", 0),
            ("max_validation_rounds", MIN_VALIDATION_ROUNDS),
        ):
            number = getattr(options, name)
            if name in {"max_evidence_supplements", "max_repair_rounds"} and number is None:
                continue
            if type(number) is not int or number < fewest:
                raise ValueError(f"quality_review.{name} must be an integer of at least {fewest}")
        if (
            type(options.max_seconds) not in (int, float)
            or not math.isfinite(options.max_seconds)
            or options.max_seconds < MIN_SECONDS
        ):
            raise ValueError(f"quality_review.max_seconds must be finite and at least {MIN_SECONDS}")
        return options

    def document(self):
        return {**asdict(self), "physical_checks": list(self.physical_checks)}


class QualityBudget:
    """Wall time survives process restarts; only explicit human wait is paused.

    No Stage A code uses this class. A model timeout/reconnect, failed candidate,
    GPU queue or native check cannot create a fresh allowance.
    """

    def __init__(self, path, state):
        self.path, self.state = Path(path), state
        self.options = QualityOptions.parse(state["options"])

    def elapsed(self):
        current = self.state.get("finished_at", time.time())
        paused = self.state.get("human_wait_started")
        return max(
            self.state.get("elapsed_seconds", 0.0),
            (paused if paused is not None else current) - self.state["started_at"] - self.state["human_wait_seconds"],
        )

    def remaining(self):
        return max(0.0, self.options.max_seconds - self.elapsed())

    def expired(self):
        return self.remaining() <= 0

    def stop_reason(self):
        if self.expired():
            return "time_limit"
        if self.options.max_repair_rounds is not None and self.state["repair_rounds"] >= self.options.max_repair_rounds:
            return "repair_round_limit"
        return None

    def save(self):
        self.state["elapsed_seconds"] = self.elapsed()
        write_json(self.path, self.state, durable=True)

    def begin_repair(self):
        reason = self.stop_reason()
        if reason:
            raise ValueError(f"Task quality repair budget ended: {reason}")
        self.state["repair_rounds"] += 1
        self.state["phase"] = "repairing"
        self.save()

    def begin_validation(self):
        if self.expired() or self.state["validation_rounds"] >= self.options.max_validation_rounds:
            raise ValueError("Selected validation budget ended")
        self.state["validation_rounds"] += 1
        self.state["phase"] = "validating"
        self.save()

    def begin_supplement(self, domain, batch):
        """Reserve before dispatch; reconnect/failure cannot refresh this allowance."""
        if self.expired() or (
            self.options.max_evidence_supplements is not None
            and self.state["evidence_supplements"] >= self.options.max_evidence_supplements
        ):
            return False
        self.state["evidence_supplements"] += 1
        self.state["phase"] = "supplementing_evidence"
        self.state["history"].append(
            {
                "phase": "platform_evidence_supplement",
                "domain": domain,
                "batch": batch,
                "attempt": self.state["evidence_supplements"],
                "author_round": self.state["repair_rounds"],
                "status": "reserved_before_dispatch",
            }
        )
        self.save()
        return True

    def pause_for_human(self):
        if self.state.get("human_wait_started") is None:
            self.state["human_wait_started"] = time.time()
        self.state["phase"] = "awaiting_user"
        self.save()

    def resume_from_human(self):
        paused = self.state.pop("human_wait_started", None)
        if paused is not None:
            self.state["human_wait_seconds"] += max(0, time.time() - paused)
        self.state["phase"] = "repairing"
        self.save()
