"""Episode-owned optional decision/time bounds, independent of simulator stepping.

The wall clock starts only on the first formal ready observation. Blocking model
waits can be interrupted on the native process's main thread; physics is checked
at control boundaries so partially executed native controls are never cancelled.
"""

from contextlib import contextmanager
import signal
import threading
from time import monotonic


class EpisodeWallGuardExpired(BaseException):
    """Control-flow stop, deliberately not an inference/infrastructure failure."""


class EpisodeGuard:
    def __init__(self, snapshot):
        common = (snapshot or {}).get("common", {})
        limits = (snapshot or {}).get("limits", {})
        self.wall_limit = common.get("wall_seconds", {}).get("value")
        cycle = limits.get("decision_cycles", {})
        self.cycle_limit = cycle.get("value") if cycle.get("enforced") else None
        sim = common.get("simulation_seconds", {})
        self.sim_limit = sim.get("value") if sim.get("enforced") else None
        self.started, self.cycles, self.wall_fired = None, 0, False
        self.finished = None

    def ready(self):
        if self.started is None:
            self.started = monotonic()

    def elapsed(self):
        endpoint = monotonic() if self.finished is None else self.finished
        return 0.0 if self.started is None else max(0.0, endpoint - self.started)

    def finish(self):
        """Seal the active episode before terminal observations and cleanup.

        Do not poll a deadline here: an already established normal terminal must
        not turn into a later wall cutoff while its result is being collected.
        A wall cutoff that actually ended the active episode remains recorded.
        """
        if self.finished is None:
            self.finished = monotonic()

    def reason(self, *, actions=0, frequency=None):
        if self.finished is not None:
            return None
        if self.started is not None and self.wall_limit is not None and self.elapsed() >= self.wall_limit:
            self.wall_fired = True
            return "wall_guard"
        if self.sim_limit is not None and frequency and actions / frequency >= self.sim_limit - 1e-8:
            return "simulation_time_budget"
        return None

    def begin_decision(self):
        reason = self.reason()
        if reason:
            return reason
        if self.cycle_limit is not None and self.cycles >= self.cycle_limit:
            return "decision_cycle_budget"
        self.cycles += 1
        return None

    @contextmanager
    def model_wait(self):
        """Enforce the wall bound during synchronous model/network/repair waits."""
        if self.finished is not None or self.wall_limit is None or self.started is None:
            yield
            return
        remaining = self.wall_limit - self.elapsed()
        if remaining <= 0:
            self.wall_fired = True
            raise EpisodeWallGuardExpired()
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
            raise RuntimeError("An episode wall guard requires main-thread POSIX timer support")
        previous_handler = signal.getsignal(signal.SIGALRM)
        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        if previous_timer[0] > 0:
            raise RuntimeError("Episode wall guard cannot replace an active process alarm")

        def expired(signum, frame):
            self.wall_fired = True
            raise EpisodeWallGuardExpired()

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)

    def report(self):
        return {
            "wall_seconds": self.elapsed(),
            "max_wall_seconds": self.wall_limit,
            "wall_guard_activated": self.wall_fired,
            "wall_guard_scope": "ready_observation_through_termination",
            "decision_cycles": self.cycles,
            "max_decision_cycles": self.cycle_limit,
        }
