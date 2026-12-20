"""One shared physics clock with measured feedback after every executed action."""

import math
import sys


def execute_shared(
    streams,
    holds,
    step,
    *,
    dt,
    remaining_seconds,
    budget=None,
    should_stop=lambda: None,
    after_step=lambda elapsed: None,
    after_execution=None,
    stop_holds=None,
):
    if not streams or len(streams) > 2 or set(streams) != set(holds):
        raise ValueError("Provide one or two action streams and matching hold callbacks")
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(remaining_seconds) or remaining_seconds < 0:
        raise ValueError("Invalid simulation cadence or remaining time")
    callbacks = after_execution or {}
    emergency = stop_holds or holds
    if set(emergency) != set(holds):
        raise ValueError("Stop holds must match robot identities")
    if set(callbacks) - set(streams):
        raise ValueError("Feedback callbacks must use stream identities")
    active = {name: iter(stream) for name, stream in streams.items()}
    results, feedback = {}, {}
    # Env steps each robot's own action ran; a robot whose action ended early holds for the rest.
    robot_steps = dict.fromkeys(streams, 0)
    elapsed, ticks, reason = 0.0, 0, None

    def finish(name, result):
        results[name] = result
        iterator = active.pop(name, None)
        if iterator is not None and hasattr(iterator, "close"):
            iterator.close()
        emergency[name]()

    try:
        while active:
            reason = should_stop()
            if reason:
                break
            if elapsed + dt > remaining_seconds + 1e-8:
                reason = "simulation_time_budget"
                break
            commands = {}
            for name, stream in list(active.items()):
                try:
                    command = next(stream)
                    if not callable(command):
                        raise TypeError("An action stream must yield target-write callables")
                    commands[name] = command
                except StopIteration as completed:
                    results[name] = completed.value or {"status": "completed"}
                    del active[name]
            if not commands:
                break
            for name in streams:
                (commands[name] if name in commands else holds[name])()
            if step() is False:
                # The native boundary may expire during planning/target writes.
                # No physics was admitted; neither team time nor callbacks may
                # claim an executed interval. Callbacks without an admission result return None.
                reason = should_stop() or "control_interval_not_admitted"
                break
            ticks += 1
            for name in commands:
                robot_steps[name] += 1
            elapsed = ticks * dt
            if budget is not None:
                budget.advance_simulation(dt)
            # The terminal physical interval is still an executed action. Every
            # executor samples it before task termination or stream cancellation.
            reason = should_stop()
            for name, callback in callbacks.items():
                failure = callback(terminal=bool(reason))
                if failure:
                    feedback[name] = failure
                    finish(name, {"status": "execution_stopped", "reason": failure["reason"], "feedback": failure})
            after_step(elapsed)
            if reason:
                break
        for name in list(active):
            results[name] = {"status": "interrupted", "reason": reason or "stream_interrupted"}
        return {
            "robots": results,
            "elapsed_seconds": elapsed,
            "ticks": ticks,
            "robot_steps": robot_steps,
            "termination": reason,
            "execution_feedback": feedback,
        }
    finally:
        # Attempt all holds even if one backend reports an infrastructure error.
        errors = []
        interrupted = reason or sys.exc_info()[0] is not None
        final_holds = {
            name: (
                emergency[name] if interrupted and results.get(name, {}).get("status") != "completed" else holds[name]
            )
            for name in holds
        }
        for hold in final_holds.values():
            try:
                hold()
            except Exception as error:
                errors.append(error)
        for stream in active.values():
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        if errors:
            raise errors[0]
