"""Bounded, JSON-safe CuRobo result evidence without guessing failure causes."""

from contextlib import contextmanager
from functools import wraps

import numpy as np


def _summary(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    values = np.asarray(value).reshape(-1)
    finite = values[np.isfinite(values)]
    return {
        "count": int(values.size),
        "nonfinite_count": int(values.size - finite.size),
        "minimum": float(finite.min()) if finite.size else None,
        "maximum": float(finite.max()) if finite.size else None,
        "nonzero_count": int(np.count_nonzero(finite)),
    }


@contextmanager
def capture_ik_attempts(solver):
    """Retain the pinned solver's returned IK evidence without changing calls."""
    attempts = []
    original = solver.solve_pose

    @wraps(original)
    def solve(*args, **kwargs):
        result = original(*args, **kwargs)
        attempts.append(
            {
                name: _summary(getattr(result, name, None))
                for name in ("success", "feasible", "position_error", "rotation_error")
            }
        )
        return result

    solver.solve_pose = solve
    try:
        yield attempts
    finally:
        solver.solve_pose = original


def planning_diagnostics(result, *, ik_attempts=None):
    """Metrics are solver evidence, not a geometric diagnosis or safety proof."""
    if result is None:
        if ik_attempts:
            return {
                "code": "ik_attempts_exhausted",
                "ik_attempts": ik_attempts,
                "detail": "Pose planning returned no trajectory after the recorded inverse-kinematics attempts.",
                "scope": "Feasibility covers multiple constraints; failure does not by itself prove unreachability.",
            }
        return {
            "code": "no_trajectory_candidate",
            "detail": "The planner returned no trajectory candidate; no solver metrics are available.",
            "scope": "Does not distinguish unreachable pose, collision, joint limits or solver exhaustion.",
        }
    metrics = {
        name: _summary(getattr(result, name, None))
        for name in ("success", "feasible", "position_error", "rotation_error", "cspace_error")
    }
    return {
        "code": "solver_result",
        "metrics": metrics,
        **({"ik_attempts": ik_attempts} if ik_attempts else {}),
        "scope": "Feasibility includes multiple constraints; these aggregates do not identify a colliding object.",
    }
