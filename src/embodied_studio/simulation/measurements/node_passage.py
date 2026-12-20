"""Persistent native-node passage through a declared planar aperture.

Linear crossing witnesses connect consecutive measured positions. This is not
continuous collision detection or evidence that a declared aperture matches USD.
"""

import numpy as np

from embodied_studio.simulation.geometry.collision_world import pose_matrix
from embodied_studio.simulation.physics.physics import require_fields, require_number


def validate_aperture(p):
    pose_matrix(p["pose"])
    if type(p["direction"]) is not int or p["direction"] not in (-1, 1):
        raise ValueError("Passage direction must be -1 or 1")
    if not isinstance(p["half_extent_m"], list) or len(p["half_extent_m"]) != 2:
        raise ValueError("Declare two positive aperture half extents")
    for value in p["half_extent_m"]:
        require_number(value, "aperture half extent", minimum=1e-6)


def validate_passages(passages, config):
    bodies = set(config.get("surface_bodies", {})) | set(config.get("volume_bodies", {}))
    if not isinstance(passages, dict) or not passages:
        raise ValueError("Declare named passage observations")
    for name, p in passages.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Name each passage")
        require_fields(p, "body pose half_extent_m direction", "node passage")
        if p["body"] not in bodies:
            raise ValueError("Passage needs a configured deformable body")
        validate_aperture(p)


class NodePassageObserver:
    def __init__(self, passages):
        self.passages = passages
        self.state = {}

    def sample(self, positions):
        result = {}
        for name, p in self.passages.items():
            x = np.asarray(positions[p["body"]], dtype=float)
            if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
                raise ValueError("Require finite native collision nodes")
            pose = pose_matrix(p["pose"])
            local = (x - pose[:3, 3]) @ pose[:3, :3]
            signed = local[:, 2] * p["direction"]
            if name not in self.state:
                self.state[name] = {
                    "previous": local.copy(),
                    "initial_count": int((signed < 0).sum()),
                    "crossed": np.zeros(len(x), dtype=bool),
                    "outside": np.zeros(len(x), dtype=bool),
                    "worst_excess_m": 0.0,
                    "witness": None,
                }
            state = self.state[name]
            if state["previous"].shape != local.shape:
                raise ValueError("Passage node topology changed")
            previous = state["previous"]
            prior = previous[:, 2] * p["direction"]
            crossing = (prior < 0) & (signed >= 0)
            indices = np.flatnonzero(crossing)
            if len(indices):
                alpha = -prior[indices] / (signed[indices] - prior[indices])
                points = previous[indices] + alpha[:, None] * (local[indices] - previous[indices])
                excess = (np.abs(points[:, :2]) - p["half_extent_m"]).max(1)
                bad = excess > 0
                state["crossed"][indices] = True
                state["outside"][indices[bad]] = True
                worst = int(excess.argmax())
                if excess[worst] > state["worst_excess_m"]:
                    state["worst_excess_m"] = float(excess[worst])
                    state["witness"] = {"node_index": int(indices[worst]), "crossing_local_m": points[worst].tolist()}
            state["previous"] = local.copy()
            result[name] = {
                "node_count": len(x),
                "initial_upstream_count": state["initial_count"],
                "crossed_count": int(state["crossed"].sum()),
                "crossed_outside_count": int(state["outside"].sum()),
                "currently_downstream_count": int((signed >= 0).sum()),
                "worst_aperture_excess_m": state["worst_excess_m"],
                "witness": state["witness"],
            }
        return result


def validate_passage_checks(checks):
    if not isinstance(checks, list) or not checks:
        raise ValueError("Declare passage checks")
    names, observed = set(), set()
    for c in checks:
        require_fields(c, "id passage minimum_fraction", "passage check")
        if not isinstance(c["id"], str) or not c["id"] or c["id"] in names:
            raise ValueError("Distinct passage check IDs required")
        if not isinstance(c["passage"], str) or not c["passage"] or c["passage"] in observed:
            raise ValueError("Check each passage once")
        require_number(c["minimum_fraction"], "passage fraction", minimum=0, maximum=1)
        if c["minimum_fraction"] == 0:
            raise ValueError("Passage fraction must be positive")
        names.add(c["id"])
        observed.add(c["passage"])


def evaluate_passages(report, rows, criteria):
    validate_passage_checks(criteria)
    declared = report["plan"].get("passages", {})
    if not declared or {c["passage"] for c in criteria} != set(declared):
        raise ValueError("Check every declared passage")
    checks, issues = [], []
    for c in criteria:
        name = c["passage"]
        previous_crossed = previous_outside = 0
        count = None
        upstream = None
        for row in [{"step": 0, **report["initial"]}, *rows]:
            s = row.get("node_passages", {}).get(name)
            if s is None:
                raise ValueError("Missing native passage observations")
            require_fields(
                s,
                "node_count initial_upstream_count crossed_count crossed_outside_count "
                "currently_downstream_count worst_aperture_excess_m witness",
                "passage measurement",
            )
            if type(s["node_count"]) is not int or s["node_count"] < 1 or count not in (None, s["node_count"]):
                raise ValueError("Passage node count changed")
            count = s["node_count"]
            if upstream not in (None, s["initial_upstream_count"]):
                raise ValueError("Initial passage population changed")
            upstream = s["initial_upstream_count"]
            for key in [
                "initial_upstream_count",
                "crossed_count",
                "crossed_outside_count",
                "currently_downstream_count",
            ]:
                if type(s[key]) is not int or not 0 <= s[key] <= count:
                    raise ValueError("Invalid passage count")
            if (
                s["crossed_count"] < previous_crossed
                or not previous_outside <= s["crossed_outside_count"] <= s["crossed_count"]
            ):
                raise ValueError("Persistent passage counts decreased")
            previous_crossed, previous_outside = s["crossed_count"], s["crossed_outside_count"]
            require_number(s["worst_aperture_excess_m"], "aperture excess", minimum=0)
            if bool(s["crossed_outside_count"]) != (s["worst_aperture_excess_m"] > 0):
                raise ValueError("Outside passage count disagrees with witness")
        fraction = min(s["crossed_count"], s["currently_downstream_count"]) / count
        passed = (
            s["initial_upstream_count"] == count
            and not s["crossed_outside_count"]
            and fraction >= c["minimum_fraction"]
        )
        checks.append({"id": c["id"], "passage": name, "passed": passed, "fraction": fraction, "final": s})
        if not passed:
            issues.append(
                {
                    "check_id": c["id"],
                    "code": "incomplete_or_outside_aperture_passage",
                    "body": declared[name]["body"],
                    "observed": s,
                    "minimum_fraction": c["minimum_fraction"],
                }
            )
    return {"status": "failed" if issues else "passed", "checks": checks, "issues": issues}
