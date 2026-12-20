"""Local displacement evidence and explicit static-position criteria support.

The final half second is observed at every physics step. Storage is O(nodes),
not O(nodes * steps); a bounding-box diagonal is labelled as an upper bound,
not an actual travelled distance. No simulation state is modified.
"""

import io
import math

import numpy as np

from embodied_studio.simulation.physics.physics import duration_steps
from embodied_studio.tasks.core import content_hash

#: The observed motion window: the final half second.
WINDOW_S = 0.5
MOTION_STATS = (
    "maximum_node_bbox_diagonal_m",
    "median_node_bbox_diagonal_m",
    "p99_node_bbox_diagonal_m",
    "maximum_node_net_displacement_m",
    "centroid_net_displacement_m",
)


def motion_stats(first, last, minimum, maximum):
    """Per-node bounding-box and net-displacement statistics of one motion window."""
    spans = np.linalg.norm(maximum - minimum, axis=1)
    values = (
        spans.max(),
        np.median(spans),
        np.quantile(spans, 0.99),
        np.linalg.norm(last - first, axis=1).max(),
        np.linalg.norm(last.mean(0) - first.mean(0)),
    )
    return dict(zip(MOTION_STATS, map(float, values))), spans


class NodeMotionWindow:
    def __init__(self, *, final_step, dt):
        if type(final_step) is not int or final_step < 1:
            raise ValueError("Require positive final step")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Require positive finite motion-window timing")
        self.dt = dt
        self.requested_duration_s = WINDOW_S
        self.start_step = max(0, final_step - duration_steps(WINDOW_S, dt))
        self.final_step = final_step
        self.previous_step = None
        self.first = self.previous = self.minimum = self.maximum = None
        self.fastest = None
        self.reported_speed = 0.0

    def add(self, step, positions, velocities):
        if type(step) is not int or not 0 <= step <= self.final_step:
            raise ValueError("Invalid motion-window step")
        if step < self.start_step:
            return
        expected = self.start_step if self.previous_step is None else self.previous_step + 1
        if step != expected:
            raise ValueError("Motion window requires consecutive physics steps")
        x, v = np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not len(x) or v.shape != x.shape:
            raise ValueError("Require matching nonempty Nx3 node positions and velocities")
        if not np.isfinite(x).all() or not np.isfinite(v).all():
            raise ValueError("Nonfinite motion-window state")
        if self.first is None:
            self.first, self.minimum, self.maximum = x.copy(), x.copy(), x.copy()
        else:
            if x.shape != self.first.shape:
                raise ValueError("Motion-window node topology changed")
            self.minimum = np.minimum(self.minimum, x)
            self.maximum = np.maximum(self.maximum, x)
            speeds = np.linalg.norm(x - self.previous, axis=1) / self.dt
            index = int(speeds.argmax())
            if self.fastest is None or speeds[index] > self.fastest["speed_m_s"]:
                self.fastest = {
                    "node_index": index,
                    "from_step": step - 1,
                    "to_step": step,
                    "from_position_m": self.previous[index].tolist(),
                    "to_position_m": x[index].tolist(),
                    "speed_m_s": float(speeds[index]),
                }
        self.reported_speed = max(self.reported_speed, float(np.linalg.norm(v, axis=1).max()))
        self.previous, self.previous_step = x.copy(), step

    def result(self):
        if self.previous_step != self.final_step or self.fastest is None:
            raise ValueError("Motion window is incomplete")
        stats, spans = motion_stats(self.first, self.previous, self.minimum, self.maximum)
        index = int(spans.argmax())
        return {
            "schema_version": 1,
            "start_step": self.start_step,
            "end_step": self.final_step,
            "dt": self.dt,
            "requested_duration_s": self.requested_duration_s,
            "observed_duration_s": (self.final_step - self.start_step) * self.dt,
            "node_count": len(self.first),
            **{key: stats[key] for key in MOTION_STATS[:3]},
            "largest_span_node": {
                "node_index": index,
                "min_position_m": self.minimum[index].tolist(),
                "max_position_m": self.maximum[index].tolist(),
            },
            **{key: stats[key] for key in MOTION_STATS[3:]},
            "maximum_reported_speed_m_s": self.reported_speed,
            "fastest_position_interval": self.fastest,
            "scope": "Position differences and per-node bounding boxes. "
            "A bounding-box diagonal bounds excursion; it is not distance travelled. "
            "Only explicitly selected settled_positions checks use displacement for pass/fail; "
            "reported velocities and other acceptance checks remain separate.",
        }

    def arrays(self, prefix):
        self.result()  # Do not persist a partial window as complete evidence.
        return {
            prefix + "_motion_first": self.first,
            prefix + "_motion_last": self.previous,
            prefix + "_motion_min": self.minimum,
            prefix + "_motion_max": self.maximum,
        }


def motion_feedback(report, bodies):
    """Check each body's native node motion window: timing, counts and coordinate witnesses.

    Probe receipts already bind the complete native report and array hashes.
    """
    windows = report.get("node_motion_windows")
    if not isinstance(windows, dict) or any(body not in windows for body in bodies):
        raise ValueError("Missing native node motion window")
    for body in bodies:
        w = windows[body]
        if type(w.get("schema_version")) is not int or w["schema_version"] != 1:
            raise ValueError("Unsupported node motion window")
        start, end, count = w["start_step"], w["end_step"], w["node_count"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end == report["steps"]
            or type(count) is not int
            or count < 1
            or w["dt"] != report["dt"]
        ):
            raise ValueError("Invalid node motion timing or count")
        for key in ("requested_duration_s", "observed_duration_s", *MOTION_STATS, "maximum_reported_speed_m_s"):
            if (
                isinstance(w[key], bool)
                or not isinstance(w[key], int | float)
                or not math.isfinite(w[key])
                or w[key] < 0
            ):
                raise ValueError("Invalid node motion measurement")
        if not math.isclose(w["observed_duration_s"], (end - start) * w["dt"], abs_tol=1e-10):
            raise ValueError("Inconsistent node motion duration")
        span, interval = w["largest_span_node"], w["fastest_position_interval"]
        for item, keys in (
            (span, ("min_position_m", "max_position_m")),
            (interval, ("from_position_m", "to_position_m")),
        ):
            if type(item["node_index"]) is not int or not 0 <= item["node_index"] < count:
                raise ValueError("Invalid motion witness node")
            for key in keys:
                xyz = item[key]
                if (
                    not isinstance(xyz, list)
                    or len(xyz) != 3
                    or any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in xyz)
                ):
                    raise ValueError("Invalid motion witness coordinate")
        if any(a > b for a, b in zip(span["min_position_m"], span["max_position_m"])) or not math.isclose(
            math.dist(span["min_position_m"], span["max_position_m"]), w["maximum_node_bbox_diagonal_m"], abs_tol=1e-10
        ):
            raise ValueError("Inconsistent node motion bounds")
        if (
            type(interval["from_step"]) is not int
            or type(interval["to_step"]) is not int
            or not start <= interval["from_step"] < interval["to_step"] <= end
            or interval["to_step"] != interval["from_step"] + 1
            or not math.isclose(
                math.dist(interval["from_position_m"], interval["to_position_m"]) / w["dt"],
                interval["speed_m_s"],
                abs_tol=1e-10,
            )
        ):
            raise ValueError("Inconsistent motion interval")
    return {body: windows[body] for body in sorted(bodies)}


def load_motion_arrays(output, receipt, criteria):
    """Read hash-bound native arrays only when a selected check needs node positions or topology."""
    if not any(c["kind"] in {"settled_positions", "self_crossings_final", "folded_layers"} for c in criteria["checks"]):
        return None
    return load_node_arrays(output, receipt)


def load_node_arrays(output, receipt):
    """Read native node data with its retained receipt hash."""
    raw = (output / "nodes.npz").read_bytes()
    if content_hash(raw) != receipt["artifacts"].get("nodes.npz"):
        raise ValueError("Native motion arrays changed during reading")
    with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def verify_motion_arrays(report, samples, bodies, arrays):
    """Recompute excursion bounds from retained O(nodes) native measurements.

    The native sampler accumulates min/max at every physics step. Receipt hashes
    bind that sampler output; checking all nodes prevents relying only on its
    selected largest-span witness. Centroids are geometric simulation-node means,
    not mass-weighted centers of mass.
    """
    if arrays is None:
        raise ValueError("settled_positions requires retained native node arrays")
    windows = motion_feedback(report, bodies)
    for body in bodies:
        w = windows[body]
        info = report["surfaces"][body]
        if info["node_count"] != w["node_count"]:
            raise ValueError("Native motion and body node counts differ")
        prefix = info["array_key"]
        data = {}
        for name in ("first", "last", "min", "max"):
            a = np.asarray(arrays[prefix + "_motion_" + name], dtype=float)
            if a.shape != (w["node_count"], 3) or not np.isfinite(a).all():
                raise ValueError("Invalid retained native motion arrays")
            data[name] = a
        if np.any(data["min"] > data["max"]) or any(
            np.any(data[name] < data["min"]) or np.any(data[name] > data["max"]) for name in ("first", "last")
        ):
            raise ValueError("Native node positions lie outside retained motion bounds")
        stats, _ = motion_stats(data["first"], data["last"], data["min"], data["max"])
        if any(not math.isclose(v, w[key], rel_tol=1e-8, abs_tol=1e-10) for key, v in stats.items()):
            raise ValueError("Motion report disagrees with retained native node arrays")
        index = w["largest_span_node"]["node_index"]
        for name in ("min", "max"):
            if not np.array_equal(data[name][index], w["largest_span_node"][name + "_position_m"]):
                raise ValueError("Motion witness disagrees with retained node arrays")
        for name, step in (("first", w["start_step"]), ("last", w["end_step"])):
            centroid = samples[step]["surfaces"][body]["centroid_m"]
            if not np.allclose(data[name].mean(0), centroid, rtol=1e-8, atol=1e-10):
                raise ValueError("Native motion centroid disagrees with per-step samples")
    return windows
