"""Check the exact openings_example fixture from retained native observations.

This is a mechanism diagnostic, not a task scorer. Different dimensions,
materials, timesteps or moving assemblies require their own qualification.
"""

import argparse
import json
import math
from pathlib import Path


def check(directory):
    report = json.loads((directory / "report.json").read_text())
    rows = [json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()]
    if report["status"] != "observed" or report["object_pose_writes_after_reset"] is not False:
        raise ValueError("Require actual passive physics without post-reset pose writes")
    if len(rows) != report["steps"] or len(rows) < 180 or abs(report["dt"] - 1 / 120) > 1e-9:
        raise ValueError("This fixture requires at least 180 consecutive samples at 120 Hz")
    states = []
    for step, row in enumerate(rows, 1):
        state = row["states"]["Ball"]
        if row["step"] != step or len(state) != 13 or not all(math.isfinite(v) for v in state):
            raise ValueError("Invalid or incomplete native states")
        states.append(state)
    mass = report["native_masses_kg"]["Ball"][0][0]
    if abs(mass - 0.02) > 1e-6 or report["initial"]["Ball"][2] <= 0.218:
        raise ValueError("Ball mass or initial placement differs from the fixture")
    # Radius .01, hole radius .02, plate underside .192. Check center stays
    # in the hole until the entire sphere is below the plate.
    crossing = next((i for i, s in enumerate(states) if s[2] < 0.182), None)
    if crossing is None or any(math.hypot(s[0], s[1]) > 0.01 for s in states[: crossing + 1]):
        raise ValueError("No physical passage through the hole")
    # The interior floor is .068, so a supported sphere center is near .078.
    # Last .25 seconds must remain inside and almost still; no transient pass.
    for s in states[-30:]:
        if abs(s[0]) > 0.025 or abs(s[1]) > 0.025 or not 0.077 <= s[2] <= 0.079:
            raise ValueError("Sphere did not remain supported inside the receiver")
        if math.sqrt(sum(v * v for v in s[7:10])) > 0.01:
            raise ValueError("Sphere has not settled")
    return {
        "status": "passed",
        "scope": "Exact static hole and receiver fixture; gravity passage and settled containment only",
        "task_acceptance": False,
        "passage_time_s": (crossing + 1) * report["dt"],
        "settled_observation_s": 30 * report["dt"],
        "final_position_m": states[-1][:3],
        "native_mass_kg": mass,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.observation), indent=2))
