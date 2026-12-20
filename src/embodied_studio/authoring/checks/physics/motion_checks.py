"""Read-only checks of native rigid trajectories against explicit diagnostic criteria.

These checks describe sampled motion, not contact forces, visual fidelity or task
acceptance. Agent-authored criteria are proposals, not an independent test oracle.
"""

import math

from embodied_studio.simulation.physics.physics import duration_steps, positive, region, require_fields, require_number


def inside(state, bounds):
    return all(a <= p <= b for a, p, b in zip(bounds["min_m"], state[:3], bounds["max_m"]))


def validate_criteria(criteria):
    require_fields(criteria, "schema_version checks", "motion criteria")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported motion criteria schema")
    if not isinstance(criteria["checks"], list) or not criteria["checks"]:
        raise ValueError("Provide nonempty motion checks")
    names = set()
    for check in criteria["checks"]:
        if not isinstance(check, dict):
            raise ValueError("Each motion check must be an object")
        kind = check.get("kind")
        fields = {
            "ordered_regions": "id body kind regions",
            "settled_region": "id body kind region duration_s max_speed_m_s",
            "displacement": "id body kind minimum_m",
            "rotation": "id body kind minimum_rad",
        }
        if kind not in fields:
            raise ValueError("Unsupported motion check")
        require_fields(check, fields[kind], "motion check")
        for field in ("id", "body"):
            if not isinstance(check[field], str) or not check[field].strip():
                raise ValueError("Name each check and body")
        if check["id"] in names:
            raise ValueError("Check IDs must be unique")
        names.add(check["id"])
        if kind == "ordered_regions":
            if not isinstance(check["regions"], list) or len(check["regions"]) < 2:
                raise ValueError("An ordered route requires at least two regions")
            for bounds in check["regions"]:
                region(bounds)
        elif kind == "settled_region":
            region(check["region"])
            positive(check["duration_s"], "settled duration")
            require_number(check["max_speed_m_s"], "speed tolerance", minimum=0)
        elif kind == "rotation":
            positive(check["minimum_rad"], "required angular travel")
        else:
            positive(check["minimum_m"], "required displacement")
    return criteria


def evaluate_motion(report, rows, criteria):
    validate_criteria(criteria)
    if report.get("status") != "observed" or report.get("object_pose_writes_after_reset") is not False:
        raise ValueError("Require native passive observations without post-reset pose writes")
    dt = report["dt"]
    positive(dt, "sample timestep")
    if type(report["steps"]) is not int or report["steps"] < 1 or len(rows) != report["steps"]:
        raise ValueError("Incomplete native trajectory")
    bodies = {check["body"] for check in criteria["checks"]}
    samples = [{"step": 0, "states": report["initial"]}, *rows]
    for step, row in enumerate(samples):
        if type(row.get("step")) is not int or row["step"] != step:
            raise ValueError("Samples must be consecutive from the initial state")
        for body in bodies:
            state = row.get("states", {}).get(body)
            if not isinstance(state, list) or len(state) != 13:
                raise ValueError(f"Missing 13-value native state: {body}")
            for number in state:
                require_number(number, "native state")
    results, issues = [], []
    for check in criteria["checks"]:
        states = [row["states"][check["body"]] for row in samples]
        item = {"id": check["id"], "body": check["body"], "kind": check["kind"]}
        if check["kind"] == "ordered_regions":
            hits, cursor = [], 0
            for bounds in check["regions"]:
                hit = next((i for i in range(cursor, len(states)) if inside(states[i], bounds)), None)
                if hit is None:
                    break
                hits.append(hit)
                cursor = hit + 1
            passed = len(hits) == len(check["regions"])
            item.update(
                visited_steps=hits,
                visited_times_s=[i * dt for i in hits],
                first_unvisited_region=None if passed else len(hits),
            )
            if not passed:
                issues.append(
                    {
                        "check_id": check["id"],
                        "body": check["body"],
                        "code": "ordered_region_not_observed",
                        "message": "The sampled trajectory did not visit the next required region in order.",
                        "region_index": len(hits),
                        "expected_region": check["regions"][len(hits)],
                        "visited_steps": hits,
                    }
                )
        elif check["kind"] == "settled_region":
            count = duration_steps(check["duration_s"], dt) + 1
            window = states[-count:]
            speed = max(math.sqrt(sum(v * v for v in state[7:10])) for state in window)
            outside = [
                len(states) - len(window) + i for i, state in enumerate(window) if not inside(state, check["region"])
            ]
            covered = (len(window) - 1) * dt
            passed = len(window) == count and not outside and speed <= check["max_speed_m_s"]
            item.update(observed_duration_s=covered, maximum_speed_m_s=speed, outside_steps=outside[:20])
            failures = [
                (
                    len(window) < count,
                    "insufficient_observation_duration",
                    "The trajectory is shorter than the requested final observation window.",
                    covered,
                    check["duration_s"],
                ),
                (
                    bool(outside),
                    "outside_final_region",
                    "The body left the required region during the final observation window.",
                    outside[:20],
                    check["region"],
                ),
                (
                    speed > check["max_speed_m_s"],
                    "speed_above_limit",
                    "The body's sampled speed exceeded the proposed settling limit.",
                    speed,
                    check["max_speed_m_s"],
                ),
            ]
            for failed, code, message, observed, expected in failures:
                if failed:
                    issues.append(
                        {
                            "check_id": check["id"],
                            "body": check["body"],
                            "code": code,
                            "message": message,
                            "observed": observed,
                            "expected": expected,
                        }
                    )
        elif check["kind"] == "rotation":
            if report.get("quaternion_order") != "wxyz":
                raise ValueError("Rotation checks require explicit native quaternion ordering")
            quaternions = []
            for state in states:
                q = state[3:7]
                norm = math.sqrt(sum(v * v for v in q))
                if not 0.999 <= norm <= 1.001:
                    raise ValueError("Native orientation quaternion is not normalized")
                quaternions.append([v / norm for v in q])
            # q and -q describe one orientation. Consecutive shortest arcs do
            # not count representation sign flips as physical rotation.
            travel = sum(
                2 * math.acos(min(1, abs(sum(x * y for x, y in zip(a, b)))))
                for a, b in zip(quaternions, quaternions[1:])
            )
            passed = travel >= check["minimum_rad"]
            item.update(angular_travel_rad=travel, measurement="Sum of sampled shortest orientation arcs")
            if not passed:
                issues.append(
                    {
                        "check_id": check["id"],
                        "body": check["body"],
                        "code": "rotation_below_minimum",
                        "observed_rad": travel,
                        "minimum_rad": check["minimum_rad"],
                    }
                )
        else:
            distance = math.dist(states[0][:3], states[-1][:3])
            passed = distance >= check["minimum_m"]
            item["displacement_m"] = distance
            if not passed:
                issues.append(
                    {
                        "check_id": check["id"],
                        "body": check["body"],
                        "code": "displacement_below_minimum",
                        "message": "Net displacement from initial to final position is below the proposed minimum.",
                        "observed_m": distance,
                        "minimum_m": check["minimum_m"],
                    }
                )
        item["passed"] = passed
        results.append(item)
    return {
        "status": "passed" if all(c["passed"] for c in results) else "failed",
        "checks": results,
        "issues": issues,
        "task_acceptance": False,
        "scope": "Sampled rigid motion only; no contact, visual, robot or benchmark qualification",
    }
