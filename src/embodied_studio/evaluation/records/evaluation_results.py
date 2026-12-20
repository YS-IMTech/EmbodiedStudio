"""Portable evaluation evidence. Reading results never resolves or runs task code."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import re

from embodied_studio.evaluation.records.evaluation_records import (
    confirmed_terminal_outcome,
    recorded_file,
    validate_episode_records,
)
from embodied_studio.json_files import write_json
from embodied_studio.models.token_accounting import FIELDS, UsageLedger, counters

SCHEMA_VERSION = 1
TERMINAL = {"succeeded", "failed", "cancelled", "interrupted", "completed"}


def default_results_root():
    """Where a run without a configured results root writes: ``results`` in the launch directory."""
    return Path.cwd().resolve() / "results"


def run_directory(task_name, config_name, seed, run_id, *, results_root=None):
    """The directory of one run: <results root>/<benchmark>/<task>/<environment config>/<seed>/<run id>."""
    # paths resolves the resource root on import, which can raise; Studio and the CLI import this module.
    from embodied_studio.simulation.environment.paths import BENCHMARK

    if results_root is None:
        results_root = os.environ.get("EMBODIED_STUDIO_RESULTS_ROOT") or default_results_root()
    return os.path.join(results_root, BENCHMARK, task_name, config_name, str(seed), run_id)


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def safe_file(directory, relative):
    root = Path(directory).resolve()
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Result files must stay inside their run directory")
    path = root / rel
    if any(p.is_symlink() for p in (path, *path.parents) if p != root and root in p.parents):
        raise ValueError("Result files cannot traverse symbolic links")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Result file is unavailable")
    return path


def read_json(path, default=None):
    try:
        path = Path(path)
        safe_file(path.parent, path.name)
        if path.stat().st_size > 32 * 1024 * 1024:
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return default


def read_lines(path):
    try:
        path = Path(path)
        safe_file(path.parent, path.name)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield row
                except ValueError:
                    # A process killed while writing may leave a final partial line.
                    continue
    except (OSError, ValueError):
        return


_CREDENTIAL_KEY = re.compile(
    r"secret|password|authorization|apikey|accesskeyid|accesstoken|refreshtoken|"
    r"sessiontoken|securitytoken|bearertoken|idtoken|identitytoken|cookie",
    re.I,
)
_CREDENTIAL_TEXT = re.compile(
    r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*|"
    r"\b(?:sk-|xai-)[A-Za-z0-9_-]+|"
    r"\bABSK[A-Za-z0-9+/_=-]+|"
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|"
    r"\bAIza[A-Za-z0-9_-]{35}\b",
    re.I,
)
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"""(?ix)\b(?:
    AWS_(?:ACCESS_KEY_ID|SECRET_ACCESS_KEY|SESSION_TOKEN|BEARER_TOKEN_BEDROCK)|
    X[-_]AMZ[-_]SECURITY[-_]TOKEN|
    (?:API[-_]?KEY|ACCESS[-_]?TOKEN|REFRESH[-_]?TOKEN|SESSION[-_]?TOKEN|
       CLIENT[-_]?SECRET|PASSWORD|AUTHORIZATION)
    )["']?\s*[:=]\s*(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;}\]]+)"""
)


def credential_value(value):
    """Remove recognizable credentials without altering metrics or private evidence."""
    if isinstance(value, dict):
        return {
            k: credential_value(v)
            for k, v in value.items()
            if not _CREDENTIAL_KEY.search(re.sub(r"[^a-z0-9]", "", str(k).lower()))
        }
    if isinstance(value, (list, tuple)):
        return [credential_value(v) for v in value]
    if isinstance(value, str):
        value = _CREDENTIAL_TEXT.sub("[redacted]", value)
        return _CREDENTIAL_ASSIGNMENT.sub("[redacted credential]", value)
    return value


def public_value(value):
    """Defence in depth for evidence text; configuration is allowlisted separately."""
    value = credential_value(value)
    if isinstance(value, dict):
        return {k: public_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [public_value(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r"(?:https?|wss?|ssh)://[^\s\"'<>]+", "[service address]", value)
        value = re.sub(
            r"/(?:Users|home|tmp|var|private|mnt|opt|data|scr|scratch|srv|root|nfs|media|Volumes|workspace)/[^\s\"'<>]+",
            "[host path]",
            value,
        )
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def configuration(config, policy=None):
    keys = ("tasks", "episodes", "seed", "vlm_route", "vlm_model", "vlm_effort", "vlm_compaction")
    result = {k: config[k] for k in keys if k in config}
    # Never include host paths, endpoints, account identities or arbitrary environment variables.
    policy_keys = (
        "model",
        "effort",
        "compaction",
        "max_calls",
        "max_motion_seconds",
        "timeout_seconds",
        "gripper_dwell_step",
        "disable_give_up",
        "use_task_planning_world",
        "planning_mode",
    )
    result["policy_settings"] = {k: v for k, v in (policy or {}).items() if k in policy_keys}
    if config.get("env_config"):
        result["robot_environment"] = Path(config["env_config"]).name
    return public_value(result)


def tokens_for(calls):
    expected = sum(c.get("request_attempts", 1) for c in calls)
    known = sum(all(c["tokens"][k] is not None for k in ("input", "output", "total")) for c in calls)
    values = {
        k: sum(v) if (v := [c["tokens"][k] for c in calls if c["tokens"][k] is not None]) else None for k in FIELDS
    }
    covered = all(c.get("coverage_complete", False) for c in calls)
    resolved = sum(
        c.get("coverage_complete", False) and all(c["tokens"][k] is not None for k in ("input", "output", "total"))
        for c in calls
    )
    return {
        "status": "complete"
        if known == expected and expected and covered
        else "partial"
        if any(v is not None for v in values.values())
        else "unavailable",
        "reported_calls": known,
        "expected_calls": expected,
        "unknown_requests": expected - resolved,
        "unknown_failed_requests": sum(
            c.get("status") in {"failed", "interrupted", "incomplete", "cancelled", "usage_unavailable", "unknown"}
            and (not c.get("coverage_complete") or any(c["tokens"][k] is None for k in ("input", "output", "total")))
            for c in calls
        ),
        "request_count_is_lower_bound": not covered,
        **values,
    }


def _call(record, key, **metadata):
    response = record.get("response") or {}
    inference = (
        response.get("inference") or record.get("inference") or (record.get("failure") or {}).get("usage") or record
    )
    usage = inference.get("token_usage") or response.get("usage") or record.get("usage")
    transport = inference.get("transport") or {}
    value = {
        "id": str(
            inference.get("turn_id")
            or (inference.get("token_accounting") or {}).get("operation_id")
            or response.get("id")
            or key
        ),
        "model": inference.get("model") or response.get("model"),
        "effort": inference.get("effort"),
        "layout_id": None,
        "owner": "robot0",
        "phase": "action",
        "cycle": None,
        "status": "received",
        "request_attempts": max(1, int(transport.get("request_attempts", 1))),
        "latency_seconds": number(record.get("wall_seconds", transport.get("elapsed_seconds"))),
        "tokens": counters(usage),
        "decision": public_value(inference.get("decision")),
        "token_accounting": inference.get("token_accounting"),
        "context": public_value(inference.get("input_history")),
        "context_compactions": inference.get("context_compactions"),
        "native_capacity": public_value(inference.get("native_capacity")),
        "capacity_compaction": public_value(inference.get("capacity_compaction")),
    }
    value.update(metadata)
    return value


def policy_records(directory):
    """The run's model calls: call records attribute them to episodes and phases; provider turns are deduplicated."""
    directory = Path(directory)
    calls, cycles = {}, {}
    policy = directory / "policy"

    def paths(pattern):
        for path in sorted(policy.rglob(pattern)) if policy.exists() else []:
            try:
                safe_file(directory, path.relative_to(directory))
                yield path
            except ValueError:
                continue

    for path in paths("calls.jsonl"):
        meta = read_json(path.parent.parent / "configuration.json", {}) or {}
        layout = meta.get("layout_id")
        for row in read_lines(path):
            if row.get("model_request_state") == "not_submitted":
                # A local input rejection is a decision failure, not an unknown
                # paid API request. The original calls.jsonl keeps its evidence.
                if type(row.get("cycle")) is int:
                    cycles[layout] = max(cycles.get(layout, 0), row["cycle"])
                continue
            item = _call(
                row,
                f"{path.relative_to(directory)}:{row.get('call')}",
                layout_id=layout,
                owner=row.get("owner", "team"),
                phase=row.get("phase", "action"),
                cycle=row.get("cycle"),
                repair=row.get("repair", 0),
                status=row.get("status", "unknown"),
            )
            calls[item["id"]] = item
            if type(item["cycle"]) is int:
                cycles[layout] = max(cycles.get(layout, 0), item["cycle"])
            item.update(
                call_accounting=row.get("call_accounting"),
                budget_counted=row.get("budget_counted", True),
                http_status=(row.get("failure") or {}).get("http_status"),
            )
    # Decision records also cover responses whose call record a stopped run never wrote.
    for path in paths("decision.json"):
        record = read_json(path, {}) or {}
        if not record.get("turn_id") and not record.get("token_accounting"):
            continue
        item = _call(record, str(path.relative_to(directory)))
        if item["id"] not in calls:
            calls[item["id"]] = item
        elif calls[item["id"]]["tokens"]["total"] is None:
            calls[item["id"]]["tokens"] = item["tokens"]
        if item.get("token_accounting"):
            calls[item["id"]]["token_accounting"] = item["token_accounting"]
        # attempt_usage holds the usage of failed request attempts, without their request text.
        for i, attempt in enumerate(record.get("attempt_usage", [])):
            attempt_id = attempt.get("turn_id") or (attempt.get("token_accounting") or {}).get("operation_id")
            if attempt_id and attempt_id != item["id"] and attempt_id not in calls:
                extra = _call(
                    attempt,
                    f"{item['id']}:attempt:{i}",
                    layout_id=calls[item["id"]]["layout_id"],
                    status=attempt.get("outcome", "failed"),
                )
                calls[extra["id"]] = extra
                calls[item["id"]]["request_attempts"] = max(1, calls[item["id"]]["request_attempts"] - 1)
    for path in paths("attempt-*.json"):
        record = read_json(path, {}) or {}
        record_id = record.get("turn_id") or (record.get("token_accounting") or {}).get("operation_id")
        if record_id and record_id not in calls:
            item = _call(record, str(path.relative_to(directory)), status=record.get("outcome", "failed"))
            calls[item["id"]] = item
    for path in paths("failure.json"):
        record = read_json(path, {}) or {}
        attempts = record.get("attempt_usage", []) or ([record["usage"]] if record.get("usage") else [])
        for i, attempt in enumerate(attempts):
            attempt_id = attempt.get("turn_id") or (attempt.get("token_accounting") or {}).get("operation_id")
            if attempt_id and attempt_id not in calls:
                item = _call(attempt, f"{path.relative_to(directory)}:{i}", status="failed")
                calls[item["id"]] = item
    request_count = sum(
        1
        for path in paths("request.json")
        if isinstance((data := read_json(path, {}) or {}).get("single_attempt"), bool)
        and data.get("model_request_state") != "not_submitted"
    )
    expanded = {}
    for item in calls.values():
        accounting = item.pop("token_accounting", None) or {}
        if accounting.get("requests"):
            for row in accounting["requests"]:
                expanded[row["id"]] = {
                    **item,
                    "id": row["id"],
                    "operation_id": row["operation_id"],
                    "tokens": row["tokens"],
                    "status": row["outcome"],
                    "request_attempts": 1,
                    "coverage_complete": row["coverage_complete"],
                    "usage_source": row["source"],
                    "raw_usage": row["raw_usage"],
                    "request_metadata": public_value(row.get("request_metadata")),
                    "component": row.get("component"),
                }
        else:
            expanded[item["id"]] = item
    # Local policy processes can be killed before they write a decision record.
    # Read their durable attempts directly; never infer remote coverage.
    for ledger_path in paths("token-accounting.sqlite3"):
        rows = UsageLedger(ledger_path).rows()
        operations = {row["operation_id"] for row in rows}
        prior_by_id = dict(expanded)
        prior = {item["operation_id"]: item for item in expanded.values() if item.get("operation_id") in operations}
        audit = {row["id"]: row for row in read_lines(ledger_path.parent / "native-requests.jsonl") if row.get("id")}
        expanded = {key: item for key, item in expanded.items() if item.get("operation_id") not in operations}
        for row in rows:
            item = dict(
                prior_by_id.get(row["id"])
                or prior.get(row["operation_id"])
                or _call({}, row["id"], status=row["outcome"])
            )
            item.update(
                id=row["id"],
                status=row["outcome"],
                tokens=row["tokens"],
                request_attempts=1,
                coverage_complete=row["coverage_complete"],
                usage_source=row["source"],
                raw_usage=row["raw_usage"],
                operation_id=row["operation_id"],
                component=row.get("component"),
            )
            if row["id"] in audit:
                item["request_metadata"] = public_value(audit[row["id"]])
            expanded[row["id"]] = item
    known_count = sum(c["request_attempts"] for c in expanded.values())
    for i in range(max(0, request_count - known_count)):
        item = _call({}, f"unreported-request-{i}", status="usage_unavailable", owner="unknown")
        expanded[item["id"]] = item
    return list(expanded.values()), cycles


def trace_summary(path):
    count, native, initial, last, wall, layout, terminal = 0, 0, None, None, None, None, False
    for row in read_lines(path):
        if row.get("event") == "initial":
            initial = number(row.get("state", {}).get("simulation_time_s"))
            layout = row.get("layout_id")
        elif row.get("event") == "executed_action":
            count += 1
            native += number(row.get("native_steps")) or 0
            last = number(row.get("after", {}).get("simulation_time_s"))
        elif row.get("event") == "terminal":
            terminal = True
            last = number(row.get("state", {}).get("simulation_time_s"))
        wall = number(row.get("wall_elapsed_s", wall))
    return {
        "layout_id": layout,
        "actions": count,
        "physical_steps": native,
        "wall_seconds": wall,
        "simulation_seconds": max(0, last - initial) if initial is not None and last is not None else None,
        "trace_complete": terminal,
    }


def _sum(items, key):
    values = [x[key] for x in items if number(x.get(key)) is not None]
    return sum(values) if values else None


def build_report(job, directories):
    config = job.get("request", {}).get("config", {})
    episodes, calls, warnings = [], [], []
    private_files, evidence = [], {}
    snapshot = configuration(config)
    run_budget = job.get("request", {}).get("execution_budget")
    for task_index, (task, directory) in enumerate(directories):
        directory = Path(directory)
        result = read_json(directory / "_result.json", {}) or {}
        experiment = read_json(directory / "experiment.json", {}) or {}
        episodes_cleanup = [
            read_json(path, {}) or {}
            for path in sorted((directory / "policy").glob("episode-*/decisions/cleanup.json"))
        ]
        if any(item.get("status") != "complete" for item in episodes_cleanup):
            warnings.append(
                f"{task}: model-session cleanup was not acknowledged; "
                "the original episode outcome is retained and owned-process cleanup must be checked."
            )
        # Only budgets retained by this run may be compared with its usage.
        budget = experiment.get("execution_budget") or job.get("request", {}).get("execution_budget")
        if budget is not None:
            run_budget = budget
        from embodied_studio.tasks.execution_budget import policy_call_counts

        strategy_calls = policy_call_counts(directory)
        if experiment.get("config"):
            snapshot = configuration(experiment["config"], experiment.get("policy_settings"))
        result_calls, cycles = policy_records(directory)
        details = result.get("details") or {}
        # A process may fail after the terminal journal was committed but
        # before the aggregate result or media could be written.
        details = dict(details)
        recorded_layouts = {d.get("layout_id") for d in details.values() if isinstance(d, dict)}
        for terminal_path in sorted((directory / "_terminal").glob("episode-*.json")):
            try:
                relative = str(terminal_path.relative_to(directory))
                path = safe_file(directory, relative)
                payload = json.loads(path.read_bytes())
                detail = payload["detail"]
                record = {"file": relative, "bytes": path.stat().st_size}
                detail = {**detail, "terminal_outcome": record}
                confirmed_terminal_outcome(directory, detail)
                if detail["layout_id"] not in recorded_layouts:
                    details["terminal-" + str(payload["episode_index"])] = detail
                    recorded_layouts.add(detail["layout_id"])
            except (KeyError, OSError, ValueError, TypeError):
                warnings.append(f"{task}: a terminal outcome record is unavailable or inconsistent.")
        known_layouts = {d.get("layout_id") for d in details.values() if isinstance(d, dict)}
        records = [(str(index), detail, True) for index, detail in details.items() if isinstance(detail, dict)]
        for path in sorted((directory / "_actions").glob("*.jsonl")):
            try:
                safe_file(directory, path.relative_to(directory))
                trace = trace_summary(path)
            except (ValueError, OSError):
                continue
            if trace["layout_id"] not in known_layouts:
                records.append(
                    (
                        f"partial-{path.stem}",
                        {
                            "layout_id": trace["layout_id"],
                            "execution_trace": {"file": str(path.relative_to(directory))},
                        },
                        False,
                    )
                )
                known_layouts.add(trace["layout_id"])
        partial_cameras = {}
        for path in sorted((directory / "partial-recordings").glob("*.json")):
            item = read_json(path, {}) or {}
            if type(item.get("layout_id")) is int:
                partial_cameras.setdefault(item["layout_id"], []).append(item)
        for layout, cameras in partial_cameras.items():
            if layout not in known_layouts:
                records.append((f"partial-{layout}", {"layout_id": layout}, False))
                known_layouts.add(layout)
        # With exactly one layout, calls without a layout belong to it; otherwise they stay unassigned.
        fallback = next(iter(known_layouts)) if len(known_layouts) == 1 else None
        for item in result_calls:
            if item["layout_id"] is None:
                item["layout_id"] = fallback
            item["task_index"] = task_index
        for ordinal, (index, detail, complete) in enumerate(records):
            if not complete:
                detail = {**detail, "recordings": partial_cameras.get(detail.get("layout_id"), [])}
            layout = detail.get("layout_id")
            key = f"{task_index}:{ordinal}"
            evidence[f"episodes/{key.replace(':', '-')}/scoring.json"] = public_value(
                {k: detail.get(k) for k in ("layout_id", "score", "success", "termination_reason", "task_metrics")}
            )
            trace, valid = {}, complete
            terminal_confirmed = False
            if detail.get("terminal_outcome"):
                try:
                    terminal = confirmed_terminal_outcome(directory, detail)
                    terminal_confirmed = True
                    evidence[f"episodes/{key.replace(':', '-')}/terminal.json"] = public_value(terminal)
                except (KeyError, OSError, ValueError, TypeError):
                    warnings.append(f"{task}: episode {index} has an inconsistent terminal outcome.")
            if complete:
                try:
                    validate_episode_records(directory, detail, required=bool(config.get("task_package")))
                except (KeyError, OSError, ValueError, TypeError):
                    valid = False
                    warnings.append(f"{task}: episode {index} has missing or inconsistent execution evidence.")
            trace_file = detail.get("execution_trace", {}).get("file")
            if trace_file:
                try:
                    path = safe_file(directory, trace_file)
                    trace = trace_summary(path)
                    private_files.append(
                        {
                            "path": str(path),
                            "name": f"episodes/{key.replace(':', '-')}/actions.jsonl",
                            "kind": "actions",
                            "episode": key,
                        }
                    )
                except (ValueError, OSError):
                    pass
            episode_calls = [c for c in result_calls if c["layout_id"] == layout]
            for c in episode_calls:
                c["episode"] = key
            cameras = []
            for record in detail.get("recordings", []):
                try:
                    path = recorded_file(directory, record)
                except (ValueError, OSError, KeyError, TypeError):
                    warnings.append(f"{task}: a recording is unavailable.")
                    continue
                camera = record.get("camera")
                if not isinstance(camera, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", camera):
                    continue
                name = f"episodes/{key.replace(':', '-')}/videos/{camera}.mp4"
                cameras.append(
                    {k: record.get(k) for k in ("camera", "frames", "fps", "width", "height")} | {"file": name}
                )
                private_files.append(
                    {
                        "path": str(path),
                        "name": name,
                        "kind": "video",
                        "bytes": record.get("bytes"),
                        "episode": key,
                        "camera": camera,
                    }
                )
            cycles_value = cycles.get(layout, cycles.get(None) if fallback == layout else None)
            outcome_available = valid or terminal_confirmed
            episodes.append(
                {
                    "id": key,
                    "task": task,
                    "layout_id": layout,
                    "index": index,
                    "state": "completed"
                    if valid
                    else "completed_with_evidence_error"
                    if terminal_confirmed
                    else "partial",
                    "score": number(detail.get("score")) * 100
                    if outcome_available and number(detail.get("score")) is not None
                    else None,
                    "success": detail.get("success") if outcome_available else None,
                    "stop_reason": detail.get("termination_reason")
                    if outcome_available
                    else job.get("state", "interrupted"),
                    "execution_evidence_status": "complete" if valid else "incomplete",
                    "terminal_outcome_confirmed": terminal_confirmed,
                    "finalization_error": detail.get("finalization_error"),
                    "actions": trace.get("actions", number(detail.get("executed_actions"))),
                    "physical_steps": trace.get(
                        "physical_steps", number(detail.get("execution_trace", {}).get("native_steps"))
                    ),
                    "simulation_seconds": trace.get("simulation_seconds"),
                    "wall_seconds": detail.get("episode_guard", {}).get("wall_seconds", trace.get("wall_seconds")),
                    "episode_guard": detail.get("episode_guard"),
                    "decision_cycles": detail.get("episode_guard", {}).get("decision_cycles", cycles_value),
                    "model_calls": sum(c["request_attempts"] for c in episode_calls) if episode_calls else None,
                    "policy_calls": strategy_calls.get(layout),
                    "policy_calls_status": (
                        "unavailable" if strategy_calls.get(layout) is None else "complete" if valid else "partial"
                    ),
                    "execution_budget": budget,
                    "tokens": tokens_for(episode_calls),
                    "recordings": cameras,
                }
            )
        calls.extend(result_calls)
    completed = [e for e in episodes if e["state"] in {"completed", "completed_with_evidence_error"}]
    expected = (number(config.get("episodes")) or 1) * max(1, len(directories) or len(config.get("tasks", [])))
    wall = None
    if number(job.get("finished_at")) is not None and number(job.get("started_at")) is not None:
        wall = max(0, job["finished_at"] - job["started_at"])
    unassigned = sum(not c.get("episode") for c in calls)
    if unassigned:
        warnings.append(
            f"{unassigned} model responses could not be attributed to a unique episode; included in run totals."
        )
    summary = {
        "requested_episodes": int(expected),
        "completed_episodes": len(completed),
        "evidence_incomplete_episodes": sum(e["state"] == "completed_with_evidence_error" for e in episodes),
        "partial_episodes": len(episodes) - len(completed),
        "unfinished_episodes": max(0, int(expected) - len(completed)),
        "score": sum(e["score"] for e in completed) / len(completed)
        if completed and all(e["score"] is not None for e in completed)
        else None,
        "success_rate": sum(bool(e["success"]) for e in completed) / len(completed) if completed else None,
        "actions": _sum(episodes, "actions"),
        "physical_steps": _sum(episodes, "physical_steps"),
        "simulation_seconds": _sum(episodes, "simulation_seconds"),
        "wall_seconds": wall,
        "decision_cycles": _sum(episodes, "decision_cycles"),
        "model_calls": sum(c["request_attempts"] for c in calls) if calls else None,
        "policy_calls": _sum(episodes, "policy_calls"),
        "tokens": tokens_for(calls),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": job["id"],
        "state": job.get("state", "unknown"),
        "created_at": job.get("created_at"),
        # A run that failed before staging its task has no identity yet.
        "task": job.get("request", {}).get("task_identity") or {},
        "configuration": snapshot,
        "summary": summary,
        "episodes": episodes,
        "execution_budget": run_budget,
        "calls": public_value(calls),
        "error": public_value(job.get("error")),
        "warnings": list(dict.fromkeys(warnings)),
        "definitions": {
            "actions": "Executed control intervals, not generated action chunks or native physics steps.",
            "decision_cycles": "Observation/decision cycles; replans and repairs can require extra calls.",
            "model_calls": "Recorded request attempts, including known retries. Not the number of decision cycles.",
            "policy_calls": "Budget-charged strategy calls, including regenerated "
            "output. A call rejected with HTTP 429 before any response is not charged.",
            "tokens": "Provider-reported usage. Cached input and reasoning output "
            "are subsets; never add them to total.",
            "score": "Mean over confirmed completed outcomes. A durable normal "
            "terminal survives later evidence-finalization failure, which "
            "remains explicitly flagged. Failed startup and unfinished episodes have no final score.",
            "unknown": "null means not recorded or not applicable; it does not mean zero.",
        },
        "_files": private_files,
        "_evidence": evidence,
    }


def public_report(report):
    return public_value({k: v for k, v in report.items() if not k.startswith("_")})


def episodes_csv(report):
    columns = [
        "id",
        "task",
        "layout_id",
        "state",
        "score",
        "success",
        "stop_reason",
        "execution_evidence_status",
        "terminal_outcome_confirmed",
        "finalization_error",
        "actions",
        "physical_steps",
        "simulation_seconds",
        "wall_seconds",
        "decision_cycles",
        "model_calls",
        "policy_calls",
        "policy_calls_status",
        "tokens_status",
        "input_tokens",
        "output_tokens",
        "total_tokens",
    ]
    output = io.StringIO()
    writer = csv.DictWriter(output, columns, lineterminator="\n")
    writer.writeheader()
    for episode in report["episodes"]:
        row = {k: episode.get(k) for k in columns}
        row.update(
            tokens_status=episode["tokens"]["status"],
            **{f"{k}_tokens": episode["tokens"][k] for k in ("input", "output", "total")},
        )
        # Spreadsheet formula injection must not turn a task label into executable content.
        writer.writerow(
            {k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for k, v in row.items()}
        )
    return output.getvalue()


def persist_run(directory, *, state=None):
    """Write a run's evaluation-summary.json, after keeping its usable partial recordings once the run has ended.

    The CLI and the Studio worker call this when a run ends, however it ended.
    """
    directory = Path(directory)
    manifest = read_json(directory / "experiment.json", {}) or {}
    config = manifest.get("config", {})
    if not config:
        return None
    if (state or manifest.get("status")) in TERMINAL:
        from embodied_studio.evaluation.records.partial_recordings import preserve_partial_recordings

        preserve_partial_recordings(directory)
    job = {
        "id": directory.name,
        "state": state or manifest.get("status", "unknown"),
        "request": {
            "config": config,
            "task_identity": manifest.get("task_identity"),
        },
        "error": manifest.get("error"),
    }
    report = build_report(job, [(manifest.get("plan", {}).get("task", "task"), directory)])
    write_json(directory / "evaluation-summary.json", public_report(report), ensure_ascii=False)
    return report
