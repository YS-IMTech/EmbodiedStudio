"""Shared CLI/GUI batch orchestration over independently recorded evaluations."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import UTC, datetime
import fcntl
import json
import math
import os
from pathlib import Path
from urllib.parse import quote
import uuid

from embodied_studio.evaluation.evaluation import EvaluationConfig, evaluation_plan, run_evaluation
from embodied_studio.json_files import write_json
from embodied_studio.tasks.catalog.benchmarks import benchmark_root, select_benchmarks
from embodied_studio.tasks.core import inspect_task
from embodied_studio.tasks.packages.package_input import resolve_task_input


def benchmark_configs(config, *, tasks="all", root=None):
    """Resolve selected archives with their own names, environments and seeds.

    Task budgets, simulation profiles and assets are read by EvaluationConfig
    from each package. No batch-wide episode horizon replaces those settings.
    """
    cache = config.task_cache or str(benchmark_root(root) / ".cache")
    for entry in select_benchmarks(tasks, root=root):
        # Collection packages take their robot files from the installation's shared assets.
        assets = benchmark_root(root) / "assets" if entry["shared_assets"] else None
        resolved = resolve_task_input(entry["archive"], cache=cache, assets_root=assets, collection=entry["collection"])
        manifest = inspect_task(resolved["package"])
        yield (
            entry,
            replace(
                config,
                tasks=(manifest["task_name"],),
                task_package=resolved["package"],
                task_cache=cache,
                assets_root=resolved["assets_root"],
                env_config=manifest["environment"],
                seed=manifest["seed"],
                vlm_route="auto",
            ),
        )


def _batch_counts(items: list[dict]) -> dict[str, int]:
    return {
        "completed": sum(item["status"] == "completed" for item in items),
        "failed": sum(item["status"] == "failed" for item in items),
    }


def evaluate_benchmarks(config: EvaluationConfig, *, tasks="all", root=None, dry_run=False):
    """Run each selection once; preserve failures and continue unrelated tasks.

    A nonblocking task/model/effort lock prevents identical concurrent
    attempts within the same results root. There are no implicit retries.
    """
    entries = select_benchmarks(tasks, root=root)
    batch_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
    output = Path(config.results_root or "results").expanduser().absolute()
    batch_directory = output / "batches" / batch_id
    items: list[dict] = []
    report = {
        "batch_id": batch_id,
        "status": "planned" if dry_run else "running",
        "tasks": items,
        "results_root": str(output),
        "task_count": len(entries),
    }
    if not dry_run:
        batch_directory.mkdir(parents=True, exist_ok=False)
    for entry in entries:
        run_id = batch_id + "-" + entry["id"]
        item = {"id": entry["id"], "run_id": run_id, "status": "pending", "score": None}
        items.append(item)
        lock = None
        try:
            _, selected = next(benchmark_configs(config, tasks=entry["id"], root=root))
            selected = replace(selected, results_root=str(output))
            if dry_run:
                item.update(status="planned", config=asdict(selected), plan=evaluation_plan(selected, run_id=run_id))
            else:
                identity = {
                    "task": entry["id"],
                    "model": selected.vlm_model,
                    "effort": selected.vlm_effort,
                    "connection": selected.vlm_connection,
                }
                if selected.vlm_model or selected.policy_config:
                    policy_settings = selected.resolved_policy_settings()
                    identity.update(
                        model=policy_settings["model"],
                        effort=policy_settings["effort"],
                        connection=policy_settings.get("connection"),
                    )
                    item["policy_selection"] = {
                        key: policy_settings[key] for key in ("model", "effort", "compaction") if key in policy_settings
                    }
                    item["policy_selection"]["connection"] = identity["connection"]
                # Changing a connection must not run the same trial twice.
                lock_identity = {key: value for key, value in identity.items() if key != "connection"}
                name = "-".join(quote(str(lock_identity[key]), safe="") for key in ("task", "model", "effort"))
                lock_path = output / ".task-locks" / (name + ".lock")
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                lock = os.fdopen(os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "a+")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError("This task/model/effort already has an active evaluation") from error
                lock.seek(0)
                lock.truncate()
                json.dump({**identity, "pid": os.getpid(), "run_id": run_id}, lock)
                lock.flush()
                item.update(status="running", config=asdict(selected))
                write_json(batch_directory / (entry["id"] + ".json"), item, durable=True, private=True)
                results = run_evaluation(selected, run_id=run_id)
                item["results"] = results
                if not results or any(result.get("status") != "completed" for result in results):
                    raise RuntimeError("Task did not produce a completed evaluation")
                if any(
                    type(result.get("result", {}).get("score")) not in (int, float)
                    or not math.isfinite(result["result"]["score"])
                    for result in results
                ):
                    raise RuntimeError("Task did not produce a finite scored result")
                item.update(status="completed", results=results)
                if len(results) == 1:
                    item["score"] = results[0].get("result", {}).get("score")
        except KeyboardInterrupt:
            item.update(status="interrupted", error="Interrupted by user")
            if not dry_run:
                write_json(batch_directory / (entry["id"] + ".json"), item, durable=True, private=True)
                report.update(status="interrupted", **_batch_counts(items))
                write_json(batch_directory / "batch.json", report, durable=True, private=True)
            raise
        except Exception as error:
            item.update(status="failed", error=str(error), error_type=type(error).__name__)
        finally:
            if lock is not None:
                lock.close()
        if not dry_run:
            write_json(batch_directory / (entry["id"] + ".json"), item, durable=True, private=True)
            write_json(batch_directory / "batch.json", report, durable=True, private=True)
    counts = _batch_counts(items)
    status = "planned" if dry_run else "completed"
    report.update(status="failed" if counts["failed"] else status, **counts)
    if not dry_run:
        write_json(batch_directory / "batch.json", report, durable=True, private=True)
        report["report_file"] = str(batch_directory / "batch.json")
    return report
