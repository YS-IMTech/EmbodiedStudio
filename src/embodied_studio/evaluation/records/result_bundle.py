"""Stream a portable, explicitly scoped evaluation evidence archive."""

import html
import json
import os
from pathlib import Path
import re
from uuid import uuid4
import zipfile

from embodied_studio.evaluation.records.evaluation_results import (
    TERMINAL,
    credential_value,
    episodes_csv,
    public_report,
    public_value,
)


def _text(value):
    return html.escape("Not recorded" if value is None else str(value))


def offline_report(report):
    """The self-contained HTML report of a public report (see public_report)."""
    summary = report["summary"]
    cards = "".join(
        f"<div><small>{_text(label)}</small><strong>{_text(value)}</strong></div>"
        for label, value in [
            ("Score / 100 · completed episodes", summary["score"]),
            ("Executed actions", summary["actions"]),
            ("Decision cycles", summary["decision_cycles"]),
            ("Model request attempts", summary["model_calls"]),
            ("Tokens · " + summary["tokens"]["status"], summary["tokens"]["total"]),
            ("Elapsed seconds", summary["wall_seconds"]),
        ]
    )
    sections = []
    for ordinal, ep in enumerate(report["episodes"], 1):
        budget = ep.get("execution_budget")
        if budget:
            limits = {**budget["common"], **budget["limits"]}
            metrics = [
                ("Executed actions", "actions", "actions"),
                ("Simulation seconds", "simulation_seconds", "simulation_seconds"),
                ("Episode wall seconds", "wall_seconds", "wall_seconds"),
                ("Decision cycles", "decision_cycles", "decision_cycles"),
                ("Policy calls", "policy_calls", "policy_calls"),
            ]
            rows = ""
            for label, metric, key in metrics:
                limit = limits.get(key) or {}
                cap = (
                    "Unlimited (explicit task declaration)"
                    if limit.get("source") == "task_unlimited"
                    else limit.get("value")
                    if limit.get("enforced")
                    else "No enforced independent cap"
                )
                used = _text(ep.get(metric))
                if (
                    metric == "policy_calls"
                    and ep.get("policy_calls_status") == "partial"
                    and ep.get(metric) is not None
                ):
                    used = "≥ " + used
                rows += f"<tr><td>{label}</td><td>{used}</td><td>{_text(cap)}</td></tr>"
            comparison = (
                "<h3>Budget usage · this episode</h3><table><thead><tr>"
                "<th>Metric</th><th>Used</th><th>Limit</th></tr></thead><tbody>" + rows + "</tbody></table>"
            )
        else:
            comparison = "<p>No execution budget snapshot was recorded for this run. Limits are unknown.</p>"
        videos = "".join(
            f'<figure><video muted playsinline controls preload="metadata" src="{_text(v["file"])}"></video>'
            f'<figcaption>{_text(v["camera"])} · <a href="{_text(v["file"])}" '
            f"download>Download</a></figcaption></figure>"
            for v in ep["recordings"]
        )
        sections.append(
            f"<section><h2>{_text(ep['task'])} · Episode {ordinal} · {_text(ep['state'])}</h2>"
            f"<p>Score: {_text(ep['score'])} / 100 · Actions: {_text(ep['actions'])} · "
            f"Stop: {_text(ep['stop_reason'])}</p>"
            f"{comparison}"
            f'<p><a href="episodes/{_text(ep["id"].replace(":", "-"))}/scoring.json">Scoring record</a></p>'
            f'<div class="videos">{videos or "<p>No finalized recording.</p>"}</div>'
            "<button onclick=\"const vs=this.parentElement.querySelectorAll('video');"
            'const t=vs[0]?.currentTime||0;vs.forEach(v=>{v.currentTime=t;v.play().catch(()=>{});})">Play '
            "together</button>"
            "<button onclick=\"this.parentElement.querySelectorAll('video')"
            '.forEach(v=>v.pause())">Pause</button></section>'
        )
    call_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{_text(value)}</td>"
            for value in [
                c.get("episode"),
                c.get("owner"),
                c.get("phase"),
                c.get("cycle"),
                c.get("status"),
                c.get("model"),
                c["tokens"]["input"],
                c["tokens"]["output"],
                c["tokens"]["total"],
            ]
        )
        + "</tr>"
        for c in report["calls"]
    )
    call_heading = "Model calls and token usage"
    call_columns = ["Episode", "Owner", "Phase", "Cycle", "Status", "Model", "Input", "Output", "Total"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evaluation · {_text(report["run_id"])}</title>
<style>body{{font:16px/1.6 system-ui;color:#252824;background:#f5f6f2;max-width:1150px;margin:40px auto;padding:0 22px}}
h1{{font:42px Georgia}}small{{display:block;color:#666}}strong{{font-size:26px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px}}
.cards>div,section,details{{background:white;border:1px solid #dedfd7;border-radius:12px;padding:20px;margin:12px 0}}
.videos{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}}figure{{margin:0}}video{{width:100%;background:#e7e8e3}}
button{{padding:10px 14px;margin:12px 8px 0 0}}a{{color:#345445}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}
.scroll{{overflow:auto}}</style></head><body>
<small>EMBODIED STUDIO / EVALUATION RESULTS</small><h1>Run report</h1>
<p>{_text(report["task"].get("id"))} @ {_text(report["task"].get("version"))} · {_text(report["state"])}</p>
<p>{summary["completed_episodes"]} / {summary["requested_episodes"]} completed episodes.
Unfinished: {summary["unfinished_episodes"]}. Failed startup and interrupted episodes have no final score.</p>
<div class="cards">{cards}</div><p>{_text(report.get("error") or "")}</p>
<p>Simulation time: {_text(summary["simulation_seconds"])} seconds.
Native physics steps: {_text(summary["physical_steps"])}.</p>
<p><a href="episodes.csv" download>Episode metrics CSV</a> · <a href="summary.json">Summary JSON</a> ·
<a href="decisions.jsonl">Decision records</a> ·
<a href="configuration.json">Configuration</a></p>
{"".join(sections)}
<details><summary>{call_heading}</summary><p>Token status: {_text(summary["tokens"]["status"])};
{summary["tokens"]["reported_calls"]} / {summary["tokens"]["expected_calls"]} attempts reported usage.
Cached input and reasoning output are subsets. Unknown usage is not zero.</p>
<div class="scroll"><table><thead><tr>{"".join(f"<th>{c}</th>" for c in call_columns)}</tr></thead>
<tbody>{call_rows}</tbody></table></div></details>
<details><summary>Metric definitions and notices</summary><pre>{_text(json.dumps(report["definitions"], indent=2))}</pre>
<pre>{_text(json.dumps(report["warnings"], indent=2))}</pre></details>
</body></html>"""  # noqa: E501


def export_result_bundle(report, destination):
    """Only normalized records and verified media/action files enter the archive."""
    if report["state"] not in TERMINAL:
        raise ValueError("Wait for this run to stop before downloading its final result bundle")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    private_files = report.get("_files", [])
    private_evidence = report.get("_evidence", {})
    report = public_report(report)
    payloads = {
        "summary.json": json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        "configuration.json": json.dumps(
            {"task": report["task"], **report["configuration"], "execution_budget": report.get("execution_budget")},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        "execution-budgets.json": json.dumps(
            {
                "schema_version": 1,
                "run_budget": report.get("execution_budget"),
                "episodes": [{"episode": ep["id"], "budget": ep.get("execution_budget")} for ep in report["episodes"]],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        "episodes.csv": "\ufeff" + episodes_csv(report),
        "decisions.jsonl": "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in report["calls"]),
        "diagnostics.json": json.dumps(
            {k: report[k] for k in ("state", "error", "warnings")}, ensure_ascii=False, indent=2
        )
        + "\n",
        "report.html": offline_report(report),
        "README.md": (
            "# Evaluation result bundle\n\nOpen `report.html` for the report and recordings. All files belong to "
            "one run.\n\n"
            "- `summary.json`: task version, configuration, run summary and per-episode results.\n"
            "- `episodes.csv`: score, actions, decision cycles, model calls, tokens and time per episode.\n"
            "- `configuration.json`: shareable task/model configuration; no credentials or server paths.\n"
            "- `execution-budgets.json`: the budget in force for each episode; null when none was recorded.\n"
            "- `episodes/*/videos/*.mp4`: camera recordings per episode and robot.\n"
            "- `episodes/*/actions.jsonl`: requested actions, executed control sequences and simulator feedback.\n"
            "- `episodes/*/scoring.json`: raw score, termination reason and task scorer output.\n"
            "- `episodes/*/terminal.json`: the preserved terminal outcome, when present.\n"
            "- `decisions.jsonl`: model calls, decisions, statuses and reported usage.\n"
            "- `diagnostics.json`: run state, error category and missing-data notes.\n"
            "- `manifest.json`: file sizes.\n\n"
            "Actions are not decisions or physics steps; one decision may need several model calls. Cached input "
            "and reasoning output are subsets of the token totals. null means not recorded, not zero.\n\n"
            "Interrupted or failed bundles keep the evidence that exists; episodes "
            "without a confirmed terminal outcome "
            "have no final score. Recordings may cover only the written part of an episode.\n\n"
            "This bundle is evaluation evidence. Editing or re-running the task needs its Full task package.\n"
        ),
    }
    for name, value in private_evidence.items():
        if not re.fullmatch(r"episodes/[A-Za-z0-9_-]+/(?:scoring|terminal)\.json", name):
            raise ValueError("Invalid result evidence member")
        payloads[name] = json.dumps(public_value(value), ensure_ascii=False, indent=2) + "\n"
    manifest = {"schema_version": 1, "run_id": report["run_id"], "files": []}
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for name, text in payloads.items():
                data = text.encode("utf-8")
                archive.writestr(name, data)
                manifest["files"].append({"file": name, "bytes": len(data)})
            seen = set(payloads)
            for item in private_files:
                name, source = item["name"], Path(item["path"])
                if (
                    name in seen
                    or not re.fullmatch(r"episodes/[A-Za-z0-9_-]+/(?:actions\.jsonl|videos/[A-Za-z0-9_-]+\.mp4)", name)
                    or source.is_symlink()
                    or not source.is_file()
                ):
                    raise ValueError("Invalid or changed result bundle member")
                seen.add(name)
                size = 0
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_STORED if name.endswith(".mp4") else zipfile.ZIP_DEFLATED
                with source.open("rb") as stream, archive.open(info, "w", force_zip64=True) as output:
                    # Preserve exact action evidence. Refuse a credential-bearing trace
                    # instead of silently rewriting an executed action or its feedback.
                    chunks = (
                        iter(stream.readline, b"")
                        if name.endswith(".jsonl")
                        else iter(lambda: stream.read(1024 * 1024), b"")
                    )
                    for chunk in chunks:
                        if name.endswith(".jsonl"):
                            try:
                                row = json.loads(chunk)
                            except (ValueError, UnicodeError) as exc:
                                raise ValueError("Invalid action trace; public export refused") from exc
                            if credential_value(row) != row:
                                raise ValueError("Action trace contains credential-like data; public export refused")
                        size += len(chunk)
                        output.write(chunk)
                if item.get("bytes") is not None and size != item["bytes"]:
                    raise ValueError("A recording changed during export; retry after checking it")
                manifest["files"].append({"file": name, "bytes": size})
            archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
