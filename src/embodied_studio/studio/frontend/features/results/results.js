import { api } from "../../core/api.js";
import { $, node } from "../../core/dom.js";
import { formatNumber, locale, ui } from "../../core/i18n.js";
import { modelName, refreshRuns, stateLabels } from "../../core/runs.js";
import { modelState, resultStateStore, uiState, workspaceState } from "../../core/state.js";
import { showRecordings } from "./playback.js";
import { renderResultBudget } from "../tasks/budget.js";

const resultDuration = value => value === null || value === undefined ? "—" :
  value < 60 ? formatNumber(value) + " s" : `${Math.floor(value / 60)}m ${Math.floor(value % 60)}s`;

// Besides the job states, a result names the completed state of its run record and the states of its episodes.
const resultLabels = {completed: "Evaluation completed", completed_with_evidence_error: "Completed with evidence errors",
  partial: "Partial evidence"};

function resultState(value) {
  return ui(stateLabels[value] || resultLabels[value]) || value;
}

function resultMetric(label, value, note) {
  const box=node("div",undefined,"result-metric");
  box.append(node("span",label),node("strong",value),node("small",note || ""));
  return box;
}

function resultHeading(label, text) {
  const section=node("div");
  section.append(node("h3",label),node("p",text)); return section;
}

function resultsInit() {
  $("result-run").onchange=async event=>{
    workspaceState.selected=event.target.value;localStorage.setItem("studio-job",workspaceState.selected);
    resultStateStore.resultEpisode=null; resultStateStore.resultReport=null; resultStateStore.resultRenderKey="";
    showRecordings([]);renderResults();await refreshRuns();
  };
  $("result-episode").onchange=event=>{
    resultStateStore.resultEpisode=event.target.value;resultStateStore.resultRenderKey="";renderResults();
  };
  $("download-results").onclick=downloadResults;
  $("download-result-csv").onclick=()=>{
    if (!resultStateStore.resultReport || resultStateStore.resultReport.run_id!==workspaceState.selected) return;
    const fields=["id","task","layout_id","state","score","success","stop_reason","actions","physical_steps",
      "decision_cycles","model_calls","policy_calls","policy_calls_status","simulation_seconds","wall_seconds",
      "tokens_status","input_tokens","output_tokens","total_tokens"];
    const rows=[fields,...resultStateStore.resultReport.episodes.map(ep=>{
      const row={...ep,tokens_status:ep.tokens.status,input_tokens:ep.tokens.input,
        output_tokens:ep.tokens.output,total_tokens:ep.tokens.total};return fields.map(k=>row[k] ?? "");
    })];
    const quote=value=>'"'+String(value).replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"';
    const blob=new Blob(["\ufeff"+rows.map(row=>row.map(quote).join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"});
    const link=node("a");link.href=URL.createObjectURL(blob);
    link.download=`episodes-${resultStateStore.resultReport.run_id}.csv`;link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
}

async function refreshResults(job) {
  if(job?.kind!=="evaluation")return;
  const identity=job.id;
  if(resultStateStore.resultReport?.run_id!==identity) {
    resultStateStore.resultReport=null;resultStateStore.resultRenderKey="";resultStateStore.resultEpisode=null;showRecordings([]);
    $("result-export-status").replaceChildren();
    $("result-status").textContent=ui("Reading saved evidence…");
  }
  try {
    const report=await api(`jobs/${identity}/result-summary`);
    if(workspaceState.selected!==identity || workspaceState.project!==job.project_id)return;
    resultStateStore.resultReport=report;renderResults();
  } catch(error) {
    if(workspaceState.selected!==identity)return;
    $("result-status").textContent=ui("Could not read this run: ")+error.message;
    $("download-results").disabled=true;
  }
}

function renderResults() {
  if(!$("result-run"))return;
  const runs=workspaceState.jobs.filter(j=>j.kind==="evaluation"),history=$("result-run");
  // Model names come from the catalogues, which may finish loading after the first render.
  const names=modelState.modelCatalog.length+modelState.sceneModels.length;
  const historyKey=JSON.stringify([runs.map(j=>[j.id,j.state]),workspaceState.selected,uiState.uiLanguage,names]);
  if(history.dataset.key!==historyKey) {
    history.dataset.key=historyKey;history.replaceChildren();
    if(!runs.length)history.append(node("option",ui("No evaluations yet")));
    for(const job of runs) {
      const cfg=job.request.config, option=node("option",
        `${new Date(job.created_at*1000).toLocaleString(locale())} · ${cfg.vlm_model ? modelName(cfg.vlm_model, job.model_name) : "—"} · ${resultState(job.state)}`);
      option.value=job.id;history.append(option);
    }
    history.value=workspaceState.selected;
  }
  $("result-run-label").textContent=ui("Evaluation history");
  $("result-title").textContent=ui("Evaluation results");
  $("download-results").textContent=resultStateStore.resultPending && resultStateStore.resultPending===workspaceState.selected ? ui("Preparing ZIP…") :
    ui("Download result bundle");
  $("download-result-csv").textContent=ui("Metrics CSV");
  $("result-episode-label").textContent=ui("Episode playback");
  $("result-details-heading").textContent=ui("Calls, usage & configuration");
  $("result-package-heading").textContent=ui("What's in the result bundle?");
  $("result-package-copy").textContent=ui("Offline report · all episode metrics · camera videos · action trace · model call records · configuration snapshot · file sizes. Task assets belong to the separate task packages.");
  const report=resultStateStore.resultReport?.run_id===workspaceState.selected ? resultStateStore.resultReport : null;
  $("result-content").hidden=!report;
  const terminal=report && ["succeeded","failed","cancelled","interrupted","completed"].includes(report.state);
  $("download-results").disabled=!terminal || resultStateStore.resultPending===workspaceState.selected;
  $("download-result-csv").disabled=!report?.episodes.length;
  if(!report) {
    // Selection changes clear visible status/media; the cached report must
    // render them again when the user returns to that same evaluation.
    resultStateStore.resultRenderKey="";
    renderResultBudget(null);
    $("result-identity").textContent="";
    $("result-status").className="result-status";
    $("result-status").textContent=ui("Select an evaluation to see its saved results.");
    return;
  }
  const key=JSON.stringify([report,uiState.uiLanguage,resultStateStore.resultEpisode,names]);
  if(key===resultStateStore.resultRenderKey)return;
  resultStateStore.resultRenderKey=key;
  const s=report.summary,tokens=s.tokens;
  $("result-identity").textContent=`${report.task.id || report.configuration.tasks?.join(" · ") || ui("Task")}${report.task.version ? " @ "+report.task.version : ""} · ${report.run_id.slice(0,8)}`;
  $("result-status").textContent=`${resultState(report.state)} · ${s.completed_episodes} / ${s.requested_episodes} `+
    ui("episodes completed")+
    (s.unfinished_episodes ? ui(" · unfinished episodes have no final score") : "");
  $("result-status").className="result-status "+report.state;
  const policyConfig = report.configuration;
  const settings = policyConfig.policy_settings || {};
  const model = settings.model || policyConfig.vlm_model;
  const policy = [model && modelName(model, runs.find(j => j.id === report.run_id)?.model_name),
    settings.effort || policyConfig.vlm_effort];
  const compaction = settings.compaction || policyConfig.vlm_compaction;
  if (compaction) policy.push(compaction.image_threshold == null
    ? ui("Native compaction")
    : ui("Compact at {count} images", {count: compaction.image_threshold}));
  $("result-policy").replaceChildren(node("h3", ui("Policy configuration")),
    node("p", policy.filter(Boolean).join(" · ")));
  const cards=$("result-metrics");cards.replaceChildren();
  cards.append(
    resultMetric(ui("Score"),formatNumber(s.score),ui(" / 100 · completed episodes only")),
    resultMetric(ui("Executed actions"),formatNumber(s.actions),
      formatNumber(s.physical_steps)+ui(" native physics steps")),
    resultMetric(ui("Elapsed time"),resultDuration(s.wall_seconds),
      ui("Simulation ")+resultDuration(s.simulation_seconds)),
    resultMetric(ui("Decision cycles"),formatNumber(s.decision_cycles),
      ui("Fresh-observation cycles")),
    resultMetric(ui("Model calls"),formatNumber(s.model_calls),
      ui("Includes recorded retry attempts")),
    resultMetric(ui("Tokens used"),formatNumber(tokens.total),
        tokens.status==="complete"?ui("Provider-reported total"):
        tokens.status==="partial"?(tokens.reported_calls===tokens.expected_calls ?
          ui("Known usage · interrupted requests may be missing") :
          `${tokens.reported_calls} / ${tokens.expected_calls} `+ui("attempts reported usage")):
        ui("Usage was not reported"))
  );
  const alert=$("result-alert");
  alert.hidden=!report.error && !report.warnings.length;
  alert.textContent=report.error || (report.warnings.length ?
    ui("Some evidence is missing or could not be verified. See details below.") : "");
  const selector=$("result-episode");selector.replaceChildren();
  for(const [ordinal,ep] of report.episodes.entries()) {
    const option=node("option",`${ep.task} · ${ui("Episode {n}", {n: ordinal + 1})} · ${formatNumber(ep.score)} / 100 · ${resultState(ep.state)}`);
    option.value=ep.id;selector.append(option);
  }
  if(!report.episodes.some(ep=>ep.id===resultStateStore.resultEpisode))resultStateStore.resultEpisode=report.episodes[0]?.id || null;
  selector.value=resultStateStore.resultEpisode || "";selector.disabled=!report.episodes.length;
  const ep=report.episodes.find(e=>e.id===resultStateStore.resultEpisode);
  renderResultBudget(ep);
  // Stop reasons the platform produces; a task's own reason shows as it is.
  const reasons={success:"Task succeeded",action_budget:"Action budget exhausted",
    simulation_time_budget:"Simulation time exhausted",model_call_budget:"Model call budget exhausted",
    decision_cycle_budget:"Decision cycle budget exhausted",policy_budget:"Policy budget reached",
    wall_guard:"Episode wall guard reached",give_up:"Policy gave up",policy_error:"Policy error",
    task_or_policy_stop:"Stopped by the task or policy",cancelled:"Cancelled by user",
    interrupted:"Execution interrupted",failed:"Execution failed"};
  const reason=ep && reasons[ep.stop_reason] ? ui(reasons[ep.stop_reason]) : ep?.stop_reason;
  $("result-episode-info").textContent=ep ?
    `${formatNumber(ep.actions)} ${ui("executed actions")} · ${resultDuration(ep.simulation_seconds)} ${ui("simulation")} · ${ui("Stop: ")}${reason || "—"}` :
    ui("No episode evidence was produced. The configuration and failure report can still be downloaded.");
  showRecordings(ep?.recordings || []);
  const detail=$("result-details");detail.replaceChildren();
  const modes = [...new Set(report.calls.map(row=>row.context?.mode).filter(Boolean))];
  if (modes.length) detail.append(resultHeading(ui("Conversation method"),
    modes.map(mode=>mode==="native_session" ?
      ui("Persistent native session · new observations and feedback are appended; API usage can still grow with context.") : mode).join(" · ")));
  const usage=node("div",undefined,"result-usage");
  for(const [label,field] of [[ui("Input tokens"),"input"],[ui("Output tokens"),"output"],
    [ui("Cached input · subset"),"cached_input"],[ui("Reasoning output · subset"),"reasoning_output"]]) {
    usage.append(resultMetric(label,formatNumber(tokens[field]),""));
  }
  detail.append(usage,node("p",ui("Cached input and reasoning output are already included in the totals. Missing usage is never counted as zero."),"muted small"));
  if (tokens.status !== "complete") detail.append(node("p", ui("UNKNOWN / incomplete: displayed counters include only reported usage; missing requests or counters are not zero."), "muted small"));
  const table=node("table",undefined,"result-table"),thead=node("thead"),header=node("tr");
  const columns=[ui("Episode / cycle"),ui("Robot / phase"),ui("Model"),ui("Status"),ui("Images · new / request"),ui("Tokens · in / out / total"),ui("Latency"),ui("Decision")];
  columns.forEach(c=>header.append(node("th",c)));thead.append(header);table.append(thead);
  const tbody=node("tbody");
  for(const row of report.calls) {
    const compact=row.request_metadata?.kind==="compaction" || row.component==="native_compaction";
    const tr=node("tr"),values=[`${row.episode || "—"} / ${row.cycle ?? "—"}`,`${row.owner} / ${
      compact ? ui("Native compaction") : row.phase}`,row.model || "—",row.status,
      `${formatNumber(compact ? 0 : row.native_capacity?.new_images)} / ${formatNumber(row.request_metadata?.input_images)}`,
      ["input","output","total"].map(k=>formatNumber(row.tokens[k])).join(" / "),
      resultDuration(row.request_metadata?.elapsed_seconds ?? row.latency_seconds)];
    values.forEach(v=>tr.append(node("td",v)));
    const cell=node("td");
    if(row.decision && !compact) {
      const view=node("details");view.append(node("summary",row.decision.tool || ui("View")),
        node("pre",JSON.stringify(row.decision,null,2)));cell.append(view);
    } else cell.textContent="—";
    tr.append(cell);
    tbody.append(tr);
  }
  table.append(tbody);const scroll=node("div",undefined,"result-table-scroll");scroll.append(table);detail.append(scroll);
  const config=node("details");config.append(node("summary",ui("Saved configuration & task identity")),
    node("pre",JSON.stringify({task:report.task,...report.configuration,execution_budget:report.execution_budget},null,2)));detail.append(config);
  const definitions=node("details");definitions.append(node("summary",ui("Counting definitions & evidence notices")),
    node("p",ui("Actions, decision cycles and model calls are different units. Scores summarize completed episodes only; interrupted episodes have no final score.")),
    node("pre",JSON.stringify(report.warnings,null,2)));detail.append(definitions);
}

async function downloadResults() {
  const id=resultStateStore.resultReport?.run_id;
  if(!id || resultStateStore.resultPending===id)return;
  resultStateStore.resultPending=id;renderResults();
  const status=$("result-export-status");
  status.textContent=ui("Packaging this run's saved evidence…");
  try {
    const data=await api(`jobs/${id}/export-results`,{});
    const link=node("a",ui("ZIP ready · click to download"));
    link.href=data.url;link.download=data.name;link.className="result-ready";
    if(workspaceState.selected===id)status.replaceChildren(link);
    link.click();
  } catch(error) {
    if(workspaceState.selected===id)status.textContent=ui("Export failed: ")+error.message;
  } finally {resultStateStore.resultPending=null;renderResults();}
}

export { refreshResults, renderResults, resultsInit };
