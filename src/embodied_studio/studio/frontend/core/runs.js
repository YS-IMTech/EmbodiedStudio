import { api } from "./api.js";
import { $, markdown, node, notice } from "./dom.js";
import { locale, ui } from "./i18n.js";
import { lifecycleStore, modelState, runState, taskStateStore, uiState, workspaceState } from "./state.js";
import { setStage, syncWorkflow } from "./workflow.js";
import { renderTaskQualityReview } from "../features/authoring/quality-review.js";
import { renderBuildReports } from "../features/authoring/reports.js";
import { syncQualityOptions, syncRefinement } from "../features/authoring/review-options.js";
import { refreshLive } from "../features/evaluation/live.js";
import { runtimeOption } from "../features/evaluation/evaluation.js";
import { refreshPolicySelection } from "../features/evaluation/policy.js";
import { closeProjectNavigation, refreshProjects } from "../features/projects/projects.js";
import { showRecordings } from "../features/results/playback.js";
import { refreshResults } from "../features/results/results.js";
import { refreshSceneEditor, scenePreviews } from "../features/scene/preview.js";
import { selectBuildModel } from "../features/settings/models.js";
import { refreshTasks, syncTaskToolbar } from "../features/tasks/lifecycle.js";
import { defaultTaskScene, refreshTaskSettings, showTaskReview, taskSelection, updateTaskButtons } from "../features/tasks/review.js";

const stateLabels = {
  queued: "Queued",
  running: "Running",
  cancel_requested: "Stopping",
  succeeded: "Evaluation completed",
  failed: "Execution failed",
  cancelled: "Cancelled",
  interrupted: "Interrupted",
};

const sceneToolLabels = {
  studio_build_blender: "Building in Blender",
  studio_preview_native: "Rendering in IsaacLab",
  studio_configure_physics: "Applying physical configuration",
  studio_probe_physics: "Observing physical behavior",
  studio_plan_construction: "Planning required structure and checks",
  studio_finish_construction: "Checking build evidence",
  studio_request_clarification: "Waiting for a task decision",
  studio_probe_reset: "Checking reset and replay",
  studio_probe_robot: "Loading or observing robot",
  studio_inspect_collisions: "Inspecting native collision geometry",
  studio_check_robot: "Checking robot observations",
  studio_check_motion: "Checking measured motion",
  studio_check_rigid_interaction: "Checking contact and object motion",
  studio_verify_task_rules: "Checking task rule behavior",
};

// Each physics family has a configure, probe and check tool; their labels name the family's behavior.
const familyBehaviors = {
  surface: "sheet deformation", mechanism: "joint motion", volume: "volume deformation",
  liquid: "liquid behavior", slender: "flexible strands", contact: "combined contact",
  actuated_liquid: "liquid transfer",
};
const familyActions = {configure: "Configuring {behavior}", probe: "Observing {behavior}", check: "Checking {behavior}"};

function toolLabel(tool) {
  const [, action, family] = /^studio_(configure|probe|check)_(\w+)$/.exec(tool) || [];
  return familyBehaviors[family] ? ui(familyActions[action], {behavior: ui(familyBehaviors[family])})
    : ui(sceneToolLabels[tool] || "Agent tool");
}

// A scene tool event's state, as the server records it.
const toolStates = {started: "started", completed: "completed"};

// Event kinds are record identifiers; these name every kind the server records, the Build ones in the Build wording.
const eventNames = {
  queued: "queued", claimed: "claimed", cancel_requested: "cancel requested", cancelled: "cancelled",
  succeeded: "succeeded", failed: "failed", interrupted: "interrupted", "execution.quiescent": "execution.quiescent",
  evaluation_started: "evaluation started", result_summary_pending: "result summary pending",
  authoring_started: "authoring started", authoring_result: "authoring result", authoring_artifacts: "authoring artifacts",
  scene_tool: "scene tool", scene_message: "scene message", scene_continuing: "scene continuing",
  scene_revision_started: "scene revision started", scene_revision_applied: "scene revision applied",
  policy_context_prepared: "policy context prepared", task_runtime_obligations: "task runtime obligations",
  task_runtime_started: "task runtime started", task_runtime_completed: "task runtime completed",
  task_runtime_reused: "task runtime reused", task_review_ready: "task review ready",
  author_self_review_completed: "author self review completed",
  construction_review_blocked: "build review blocked", construction_review_reopened: "build review reopened",
  task_setting: "rules and scoring", task_setting_started: "rules and scoring started",
  task_setting_continuing: "rules and scoring continuing",
  task_quality_started: "task quality started", task_quality_reviewed: "task quality reviewed",
  task_quality_returned: "task quality returned", task_quality_validation_started: "task quality validation started",
  task_quality_repair_started: "task quality repair started",
  task_quality_evidence_supplement_started: "task quality evidence supplement started",
  task_quality_candidate_rejected: "task quality candidate rejected",
};

const activeStates = ["queued", "running", "cancel_requested"];

function continuedJob(job) {
  return job.result?.id && workspaceState.jobs.some(next => next.request.resume === job.result.id);
}

// The task list value of an evaluation's task: an uploaded Runtime ZIP, a saved project version or a catalog version.
function evaluationTaskValue(job) {
  const config = job.request.config, identity = job.request.task_identity;
  if (config.task_cache && identity && config.task_package?.startsWith(config.task_cache + "/"))
    return `runtime:${identity.id}@${identity.version}`;
  const fixed = lifecycleStore.lifecycleState?.versions.find(v =>
    config.task_package?.endsWith(`/tasks/${v.id}/${v.version}`));
  if (fixed) return `project:${fixed.id}@${fixed.version}`;
  const catalog = workspaceState.options.catalog?.find(v =>
    config.task_package?.endsWith("/" + v.version.replace("@", "/")));
  return catalog ? `fixed:${catalog.version}` : "";
}

function authoringLabel(job) {
  if (job.state !== "succeeded") return ui(stateLabels[job.state]);
  if (continuedJob(job)) return ui("Continued · history");
  if (job.result?.status === "needs_user") return ui("Waiting for your decision");
  if (job.result?.scene_revision?.status === "applied_to_review")
    return ui("Scene updated · ready for review");
  if (job.result?.status === "ready_for_review") return ui("Checks passed · review candidate");
  return ui("Turn completed · checks pending");
}

// An authoring job keeps its agent selection under config.agent; Studio shows the catalogue name.
export function authorSelection(config) {
  return {model: config.agent?.model, effort: config.agent?.effort};
}

// A run's model name: the server's for a known model, else either loaded catalogue's, else the model ID.
export function modelName(model, known) {
  return known || [...modelState.modelCatalog, ...modelState.sceneModels].find((m) => m.model === model)?.display_name || model;
}

function authorLabel(job, withEffort = true) {
  const {model, effort} = authorSelection(job.request.config);
  const name = model ? modelName(model, job.model_name) : ui("Authoring Agent");
  return name + (withEffort && effort ? " · " + effort : "");
}

function policyLabel(job) {
  const config = job.request.config;
  const model = config.vlm_model
    ? modelName(config.vlm_model, job.model_name) + " · " + config.vlm_effort : "MLLM";
  return model + " · " + ui(workspaceState.options.routes.find(item => item.id === config.vlm_route).title);
}

function selectSubmittedJob(job) {
  // Keep the returned job available to stage navigation before the list fetch.
  ++runState.runRefreshGeneration;
  workspaceState.jobs = [job, ...workspaceState.jobs.filter((item) => item.id !== job.id)];
  workspaceState.selected = job.id;
  localStorage.setItem("studio-job", workspaceState.selected);
}

async function refreshRuns(refreshSettings = true) {
  const generation = ++runState.runRefreshGeneration;
  const requestedProject = workspaceState.project;
  const receivedJobs = workspaceState.project ? await api(`projects/${workspaceState.project}/jobs`) : [];
  if (requestedProject !== workspaceState.project || generation !== runState.runRefreshGeneration) return;
  workspaceState.jobs = receivedJobs;
  if (!workspaceState.jobs.some((j) => j.id === workspaceState.selected)) workspaceState.selected = workspaceState.jobs[0]?.id || null;
  if (taskStateStore.taskStateProject === workspaceState.project && !taskSelection()) {
    $("task-scene").value = defaultTaskScene(taskStateStore.taskState.candidates);
    updateTaskButtons();
  }
  const nextJobsKey = JSON.stringify([
    workspaceState.selected,
    workspaceState.jobs.map((j) => [j.id, j.state, j.result?.status]),
  ]);
  if (nextJobsKey !== runState.jobsKey) {
    runState.jobsKey = nextJobsKey;
    $("jobs").replaceChildren();
    workspaceState.jobs.forEach((job) => {
      const button = node(
        "button",
        undefined,
        "job" + (job.id === workspaceState.selected ? " active" : ""),
      );
      button.append(node("strong", job.kind === "authoring" ? ui("Build") : ui("MLLM evaluation")));
      button.append(
        node("small", (job.kind === "authoring" ? authorLabel(job, false) : policyLabel(job)) + " · " +
          (job.kind === "authoring" ? authoringLabel(job) : ui(stateLabels[job.state]))),
      );
      button.onclick = async () => {
        closeProjectNavigation();
        workspaceState.selected = job.id;
        localStorage.setItem("studio-job", workspaceState.selected);
        let policy = null;
        if (job.kind === "evaluation") {
          const value = evaluationTaskValue(job), config = job.request.config;
          // A Runtime ZIP from an earlier session is selected again by the payload root of its cached task.
          if (value.startsWith("runtime:") && !Array.from($("task").options).some(option => option.value === value))
            runtimeOption(value, job.request.task_identity, config.task_package.slice(0, config.task_package.lastIndexOf("/")),
              workspaceState.project);
          if (Array.from($("task").options).some(option => option.value === value)) {
            $("task").value = value;
            policy = refreshPolicySelection();
          }
        }
        // The run's page opens before anything loads, so a slower earlier click cannot switch it back.
        setStage(job.kind === "evaluation" ? (activeStates.includes(job.state) ? "evaluate" : "results") : (job.request.task_selection ? "task" : "build"), false);
        await Promise.all([refreshRuns(), policy]);
      };
      $("jobs").append(button);
    });
    if (refreshSettings) await refreshTaskSettings();
  }
  if (requestedProject !== workspaceState.project || generation !== runState.runRefreshGeneration) return;
  const job = workspaceState.jobs.find((j) => j.id === workspaceState.selected);
  const reviewId = job?.result?.task_review?.id;
  if (job?.result?.status !== "needs_user" || continuedJob(job)) { $("decision-panel").hidden = true; $("decision-panel").replaceChildren(); }
  if (reviewId && !taskStateStore.taskHistoryReview && taskStateStore.openedTaskReview !== reviewId &&
      (!taskStateStore.taskState.runtime_present || taskStateStore.taskState.current_review === reviewId) &&
      (!lifecycleStore.lifecycleState?.active_draft || job.created_at >= lifecycleStore.lifecycleState.active_draft.created_at)) {
    taskStateStore.openedTaskReview = reviewId;
    $("task-review-choice").value = reviewId;
    await showTaskReview(reviewId);
  }
  if (requestedProject !== workspaceState.project || generation !== runState.runRefreshGeneration) return;
  $("scene-reports").hidden = !job || job.kind !== "authoring";
  const state = $("run-state");
  $("cancel-run").hidden = !job || !["queued", "running"].includes(job.state);
  $("rerun").hidden =
    !job || job.kind !== "evaluation" ||
    !["succeeded", "failed", "cancelled", "interrupted"].includes(job.state);
  $("scene-resume").disabled = !job || job.kind !== "authoring" || !job.result?.id || !job.request?.task_request ||
    !["succeeded", "failed", "cancelled"].includes(job.state);
  $("scene-resume").checked = !$("scene-resume").disabled;
  // A newly selected build, also the one selected when the page opens, sets the card once; later choices stay.
  // Until the model list has loaded, the next poll tries again.
  if (runState.modelJob !== workspaceState.selected &&
      (job?.kind !== "authoring" || selectBuildModel(job.request.config.agent))) runState.modelJob = workspaceState.selected;
  if (!job) {
    $("scene-edit-panel").hidden = true;
    state.textContent = ui("No run selected");
    $("events").replaceChildren();
    runState.eventsKey = "";
    $("run-summary").replaceChildren();
    for (const label of ["Policy", "Score", "Task success"]) {
      const cell = node("div");
      cell.append(node("span", ui(label)), node("strong", "—"));
      $("run-summary").append(cell);
    }
    scenePreviews([]);
    showRecordings([]);
    syncWorkflow();
    return;
  }
  const authoring = job.kind === "authoring";
  if (!authoring) $("scene-edit-panel").hidden = true;
  $("run-title").textContent = authoring ? ui("Build") : job.request.config.tasks.join(" · ");
  state.textContent = authoring ? authoringLabel(job) : ui(stateLabels[job.state]);
  syncTaskToolbar();
  const result = job.result?.evaluations?.[0]?.result;
  const [events, artifacts] = await Promise.all([
    api(`jobs/${job.id}/events`),
    authoring ? api(`jobs/${job.id}/artifacts`) : Promise.resolve([]),
  ]);
  if (workspaceState.selected !== job.id || generation !== runState.runRefreshGeneration) return;
  syncRefinement(job, artifacts);
  syncQualityOptions(job);
  renderTaskQualityReview(taskStateStore.taskReview);
  const summary = $("run-summary");
  summary.replaceChildren();
  const cycleOptions = job.request.appearance_refinement || job.result?.appearance_options ||
    artifacts.find(item=>item.kind==="appearance_settings")?.options;
  const refinement = artifacts.filter((item) => item.kind === "appearance_refinement" && item.current_cycle!==false).at(-1)?.refinement ||
    (authoring && cycleOptions ? {options:cycleOptions, review_rounds_completed:0, modified_rounds:0,
      accepted_candidates:0, phase:cycleOptions.rounds ? "waiting_for_base" : "disabled"} : null);
  const refinementStatus = {
    waiting_for_base: "Waiting for required checks", editing: "Reviewing",
    awaiting_decision: "Comparing candidate", between_rounds: "Next review",
    rounds_completed: "All reviews completed", early_finish: "Finished early",
    time_budget_exhausted: "Review time budget exhausted", disabled: "Disabled",
  }[refinement?.end_reason || refinement?.phase] || "Reviewing";
  const rows = authoring ? [
    ["Authoring Agent", authorLabel(job)],
    ["Builds", String(new Set(artifacts.filter((item) => item.kind === "scene_info").map((item) => item.id)).size)],
    ["Task review", taskStateStore.taskReview?.id === reviewId && taskStateStore.taskReview?.status === "saved_private" ?
      "Saved privately" : reviewId ? "Ready for review" : "Not prepared"],
  ] : [
    ["Policy", policyLabel(job)],
    ["Score", result ? result.score + " / 100" : "—"],
    [
      "Task success",
      result ? Math.round(result.success_rate * 100) + "%" : "—",
    ],
  ];
  if (authoring && refinement) rows.push(
    ["Extra reviews", `${refinement.review_rounds_completed ?? "—"} / ${refinement.options?.rounds ?? "—"}`],
    ["Modified / adopted", `${refinement.modified_rounds ?? "—"} / ${refinement.accepted_candidates ?? "—"}`],
    ["Review status", refinementStatus],
  );
  if (authoring && job.result?.scene_revision) rows.push([
    "Scene change",
    job.result.scene_revision.status === "applied_to_review" ? "Applied to new task draft" : "Not yet applied to task draft",
  ]);
  for (const [label, value] of rows) {
    const cell = node("div");
    cell.append(node("span", ui(label)), node("strong", ui(value)));
    summary.append(cell);
  }
  const nextEventsKey = JSON.stringify([job.id, events, job.error]);
  if (nextEventsKey !== runState.eventsKey) {
    runState.eventsKey = nextEventsKey;
    $("events").replaceChildren();
    events.forEach((event) => {
      const row = node("div", undefined, "event");
      const kind = event.kind.replace("progress.", "");
      row.append(
        node("time", new Date(event.created_at * 1000).toLocaleTimeString(locale())),
        node("span", event.kind === "succeeded" && authoring ? authoringLabel(job) :
          ui(eventNames[kind] || kind.replaceAll("_", " "))),
      );
      if (event.details?.text) row.append(markdown(event.details.text));
      if (event.details?.tool) row.append(node("small",
        toolLabel(event.details.tool) + " · " + ui(toolStates[event.details.state] || event.details.state)));
      $("events").append(row);
    });
    if (job.error) $("events").append(node("p", job.error));
  }
  if (authoring) {
    scenePreviews(artifacts);
    await refreshSceneEditor(job, artifacts);
    if (requestedProject !== workspaceState.project || generation !== runState.runRefreshGeneration) return;
    renderBuildReports(job, events, artifacts, refinement, refinementStatus);
  }
  else if (activeStates.includes(job.state)) await refreshLive();

  if (!authoring) await refreshResults(job);
  syncWorkflow();
}

async function pollRuns() {
  if (runState.runPollBusy || workspaceState.projectLoading || workspaceState.projectLoadError) return;
  runState.runPollBusy = true;
  const requestedProject = workspaceState.project, generation = workspaceState.projectLoadGeneration;
  try {
    await refreshRuns();
    if (requestedProject === workspaceState.project && generation === workspaceState.projectLoadGeneration)
      $("connection").textContent = ui("● Studio online");
  } catch (e) {
    if (requestedProject !== workspaceState.project || generation !== workspaceState.projectLoadGeneration) return;
    if (e.message?.startsWith("Unknown project")) {
      try {
        await refreshProjects(); await refreshTasks(); await refreshRuns();
        $("connection").textContent = ui("● Studio online");
        return;
      } catch (_) { /* Retry recovery on the next poll. */ }
    }
    $("connection").textContent = ui("Reconnecting…");
  } finally {
    runState.runPollBusy = false;
  }
}

function setupRunActions() {
  $("cancel-run").onclick = async () => {
    try {
      const target = uiState.workflowStage === "task" ? $("cancel-run").dataset.jobId : workspaceState.selected;
      if (!target) return;
      await api(`jobs/${target}/cancel`, {});
      await refreshRuns();
    } catch (e) {
      notice(e);
    }
  };
  $("rerun").onclick = async () => {
    try {
      const job = await api(`jobs/${workspaceState.selected}/rerun`, {});
      selectSubmittedJob(job);
      await refreshRuns();
      notice("");
    } catch (error) {
      notice(error);
    }
  };
}

export { activeStates, continuedJob, evaluationTaskValue, pollRuns, refreshRuns, selectSubmittedJob, setupRunActions, stateLabels };
