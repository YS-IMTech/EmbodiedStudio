import { api } from "../../core/api.js";
import { $, choice, node, notice, uiNode } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { refreshRuns } from "../../core/runs.js";
import { modelState, reviewOptionsState, taskStateStore, workspaceState } from "../../core/state.js";
import { setStage, syncWorkflow } from "../../core/workflow.js";
import { renderTaskQualityReview } from "../authoring/quality-review.js";
import { qualityReviewOverride } from "../authoring/review-options.js";
import { refreshPolicySelection } from "../evaluation/policy.js";
import { connectionSelection } from "../settings/connections.js";
import { lifecycleDraftSaved, refreshLifecycle, refreshTasks, renderReviewHistory, renderTaskCard } from "./lifecycle.js";

function taskSelection() {
  return taskStateStore.taskState.candidates.find((c) => c.probe_id === $("task-scene").value);
}

function taskSettingAuthor(selection) {
  if (!selection) return null;
  const compatible = workspaceState.jobs.filter(job => {
    if (job.project_id !== workspaceState.project || job.kind !== "authoring" || !job.result?.id ||
        !["succeeded", "failed", "interrupted"].includes(job.state)) return false;
    const scene = job.result.task_selection || job.request?.task_selection;
    if (scene) return scene.candidate_id === selection.candidate_id && scene.probe_id === selection.probe_id;
    return job.result.completion?.delivery?.candidate_id === selection.candidate_id;
  });
  const preferred = compatible.find(job => job.id === workspaceState.selected);
  // An explicit answer must remain in the conversation that asked the question.
  if (preferred?.result.status === "needs_user") return preferred;
  const review = taskStateStore.taskState.reviews.find(item => item.id === taskStateStore.taskState.current_review && item.matches_draft);
  const checked = review && compatible.find(job => job.state === "succeeded" &&
    job.result.status === "ready_for_review" && job.result.task_review?.id === review.id);
  return checked || preferred || compatible[0] || null;
}

function defaultTaskScene(candidates) {
  const current = workspaceState.jobs.find(j => j.id === workspaceState.selected && j.project_id === workspaceState.project);
  const selection = current?.result?.task_selection || current?.request?.task_selection;
  return candidates.find(c => c.candidate_id === selection?.candidate_id &&
    c.probe_id === selection?.probe_id)?.probe_id || (candidates.length === 1 ? candidates[0].probe_id : "");
}

function appendScoring(container, rules = []) {
  if (!rules.length) return;
  container.append(node("h3", ui("Scoring")), node("p", rules[0], "score-summary"));
  if (rules.length === 1) return;
  const details = node("details");
  details.append(node("summary", ui("Scoring details") + " (" + (rules.length - 1) + ")"));
  const list = node("ul", undefined, "score-list");
  for (const rule of rules.slice(1)) list.append(node("li", rule));
  details.append(list);
  container.append(details);
}

function showCurrentDraft() {
  const draft = taskStateStore.taskState.draft_view;
  if (!draft) return false;
  taskStateStore.taskReview = null; taskStateStore.openedTaskReview = ""; taskStateStore.taskHistoryReview = ""; taskStateStore.taskReviewLoading = false; ++taskStateStore.taskReviewRequest;
  $("task-review-choice").value = "";
  $("task-review-panel").hidden = true;
  $("confirm-rules").checked = false;
  const content = $("task-review-content");
  content.replaceChildren();
  $("task-review-details").replaceChildren();
  renderTaskQualityReview(null);
  if (draft.status !== "unreviewed_draft") {
    content.append(node("p", ui("The task draft is retained. Its current contents could not be read; refresh to retry."), "muted"));
    updateTaskButtons();
    return true;
  }
  content.append(node("p", `${draft.task.id} @ ${draft.task.version} · ` +
    ui("Current task draft · checks pending"), "review-current-label"),
    node("p", ui("The scene and current rules are retained. Continue editing below. This draft is not a completed review or a saved version."), "muted"),
    node("p", draft.rules.instruction, "task-goal"));
  appendScoring(content, draft.rules.partial_score);
  const details = node("details");
  details.append(node("summary", ui("Current draft rules")));
  for (const [key, label] of [["success", "Success"], ["violations", "Violations"],
      ["termination", "Termination"], ["notes", "Notes"]]) {
    details.append(uiNode("h3", label));
    const values = draft.rules[key] || [];
    const list = node("ul");
    values.forEach(value => list.append(node("li", value)));
    details.append(values.length ? list : uiNode("p", "None specified"));
  }
  $("task-review-details").append(details);
  updateTaskButtons();
  return true;
}

function updateTaskButtons() {
  $("draft-setting").disabled = !!taskStateStore.taskHistoryReview || !workspaceState.project || !modelState.sceneReady ||
    !reviewOptionsState.options || !taskSelection() || lifecycleDraftSaved();
  $("prepare-setting").disabled = !!taskStateStore.taskHistoryReview || !workspaceState.project || !taskStateStore.taskState.runtime_present || !taskSelection() || lifecycleDraftSaved();
  $("confirm-setting").disabled = !taskStateStore.taskReview || taskStateStore.taskReview.status !== "awaiting_user_confirmation" ||
    taskStateStore.taskReview.qualification?.status !== "passed" ||
    (!!taskStateStore.taskState.current_review && taskStateStore.taskState.current_review !== taskStateStore.taskReview.id) ||
    !$("confirm-rules").checked;
  $("export-setting").disabled = !taskStateStore.taskReview || taskStateStore.taskReview.status !== "saved_private" ||
    taskStateStore.taskReview.qualification?.status !== "passed";
  renderTaskCard();
}

async function refreshTaskSettings() {
  $("task-setting-panel").hidden = !workspaceState.options.authoring;
  if (!workspaceState.project) return;
  const requestedProject = workspaceState.project, generation = workspaceState.projectLoadGeneration, request = ++taskStateStore.taskSettingsRequest;
  const state = await api(`projects/${workspaceState.project}/task-settings`);
  if (workspaceState.project !== requestedProject || generation !== workspaceState.projectLoadGeneration || request !== taskStateStore.taskSettingsRequest) return;
  const sameProject = taskStateStore.taskStateProject === workspaceState.project;
  const oldScene = sameProject ? $("task-scene").value : "";
  if (!sameProject) taskStateStore.taskHistoryReview = "";
  taskStateStore.taskState = state; taskStateStore.taskStateProject = workspaceState.project;
  $("task-scene").replaceChildren();
  choice($("task-scene"), "", ui("Select a checked scene candidate"));
  state.candidates.forEach((c) => choice($("task-scene"), c.probe_id,
    ui("Scene {candidate} · check {check}", {candidate: c.candidate_id.slice(0, 8), check: c.probe_id.slice(0, 8)})));
  $("task-scene").value = state.candidates.some(c => c.probe_id === oldScene) ?
    oldScene : defaultTaskScene(state.candidates);
  $("task-review-choice").replaceChildren();
  choice($("task-review-choice"), "", ui("Select a prepared review"));
  state.versions.forEach((r) => choice($("task-review-choice"), r.id,
    r.task.id + " @ " + r.task.version + " · " + (r.matches_draft ? ui("Current draft") : ui("Historical review")) + (r.version_conflict ? " · " + r.id.slice(0, 8) : "")));
  if (taskStateStore.taskHistoryReview && !state.reviews.some(r => r.id === taskStateStore.taskHistoryReview)) taskStateStore.taskHistoryReview = "";
  $("task-review-choice").value = taskStateStore.taskHistoryReview || state.current_review ||
    (!state.runtime_present ? state.versions[0]?.id : "") || "";
  renderReviewHistory(state);
  if (!sameProject) {
    taskStateStore.taskReview = null; taskStateStore.openedTaskReview = "";
    $("task-review-content").replaceChildren(uiNode("p", "Select a checked scene or a prepared review.", "muted")); $("task-review-panel").hidden = true; $("task-review-details").replaceChildren();
    $("confirm-rules").checked = false;
  }
  const targetReview = $("task-review-choice").value;
  const target = state.reviews.find(r => r.id === targetReview);
  if (targetReview && (taskStateStore.taskReview?.id !== targetReview || taskStateStore.taskReview?.status !== target?.status))
    await showTaskReview(targetReview, {history: !!taskStateStore.taskHistoryReview});
  else if (!targetReview) { taskStateStore.taskReview = null; showCurrentDraft(); }
  // Lifetime costs also exist before construction produces any draft or review.
  renderTaskQualityReview(taskStateStore.taskReview);
  let draftButton = $("show-current-draft");
  if (!draftButton) {
    draftButton = node("button"); draftButton.id = "show-current-draft"; draftButton.type = "button";
    draftButton.onclick = showCurrentDraft;
    $("task-setting-panel").prepend(draftButton);
  }
  draftButton.hidden = !state.draft_view;
  draftButton.textContent = ui("View current task draft");
  updateTaskButtons();
}

async function showTaskReview(id, {history = false} = {}) {
  if (!id && showCurrentDraft()) return;
  if (!id) { renderTaskQualityReview(null); taskStateStore.taskReview = null; $("task-review-panel").hidden = true; $("task-review-content").replaceChildren(uiNode("p", "Select a checked scene or a prepared review.", "muted")); $("task-review-details").replaceChildren(); updateTaskButtons(); return; }
  const requestedProject = workspaceState.project, generation = workspaceState.projectLoadGeneration, request = ++taskStateStore.taskReviewRequest;
  const previousHistory = taskStateStore.taskHistoryReview;
  taskStateStore.taskHistoryReview = history ? id : ""; taskStateStore.taskReviewLoading = true;
  updateTaskButtons();
  let review;
  try { review = await api(`projects/${workspaceState.project}/task-review?review=${encodeURIComponent(id)}`); }
  catch (error) {
    if (workspaceState.project === requestedProject && request === taskStateStore.taskReviewRequest) {
      taskStateStore.taskHistoryReview = previousHistory; taskStateStore.taskReviewLoading = false;
      updateTaskButtons();
    }
    throw error;
  }
  if (workspaceState.project !== requestedProject || generation !== workspaceState.projectLoadGeneration || request !== taskStateStore.taskReviewRequest) return;
  taskStateStore.taskHistoryReview = history ? id : ""; taskStateStore.taskReviewLoading = false;
  $("task-review-choice").value = id;
  const same = taskStateStore.taskReview?.id === review.id && taskStateStore.taskReview?.digest === review.digest;
  taskStateStore.taskReview = review; if (!same) $("task-review-panel").querySelector("input").checked = false;
  const candidate=taskStateStore.taskState.candidates.find(c=>c.candidate_id===review.construction.candidate_id && c.probe_id===review.construction.probe_id);
  if(candidate)$("task-scene").value=candidate.probe_id;
  $("task-review-panel").hidden = false;
  const container = $("task-review-content"); container.replaceChildren();
  container.append(node("p",
    `${review.task.id} @ ${review.task.version} · ` + (history ? ui("Historical version") : review.status === "saved_private"
      ? ui("Saved fixed version")
      : taskStateStore.taskState.current_review === review.id
      ? ui("Current draft review")
      : ui("Retained version · may differ from the current draft")),
    !history && taskStateStore.taskState.current_review === review.id ? "review-current-label current" : "review-current-label"));
  // Frozen task text remains verbatim; only interface labels are translated.
  renderTaskQualityReview(review);
  const success = review.rules.success;
  const goal = review.rules.instruction;
  container.append(node("p", goal, "task-goal"));
  container.append(node("p", review.qualification?.status === "passed"
    ? ui("Execution checks passed: restored package, native motion, cameras, scoring and reset.")
    : ui("Execution checks are pending. Complete the draft repair before saving or downloading."),
    review.qualification?.status === "passed" ? "task-qualification passed" : "task-qualification"));
  const scores=review.rules.partial_score;
  if (scores.length) appendScoring(container, scores);
  else if (success[0] !== goal) container.append(node("p",success[0],"score-summary"));
  const details=node("details");details.append(uiNode("summary","Full rules & code"));
  if(review.task_input_yaml){
    const input=node("details");input.open=true;
    input.append(node("summary",ui("Task Input reviewed with this version")),node("pre",review.task_input_yaml));
    details.append(input);
  }
  for(const [key,label] of [["instruction","Policy instruction"],["success","Success"],["partial_score","Partial score"],["violations","Violations"],["termination","Termination"],["notes","Notes"]]) {
    details.append(uiNode("h3",label));const value=review.rules[key];
    if(Array.isArray(value)){if(!value.length)details.append(uiNode("p","None specified"));else{const list=node("ul");value.forEach(v=>list.append(node("li",v)));details.append(list);}}
    else details.append(node("p",value));
  }
  const context=review.policy_context;details.append(uiNode("h3","Supplementary MLLM context"));
  if(context?.text)details.append(node("p",context.text));
  for(const media of context?.media||[])details.append(node("p",ui("{role} · {reference} · {count} image(s)",
    {role:media.role,reference:media.reference_id,count:media.images.length})));
  if(!context?.text && !context?.media?.length)details.append(uiNode("p","None specified"));
  const checks=node("details");checks.append(uiNode("summary","Checks and limits"));
  const behavior=review.behavior_verification?.report, runtime=review.runtime_verification?.report;
  checks.append(node("p", ui("Execution qualification checks the platform and package. Policy task success is measured separately.")));
  checks.append(node("pre",JSON.stringify({construction:review.construction,behavior_verification:behavior||null,runtime_verification:runtime||null},null,2)));
  details.append(checks);
  const source=node("details");source.append(uiNode("summary","Review task code and configuration"));
  for(const [name,content] of Object.entries(review.source)){const entry=node("details");entry.append(node("summary",name),node("pre",content));source.append(entry);}
  details.append(source);$("task-review-details").replaceChildren(details);updateTaskButtons();syncWorkflow();
}

function setupTaskSetting() {
    const exportTask = async (profile, button) => {
      const selectedReview = taskStateStore.taskReview;
      if (selectedReview?.status !== "saved_private" || selectedReview.qualification?.status !== "passed") return;
      const requestedProject = workspaceState.project;
      button.disabled = true;
      try {
        const bundle = await api("projects/" + requestedProject + "/export-task",
          {review_id: selectedReview.id, profile});
        if (workspaceState.project !== requestedProject || taskStateStore.taskReview?.id !== selectedReview.id) return;
        const link = node("a");
        link.href = bundle.url;
        link.download = selectedReview.task.id + "-" + selectedReview.task.version + "-" + profile + ".zip";
        link.click();
        notice(ui(profile === "runtime" ? "Downloaded Runtime ZIP." : "Downloaded Full ZIP."));
      } catch (error) { notice(error); }
      finally { updateTaskButtons(); }
    };
    $("export-setting").onclick = () => exportTask("full", $("export-setting"));
    $("export-runtime-setting").onclick = () => exportTask("runtime", $("export-runtime-setting"));
    $("task-scene").onchange = updateTaskButtons;
    $("confirm-rules").onchange = updateTaskButtons;
    $("refresh-setting").onclick = () => refreshTaskSettings().catch(notice);
    $("task-review-choice").onchange = () => showTaskReview($("task-review-choice").value,
      {history: $("task-review-choice").value !== taskStateStore.taskState.current_review}).catch(notice);
    $("task-setting-form").onsubmit = async (event) => {
      event.preventDefault();
      const requestedProject = workspaceState.project;
      try {
        const scene = taskSelection(), current = taskSettingAuthor(scene);
        if (!current?.result?.id || !current?.request?.task_request) {
          throw new Error(ui("Upload a Task Input ZIP to start a build."));
        }
        const body = {prompt: $("task-requirements").value, task_selection: scene, resume: current.result.id,
          model: $("scene-model").value, effort: $("scene-effort").value, ...connectionSelection("scene")};
        Object.assign(body, qualityReviewOverride(current));
        const job = await api(`projects/${requestedProject}/authoring`, body);
        if (workspaceState.project !== requestedProject) return;
        taskStateStore.taskHistoryReview = "";
        workspaceState.selected = job.id; localStorage.setItem("studio-job", workspaceState.selected);
        setStage("task", false);
        await refreshRuns(); notice(ui("Build queued with the Authoring Agent. Review is required before saving."));
      } catch (e) { notice(e); }
    };
    $("prepare-setting").onclick = async () => {
      try {
        const review = await api(`projects/${workspaceState.project}/prepare-task`, taskSelection());
        await refreshTaskSettings(); $("task-review-choice").value = review.id;
        await showTaskReview(review.id); notice(ui("Review prepared from the current task draft."));
      } catch (e) { notice(e); }
    };
    $("confirm-setting").onclick = async () => {
      if (!taskStateStore.taskReview || !$("confirm-rules").checked) return;
      $("confirm-setting").disabled = true;
      const requestedProject = workspaceState.project, reviewId = taskStateStore.taskReview.id;
      try {
        const task = await api(`projects/${workspaceState.project}/confirm-task`, {review_id: reviewId,
          digest: taskStateStore.taskReview.digest, confirm_rules: true});
        if (workspaceState.project !== requestedProject) return;
        await refreshTasks(); await showTaskReview(reviewId); await refreshLifecycle();
        $("task").value = "project:" + task.id + "@" + task.version;
        await refreshPolicySelection();
        notice(ui("Rules confirmed. Private task saved and selected for evaluation; benchmark admission is separate."));
      } catch (e) { notice(e); updateTaskButtons(); }
    };
}

export { defaultTaskScene, refreshTaskSettings, setupTaskSetting, showTaskReview, taskSelection, updateTaskButtons };
