import { api } from "../../core/api.js";
import { $, choice, node, notice } from "../../core/dom.js";
import { locale, ui } from "../../core/i18n.js";
import { activeStates, refreshRuns } from "../../core/runs.js";
import { lifecycleStore, taskStateStore, uiState, workspaceState } from "../../core/state.js";
import { setStage } from "../../core/workflow.js";
import { refreshPolicySelection } from "../evaluation/policy.js";
import { refreshOptions } from "../settings/models.js";
import { refreshTaskSettings, showTaskReview, updateTaskButtons } from "./review.js";

async function refreshTasks() {
  const requestedProject = workspaceState.project, generation = workspaceState.projectLoadGeneration, previousTask = $("task").value;
  // Independent reads should not add one network round trip after another.
  await Promise.all([refreshTaskSettings(), refreshLifecycle()]);
  if (requestedProject !== workspaceState.project || generation !== workspaceState.projectLoadGeneration) return;
  Array.from($("task").options)
    .filter((option) => option.value.startsWith("project:") || (option.value.startsWith("runtime:") && option.dataset.project !== requestedProject))
    .forEach((option) => option.remove());
  $("saved-tasks").replaceChildren();
  if (!workspaceState.project) { await refreshPolicySelection(); return; }
  const saved = await api(`projects/${workspaceState.project}/tasks`);
  if (requestedProject !== workspaceState.project || generation !== workspaceState.projectLoadGeneration) return;
  saved.forEach((task) => {
    choice(
      $("task"),
      "project:" + task.id + "@" + task.version,
      ui("Project · {task}@{version}", {task: task.id, version: task.version}),
    );
    const row = node("div", task.id + " @ " + task.version, "saved-task");
    const add = node("button", ui("Add to local catalog"));
    add.onclick = async () => {
      try {
        await api(`projects/${workspaceState.project}/register`, {
          id: task.id,
          version: task.version,
        });
        await refreshOptions();
        await refreshTasks();
        notice(ui("Task added to this Studio's local catalog. Official admission is a separate maintainer review."));
      } catch (e) {
        notice(e);
      }
    };
    row.append(document.createElement("br"), add);
    $("saved-tasks").append(row);
  });
  if (Array.from($("task").options).some((o) => o.value === previousTask)) $("task").value = previousTask;
  await refreshPolicySelection();
}

function lifecycleDraftSaved() {
  const draft = lifecycleStore.lifecycleState?.active_draft;
  return !!draft && lifecycleStore.lifecycleState.versions.some(v => v.id === draft.task_id && v.version === draft.version);
}

async function beginVersionEdit(version) {
  const currentProject = workspaceState.project, generation = workspaceState.projectLoadGeneration;
  await api(`projects/${workspaceState.project}/begin-edit`, {id: version.id, version: version.version,
    expected_draft: lifecycleStore.lifecycleState.active_draft});
  if (workspaceState.project !== currentProject || generation !== workspaceState.projectLoadGeneration) return;
  workspaceState.selected = null; taskStateStore.openedTaskReview = ""; taskStateStore.taskReview = null; taskStateStore.taskHistoryReview = ""; taskStateStore.taskStateProject = null;
  await refreshTasks();
  if (workspaceState.project !== currentProject || generation !== workspaceState.projectLoadGeneration) return;
  // A new edition restores the editable sources; its scene is rebuilt before any new review.
  setStage("build", false);
  notice(ui("Sources restored. Rebuild the scene before preparing a new review."));
}

async function refreshLifecycle() {
  if (!workspaceState.project) {
    lifecycleStore.lifecycleState = null; lifecycleStore.lifecycleProject = null;
    $("draft-lifecycle").hidden = true; $("fixed-version-list").replaceChildren();
    return;
  }
  const requestedProject = workspaceState.project, generation = workspaceState.projectLoadGeneration;
  const state = await api(`projects/${workspaceState.project}/task-lifecycle`);
  if (requestedProject !== workspaceState.project || generation !== workspaceState.projectLoadGeneration) return;
  lifecycleStore.lifecycleState = state; lifecycleStore.lifecycleProject = workspaceState.project;
  const versions = $("fixed-version-list"); versions.replaceChildren();
  const draft = state.active_draft;
  $("draft-lifecycle").hidden = !draft && !state.source_task;
  $("draft-lifecycle").textContent = draft
    ? lifecycleDraftSaved()
      ? ui("Saved {task} @ {version}. Choose Edit from this version to create a new draft.", {task: draft.task_id, version: draft.version})
      : ui("Editing draft {task} @ {version} · Based on {parent}. Save after fresh checks.",
        {task: draft.task_id, version: draft.version, parent: draft.parent_version})
    : ui("Imported fixed task. Choose a saved version below to evaluate, download or continue editing.");
  updateTaskButtons();
}

function taskCardState() {
  const reviews = taskStateStore.taskState.reviews || [], versions = lifecycleStore.lifecycleState?.versions || [];
  const current = reviews.find(r => r.id === taskStateStore.taskState.current_review) ||
    (!taskStateStore.taskState.runtime_present && !taskStateStore.taskState.draft_view
      ? reviews.find(r => r.id === versions[0]?.confirmation?.review_id) : null);
  const history = !!taskStateStore.taskHistoryReview;
  const review = history ? taskStateStore.taskReview : (taskStateStore.taskReview?.id === current?.id ? taskStateStore.taskReview : current);
  const active = lifecycleStore.lifecycleState?.active_draft;
  const task = history ? review?.task : taskStateStore.taskState.draft_view?.task || current?.task ||
    (active ? {id: active.task_id, version: active.version} :
      (!taskStateStore.taskState.runtime_present ? review?.task || versions[0] : null));
  const fixed = review?.status === "saved_private" ? versions.find(v =>
    v.confirmation?.review_id === review.id && v.confirmation.review_digest === review.digest) : null;
  const currentFixed = versions.find(v => v.confirmation?.review_id === current?.id);
  const latest = workspaceState.jobs.filter(j => j.project_id === workspaceState.project && j.kind === "authoring")
    .sort((a,b) => b.created_at - a.created_at)[0];
  const baseline = Math.max(current?.created_at || 0, active?.created_at || 0,
    Date.parse(currentFixed?.confirmation?.confirmed_at || "") / 1000 || 0);
  const afterDraft = latest && latest.created_at >= (active?.created_at || 0);
  const busy = afterDraft && activeStates.includes(latest.state);
  const relevant = afterDraft && (busy || latest.created_at >= baseline ||
    (latest.result?.task_review?.id === current?.id && (latest.updated_at || 0) >= baseline));
  let state = fixed ? "saved" : review?.status === "awaiting_user_confirmation" &&
    review.qualification?.status === "passed" &&
    current?.id === review.id && current.matches_draft ? "ready" : "pending";
  let job = null;
  if (!history && relevant) {
    if (busy) { state = latest.state; job = latest; }
    else if (latest.result?.status === "needs_user") { state = "needs_user"; job = latest; }
    else if (["failed", "interrupted", "cancelled"].includes(latest.state)) {
      state = latest.state; job = latest;
    }
  }
  if (history && state !== "saved") state = "history";
  if (taskStateStore.taskReviewLoading) state = "loading";
  return {task, review, fixed, currentFixed, state, job, history};
}

function taskCardLabel(state) {
  const labels = {
    loading: "Loading task version…",
    saved: "Saved", ready: "Checks passed · awaiting your confirmation",
    pending: "Draft · checks pending", queued: "Changes queued",
    running: "Updating task…", cancel_requested: "Stopping changes…",
    failed: "Latest change failed", interrupted: "Latest change interrupted",
    cancelled: "Latest change cancelled", needs_user: "task|Waiting for your decision",
    history: "Historical review · not saved"
  };
  return ui(labels[state]);
}

function renderTaskCard() {
  const card = taskCardState(), {task, review, fixed, state, job, history} = card;
  $("task-review-panel").hidden = !workspaceState.project;
  $("task-card-heading").textContent = ui(history ? "Historical version" : "Current task");
  $("return-current-task").hidden = !history;
  $("return-current-task").textContent = ui("Return to current task");
  $("return-current-task").onclick = () => openCurrentTask().catch(notice);
  $("task-review-version").replaceChildren(
    node("p", task ? `${task.id} · ${task.version}` : ui("Task draft"), "task-version"),
    node("p", taskCardLabel(state), "review-state"));
  const detail = $("task-card-detail");
  detail.textContent = job ? (job.error || (state === "needs_user"
    ? ui("Open the pending question before continuing.")
    : ui("The latest retained task contents are shown while this change is pending."))) :
    fixed && fixed.compatibility.runtime !== "compatible"
    ? ui("Runtime mismatch · evaluation unavailable. ") + fixed.compatibility.detail : "";
  detail.hidden = !detail.textContent;
  detail.className = "small" + (job?.error || fixed?.compatibility.runtime === "mismatch" ? " lifecycle-warning" : " muted");
  $("task-card-recover").hidden = !job;
  $("task-card-recover").textContent = ui(state === "needs_user" ? "View question" : "View run / continue editing");
  $("task-card-recover").onclick = async () => {
    if (!job) return;
    workspaceState.selected = job.id; localStorage.setItem("studio-job", workspaceState.selected);
    setStage("build", false);
    await refreshRuns();
    const target = state === "needs_user" ? $("decision-panel") :
      job.request?.task_selection ? $("task-setting-form") : $("scene-composer");
    if (target === $("task-setting-form")) {
      $("checks-details").open = true;
      $("task-edit-disclosure").open = true;
    }
    target.scrollIntoView({behavior:"smooth", block:"center"});
    if (job.request?.task_selection && !$("task-requirements").value)
      $("task-requirements").value = job.request.prompt || "";
    const evidence = $("events").closest("details");
    if (evidence) evidence.open = true;
  };
  const canConfirm = state === "ready" && !history && taskStateStore.taskReview?.id === review?.id;
  $("confirm-rules").parentElement.hidden = !canConfirm;
  $("confirm-setting").hidden = !canConfirm;
  $("confirm-setting").disabled = !canConfirm || !$("confirm-rules").checked;
  if (!canConfirm) $("confirm-rules").checked = false;
  const saved = state === "saved" && !!fixed && taskStateStore.taskReview?.id === review?.id && taskStateStore.taskReview?.digest === review?.digest;
  $("export-setting").hidden = !saved;
  const qualified = review?.qualification?.status === "passed";
  $("export-setting").disabled = !saved || !qualified;
  $("export-runtime-setting").hidden = !saved;
  $("export-runtime-setting").disabled = !saved || !qualified;
  $("go-evaluate").hidden = !saved;
  $("go-evaluate").disabled = !saved || !qualified || fixed.compatibility.runtime !== "compatible";
  $("go-evaluate").onclick = async () => {
    if (!saved || !qualified || fixed.compatibility.runtime !== "compatible") return;
    $("task").value = `project:${fixed.id}@${fixed.version}`;
    await refreshPolicySelection(); setStage("evaluate", false);
  };
  const edit = $("edit-task-version");
  const currentDraft = canConfirm && !history;
  // Editing needs the authoring runtime.
  edit.hidden = !workspaceState.options.authoring || (!saved && !currentDraft);
  edit.textContent = saved ? ui("Edit from this version") : ui("Return to editing");
  edit.disabled = workspaceState.jobs.some(j => j.project_id === workspaceState.project && activeStates.includes(j.state));
  edit.onclick = async () => {
    if (edit.disabled) return;
    if (currentDraft) {
      setStage("build", false);
      $("scene-prompt").focus();
      return;
    }
    if (!saved) return;
    edit.disabled = true;
    try { await beginVersionEdit(fixed); } catch (error) { notice(error); }
    finally { renderTaskCard(); }
  };
  $("task-save-note").hidden = !canConfirm && !saved;
  renderSavedTaskHistory(card.currentFixed);
  syncTaskToolbar(card);
}

function renderSavedTaskHistory(currentFixed) {
  const versions = (lifecycleStore.lifecycleState?.versions || []).filter(v => v !== currentFixed);
  const key = JSON.stringify([workspaceState.project, uiState.uiLanguage, versions]);
  const list = $("fixed-version-list");
  if (lifecycleStore.taskHistoryListKey === key && list.childElementCount) return;
  lifecycleStore.taskHistoryListKey = key;
  list.replaceChildren();
  $("fixed-version-heading").textContent = ui("Version history ({count})", {count: versions.length});
  if (!versions.length) list.append(node("p", ui("No older saved versions."), "muted small"));
  for (const version of versions) {
    const row = node("div", undefined, "task-history-row");
    const info = node("div");
    info.append(node("strong", version.version), node("p", version.compatibility.runtime === "compatible"
      ? ui("Saved") : ui("Runtime mismatch"), "muted small"));
    const view = node("button", ui("View"), "text-button");
    view.disabled = !version.confirmation;
    view.onclick = () => showTaskReview(version.confirmation.review_id, {history: true}).catch(notice);
    row.append(info, view); list.append(row);
  }
}

function syncTaskToolbar(card = taskCardState()) {
  if (uiState.workflowStage !== "task") return;
  document.querySelector(".run-toolbar").hidden = false;
  $("run-state").textContent = (card.history ? ui("Historical version · ") : "") + taskCardLabel(card.state);
  $("cancel-run").hidden = !card.job || !["queued", "running"].includes(card.job.state);
  $("cancel-run").dataset.jobId = card.job?.id || "";
  $("rerun").hidden = true;
}

async function openCurrentTask() {
  taskStateStore.taskHistoryReview = ""; taskStateStore.taskReviewLoading = false; ++taskStateStore.taskReviewRequest;
  await refreshTaskSettings();
}

function renderReviewHistory(state) {
  const history = $("review-version-history"); history.replaceChildren();
  const groups = state.versions || [];
  $("review-history-heading").textContent = ui("Draft checks · {count} content versions", {count: groups.length});
  for (const version of groups) {
    const entry = node("details", undefined, "review-history-entry");
    const date = new Date(version.created_at * 1000).toLocaleString(locale());
    entry.append(node("summary", `${version.task.id} @ ${version.task.version} · ${date} · ` +
      ui("{count} check(s)", {count: version.check_count}) +
      (version.version_conflict ? ` · ${version.id.slice(0, 8)}` : "")));
    entry.append(node("p", version.first_retained_version ? ui("First retained version") :
      ui("Changed files: ") + (version.changed_files || []).join(", "), "small"));
    for (const check of version.checks) {
      const status = check.runtime_verification?.report?.status || check.runtime_verification?.status || "not_run";
      const button = node("button", `${new Date(check.created_at * 1000).toLocaleString(locale())} · ` +
        ui("Runtime check: ") + status);
      button.onclick = () => {
        $("task-review-choice").value = version.id;
        showTaskReview(check.id, {history: check.id !== taskStateStore.taskState.current_review}).catch(notice);
      };
      entry.append(button);
    }
    history.append(entry);
  }
}

export { beginVersionEdit, lifecycleDraftSaved, refreshLifecycle, refreshTasks, renderReviewHistory, renderTaskCard, syncTaskToolbar };
