import { api } from "../../core/api.js";
import { $, node, notice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { refreshRuns } from "../../core/runs.js";
import { lifecycleStore, liveState, projectState, runState, sceneState, taskStateStore, uiState, workspaceState } from "../../core/state.js";
import { setStage, syncWorkflow, updateQueue } from "../../core/workflow.js";
import { renderTaskQualityReview } from "../authoring/quality-review.js";
import { syncLiveSelection } from "../evaluation/live.js";
import { showRecordings } from "../results/playback.js";
import { emptyCameras } from "../scene/cameras.js";
import { scenePreviews } from "../scene/preview.js";
import { updateSceneView } from "../scene/viewer.js";
import { refreshTasks } from "../tasks/lifecycle.js";
import { updateTaskButtons } from "../tasks/review.js";

function projectActions(item) {
  const menu = node("details", undefined, "project-actions");
  const trigger = node("summary", "⋯");
  trigger.setAttribute("aria-label", ui("Project actions") + " · " + item.title);
  const remove = node("button", ui("Delete project"), "project-delete-action");
  remove.type = "button";
  remove.onclick = () => { menu.open = false; openProjectDeletion(item); };
  menu.ontoggle = () => {
    if (menu.open) document.querySelectorAll(".project-actions").forEach(other => {
      if (other !== menu) other.open = false;
    });
  };
  menu.append(trigger, remove);
  return menu;
}

// In Chinese, a known refusal puts a hint before the server's message.
function deletionMessage(error) {
  const hints = {active_jobs: "running|{message}", execution_cleanup_required: "cleanup|{message}",
    project_changed: "changed|{message}", shared_reference: "shared|{message}", deletion_incomplete: "incomplete|{message}"};
  return hints[error.code] ? ui(hints[error.code], {message: error.message}) : error.message;
}

async function openProjectDeletion(item) {
  if (projectState.deletionBusy) return;
  projectState.deletionTarget = item;
  projectState.deletionPreview = null;
  $("delete-project-name").textContent = item.title;
  $("delete-project-error").textContent = "";
  $("delete-project-details").textContent = ui("Preparing deletion details…");
  $("delete-project-confirm").disabled = true;
  $("delete-project-reload").hidden = true;
  $("delete-project-confirm").textContent = ui("Delete permanently");
  const dialog = $("delete-project-dialog");
  if (!dialog.open) dialog.showModal();
  $("delete-project-cancel").focus();
  try {
    const preview = await api(`projects/${item.id}/deletion`);
    if (projectState.deletionTarget !== item || !dialog.open) return;
    projectState.deletionPreview = preview;
    const details = $("delete-project-details");
    details.replaceChildren();
    details.append(node("p", ui("{jobs} runs · {results} evaluation result directories",
      {jobs: preview.job_count, results: preview.result_count})));
    if (preview.incomplete) {
      details.append(node("p", ui("Deletion is incomplete. Some files may already have been removed.")));
      $("delete-project-confirm").textContent = ui("Retry deletion");
    }
    const paths = node("details");
    paths.append(node("summary", ui("Directories to remove")));
    paths.append(node("pre", preview.directories.join("\n")));
    details.append(paths);
    $("delete-project-confirm").disabled = false;
  } catch (error) {
    if (projectState.deletionTarget !== item || !dialog.open) return;
    $("delete-project-details").replaceChildren();
    $("delete-project-error").textContent = deletionMessage(error);
    $("delete-project-reload").hidden = false;
  }
}

function forgetDeletedProject(identity) {
  ++workspaceState.projectRefreshGeneration;
  localStorage.removeItem("studio-draft:" + identity);
  if (workspaceState.draftProject === identity) workspaceState.draftProject = null;
  if (workspaceState.project !== identity) return;
  ++workspaceState.projectLoadGeneration;
  workspaceState.projectLoading = false; workspaceState.projectLoadError = null;
  lifecycleStore.lifecycleState = null; lifecycleStore.lifecycleProject = null;
  renderProjectLoad();
  ++runState.runRefreshGeneration;
  workspaceState.project = null; workspaceState.selected = null; workspaceState.jobs = [];
  runState.jobsKey = ""; runState.eventsKey = ""; sceneState.mediaKey = "";
  localStorage.removeItem("studio-project");
  localStorage.removeItem("studio-job");
  $("jobs").replaceChildren(); $("events").replaceChildren();
  $("decision-panel").hidden = true;
  $("scene-edit-panel").hidden = true;
  $("settings-dialog").close();
  taskStateStore.taskReview = null; taskStateStore.taskState = { candidates: [], reviews: [] }; taskStateStore.taskStateProject = null;
  taskStateStore.openedTaskReview = "";
  $("task-review-panel").hidden = true;
  $("task-review-content").replaceChildren();
  $("result-details").replaceChildren();
  for (const id of ["task-package-file", "task-package-source"]) $(id).value = "";
  scenePreviews([]); showRecordings([]);
  emptyCameras($("live-grid"));
  liveState.liveJob = ""; liveState.liveSequence = "";
  $("live-caption").textContent = "";
  updateSceneView(null, [], null);
  syncWorkflow();
}

function setupProjectDeletion() {
    const dialog = $("delete-project-dialog");
    $("delete-project-cancel").onclick = () => dialog.close();
    dialog.addEventListener("cancel", event => { if (projectState.deletionBusy) event.preventDefault(); });
    dialog.addEventListener("close", () => { if (!projectState.deletionBusy) projectState.deletionTarget = null; });
    $("delete-project-reload").onclick = () => openProjectDeletion(projectState.deletionTarget);
    document.addEventListener("click", event => {
      document.querySelectorAll(".project-actions[open]").forEach(menu => {
        if (!menu.contains(event.target)) menu.open = false;
      });
    });
    $("delete-project-form").onsubmit = async event => {
      event.preventDefault();
      if (projectState.deletionBusy || !projectState.deletionPreview || !projectState.deletionTarget) return;
      const item = projectState.deletionTarget;
      projectState.deletionBusy = true;
      $("delete-project-confirm").disabled = true;
      $("delete-project-cancel").disabled = true;
      $("delete-project-reload").hidden = true;
      $("delete-project-confirm").textContent = ui("Deleting…");
      $("delete-project-error").textContent = "";
      let deleted = false;
      try {
        await api(`projects/${item.id}`, {confirm: item.id, token: projectState.deletionPreview.token}, "DELETE");
        deleted = true;
        forgetDeletedProject(item.id);
        dialog.close();
        await refreshProjects();
        await refreshTasks();
        if (!workspaceState.selected) setStage("build", false);
        await refreshRuns();
        notice(ui("Project deleted permanently."));
      } catch (error) {
        if (deleted) notice(ui("Project deleted permanently.") + " " + error.message);
        else {
          $("delete-project-error").textContent = deletionMessage(error);
          $("delete-project-reload").hidden = false;
        }
      } finally {
        projectState.deletionBusy = false;
        $("delete-project-cancel").disabled = false;
        $("delete-project-confirm").disabled = false;
        $("delete-project-confirm").textContent = ui("Retry deletion");
        if (deleted) projectState.deletionTarget = null;
      }
    };
}

const draftDefaults = {"scene-prompt": "", "task-requirements": ""};

function rememberProjectDraft() {
  if (workspaceState.draftProject) localStorage.setItem("studio-draft:" + workspaceState.draftProject,
    JSON.stringify(Object.fromEntries(Object.keys(draftDefaults).map((id) => [id, $(id).value]))));
}

function restoreProjectDraft() {
  if (workspaceState.draftProject === workspaceState.project) return;
  rememberProjectDraft(); workspaceState.draftProject = workspaceState.project;
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("studio-draft:" + workspaceState.project) || "{}"); } catch (_) { /* Reset invalid local drafts. */ }
  for (const [id, fallback] of Object.entries(draftDefaults)) $(id).value = typeof saved?.[id] === "string" ? saved[id] : fallback;
}

function renderProjectLoad() {
  const panel = $("project-load-status");
  const blocked = workspaceState.projectLoading || !!workspaceState.projectLoadError;
  $("project-workflow").dataset.projectLoading = String(blocked);
  $("project-workflow").setAttribute("aria-busy", String(workspaceState.projectLoading));
  panel.hidden = !blocked;
  panel.replaceChildren();
  if (!blocked) return;
  panel.append(node("p", workspaceState.projectLoadError
    ? ui("Could not load this project.") + " " + workspaceState.projectLoadError.message
    : ui("Loading this project's tasks and run history…")));
  if (workspaceState.projectLoadError) {
    const retry = node("button", ui("Retry"));
    retry.onclick = () => selectProject(workspaceState.project, uiState.workflowStage, true);
    panel.append(retry);
  }
}

function clearProjectContent() {
  workspaceState.selected = null; workspaceState.jobs = [];
  ++runState.runRefreshGeneration;
  runState.jobsKey = ""; runState.eventsKey = ""; sceneState.mediaKey = "";
  taskStateStore.taskReview = null; taskStateStore.openedTaskReview = ""; taskStateStore.taskHistoryReview = ""; taskStateStore.taskReviewLoading = false; taskStateStore.taskStateProject = null;
  $("fixed-versions").open = false;
  taskStateStore.taskState = {candidates: [], reviews: []};
  lifecycleStore.lifecycleState = null; lifecycleStore.lifecycleProject = null;
  sceneState.sceneEditor = {key: "", job: null, objects: []};
  localStorage.removeItem("studio-job");
  for (const id of ["jobs", "events", "result-details", "scene-reports", "task-review-content",
    "task-review-details", "task-scene", "task-review-choice", "fixed-version-list",
    "review-version-history"]) $(id).replaceChildren();
  for (const id of ["decision-panel", "scene-edit-panel", "task-review-panel", "draft-lifecycle"])
    $(id).hidden = true;
  renderTaskQualityReview(null);
  $("settings-dialog").close();
  $("confirm-rules").checked = false;
  for (const id of ["task", "task-package-file", "task-package-source"]) $(id).value = "";
  scenePreviews([]); showRecordings([]);
  syncLiveSelection();
  updateSceneView(null, [], null);
  updateTaskButtons();
}

async function selectProject(id, stage = uiState.workflowStage, force = false) {
  if (id === workspaceState.project && !force && !workspaceState.projectLoadError) return;
  const generation = ++workspaceState.projectLoadGeneration;
  ++workspaceState.projectRefreshGeneration; // Ignore a project list fetched before this click.
  workspaceState.project = id;
  workspaceState.projectLoading = true; workspaceState.projectLoadError = null;
  localStorage.setItem("studio-project", id);
  clearProjectContent();
  restoreProjectDraft();
  notice("");
  renderProjects();
  renderProjectLoad();
  // Keep the chosen stage. Slow responses must never navigate after the user.
  setStage(stage, false);
  try {
    await refreshTasks();
    if (generation !== workspaceState.projectLoadGeneration) return;
    await refreshRuns(false);
  } catch (error) {
    if (generation !== workspaceState.projectLoadGeneration) return;
    workspaceState.projectLoadError = error;
  } finally {
    if (generation === workspaceState.projectLoadGeneration) {
      workspaceState.projectLoading = false;
      renderProjectLoad(); syncWorkflow();
    }
  }
}

async function refreshProjects() {
  const generation = ++workspaceState.projectRefreshGeneration;
  const projects = await api("projects");
  if (generation !== workspaceState.projectRefreshGeneration) return;
  uiState.workflowProjects = projects;
  if (!projects.some((p) => p.id === workspaceState.project)) {
    if (workspaceState.project) forgetDeletedProject(workspaceState.project);
    workspaceState.project = projects[0]?.id || null;
    workspaceState.selected = null;
    if (workspaceState.project) localStorage.setItem("studio-project", workspaceState.project);
    else localStorage.removeItem("studio-project");
    localStorage.removeItem("studio-job");
  }
  restoreProjectDraft();
  renderProjects();
  updateQueue(); syncWorkflow();
}

function renderProjects() {
  $("projects").replaceChildren();
  uiState.workflowProjects.forEach((p) => {
    const button = node("button", p.title, "project");
    button.setAttribute("aria-current", p.id === workspaceState.project ? "true" : "false");
    button.onclick = () => {
      closeProjectNavigation();
      return selectProject(p.id);
    };
    const row = node("div", undefined, "project-row" + (p.id === workspaceState.project ? " active" : ""));
    row.append(button, projectActions(p));
    $("projects").append(row);
  });
  if (!uiState.workflowProjects.length) $("projects").append(node("p", ui("No projects yet"), "muted small"));
}

function closeProjectNavigation() {
  document.querySelector(".sidebar").classList.remove("navigation-open");
  $("toggle-project-navigation")?.setAttribute("aria-expanded", "false");
}

function setupProjects() {
  $("new-project").onclick = () => $("project-dialog").showModal();
  $("close-dialog").onclick = () => $("project-dialog").close();
  $("project-form").onsubmit = async (event) => {
    event.preventDefault();
    try {
      const created = await api("projects", { title: $("project-title").value });
      $("project-dialog").close();
      await refreshProjects();
      await selectProject(created.id, "build", true);
      notice("");
    } catch (e) {
      notice(e);
    }
  };
  Object.keys(draftDefaults).forEach((id) => $(id).addEventListener("input", rememberProjectDraft));
  const header = $("new-project-main").parentElement;
  const navigation = node("button", "Projects");
  navigation.id = "toggle-project-navigation";
  navigation.setAttribute("aria-expanded", "false");
  navigation.onclick = () => navigation.setAttribute("aria-expanded",
      String(document.querySelector(".sidebar").classList.toggle("navigation-open")));
  header.append(navigation);
}

export { closeProjectNavigation, refreshProjects, selectProject, setupProjectDeletion, setupProjects };
