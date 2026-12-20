import { $, notice } from "./core/dom.js";
import { ui } from "./core/i18n.js";
import { pollRuns, refreshRuns, setupRunActions } from "./core/runs.js";
import { uiState, workspaceState } from "./core/state.js";
import { showWelcome } from "./core/welcome.js";
import { workflowInit } from "./core/workflow.js";
import { setupAuthoring } from "./features/authoring/build.js";
import { setupQualityReview, setupRefinement } from "./features/authoring/review-options.js";
import { setupBenchmarks } from "./features/evaluation/benchmarks.js";
import { setupEvaluation } from "./features/evaluation/evaluation.js";
import { setupEvaluationSummary } from "./features/evaluation/evaluation-summary.js";
import { refreshLive } from "./features/evaluation/live.js";
import { refreshProjects, setupProjectDeletion, setupProjects } from "./features/projects/projects.js";
import { setupPlayback } from "./features/results/playback.js";
import { resultsInit } from "./features/results/results.js";
import { setupSceneEditor } from "./features/scene/preview.js";
import { setupSceneView, updateSceneView } from "./features/scene/viewer.js";
import { setupConnections } from "./features/settings/connections.js";
import { setupEnvironment } from "./features/settings/environment.js";
import { loadSceneModels, refreshOptions, setupModels } from "./features/settings/models.js";
import { setupBundleImport } from "./features/tasks/imports.js";
import { refreshTasks } from "./features/tasks/lifecycle.js";
import { setupTaskSetting } from "./features/tasks/review.js";

async function start() {
  try {
    await refreshOptions();
    // The Build form reads its model list behind the projects and runs, and shows its own progress.
    const sceneModels = loadSceneModels();
    await refreshProjects();
    await refreshTasks();
    await refreshRuns();
    $("connection").textContent = ui("● Studio online");
    await sceneModels;
  } catch (e) {
    $("connection").textContent = ui("Connection unavailable");
    notice(e);
  }
}

function initializeStudio() {
  showWelcome();
  setupSceneView();
  setupModels();
  setupAuthoring();
  setupEvaluation();
  setupRunActions();
  setupProjects();
  setupTaskSetting();
  setupBundleImport();
  setupSceneEditor();
  setupRefinement();
  setupQualityReview();
  resultsInit();
  setupPlayback();
  setupBenchmarks();
  setupEvaluationSummary(false);
  setupEvaluationSummary(true);
  workflowInit();
  setupConnections();
  setupEnvironment();
  setupProjectDeletion();
  start();
  setInterval(() => { if (uiState.workflowStage !== "results") refreshLive().catch(() => {}); }, 500);
  setInterval(() => { if (uiState.workflowStage !== "results") updateSceneView(workspaceState.selected, workspaceState.jobs, workspaceState.project); }, 750);
  setInterval(pollRuns, 3000);
}
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initializeStudio, {once: true});
} else initializeStudio();
