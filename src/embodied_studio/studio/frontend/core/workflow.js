import { $, notice, uiNode } from "./dom.js";
import { registerStaticUI, translateStaticUI, ui } from "./i18n.js";
import { refreshRuns } from "./runs.js";
import { authoringState, connectionState, evaluationState, lifecycleStore, modelState, reviewOptionsState, runState, taskStateStore, uiState, workspaceState } from "./state.js";
import { syncQualityOptions, syncRefinement } from "../features/authoring/review-options.js";
import { renderBenchmarkPanel } from "../features/evaluation/benchmarks.js";
import { syncLiveSelection } from "../features/evaluation/live.js";
import { policyCanRun, refreshPolicySelection } from "../features/evaluation/policy.js";
import { refreshProjects } from "../features/projects/projects.js";
import { syncRecordingSelection } from "../features/results/playback.js";
import { renderResults } from "../features/results/results.js";
import { emptyCameras } from "../features/scene/cameras.js";
import { showConnections } from "../features/settings/connections.js";
import { renderEnvironment, renderEnvironmentSummary } from "../features/settings/environment.js";
import { lifecycleDraftSaved, refreshLifecycle, renderTaskCard } from "../features/tasks/lifecycle.js";
import { showTaskReview, updateTaskButtons } from "../features/tasks/review.js";

function updateQueue() {
  const p = workspaceState.options.profiles.find((x) => x.id === $("profile").value);
  $("queue").disabled = evaluationState.evaluationSubmitting || evaluationState.uploadingRuntime || !workspaceState.project || !p || !$("task").value ||
    !policyCanRun() || !modelState.vlmReady;
  const portableEdit = lifecycleStore.lifecycleState?.active_draft?.portable_task_input &&
    !workspaceState.jobs.some(job => job.kind === "authoring" && ["queued", "running"].includes(job.state));
  $("queue-scene").disabled = !workspaceState.project || !modelState.sceneReady || !reviewOptionsState.options ||
    !($("scene-resume").checked || portableEdit);
  const inputSelected = !!$("task-package-file").files[0] !== !!$("task-package-source").value.trim();
  $("queue-package").disabled = !workspaceState.project || !modelState.sceneReady || !reviewOptionsState.options ||
    authoringState.packageSubmitting || !inputSelected;
  updateTaskButtons();
}

function setStage(stage,choose=true) {
  if(!['build','task','evaluate','results'].includes(stage))return;
  const changed=stage!==uiState.workflowStage;
  if(uiState.workflowStage==='results' && stage!=='results')document.querySelectorAll('#record-grid video').forEach(v=>v.pause());
  uiState.workflowStage=stage;history.replaceState(null,'','#'+stage);
  if(document.body)document.body.dataset.workflow=stage;
  if(choose) {
    const current=workspaceState.jobs.find(j=>j.id===workspaceState.selected);
    const suitable=j=> stage==='build'||stage==='task' ? j.kind==='authoring' : j.kind==='evaluation';
    if(!current || !suitable(current)) {
      const next=workspaceState.jobs.find(suitable);if(next){workspaceState.selected=next.id;localStorage.setItem('studio-job',workspaceState.selected);refreshRuns().catch(notice);}
    }
  }
  syncWorkflow();
  if(changed)window.scrollTo({top:0});
}

function syncWorkflow() {
  if(document.body)document.body.dataset.workflow=uiState.workflowStage;
  const hasProject=!!workspaceState.project, job=workspaceState.jobs.find(j=>j.id===workspaceState.selected);
  renderEnvironmentSummary();
  syncRecordingSelection();
  syncLiveSelection();
  syncRefinement(job);
  syncQualityOptions(job);
  const matchingJob=!!job && ((uiState.workflowStage==='build'||uiState.workflowStage==='task') ? job.kind==='authoring' : job.kind==='evaluation');
  $('welcome').hidden=hasProject;$('project-workflow').hidden=!hasProject;
  $('new-project-main').hidden=!hasProject;
  $('project-display-title').textContent=uiState.workflowProjects.find(p=>p.id===workspaceState.project)?.title || ui('Your workspace');
  document.querySelectorAll('[data-workflow-stage]').forEach(n=>n.hidden=n.dataset.workflowStage!==uiState.workflowStage);
  document.querySelectorAll('[data-stage-link]').forEach(n=>{
    n.setAttribute('aria-selected',String(n.dataset.stageLink===uiState.workflowStage));n.setAttribute('role','tab');
  });
  $('stage-tabs').setAttribute('role','tablist');
  const hasAuthoringRun=workspaceState.jobs.some(j=>j.kind==='authoring' && j.project_id===workspaceState.project);
  if(uiState.workflowProject!==workspaceState.project){uiState.workflowProject=workspaceState.project;uiState.intakeHasRun=false;$('intake-details').open=true;}
  if(hasAuthoringRun && !uiState.intakeHasRun){uiState.intakeHasRun=true;$('intake-details').open=false;}
  if(!workspaceState.jobs.length)$('jobs').replaceChildren(uiNode('p','No runs yet','muted small'));
  $('scene-composer').hidden=lifecycleDraftSaved() ||
    ((!job || job.kind!=='authoring' || !job.result?.id) && !lifecycleStore.lifecycleState?.active_draft);
  // An open draft, an imported one included, shows its scene once it is built.
  $('empty-view-hint').textContent=ui(lifecycleStore.lifecycleState?.active_draft ?
    'Build this draft to see its scene here.' : 'Build or import a task to inspect its scene.');
  $('open-objects').disabled=$('scene-edit-panel').hidden;
  const archiveBytes=workspaceState.options.authoring?.max_archive_bytes;
  $('task-package-limit').textContent=archiveBytes?ui('Maximum ZIP size: {size} MiB.',{size:archiveBytes/2**20}):'';
  $('run-summary').hidden=!hasProject || !matchingJob || (uiState.workflowStage==='task'||uiState.workflowStage==='results');
  $('run-title').hidden=!!job && !matchingJob;
  document.querySelector('.run-toolbar').hidden=!!job && !matchingJob;
  if(!job)$('run-title').textContent='';
  $('record-play').textContent=ui(document.querySelector('#record-grid video:not([data-missing])')?.paused===false?'Pause':'Play');
  renderResults();
  renderTaskCard();
}

function workflowInit() {
registerStaticUI();
translateStaticUI();
emptyCameras($('live-grid'));
emptyCameras($('record-grid'));
document.querySelectorAll('[data-stage-link]').forEach(n=>n.onclick=()=>setStage(n.dataset.stageLink));
document.querySelectorAll('[data-language]').forEach(n=>n.onclick=async()=>{
    uiState.uiLanguage=n.dataset.language;localStorage.setItem('studio-language',uiState.uiLanguage);translateStaticUI();renderBenchmarkPanel();runState.jobsKey='';runState.eventsKey='';
    await refreshProjects();await refreshLifecycle();await refreshRuns();if(taskStateStore.taskReview)await showTaskReview(taskStateStore.taskReview.id, {history:!!taskStateStore.taskHistoryReview});syncWorkflow();if($('connections-dialog').open)showConnections(connectionState.connectionDialogRole).catch(notice);
    renderEnvironmentSummary();renderEnvironment();await refreshPolicySelection();
  });
$('new-project-main').onclick=()=>$('project-dialog').showModal();
$('welcome-form').onsubmit=e=>{e.preventDefault();$('project-title').value=$('welcome-name').value;$('project-form').requestSubmit();};
$('open-objects').onclick=()=>{$('settings-dialog').showModal();};
$('close-settings').onclick=()=>$('settings-dialog').close();
$('go-evaluate').onclick=$('setup-another').onclick=()=>setStage('evaluate');
window.addEventListener('hashchange',()=>setStage(location.hash.slice(1)));
syncWorkflow();
}

export { setStage, syncWorkflow, updateQueue, workflowInit };
