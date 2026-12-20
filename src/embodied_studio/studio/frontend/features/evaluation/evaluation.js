import { api } from "../../core/api.js";
import { $, notice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { refreshRuns, selectSubmittedJob } from "../../core/runs.js";
import { evaluationState, modelState, policyState, workspaceState } from "../../core/state.js";
import { setStage, syncWorkflow, updateQueue } from "../../core/workflow.js";
import { syncLiveSelection } from "./live.js";
import { evaluationTaskReference, checkSelectedPolicy, clearPolicyCheck, currentPolicyChoice, policyCanRun, refreshPolicySelection, selectMatchedPolicy } from "./policy.js";
import { connectionSelection } from "../settings/connections.js";
import { profileChanged } from "../settings/models.js";
import { compactionSettings } from "../settings/evaluation-selection.js";

// A Runtime ZIP in the task list, named by its file when this browser uploaded it.
function runtimeOption(value, identity, taskPackage, project, filename = "") {
  let option = Array.from($("task").options).find(item => item.value === value);
  if (!option) $("task").append(option = new Option());
  option.value = value;
  option.textContent = `${filename || ui("Runtime ZIP")} · ${identity.id}@${identity.version}`;
  Object.assign(option.dataset, {filename, taskVersion: `${identity.id}@${identity.version}`, package: taskPackage, project});
}

function setupEvaluation() {
  let uploadGeneration = 0;
  $("choose-runtime").onclick = () => $("runtime-zip").click();
  $("runtime-zip").onchange = async () => {
    const file = $("runtime-zip").files[0];
    if (!file) return;
    const project = workspaceState.project, generation = ++uploadGeneration;
    const projectGeneration = workspaceState.projectLoadGeneration;
    const active = () => generation === uploadGeneration && workspaceState.project === project &&
      workspaceState.projectLoadGeneration === projectGeneration && !$("task").value;
    $("runtime-zip").value = "";
    $("task").value = "";
    $("task").dispatchEvent(new Event("input", {bubbles: true}));
    clearPolicyCheck();
    evaluationState.uploadingRuntime = true;
    updateQueue();
    $("runtime-upload-status").textContent = ui("Checking ZIP…");
    try {
      const response = await fetch(`/api/projects/${project}/runtime-uploads`, {
        method: "POST", headers: {"Content-Type": "application/zip"}, body: file
      });
      const selected = await response.json();
      if (!active()) return;
      if (!response.ok) throw new Error(selected.error || ui("Upload failed"));
      const value = "runtime:" + selected.id + "@" + selected.version;
      runtimeOption(value, selected, selected.task_package, project, file.name);
      $("task").value = value;
      $("task").dispatchEvent(new Event("input", {bubbles: true}));
      await $("task").onchange();
    } catch (error) {
      if (active()) notice(error);
    } finally {
      if (generation === uploadGeneration) {
        evaluationState.uploadingRuntime = false;
        $("runtime-upload-status").textContent = "";
        updateQueue();
      }
    }
  };
  $("profile").onchange = () => selectMatchedPolicy().catch(notice);
  $("task").onchange = async () => {
    syncLiveSelection();
    try { await refreshPolicySelection(); syncWorkflow(); } catch (error) { notice(error); }
  };
  $("evaluation-form").onsubmit = async (event) => {
    event.preventDefault();
    if (evaluationState.evaluationSubmitting || evaluationState.uploadingRuntime) return;
    const requestedProject = workspaceState.project;
    evaluationState.evaluationSubmitting = true;
    updateQueue();
    try {
      if (!policyCanRun()) throw new Error(ui("Select a compatible policy and verify its service first."));
      const selection = evaluationTaskReference();
      if (!Object.keys(selection).length) throw new Error(ui("Select an evaluation task."));
      const body = {
        profile: $("profile").value,
        episodes: Number($("episodes").value),
        strategy: currentPolicyChoice().strategy.id,
        expected_task: {id: policyState.policyOptions.task.id, version: policyState.policyOptions.task.version},
        expected_execution_budget: currentPolicyChoice()?.service?.execution_budget,
        verify_service: true,
      };
      const endpoint = $("service-endpoint").value.trim();
      if (endpoint) body.service_endpoint = endpoint;
      const resultsRoot = $("results-root").value.trim();
      if (resultsRoot) body.results_root = resultsRoot;
      if (!modelState.vlmReady) throw new Error(ui("Select an available Evaluated MLLM model and effort."));
      const connection = connectionSelection("vlm");
      body.vlm_connection = connection.connection; body.vlm_provider = connection.provider;
      body.vlm_model = $("vlm-model").value;
      body.vlm_effort = $("vlm-effort").value;
      const chosenModel = modelState.modelCatalog.find(item => item.model === body.vlm_model);
      // The client family comes from the connection's catalogue, never from the model's name.
      if (chosenModel?.model_family) body.vlm_model_family = chosenModel.model_family;
      body.vlm_compaction = compactionSettings($("vlm-compact-images").value, chosenModel);
      body.vlm_allow_give_up = $("vlm-allow-give-up").checked;
      body.vlm_route = $("vlm-route").value;
      body.vlm_planning_mode = $("vlm-planning-mode").value;
      Object.assign(body, selection);
      const job = await api(`projects/${requestedProject}/evaluations`, body);
      if (workspaceState.project !== requestedProject) return;
      selectSubmittedJob(job);
      setStage("evaluate", false);
      await refreshRuns();
      notice("");
    } catch (e) {
      notice(e);
    } finally {
      evaluationState.evaluationSubmitting = false;
      updateQueue();
    }
  };
  $('connect-service').onclick=()=>Promise.allSettled([profileChanged(false),checkSelectedPolicy()]);
  $('service-endpoint').oninput=()=>{clearPolicyCheck();const p=workspaceState.options.profiles.find(x=>x.id===$('profile').value);if(p){modelState.vlmReady=false;updateQueue();$('vlm-status').textContent=ui('Address changed. Check the service and read its models again.');}};
}

export { runtimeOption, setupEvaluation };
