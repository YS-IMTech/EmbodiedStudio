import { api } from "../../core/api.js";
import { $, choice, node, notice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { modelState, policyState, workspaceState } from "../../core/state.js";
import { updateQueue } from "../../core/workflow.js";
import { configurePolicyService } from "../settings/environment.js";
import { robotName } from "../scene/cameras.js";
import { clearModelSelection, profileChanged } from "../settings/models.js";
import { renderEvaluationBudget } from "../tasks/budget.js";

function evaluationTaskReference() {
  const value = $("task").value;
  if (value.startsWith("runtime:")) {
    const option = $("task").selectedOptions[0];
    return option.dataset.project === workspaceState.project ? {task_package: option.dataset.package} : {};
  }
  if (value.startsWith("project:")) {
    const [id, version] = value.slice(8).split("@");
    return {project_task: {id, version}};
  }
  return value.startsWith("fixed:") ? {task_version: value.slice(6)} : {};
}

function currentPolicyChoice() { return policyState.policyChoices.get($("profile").value); }

function policyCheckKey() {
  const task = policyState.policyOptions.task;
  return JSON.stringify([workspaceState.project, $("task").value, task && `${task.id}@${task.version}`,
    $("profile").value, $("service-endpoint").value.trim()]);
}

function policyCanRun() {
  const choice = currentPolicyChoice();
  return !!policyState.policyOptions.task && !!choice?.service &&
    policyState.policyCheck?.key === policyCheckKey() && policyState.policyCheck?.result?.status === "connected";
}

// The service check and the Evaluate model list no longer apply; the list is unavailable until it is read again.
function clearPolicyCheck() {
  modelState.catalogRequest++; clearModelSelection("vlm", "", "unavailable");
  policyState.policyCheckGeneration++; policyState.policyCheck = null;
  renderPolicyService(); updateQueue();
}

function renderPolicySummary() {
  renderEvaluationBudget();
  const summary = $("task-robot-summary");
  summary.replaceChildren();
  const task = policyState.policyOptions.task;
  if (!task) {
    summary.append(node("p", policyState.policyList === "reading" ? ui("Reading policies…")
      : ui("Select a saved task version to see compatible policies."), "muted small"));
    return;
  }
  summary.append(node("strong", task.robots.map(r =>
    `${r.id} · ${robotName(r.preset)}`).join("  +  ")));
  summary.append(node("p", `${task.id} @ ${task.version} · ` +
    ui(task.robots.length > 1 ? "{count} robots · Saved configuration" : "{count} robot · Saved configuration",
      {count: task.robots.length}), "muted small"));
  if (task.robots.length === 2) summary.append(node("p", ui("Two-robot tasks use centralized MLLM."), "muted small"));
}

function renderPolicyService() {
  renderEvaluationBudget();
  const panel = $("policy-service-status"); if (!panel) return;
  panel.replaceChildren();
  const selected = currentPolicyChoice();
  panel.hidden = !selected;
  if (!selected) return;
  if (!selected.service) {
    panel.append(node("strong", ui("Not configured")),
      node("p", ui("This policy supports the task. Connect its model service to use it."), "muted small"));
    const configure = node("button", ui("Configure service →"), "text-button");
    configure.type = "button";
    configure.onclick = () => configurePolicyService(selected.strategy.id);
    panel.append(configure); return;
  }
  const result = policyState.policyCheck?.key === policyCheckKey() ? policyState.policyCheck.result : null;
  panel.append(node("strong", result?.status === "connected" ? ui("Service verified") :
    result?.status === "checking" ? ui("Checking service…") :
    result?.status === "failed" ? ui("Service needs attention") : ui("Check service")));
  panel.append(node("p", $("service-endpoint").value, "policy-endpoint"));
  if (result?.status === "failed") panel.append(node("p", result.detail, "account-error"));
  const check = node("button", ui("Check connection"), "text-button");
  check.type = "button"; check.disabled = result?.status === "checking";
  check.onclick = () => checkSelectedPolicy().catch(notice); panel.append(check);
}

async function refreshPolicySelection() {
  const generation = ++policyState.policyGeneration, requestedProject = workspaceState.project, taskValue = $("task").value;
  const previous = $("profile").value, reading = Boolean(workspaceState.project && taskValue);
  policyState.policyCheckGeneration++; policyState.policyCheck = null;
  policyState.policyOptions = {task: null, strategies: []}; policyState.policyChoices = new Map();
  policyState.policyList = reading ? "reading" : "";
  $("profile").replaceChildren();
  choice($("profile"), "", reading ? ui("Reading policies…") : ui("Select a task first"));
  $("profile").disabled = true; $("vlm-selection").hidden = true;
  modelState.catalogRequest++; clearModelSelection("vlm");
  $("profile-info").textContent = "";
  renderPolicySummary(); renderPolicyService(); updateQueue();
  if (!reading) return;
  try {
    const response = await api(`projects/${workspaceState.project}/policy-options`, evaluationTaskReference());
    if (generation !== policyState.policyGeneration || requestedProject !== workspaceState.project || taskValue !== $("task").value) return;
    policyState.policyOptions = response; policyState.policyList = "";
    $("profile").replaceChildren();
    choice($("profile"), "", ui("Choose a compatible policy"));
    for (const strategy of response.strategies.filter(s => s.compatible)) {
      const title = ui(strategy.title);
      for (const [index, service] of (strategy.services.length ? strategy.services : [null]).entries()) {
        const value = service?.id || "unconfigured:" + strategy.id;
        policyState.policyChoices.set(value, {strategy, service});
        choice($("profile"), value, title + (!service ? ui(" · Not configured") :
          strategy.services.length > 1 ? ui(" · service ") + (index + 1) : ""));
      }
    }
    $("profile").disabled = policyState.policyChoices.size === 0;
    $("profile").value = policyState.policyChoices.has(previous) ? previous : (Array.from(policyState.policyChoices).find(([, item]) => item.service)?.[0] || "");
    $("episodes").max = String(response.task.layouts);
    renderPolicySummary();
    if (!policyState.policyChoices.size) $("profile-info").textContent = ui("No registered policy matches this task's robot and action interfaces.");
    // The model list and the service check load behind the page; callers never wait for them.
    if ($("profile").value) selectMatchedPolicy().catch(notice); else clearModelSelection("vlm");
    updateQueue();
  } catch (error) {
    if (generation === policyState.policyGeneration) {
      policyState.policyList = "unavailable";
      $("profile").replaceChildren(); choice($("profile"), "", ui("Policy list unavailable"));
      clearModelSelection("vlm");
      $("task-robot-summary").replaceChildren(node("p", error.message, "account-error"));
      updateQueue();
    }
  }
}

async function selectMatchedPolicy() {
  policyState.policyCheckGeneration++; policyState.policyCheck = null;
  const selected = currentPolicyChoice();
  if (!selected?.service) {
    modelState.catalogRequest++;
    clearModelSelection("vlm"); $("vlm-selection").hidden = true;
    $("profile-info").textContent = ""; renderPolicyService(); updateQueue(); return;
  }
  // A task determines the route; the user selects the model within that route.
  const {routes, motion_backends: backends} = workspaceState.options;
  $("vlm-route").replaceChildren();
  for (const route of routes) choice($("vlm-route"), route.id, ui(route.title));
  $("vlm-route").disabled = true;
  $("vlm-route").value = selected.strategy.route;
  $("motion-backend-field").hidden = false;
  $("vlm-planning-mode").replaceChildren();
  for (const backend of backends) choice($("vlm-planning-mode"), backend.id, ui(backend.title));
  await Promise.allSettled([profileChanged(), checkSelectedPolicy(true)]);
  renderPolicyService(); updateQueue();
}

async function checkSelectedPolicy(useDefault = false) {
  const selected = currentPolicyChoice();
  if (!selected?.service) return;
  if (useDefault) $("service-endpoint").value = selected.service.endpoint;
  const generation = ++policyState.policyCheckGeneration, key = policyCheckKey();
  policyState.policyCheck = {key, result: {status: "checking"}}; renderPolicyService(); updateQueue();
  try {
    const response = await api("policy-services/check", {
      profile: selected.service.id, endpoint: $("service-endpoint").value.trim(),
    });
    if (generation !== policyState.policyCheckGeneration || key !== policyCheckKey()) return;
    policyState.policyCheck = {key, result: response};
  } catch (error) {
    if (generation !== policyState.policyCheckGeneration || key !== policyCheckKey()) return;
    policyState.policyCheck = {key, result: {status: "failed", detail: error.message}};
  }
  renderPolicyService(); updateQueue();
}

export { evaluationTaskReference, checkSelectedPolicy, clearPolicyCheck, currentPolicyChoice, policyCanRun, refreshPolicySelection, selectMatchedPolicy };
