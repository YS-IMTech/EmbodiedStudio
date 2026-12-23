import { api } from "../../core/api.js";
import { $, choice } from "../../core/dom.js";
import { checkedModel, compactionInputs, compactionSettings, mergeCheckedModel, modelListText, modelOptions, modelStatus, preferredModel, selectableModel, selectionSummary, statusText, thinkingChoices, VERIFY_READ } from "./evaluation-selection.js";
import { ui } from "../../core/i18n.js";
import { modelState, policyState, runState, workspaceState } from "../../core/state.js";
import { updateQueue } from "../../core/workflow.js";
import { refreshPolicySelection } from "../evaluation/policy.js";
import { connectionSelection, ensureModelConnection, refreshConnectionChoices } from "./connections.js";

// What an empty model list shows: the step before it (the task and its policy for an evaluation),
// else whether the list is being read, cannot be shown (its message says why) or waits for an account.
// While the task's policies are read, or when they cannot be, the evaluation list is in the same state.
function modelPlaceholder(role, list) {
  if (role === 'vlm' && !$('task').value) return ui('Select a task first');
  if (role === 'vlm' && policyState.policyList) return modelListText(policyState.policyList);
  if (role === 'vlm' && !policyState.policyChoices.get($('profile').value)?.service) return ui('Choose a compatible policy');
  return modelListText(list);
}

function clearModelSelection(role, message = '', list = 'account') {
  if (role === 'scene') {modelState.sceneCatalogRequest++; modelState.sceneModels = []; modelState.sceneReady = false;}
  else {modelState.catalogRequest++; modelState.modelCatalog = []; modelState.vlmReady = false;}
  for (const suffix of ['model', 'effort']) {
    const select = $(role + '-' + suffix); select.replaceChildren(); select.disabled = true;
    choice(select, '', modelPlaceholder(role, list));
  }
  if (role === 'vlm') {
    $("check-selected-vlm-model").disabled = true;
    // While the list is read, checking another model waits: a check would replace the list.
    $("check-vlm-model").disabled = list === 'reading' || policyState.policyList === 'reading';
    renderModelFamilies([]);
  } else {
    $("check-scene-model").disabled = true;
    $("agent-runtime").textContent = "";
  }
  $(role === 'scene' ? 'scene-model-status' : 'vlm-status').textContent = message;
  updateQueue();
}

// An account change clears both model lists while it runs, then reads them again. When it fails, the error is
// reported at once while the lists are read.
async function changeAccount(change) {
  for (const role of ['scene','vlm']) clearModelSelection(role, ui('Account state changed. Refreshing…'), 'reading');
  const read = () => Promise.allSettled([loadSceneModels(), profileChanged(false)]);
  try { await change(); } catch (error) { read(); throw error; }
  await read();
}

// Model IDs belong to their connection, so each connection keeps its own last choice.
function sceneModelKey() {
  return "studio-scene-model:" + $("scene-connection").value;
}

function renderSceneModels(preferred) {
  const field = $("scene-model");
  modelOptions(field, modelState.sceneModels);
  field.disabled = !modelState.sceneModels.length;
  field.value = preferredModel(modelState.sceneModels, preferred);
}

function sceneEfforts(preferred) {
  const model = modelState.sceneModels.find((m) => m.model === $("scene-model").value);
  $("scene-effort").replaceChildren();
  if (model) model.efforts.forEach((e) => choice($("scene-effort"), e, e === "default" ? ui("Model default") : e));
  $("scene-effort").disabled = !model || model.reasoning_configurable === false;
  $("scene-effort").value = preferred || "";
  const effort = $("scene-effort").value;
  modelState.sceneReady = selectableModel(model) && !!effort;
  if (modelState.sceneReady) localStorage.setItem(sceneModelKey(), JSON.stringify({model: model.model, effort}));
  $("check-scene-model").disabled = !model || !effort;
  // The selected model's family decides the runtime that builds with it.
  const runtime = model && workspaceState.options.model_families.find(family => family.id === model.model_family)?.client;
  $("agent-runtime").textContent = runtime ? ui("Agent runtime: ") + runtime : "";
  $("scene-model-status").textContent = !model ? ui("Select a model and effort.")
    : [statusText(modelStatus(model, effort)), model.validation_detail,
       modelState.sceneReady ? ui("Selection is saved with this build.") : ui("Select a model and effort.")]
      .filter(Boolean).join(" · ");
  updateQueue();
}

async function loadSceneModels() {
  clearModelSelection("scene", ui("Reading the account's model catalogue…"), "reading");
  const request = ++modelState.sceneCatalogRequest;
  $("authoring-panel").hidden = !workspaceState.options.authoring;
  if (!workspaceState.options.authoring) return;
  try {
    modelState.sceneReady = false; updateQueue();
    await refreshConnectionChoices("scene");
    if (request !== modelState.sceneCatalogRequest) return;
    if (!await ensureModelConnection("scene") || request !== modelState.sceneCatalogRequest) return;
    const catalog = await api("authoring/models?" + new URLSearchParams(connectionSelection("scene")));
    if (request !== modelState.sceneCatalogRequest) return;
    modelState.sceneModels = catalog.models;
    runState.jobsKey = "";  // Run history labels show this catalogue's model names on the next poll.
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(sceneModelKey()) || "null"); } catch (_) { /* Use the default instead. */ }
    const start = modelState.sceneModels.some(m => m.model === saved?.model && selectableModel(m)) ? saved : catalog.defaults;
    renderSceneModels(start?.model);
    sceneEfforts($("scene-model").value === start?.model ? start.effort : modelState.sceneModels.find(m=>m.model===$("scene-model").value)?.default_effort);
  } catch (e) { if (request === modelState.sceneCatalogRequest) clearModelSelection("scene", e.message, "unavailable"); }
}

// A selected build shows its own model and effort: continuing it must stay on the runtime that holds its thread.
function selectBuildModel(agent) {
  const row = modelState.sceneModels.find((m) => m.model === agent?.model);
  if (agent?.connection !== $("scene-connection").value || !selectableModel(row)) return false;
  renderSceneModels(row.model);
  sceneEfforts(agent.effort);
  return true;
}

async function verifySceneModel(model, effort) {
  if (!model || !effort) return;
  const request = ++modelState.sceneCatalogRequest;
  modelState.sceneReady = false;
  $("check-scene-model").disabled = true;
  updateQueue();
  $("scene-model-status").textContent = ui("Checking the selected model… the first check of a client release takes a few minutes");
  try {
    const catalog = await api("authoring/models?" + new URLSearchParams({...connectionSelection("scene"), model, effort}),
      undefined, "GET", VERIFY_READ);
    if (request !== modelState.sceneCatalogRequest) return;
    const selected = checkedModel(catalog, model);
    modelState.sceneModels = mergeCheckedModel(modelState.sceneModels, selected);
    runState.jobsKey = "";
    renderSceneModels(selected.model);
    sceneEfforts(effort);
  } catch (error) {
    if (request === modelState.sceneCatalogRequest) {
      sceneEfforts(effort);
      $("scene-model-status").textContent = error.message;
    }
  }
}

function renderModelFamilies(rows, preferred = "") {
  const field = $("vlm-family");
  const available = workspaceState.options.model_families.filter(family => rows.some(row => row.model_family === family.id));
  field.replaceChildren();
  choice(field, "", ui("All families"));
  for (const family of available) choice(field, family.id, family.name);
  field.value = available.some(family => family.id === preferred) ? preferred : "";
  field.disabled = !available.length;
}

function renderEvaluationModels(preferred) {
  const field = $("vlm-model");
  const family = $("vlm-family").value;
  const rows = modelState.modelCatalog.filter(row => !family || row.model_family === family);
  modelOptions(field, rows);
  field.disabled = !rows.length;
  field.value = preferredModel(rows, preferred);
}

function effortChoices(preferred) {
  const model = modelState.modelCatalog.find((x) => x.model === $("vlm-model").value);
  thinkingChoices($("vlm-effort"), model, preferred);
  compactionInputs($("vlm-compact-images"), model);
  updateEvaluationSelection();
}

function updateEvaluationSelection() {
  const model = modelState.modelCatalog.find((x) => x.model === $("vlm-model").value);
  const effort = $("vlm-effort").value;
  const images = $("vlm-compact-images");
  try { compactionSettings(images.value, model); images.setCustomValidity(""); }
  catch (error) { images.setCustomValidity(error.message); }
  modelState.vlmReady = selectableModel(model) && !!effort &&
    !images.disabled && images.validity.valid;
  $("check-selected-vlm-model").disabled = !model || !effort;
  $("vlm-status").textContent = selectionSummary(model, effort, images.value);
  updateQueue();
}

async function profileChanged(reset = true) {
  clearModelSelection("vlm", ui("Reading models from the policy service…"), "reading");
  const request = ++modelState.catalogRequest;
  const p = workspaceState.options.profiles.find((x) => x.id === $("profile").value);
  if (!p) { $("vlm-selection").hidden = true; return; }
  const matchedTask = policyState.policyOptions.task;
  $("profile-info").textContent = (matchedTask?.environment || p.environment) + " · MLLM";
  if (reset) {
    $("episodes").value = Math.min(p.episodes || 1, matchedTask?.layouts || Infinity);
    $("service-endpoint").value = p.service_endpoint || "";
    $("vlm-allow-give-up").checked = false;
    $("vlm-compact-images").value = workspaceState.options.default_image_threshold;
  }
  $("vlm-selection").hidden = false;
  updateQueue();
  try {
    const endpoint = $("service-endpoint").value.trim();
    await refreshConnectionChoices("vlm");
    if (request !== modelState.catalogRequest) return;
    if (!await ensureModelConnection("vlm") || request !== modelState.catalogRequest) return;
    const catalog = await api(`profiles/${p.id}/models?` + new URLSearchParams({...connectionSelection("vlm"), ...(endpoint ? {endpoint} : {})}));
    if (request !== modelState.catalogRequest) return;
    modelState.modelCatalog = catalog.models;
    runState.jobsKey = "";  // Evaluation labels in the run history use these model names.
    renderModelFamilies(modelState.modelCatalog);
    renderEvaluationModels(catalog.defaults?.model);
    effortChoices();
    $("check-vlm-model").disabled = false;
  } catch (e) {
    if (request === modelState.catalogRequest) clearModelSelection("vlm", e.message, "unavailable");
  }
}

async function refreshOptions() {
  const first = !("default_image_threshold" in workspaceState.options);
  workspaceState.options = await api("options");
  // The server's default fills both image thresholds once; later values are the user's.
  if (first) $("vlm-compact-images").value = $("benchmark-compact-images").value = workspaceState.options.default_image_threshold;
  for (const id of ["welcome-name", "project-title", "bundle-title"]) $(id).maxLength = workspaceState.options.max_title_chars;
  const previousTask = $("task").value;
  const privateOptions = Array.from($("task").options).filter(o => o.value.startsWith("project:") || o.dataset.project === workspaceState.project && o.value.startsWith("runtime:"));
  $("task").replaceChildren();
  choice($("task"), "", ui("Select a saved task or catalog version"));
  workspaceState.options.catalog.forEach((t) =>
    choice($("task"), "fixed:" + t.version, ui("Catalog · {version}", {version: t.version})),
  );
  privateOptions.forEach(o => $("task").append(o));
  if (previousTask) $("task").value = previousTask;
  await refreshPolicySelection();
}

function setupModels() {
  $("vlm-family").onchange = () => {
    modelState.catalogRequest++;
    renderEvaluationModels($("vlm-model").value);
    effortChoices();
  };
  $("scene-model").onchange = () => sceneEfforts($("scene-effort").value);
  $("scene-effort").onchange = () => sceneEfforts($("scene-effort").value);
  $("check-scene-model").onclick = () => verifySceneModel($("scene-model").value, $("scene-effort").value);
  $("vlm-model").onchange = () => { modelState.catalogRequest++; effortChoices(); };
  $("vlm-effort").onchange = () => { modelState.catalogRequest++; updateEvaluationSelection(); };
  $("vlm-compact-images").oninput = updateEvaluationSelection;
  $("check-selected-vlm-model").onclick = () => verifyEvaluationModel($("vlm-model").value, $("vlm-effort").value);
  $("check-vlm-model").onclick = () => verifyEvaluationModel(
    $("vlm-custom-model").value.trim(), $("vlm-custom-effort").value.trim(), true);
}

async function verifyEvaluationModel(model, effort, entered = false) {
  const profile = $("profile").value;
  // An entered check without an ID says what is missing, as on the batch form.
  if (entered && !model) { $("vlm-status").textContent = ui("Enter a Model ID first"); return; }
  if (!model || !profile) return;
  const request = ++modelState.catalogRequest;
  modelState.vlmReady = false;
  updateQueue();
  $("vlm-status").textContent = ui("Checking the selected model… the first check of a client release takes a few minutes");
  const endpoint = $("service-endpoint").value.trim();
  try {
    const existing = modelState.modelCatalog.find(item => item.model === model);
    const compaction = compactionSettings($("vlm-compact-images").value, existing);
    // A listed model keeps its catalogue family; an entered ID uses the chosen family, else the connection's.
    const family = existing?.model_family || (entered ? $("vlm-family").value : "");
    const catalog = await api(`profiles/${profile}/models?` + new URLSearchParams({
      ...connectionSelection("vlm"), ...compaction, model, ...(effort ? {effort} : {}),
      ...(family ? {model_family: family} : {}), ...(endpoint ? {endpoint} : {}),
    }), undefined, "GET", VERIFY_READ);
    if (request !== modelState.catalogRequest) return;
    const selected = checkedModel(catalog, model);
    modelState.modelCatalog = mergeCheckedModel(modelState.modelCatalog, selected);
    runState.jobsKey = "";
    const activeFamily = $("vlm-family").value;
    renderModelFamilies(modelState.modelCatalog,
      !activeFamily || activeFamily === selected.model_family ? activeFamily : selected.model_family);
    renderEvaluationModels(selected.model);
    if (!selectableModel(selected)) {
      // Keep the model listed with its mark; it cannot run camera observations.
      $("vlm-model").value = selected.model;
    }
    effortChoices(effort || undefined);
  } catch (error) {
    if (request === modelState.catalogRequest) {
      updateEvaluationSelection();
      $("vlm-status").textContent = error.message;
    }
  }
}

export { changeAccount, clearModelSelection, loadSceneModels, profileChanged, refreshOptions, selectBuildModel, setupModels };
