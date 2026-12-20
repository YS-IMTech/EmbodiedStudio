import { api } from "../../core/api.js";
import { $, choice, node, notice } from "../../core/dom.js";
import { docsPath, ui } from "../../core/i18n.js";
import { environmentState, policyState, uiState, workspaceState } from "../../core/state.js";
import { selectMatchedPolicy } from "../evaluation/policy.js";
import { openAccounts } from "./connections.js";
import { loadSceneModels, refreshOptions } from "./models.js";

function environmentDraftKey() { return JSON.stringify(environmentState.environmentDraft); }

function environmentButton(text, action, className = "") {
  const button = node("button", text, className);
  button.type = "button"; button.onclick = action;
  return button;
}

function environmentField(title, value, {readonly = false, placeholder = "", oninput} = {}) {
  const label = node("label", title), input = node("input");
  input.value = value || ""; input.readOnly = readonly; input.placeholder = placeholder;
  if (oninput) input.oninput = () => {oninput(input.value); environmentState.environmentReport = null;};
  label.append(input); return label;
}

function environmentLink(text, page) {
  const link = node("a", text); link.href = docsPath(page); link.target = "_blank";
  link.rel = "noopener"; return link;
}

let deviceRun = "", device = null, nextProbe = 0;

function renderEnvironmentSummary() {
  const container = $("environment-summary"); if (!container || !environmentState.environmentData) return;
  const data = environmentState.environmentData;
  const active = uiState.workflowStage === "evaluate" && workspaceState.jobs.find(job =>
    job.project_id === workspaceState.project && job.id === workspaceState.selected &&
    job.kind === "evaluation" && ["running", "cancel_requested"].includes(job.state));
  const id = active?.id || "";
  if (id !== deviceRun) { deviceRun = id; device = null; nextProbe = 0; }
  if (id && Date.now() >= nextProbe) {
    nextProbe = Date.now() + 15000;
    api(`jobs/${id}/runtime-device`).then(report => {
      if (deviceRun === id) { device = report.device; renderEnvironmentSummary(); }
    }).catch(() => { if (deviceRun === id) { device = null; renderEnvironmentSummary(); } });
  }
  const caption = device
    ? `${device.host} · GPU ${device.gpu} · ${device.name}`
    : ui("Waiting for the simulator to report its GPU");
  const defaultGpuDetected = data.gpus?.some(gpu => gpu.id === data.settings?.sim_gpu);
  const hasRuntime = data.authoring?.sim_python || data.profiles?.some(profile => profile.sim_python && profile.endpoint);
  const needsSetup = !data.configured && !(defaultGpuDetected && hasRuntime);
  const key = JSON.stringify([uiState.uiLanguage, id, id ? caption : needsSetup]);
  if (container.dataset.summaryKey === key) return;
  container.dataset.summaryKey = key;
  container.replaceChildren();
  if (id) {
    container.hidden = false;
    const text = node("div");
    text.append(node("strong", ui("Evaluation host")), node("span", caption));
    container.append(text, environmentButton(ui("Environment"), () => openEnvironment()));
    return;
  }
  container.hidden = !needsSetup;
  if (!needsSetup) return;
  const text = node("div");
  text.append(node("strong", ui("Set up the runtime")),
    node("span", ui("Choose a simulation host and connect the model services.")));
  container.append(text, environmentButton(ui("Open environment settings"), () => openEnvironment()));
}

async function refreshEnvironmentSummary() {
  environmentState.environmentData = await api("environment");
  renderEnvironmentSummary();
}

async function openEnvironment(step = 0) {
  const dialog = $("environment-dialog");
  if (!dialog.open) dialog.showModal();
  $("environment-content").replaceChildren(node("p", ui("Reading server configuration…")));
  const generation = ++environmentState.environmentGeneration;
  try {
    const [data, services] = await Promise.all([api("environment"), api("policy-services")]);
    if (generation !== environmentState.environmentGeneration || !dialog.open) return;
    environmentState.environmentData = data;
    policyState.policyServiceDirectory = services;
    environmentState.environmentDraft = structuredClone(data.settings);
    environmentState.environmentReport = data.last_check;
    environmentState.environmentStep = step; environmentState.environmentBusy = false;
    renderEnvironment(); renderEnvironmentSummary();
  } catch (error) {
    $("environment-content").replaceChildren(node("p", error.message, "account-error"));
  }
}

function renderEnvironment() {
  if (!environmentState.environmentData || !environmentState.environmentDraft || !$("environment-dialog").open) return;
  const container = $("environment-content"); container.replaceChildren();
  $("environment-title").textContent = ui("Environment");
  const steps = [[ui("Runtime")], [ui("Policy services")], [ui("Check & save")]];
  const navigation = node("nav", undefined, "environment-steps");
  navigation.setAttribute("aria-label", ui("Environment setup steps"));
  steps.forEach(([name], i) => {
    const button = environmentButton(name, () => {environmentState.environmentStep = i; renderEnvironment();});
    button.setAttribute("aria-current", i === environmentState.environmentStep ? "step" : "false");
    button.disabled = environmentState.environmentBusy; navigation.append(button);
  });
  container.append(navigation);
  const content = node("section", undefined, "environment-pane"); container.append(content);
  if (environmentState.environmentStep === 0) {
    content.append(node("p", ui("This is the server running Studio and your simulations."), "environment-lead"));
    const host = node("div", undefined, "environment-host");
    host.append(node("span", ui("Current server")), node("strong", environmentState.environmentData.host.name),
      node("small", environmentState.environmentData.host.system));
    content.append(host);
    const label = node("label", ui("Simulation GPU")), select = node("select");
    select.id = "environment-gpu";
    environmentState.environmentData.gpus.forEach(g => choice(select, g.id, `GPU ${g.id} · ${g.name}`));
    if (!environmentState.environmentData.gpus.some(g => g.id === environmentState.environmentDraft.sim_gpu))
      choice(select, environmentState.environmentDraft.sim_gpu, `GPU ${environmentState.environmentDraft.sim_gpu} · ` + ui("not detected"));
    select.value = environmentState.environmentDraft.sim_gpu;
    select.onchange = () => {environmentState.environmentDraft.sim_gpu = select.value; environmentState.environmentReport = null;};
    label.append(select); content.append(label);
    content.append(environmentField(ui("Projects are saved here"),
      environmentState.environmentData.host.project_directory, {readonly: true}));
    content.append(environmentField(ui("Results directory · optional"),
      environmentState.environmentDraft.results_root, {placeholder: ui("Keep each policy's configured directory"),
        oninput: value => {environmentState.environmentDraft.results_root = value;}}));
    content.append(node("p", ui("Paths refer to this server. Existing projects and results are not moved."), "muted small"));
    const details = node("details"), summary = node("summary", ui("Installed tools & directories"));
    details.append(summary);
    const authoring = environmentState.environmentData.authoring;
    const info = {Studio: environmentState.environmentData.host.code_directory,
      ...(authoring ? {
        [ui("Simulator Python")]: authoring.sim_python, Blender: authoring.blender,
        ...Object.fromEntries(authoring.agents.map(agent => [ui("Agent runtime") + " · " + agent.runtime,
          agent.executable || ui("Not found")])),
      } : {}), ...Object.fromEntries(environmentState.environmentData.profiles.map(p => [p.title + " · " + ui("results"), p.results_root || ui("Default")]))};
    for (const [name, value] of Object.entries(info)) {
      const row = node("div", undefined, "environment-path"); row.append(node("span", name), node("code", value)); details.append(row);
    }
    content.append(details, environmentLink(ui("Installation guide ↗"), "installation.html"));
  } else if (environmentState.environmentStep === 1) {
    content.append(node("p", ui("Connect services already started on this server or another machine."), "environment-lead"));
    for (const profile of environmentState.environmentData.profiles) {
      const card = node("section", undefined, "environment-service");
      card.append(node("h3", profile.title));
      const clients = workspaceState.options.model_families.map(family =>
        ui("{family} through {client}", {family: family.name, client: family.client}));
      card.append(node("p", ui("Each model family runs through its own native client: {clients}. Choose a connection and model on Evaluate.",
        {clients: clients.join(ui("clause|, "))}), "muted small"));
      card.append(environmentField(ui("Service address"), environmentState.environmentDraft.service_endpoints[profile.id], {
        placeholder: "ws://host:port", oninput: value => {environmentState.environmentDraft.service_endpoints[profile.id] = value.trim();},
      }));
      content.append(card);
    }
    renderServiceRegistration(content);
    content.append(node("p", ui("127.0.0.1 means the Studio server, not your browser's computer. SSH login details do not go here."), "muted small"));
    content.append(environmentLink(ui("Connect a separate policy server ↗"), "cli.html#models-serve"));
  } else {
    content.append(node("p", ui("Check software, directories and connections from the simulation server."), "environment-lead"));
    const summary = node("div", undefined, "environment-review");
    summary.append(node("span", `${environmentState.environmentData.host.name} · GPU ${environmentState.environmentDraft.sim_gpu}`));
    const profiles = environmentState.environmentData.profiles;
    // The model service shows its display name; with several policy profiles each row also names its profile.
    const serviceName = profile => profiles.length > 1
      ? ui("Model service ({profile})", {profile: profile.title}) : ui("Model service");
    for (const profile of profiles)
      summary.append(node("span", `${serviceName(profile)} · ${environmentState.environmentDraft.service_endpoints[profile.id]}`));
    content.append(summary);
    const check = environmentButton(environmentState.environmentBusy ? ui("Checking…") : ui("Check setup"),
      checkEnvironment, "primary");
    check.disabled = environmentState.environmentBusy; content.append(check);
    const results = node("div", undefined, "environment-checks"); results.setAttribute("aria-live", "polite");
    if (environmentState.environmentReport) {
      for (const check of environmentState.environmentReport.checks) {
        const row = node("div", undefined, "environment-check");
        const service = check.scope === "service_connection" && profiles.find(profile => check.id === "service-" + profile.id);
        row.append(node("span", check.status === "passed" ? "✓" : "!"),
          node("strong", service ? serviceName(service) : ui(check.label)),
          node("span", check.status === "passed" ? ui("Passed") : ui("wizard|Needs attention")));
        const detail = node("details"); detail.append(node("summary", ui("Details")), node("p", check.detail));
        row.append(detail); results.append(row);
      }
      results.append(node("p", ui("Checked: ") + new Date(environmentState.environmentReport.checked_at).toLocaleString(), "muted small"));
    } else results.append(node("p", ui("Not checked for these settings yet."), "muted small"));
    content.append(results, node("p", ui("These checks do not run a task or call a model. Sign in next, then choose your build and evaluation models."), "muted small"));
  }
  const footer = node("div", undefined, "environment-footer");
  if (environmentState.environmentStep > 0) footer.append(environmentButton(ui("wizard|Back"), () => {environmentState.environmentStep--; renderEnvironment();}));
  if (environmentState.environmentStep < 2) footer.append(environmentButton(ui("Continue →"), () => {environmentState.environmentStep++; renderEnvironment();}, "primary"));
  else {
    const save = environmentButton(environmentState.environmentReport?.status === "passed" ?
      ui("Save & continue to Accounts →") : ui("Save settings"), saveEnvironment, "primary");
    save.disabled = environmentState.environmentBusy; footer.append(save);
  }
  for (const button of footer.querySelectorAll("button")) if (environmentState.environmentBusy) button.disabled = true;
  container.append(footer, node("p", ui("Saved settings apply to new runs. Existing runs retain their original configuration."), "muted small environment-footnote"));
}

async function checkEnvironment() {
  environmentState.environmentBusy = true; renderEnvironment();
  const generation = environmentState.environmentGeneration, key = environmentDraftKey();
  try {
    const result = await api("environment/check", {settings: structuredClone(environmentState.environmentDraft)});
    if (generation === environmentState.environmentGeneration && key === environmentDraftKey()) environmentState.environmentReport = result;
  } catch (error) {notice(error);}
  finally {if (generation === environmentState.environmentGeneration) {environmentState.environmentBusy = false; renderEnvironment();}}
}

async function saveEnvironment() {
  environmentState.environmentBusy = true; renderEnvironment();
  try {
    environmentState.environmentData = await api("environment", {revision: environmentState.environmentData.revision, settings: environmentState.environmentDraft});
    environmentState.environmentReport = environmentState.environmentData.last_check;
    renderEnvironmentSummary();
    await refreshOptions();
    // The Build form reads its model list behind the dialog and shows its own progress.
    loadSceneModels().catch(notice);
    if (environmentState.environmentReport?.status === "passed") {
      $("environment-dialog").close();
      notice(ui("Environment saved. Select accounts and models independently in Build and Evaluate."));
      openAccounts(workspaceState.options.authoring ? "scene" : "vlm");
    } else notice(ui("Settings saved. Check this setup and resolve the items that need attention."));
  } catch (error) {notice(error);}
  finally {environmentState.environmentBusy = false; renderEnvironment();}
}

function setupEnvironment() {
    $("open-environment").onclick = () => openEnvironment();
    $("close-environment").onclick = () => $("environment-dialog").close();
    $("environment-dialog").addEventListener("close", () => {environmentState.environmentGeneration++;});
    document.querySelectorAll("[data-open-environment]").forEach(button => {
      button.onclick = () => openEnvironment(Number(button.dataset.openEnvironment || 0));
    });
    refreshEnvironmentSummary().catch(error => {
      $("environment-summary").replaceChildren(node("p", error.message, "account-error"),
        environmentButton(ui("Retry environment"), () => openEnvironment()));
    });
}

function configurePolicyService(strategy) {
  policyState.pendingServiceStrategy = strategy;
  openEnvironment(1);
}

function renderServiceRegistration(content) {
  if (!policyState.policyServiceDirectory) return;
  const details = node("details", undefined, "policy-service-add");
  details.open = !!policyState.pendingServiceStrategy;
  details.append(node("summary", ui("Add a policy service")));
  const box = node("div", undefined, "policy-service-fields");
  const label = node("label", ui("Policy")), select = node("select");
  select.id = "register-policy-strategy";
  for (const strategy of policyState.policyServiceDirectory.strategies)
    choice(select, strategy.id, ui(strategy.title));
  if (policyState.pendingServiceStrategy) select.value = policyState.pendingServiceStrategy;
  label.append(select); box.append(label);
  const address = node("input"); address.id = "register-policy-endpoint"; address.placeholder = "ws://host:port";
  const addressLabel = node("label", ui("Running model service")); addressLabel.append(address);
  box.append(addressLabel, node("p", ui("Start the model service with embodied-studio models serve, then add its address here. Existing runs retain their configuration."), "muted small"));
  const error = node("p", "", "account-error"), save = node("button", ui("Add service"), "primary");
  save.type = "button";
  save.onclick = async () => {
    save.disabled = true; error.textContent = "";
    try {
      const response = await api("policy-services", {revision: policyState.policyServiceDirectory.revision,
        strategy: select.value, endpoint: address.value.trim()});
      const draft = environmentState.environmentDraft;
      policyState.policyServiceDirectory = response;
      environmentState.environmentData = await api("environment");
      environmentState.environmentDraft = {...environmentState.environmentData.settings, ...draft, service_endpoints: {
        ...environmentState.environmentData.settings.service_endpoints, ...draft.service_endpoints}};
      environmentState.environmentReport = null; policyState.pendingServiceStrategy = "";
      await refreshOptions();
      if (policyState.policyChoices.has(response.created_id)) {
        $("profile").value = response.created_id; selectMatchedPolicy().catch(notice);
      }
      renderEnvironment();
      notice(ui("Service added. Return to Evaluate to check its connection."));
    } catch (problem) {error.textContent = problem.message; save.disabled = false;}
  };
  box.append(error, save); details.append(box); content.append(details);
}

export { configurePolicyService, openEnvironment, renderEnvironment, renderEnvironmentSummary, setupEnvironment };
