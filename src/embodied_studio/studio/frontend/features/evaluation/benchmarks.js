import { checkedModel, compactionInputs, compactionSettings, mergeCheckedModel, modelListText, modelOptions, preferredModel, selectableModel, selectionSummary, thinkingChoices, VERIFY_READ } from "../settings/evaluation-selection.js";
import { api } from "../../core/api.js";
import { choice } from "../../core/dom.js";
import { refreshRuns, selectSubmittedJob } from "../../core/runs.js";
import { ui } from "../../core/i18n.js";
import { workspaceState } from "../../core/state.js";

const get = id => document.getElementById("benchmark-" + id);
// What the panel last reported, so a language switch can render it again. inventoryList is "unavailable" when the
// installed tasks could not be read, and inventoryError is the reason that read gave.
let currentStatus = () => "", inventoryTasks = null, materialState = null, inventoryList = "", inventoryError = "";

function benchmarkSourceSummary(inventory) {
  const source = inventory.source?.source || ui("not configured");
  const revision = inventory.source?.revision || ui("not specified");
  return {
    configured: ui("Configured download source: {source} · Configured revision: {revision}", {source, revision}),
    installed: inventory.tasks?.length ? ui("Installed package provenance: original source is not recorded. The registry records package versions and file sizes.")
      : ui("Installed package provenance: no packages installed."),
  };
}

function renderBenchmarkPanel() {
  get("status").textContent = currentStatus();
  // A task list that cannot be read says so, as the model lists do; the reason shows below the form.
  if (inventoryList === "unavailable") get("inventory").textContent = ui("Task list unavailable");
  else if (inventoryTasks) get("inventory").textContent = ui("{installed}/{expected} Runtime tasks · {state}: {tasks}", {
    installed: inventoryTasks.length, expected: materialState.expected_runtime_count,
    state: ui(materialState.complete ? "RoboCha-40 ready" : "Incomplete"),
    tasks: inventoryTasks.map(item => item.id).join(ui("list|, ")),
  });
  const summary = materialState && benchmarkSourceSummary(materialState);
  get("release").textContent = summary ? summary.configured : "";
  get("provenance").textContent = summary ? summary.installed : "";
}

// The installed tasks as read, or null with the error when they could not be read. A list read again clears the
// reason the failed read left below the form, but not a message shown since.
function showInventory(inventory, error) {
  if (inventory && inventoryList === "unavailable" && currentStatus() === inventoryError) currentStatus = () => "";
  materialState = inventory;
  inventoryTasks = inventory ? inventory.tasks.filter(item => item.profile === "runtime") : null;
  inventoryList = inventory ? "" : "unavailable";
  inventoryError = inventory ? "" : error.message;
  renderBenchmarkPanel();
}

function setupBenchmarks() {
    const panel = document.createElement("section");
    panel.className = "benchmark-panel model-card";
    panel.id = "benchmark-panel";
    panel.innerHTML = `
      <h2>RoboCha-40 Benchmark</h2>
      <p class="muted small">Download all Runtime packages first. Full packages are optional for editing. Each task keeps its own execution budget.</p>
      <label for="benchmark-root">Installation directory</label>
      <input id="benchmark-root" placeholder="Default installation directory">
      <details><summary>Install packages</summary>
        <label for="benchmark-source">Collection URL or local source directory</label>
        <input id="benchmark-source">
        <button type="button" id="benchmark-install">Download all Runtime packages</button>
        <button type="button" id="benchmark-install-full">Download Full packages for selected IDs</button>
        <p id="benchmark-release" class="muted small"></p>
      </details>
      <button type="button" id="benchmark-refresh">Refresh tasks and services</button>
      <p id="benchmark-inventory" class="muted small" role="status"></p>
      <p id="benchmark-provenance" class="muted small"></p>
      <form id="benchmark-form">
        <label for="benchmark-tasks">Tasks</label>
        <input id="benchmark-tasks" value="all" placeholder="all or R01,D01,R02" required>
        <label for="benchmark-profile">Evaluated model service profile</label>
        <select id="benchmark-profile" required></select>
        <div id="benchmark-vlm">
          <label for="benchmark-connection">Connection</label>
          <select id="benchmark-connection"></select>
          <label for="benchmark-family">Model family</label>
          <select id="benchmark-family"></select>
          <label for="benchmark-model">Evaluated model</label>
          <select id="benchmark-model"></select>
          <label for="benchmark-effort">Thinking effort</label>
          <select id="benchmark-effort"></select>
          <p id="benchmark-model-status" class="muted small" role="status"></p>
          <details class="run-options">
            <summary>Check another model</summary>
            <label for="benchmark-custom-model">Full Model ID</label>
            <input id="benchmark-custom-model" autocomplete="off">
            <label for="benchmark-custom-effort">Thinking to verify</label>
            <input id="benchmark-custom-effort" placeholder="e.g. high" autocomplete="off">
            <button type="button" id="benchmark-check-custom">Check Model ID</button>
          </details>
          <button type="button" id="benchmark-check-model">Check selected model</button>

            <label for="benchmark-compact-images">Image threshold</label>
            <input id="benchmark-compact-images" type="text" inputmode="numeric" placeholder="null">
        </div>
        <label for="benchmark-output">Results directory (optional)</label>
        <input id="benchmark-output" placeholder="Use the profile default">
        <button type="submit" id="benchmark-run">Queue selected tasks</button>
      </form>
      <p id="benchmark-status" role="status"></p>`;
    const stage = document.getElementById("evaluate-stage");
    const single = stage.querySelector(".evaluation-grid");
    const modes = stage.querySelectorAll("[data-evaluation-mode]");
    stage.append(panel);
    // The panel reads its tasks and services the first time it is shown; Refresh reads them again.
    let opened = false;
    function showEvaluationMode(mode) {
      const isBatch = mode === "batch";
      panel.hidden = !isBatch;
      single.hidden = isBatch;
      modes.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.evaluationMode === mode)));
      if (isBatch && !opened) { opened = true; refresh().catch(error => status(error.message)); }
    }
    modes.forEach(button => button.onclick = () => showEvaluationMode(button.dataset.evaluationMode));
    showEvaluationMode("single");
    let profiles = [], connections = [], models = [], generation = 0, pending = false, submission = null;
    // The check buttons wait while the model list is read or a check runs.
    let reading = false, checks = 0;
    const checkButtons = () => { get("check-model").disabled = get("check-custom").disabled = reading || checks > 0; };
    // The packages installed under the chosen directory, or under the default one.
    const installed = root => api("benchmarks?" + new URLSearchParams(root ? {root} : {}));
    const status = message => {
      currentStatus = typeof message === "function" ? message : () => message;
      get("status").textContent = currentStatus();
    };
    function updateSelection() {
      const selected = models.find(item => item.model === get("model").value);
      get("model-status").textContent = selectionSummary(
        selected, get("effort").value, get("compact-images").value, "Check selected model",
      );
    }

    function familyModels(preferred) {
      const rows = models.filter(row => row.model_family === get("family").value);
      // Every model the connection lists, with its status; only "No image input" cannot be chosen.
      modelOptions(get("model"), rows);
      get("model").disabled = !rows.length;
      get("model").value = preferredModel(rows, preferred);
    }
    function refreshFamilies(preferred) {
      const families = [...new Set(models.map(row => row.model_family))];
      const name = key => workspaceState.options.model_families.find(family => family.id === key)?.name || key;
      get("family").replaceChildren();
      for (const family of families) choice(get("family"), family, name(family));
      get("family").disabled = !families.length;
      get("family").value = models.find(item => item.model === preferred)?.model_family || families[0] || "";
      familyModels(preferred);
    }
    get("family").onchange = () => { familyModels(); effort(); };
    function effort(preferred) {
      const selected = models.find(item => item.model === get("model").value);
      thinkingChoices(get("effort"), selected, preferred);
      compactionInputs(get("compact-images"), selected);
      updateSelection();
    }
    // An empty model list says why, as on the single-task form: it is being read, cannot be shown (the line
    // below says why) or waits for an account. While it is read, a check would replace it.
    function emptyModels(list, message) {
      for (const field of [get("model"), get("effort")]) {
        field.replaceChildren(); choice(field, "", modelListText(list)); field.disabled = true;
      }
      reading = list === "reading";
      checkButtons();
      get("model-status").textContent = message;
    }

    async function loadModels(token = generation) {
      const profile = profiles.find(item => item.id === get("profile").value);
      models = []; refreshFamilies(); effort();
      get("custom-model").value = "";
      get("custom-effort").value = "";
      if (!profile) return;
      const connection = connections.find(item => item.id === get("connection").value);
      if (!connection || connection.enabled === false) return emptyModels("account", ui("Select an enabled connection"));
      emptyModels("reading", ui("Reading models from the policy service…"));
      try {
        const query = new URLSearchParams({connection: connection.id, provider: connection.provider});
        const response = await api(`profiles/${profile.id}/models?${query}`);
        if (token !== generation) return;
        models = response.models;
        refreshFamilies(response.defaults?.model);
        effort();
        reading = false;
        checkButtons();
      } catch (error) {
        if (token === generation) emptyModels("unavailable", error.message);
      }
    }

    async function checkModel(manual) {
      const token = ++generation;
      checks++;
      try {
        const profile = profiles.find(item => item.id === get("profile").value);
        const connection = connections.find(item => item.id === get("connection").value);
        const model = manual ? get("custom-model").value.trim() : get("model").value;
        const preferred = manual ? get("custom-effort").value.trim() : get("effort").value;
        if (manual && !model) throw new Error(ui("Enter a Model ID first"));
        if (!profile || !connection || !model) throw new Error(ui("Select a connection and model"));
        const existing = models.find(item => item.model === model);
        const compaction = compactionSettings(get("compact-images").value, existing);
        const query = new URLSearchParams({connection: connection.id, provider: connection.provider, model, ...compaction});
        if (preferred) query.set("effort", preferred);
        // A listed model keeps its catalogue family; for an entered ID the connection determines it
        // (enter family/ID, e.g. claude/ID, to name another).
        if (existing?.model_family) query.set("model_family", existing.model_family);
        get("model-status").textContent = ui("Checking the selected model… the first check of a client release takes a few minutes");
        checkButtons();
        const response = await api(`profiles/${profile.id}/models?${query}`, undefined, "GET", VERIFY_READ);
        if (token !== generation) return;
        const selected = checkedModel(response, model);
        models = mergeCheckedModel(models, selected);
        refreshFamilies(selected.model);
        if (!selectableModel(selected)) get("model").value = selected.model;
        get("custom-model").value = "";
        get("custom-effort").value = "";
        effort(preferred || undefined);
      } catch (error) {
        if (token === generation) get("model-status").textContent = error.message;
      } finally {
        checks--;
        checkButtons();
      }
    }
    async function loadConnections() {
      const token = ++generation;
      const profile = profiles.find(item => item.id === get("profile").value);
      get("vlm").hidden = !profile;
      connections = []; models = [];
      if (!profile) return loadModels(token);
      emptyModels("reading", ui("Reading models from the policy service…"));
      try {
        const response = await api("connections?" + new URLSearchParams({profile: profile.id}));
        if (token !== generation) return;
        connections = response.connections;
      } catch (error) {
        if (token === generation) emptyModels("unavailable", error.message);
        return;
      }
      get("connection").replaceChildren();
      for (const item of connections.filter(item => item.enabled !== false)) choice(get("connection"), item.id, item.label);
      await loadModels(token);
    }
    // The configured services, then the chosen one's connections and models. Each failure shows under the model
    // fields; the task list's own failures show below the form.
    async function loadServices() {
      const token = ++generation;
      emptyModels("reading", ui("Reading models from the policy service…"));
      try {
        profiles = (await api("options")).profiles;
      } catch (error) {
        if (token === generation) emptyModels("unavailable", error.message);
        return;
      }
      if (token !== generation) return;
      get("profile").replaceChildren();
      for (const item of profiles) choice(get("profile"), item.id, item.title);
      await loadConnections();
    }
    async function refresh() {
      const root = get("root").value.trim();
      const services = loadServices();
      let inventory;
      try { inventory = await installed(root); } catch (error) { showInventory(null, error); throw error; }
      showInventory(inventory);
      get("source").placeholder = inventory.source?.source || "";
      await services;
    }
    get("refresh").onclick = () => refresh().catch(error => status(error.message));
    get("profile").onchange = () => loadConnections();
    get("connection").onchange = () => loadModels(++generation);
    get("model").onchange = () => { generation++; effort(); };
    get("effort").onchange = () => { generation++; updateSelection(); };
    get("compact-images").oninput = updateSelection;
    get("check-model").onclick = () => checkModel(false);
    get("check-custom").onclick = () => checkModel(true);
    async function install(profile) {
      get("install").disabled = true; get("install-full").disabled = true;
      status(() => ui("Downloading and verifying packages…"));
      const root = get("root").value.trim();
      const progress = setInterval(async () => {
        try { showInventory(await installed(root)); } catch (_) { /* The final request reports installation errors. */ }
      }, 3000);
      try {
        const source = get("source").value.trim();
        await api("benchmarks/install", {...(source ? {source} : {}),
          ...(root ? {root} : {}), tasks: profile === "runtime" ? "all" : get("tasks").value.trim(), profile});
        await refresh(); status(() => ui("Packages verified and installed"));
      } catch (error) { status(error.message); }
      finally { clearInterval(progress); get("install").disabled = false; get("install-full").disabled = false; }
    }
    get("install").onclick = () => install("runtime");
    get("install-full").onclick = () => install("full");
    get("form").onsubmit = async event => {
      event.preventDefault();
      if (pending) return;
      pending = true; get("run").disabled = true;
      try {
        const selectedProject = workspaceState.project;
        if (!selectedProject) throw new Error(ui("Create or select a project first"));
        const profile = profiles.find(item => item.id === get("profile").value);
        if (!profile) throw new Error(ui("Select a configured service"));
        const root = get("root").value.trim(), output = get("output").value.trim();
        const body = {profile: profile.id, tasks: get("tasks").value.trim(), episodes: 1,
          verify_service: true, ...(root ? {tasks_root: root} : {}), ...(output ? {results_root: output} : {})};
        const connection = connections.find(item => item.id === get("connection").value);
        if (!connection || !get("model").value || !get("effort").value)
          throw new Error(ui("Select a connection, model and effort"));
        const chosen = models.find(item => item.model === get("model").value);
        if (!selectableModel(chosen))
          throw new Error(chosen?.validation_detail || ui("Select a model that accepts image input"));
        Object.assign(body, {vlm_connection: connection.id, vlm_provider: connection.provider,
          vlm_model: get("model").value, vlm_effort: get("effort").value, vlm_model_family: chosen.model_family,
          vlm_compaction: compactionSettings(get("compact-images").value, chosen)});
        const signature = JSON.stringify([selectedProject, body]);
        if (submission?.signature !== signature) submission = {signature, id: crypto.randomUUID()};
        body.batch_id = submission.id;
        status(() => ui("Validating selected packages and service…"));
        const response = await api(`projects/${selectedProject}/benchmark-evaluations`, body);
        submission = null;
        status(() => ui("{count} tasks queued", {count: response.jobs.length}));
        if (workspaceState.project === selectedProject) {
          if (response.jobs.length) selectSubmittedJob(response.jobs[0]);
          await refreshRuns();
        }
      } catch (error) { status(error.message); }
      finally { pending = false; get("run").disabled = false; }
    };
}

export { renderBenchmarkPanel, setupBenchmarks };
