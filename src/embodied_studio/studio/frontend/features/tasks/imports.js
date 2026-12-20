import { api } from "../../core/api.js";
import { $, node, notice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { importState, lifecycleStore, workspaceState } from "../../core/state.js";
import { refreshProjects, selectProject } from "../projects/projects.js";

// Bytes [start, end) of a file as the base64 text an upload chunk carries.
async function chunkData(file, start, end) {
  const bytes = new Uint8Array(await file.slice(start, end).arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(binary);
}

async function selectLifecycleProject(id, stage = "task") {
  await refreshProjects();
  await selectProject(id, stage, true);
  if (workspaceState.projectLoadError) throw workspaceState.projectLoadError;
  if (workspaceState.project !== id || lifecycleStore.lifecycleProject !== id)
    throw new Error(ui("Project selection changed. Open the imported project again."));
}

function showImportSuccess(result) {
  if (result.status !== "imported" || !result.project?.id || !result.task?.version || !result.draft?.version)
    throw new Error(ui("The server has not confirmed this import."));
  importState.bundleImportResult = result;
  // Keep the completion receipt until acknowledged, including across refresh.
  localStorage.setItem("studio-bundle-import-result", JSON.stringify(result));
  localStorage.removeItem("studio-bundle-import");
  $("bundle-import-form").hidden = true;
  $("bundle-import-result").hidden = false;
  $("bundle-dialog-title").textContent = ui("Import complete");
  $("bundle-result-project").textContent = result.project.title;
  $("bundle-result-task").textContent = `${result.task.id} @ ${result.task.version}`;
  $("bundle-result-draft").textContent = `${result.draft.id} @ ${result.draft.version}`;
  $("bundle-result-message").textContent = ui("The task and its scene assets are in a new project as an editable draft of the next version. Review and save the draft to evaluate it.");
  const matching = result.compatibility?.runtime === "compatible";
  $("bundle-result-compatibility").hidden = matching;
  $("bundle-result-compatibility").textContent = matching ? "" : ui("Import succeeded, but this installation does not match the task's required runtime. View the task for compatibility details before evaluating.");
  // An import is a draft; only a saved version can be evaluated.
  $("bundle-result-evaluate").disabled = true;
  $("bundle-result-status").textContent = "";
  if (!$("bundle-dialog").open) $("bundle-dialog").showModal();
}

function dismissBundleDialog() {
  if (importState.importActionBusy) return;
  importState.importPaused = true;
  if (importState.bundleImportResult) {
    importState.bundleImportResult = null;
    localStorage.removeItem("studio-bundle-import-result");
  }
  $("bundle-dialog").close();
}

// Open the imported draft's project: its task ("View task") or its build stage ("Continue editing").
async function openImportedTask(stage) {
  if (!importState.bundleImportResult || importState.importActionBusy) return;
  const result = importState.bundleImportResult;
  importState.importActionBusy = true;
  for (const id of ["bundle-result-view", "bundle-result-edit", "close-bundle-dialog"]) $(id).disabled = true;
  $("bundle-result-status").textContent = ui("Opening the imported project…");
  try {
    await selectLifecycleProject(result.project.id, stage);
    importState.importActionBusy = false;
    dismissBundleDialog();
  } catch (error) {
    // Publication already succeeded. A navigation failure must never suggest reimporting.
    $("bundle-result-status").textContent = ui("Import is saved. Could not open it: ") + error.message;
  } finally {
    importState.importActionBusy = false;
    for (const id of ["bundle-result-view", "bundle-result-edit", "close-bundle-dialog"]) $(id).disabled = false;
  }
}

function setupBundleImport() {
  const header = $("new-project-main").parentElement;
  // English here; the static text registry translates it with the page.
  const open = node("button", "Import Full ZIP");
  open.id = "import-complete-task";
  open.onclick = () => {
      const completed = JSON.parse(localStorage.getItem("studio-bundle-import-result") || "null");
      if (completed) { showImportSuccess(completed); return; }
      $("bundle-dialog").showModal();
      if (importState.importBusy) return;
      $("bundle-import-form").hidden = false; $("bundle-import-result").hidden = true;
      $("bundle-import-progress").hidden = false;
      $("bundle-dialog-title").textContent = ui("Import Full ZIP");
      $("start-bundle-import").textContent = ui("Import / resume");
      $("bundle-import-status").classList.remove("lifecycle-warning");
      const retained = JSON.parse(localStorage.getItem("studio-bundle-import") || "null");
      if (retained) $("bundle-title").value = retained.title;
      else {
        $("bundle-title").value = ""; $("bundle-file").value = "";
        $("bundle-import-progress").value = 0;
      }
      $("bundle-import-status").textContent = ui("Import a downloaded Full ZIP into a new project. It opens as an editable draft of the next version.");
    };
  header.append(open);
  $("close-bundle-dialog").onclick = dismissBundleDialog;
  $("bundle-dialog").addEventListener("cancel", event => {
      event.preventDefault(); dismissBundleDialog();
    });
  $("bundle-result-view").onclick = () => openImportedTask("task");
  $("bundle-result-edit").onclick = () => openImportedTask("build");
  $("pause-bundle-import").onclick = () => { importState.importPaused = true; };
  $("cancel-bundle-import").onclick = async () => {
      importState.importPaused = true;
      if (importState.importBusy) return;
      const saved = JSON.parse(localStorage.getItem("studio-bundle-import") || "null");
      if (saved) {
        try { await api(`bundle-imports/${saved.id}`, {}, "DELETE"); }
        catch (error) { notice(error); return; }
      }
      localStorage.removeItem("studio-bundle-import");
      $("bundle-import-status").textContent = ui("Upload discarded.");
      $("bundle-import-progress").value = 0;
    };
  $("bundle-import-form").onsubmit = async event => {
      event.preventDefault();
      if (importState.importBusy) return;
      const file = $("bundle-file").files[0];
      if (!file) return;
      importState.importBusy = true; importState.importPaused = false;
      $("start-bundle-import").disabled = true; $("cancel-bundle-import").disabled = true;
      $("bundle-file").disabled = true; $("bundle-title").disabled = true;
      $("bundle-import-progress").hidden = false;
      $("bundle-import-status").classList.remove("lifecycle-warning");
      $("bundle-import-status").textContent = ui("Checking the selected ZIP…");
      try {
        const retained = JSON.parse(localStorage.getItem("studio-bundle-import") || "null");
        let state;
        if (retained && retained.name === file.name && retained.size === file.size) {
          state = await api(`bundle-imports/${retained.id}`);
          if (state.offset > 0) {
            // Re-sending the retained tail lets the server compare it with the bytes it holds.
            const start = Math.max(0, state.offset - state.chunk_bytes);
            state = await api(`bundle-imports/${state.id}`, {offset: start, data: await chunkData(file, start, state.offset)});
          }
        } else {
          if (retained) throw new Error(ui("A different upload is pending. Resume its ZIP or discard it first."));
          state = await api("bundle-imports", {name: file.name, size: file.size, title: $("bundle-title").value});
          localStorage.setItem("studio-bundle-import", JSON.stringify(state));
        }
        while (state.offset < file.size && !importState.importPaused) {
          const data = await chunkData(file, state.offset, state.offset + state.chunk_bytes);
          state = await api(`bundle-imports/${state.id}`, {offset: state.offset, data});
          $("bundle-import-progress").value = state.offset / file.size;
          $("bundle-import-status").textContent = ui("Uploading ") + Math.round(state.offset / file.size * 100) + "%";
        }
        if (importState.importPaused) {
          $("bundle-import-status").textContent = ui("Paused. Select the same file to resume, even after refresh."); return;
        }
        $("bundle-import-progress").removeAttribute("value");
        $("pause-bundle-import").disabled = true;
        $("bundle-import-status").textContent = ui("Upload complete. Verifying files and restoring the project…");
        const result = await api(`bundle-imports/${state.id}/finish`, {});
        showImportSuccess(result);
        refreshProjects().catch(() => {}); // Completion feedback is independent of navigation.
      } catch (error) {
        $("bundle-dialog-title").textContent = ui("Import not completed");
        $("bundle-import-progress").hidden = true;
        $("bundle-import-status").classList.add("lifecycle-warning");
        $("bundle-import-status").textContent = error.message;
        $("start-bundle-import").textContent = ui("Retry import");
      } finally {
        importState.importBusy = false;
        for (const id of ["start-bundle-import", "cancel-bundle-import", "pause-bundle-import", "bundle-file", "bundle-title"])
          $(id).disabled = false;
      }
    };
  const completed = JSON.parse(localStorage.getItem("studio-bundle-import-result") || "null");
  if (completed) showImportSuccess(completed);
}

export { setupBundleImport };
