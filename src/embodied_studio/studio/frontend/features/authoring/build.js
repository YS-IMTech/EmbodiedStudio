import { api } from "../../core/api.js";
import { $, notice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { refreshRuns, selectSubmittedJob } from "../../core/runs.js";
import { authoringState, lifecycleStore, modelState, workspaceState } from "../../core/state.js";
import { setStage, updateQueue } from "../../core/workflow.js";
import { qualityReviewOverride, refinementOverride } from "./review-options.js";
import { connectionSelection } from "../settings/connections.js";

function setupAuthoring() {
  $("task-package-file").addEventListener("change", updateQueue);
  $("task-package-source").addEventListener("input", updateQueue);
  $("scene-resume").addEventListener("change", updateQueue);
  $("authoring-form").onsubmit = async (event) => {
    event.preventDefault();
    const requestedProject = workspaceState.project;
    try {
      const current = workspaceState.jobs.find((j) => j.id === workspaceState.selected);
      const recovered = lifecycleStore.lifecycleState?.active_draft;
      const resume = $("scene-resume").checked && current?.request?.task_request &&
        (!recovered || current.created_at >= recovered.created_at) ? current?.result?.id : null;
      if (!resume && !recovered?.portable_task_input) {
        throw new Error(ui("Upload a Task Input ZIP to start a build."));
      }
      const body = {...connectionSelection("scene"), prompt: $("scene-prompt").value,
        model: $("scene-model").value, effort: $("scene-effort").value};
      if (resume) body.resume = resume;
      if (current?.result?.status !== "needs_user") {
        body.task_selection = null;
        Object.assign(body, refinementOverride());
        Object.assign(body, qualityReviewOverride(current));
      }
      const job = await api(`projects/${requestedProject}/authoring`, body);
      if (requestedProject !== workspaceState.project) return;
      selectSubmittedJob(job);
      $("scene-resume").checked = false;
      await refreshRuns(); notice(ui("Build queued. You can close this page while it runs."));
    } catch (e) { notice(e); }
  };
  $("task-package-form").onsubmit = async (event) => {
    event.preventDefault();
    if (authoringState.packageSubmitting) return;
    const requestedProject = workspaceState.project;
    authoringState.packageSubmitting = true; updateQueue();
    try {
      if (!requestedProject || !modelState.sceneReady) throw new Error(ui("Select a project, model and Thinking effort."));
      const file = $("task-package-file").files[0];
      const source = $("task-package-source").value.trim();
      if (!!file === !!source) throw new Error(ui("Choose a ZIP upload or a server directory."));
      const body = {model: $("scene-model").value, effort: $("scene-effort").value, ...connectionSelection("scene")};
      Object.assign(body, refinementOverride());
      Object.assign(body, qualityReviewOverride());
      if (file) {
        const limit = workspaceState.options.authoring.max_archive_bytes;
        if (file.size > limit) throw new Error(ui("Use a task ZIP under {size} MiB.", {size: limit / 2 ** 20}));
        body.archive = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result.split(",")[1]);
          reader.onerror = () => reject(new Error(ui("Could not read the task ZIP.")));
          reader.readAsDataURL(file);
        });
      } else body.source = source;
      notice(ui("Retaining and validating the task package…"));
      const endpoint = `projects/${requestedProject}/task-requests`;
      const job = await api(endpoint, body);
      if (requestedProject !== workspaceState.project) return;
      selectSubmittedJob(job);
      $("task-package-file").value = "";
      $("intake-details").open = false;
      setStage("build", false);
      await refreshRuns();
      notice(ui("Task package retained and build queued. Rules remain pending review."));
    } catch (error) { notice(error); }
    finally { authoringState.packageSubmitting = false; updateQueue(); }
  };
}

export { setupAuthoring };
