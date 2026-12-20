import { ui } from "../../core/i18n.js";

// Keep the native form controls and submit handlers as the source of truth.
export function setupEvaluationSummary(batch) {
  const get = id => document.getElementById(id);
  const form = get(batch ? "benchmark-form" : "evaluation-form");
  const task = get(batch ? "benchmark-tasks" : "task");
  const prefix = batch ? "benchmark-" : "vlm-";
  const model = get(prefix + "model");
  const effort = get(prefix + "effort");
  const images = get(prefix + "compact-images");
  const submit = get(batch ? "benchmark-run" : "queue");
  const toolbar = document.createElement("div");
  toolbar.className = "evaluation-actions";
  const inspector = document.createElement("div");
  inspector.id = batch ? "batch-settings" : "single-settings";
  const settings = document.createElement("button");
  settings.type = "button";
  settings.setAttribute("aria-controls", inspector.id);
  const overview = document.createElement("div");
  overview.className = "evaluation-summary";
  const fields = Array.from(form.children);
  inspector.append(...fields);
  toolbar.append(settings, submit);
  form.append(overview, toolbar, inspector);
  const target = document.createElement("div");
  const policy = document.createElement("div");
  overview.append(target, policy);
  const caption = document.createElement("small");
  const title = document.createElement("strong");
  target.append(caption, title);
  const filename = document.createElement("span");
  if (!batch) {
    target.append(filename, get("runtime-package-picker"));
  }
  const label = document.createElement("small");
  const name = document.createElement("strong");
  const meta = document.createElement("span");
  policy.append(label, name, meta);
  function update() {
    caption.textContent = batch ? "RoboCha-40" : ui("Task version");
    if (batch) {
      title.textContent = task.value.trim().toLowerCase() === "all" ? ui("All tasks") : task.value || ui("Select tasks");
    } else {
      const selected = task.selectedOptions[0];
      title.textContent = task.value ? selected?.dataset.taskVersion || selected?.textContent : ui("No task selected");
      filename.textContent = selected?.dataset.filename || "";
      filename.hidden = !filename.textContent;
      get("choose-runtime").textContent = filename.hidden ? ui("Choose local Runtime ZIP") : ui("Change ZIP");
    }
    label.textContent = ui("Policy model");
    const chosen = model.selectedOptions[0];
    name.textContent = chosen?.dataset.name || chosen?.textContent || ui("Select a model");
    const threshold = images.value.trim();
    meta.textContent = [effort.value, threshold && threshold.toLowerCase() !== "null" ?
      threshold + ui(" images") : ui("Native compaction")].filter(Boolean).join(" · ");
    settings.textContent = inspector.hidden ? ui("Evaluation settings") : ui("evaluation|Close settings");
    settings.setAttribute("aria-expanded", String(!inspector.hidden));
  }
  inspector.hidden = true;
  settings.onclick = () => { inspector.hidden = !inspector.hidden; update(); };
  form.addEventListener("invalid", () => { inspector.hidden = false; update(); }, true);
  form.addEventListener("input", update);
  form.addEventListener("change", update);
  const observer = new MutationObserver(update);
  for (const item of [task, model, effort]) observer.observe(item, {childList:true, subtree:true, characterData:true});
  observer.observe(document.documentElement, {attributes:true, attributeFilter:["lang"]});
  update();
}
