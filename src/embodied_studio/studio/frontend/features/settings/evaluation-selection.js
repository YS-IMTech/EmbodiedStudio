import { choice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { workspaceState } from "../../core/state.js";

// A verification qualifies the installed client on the model host; the first one of a client release takes minutes.
// The read outlasts the model service's own wait for it (QUALIFICATION_WAIT, 900 s).
export const VERIFY_READ = {readTimeout: 960000};

export function compactionSettings(images, model) {
  const options = model?.compaction_options;
  if (options?.images === false) {
    throw new Error(ui("The selected route cannot use an image compaction threshold."));
  }
  const raw = String(images ?? "").trim();
  const native = raw === "" || raw === "null";
  const threshold = native ? null : Number(raw);
  // Any positive count is accepted; above the model's image limit, the session compacts at that limit.
  if (!native && (!/^\d+$/.test(raw) || !Number.isSafeInteger(threshold) || threshold < (options?.min_images ?? 1))) {
    throw new Error(ui("Enter a whole number of images, or leave it blank for native compaction."));
  }
  return {image_threshold: threshold};
}


export function thinkingChoices(select, model, preferred) {
  select.replaceChildren();
  choice(select, "", ui("Choose a Thinking effort"));
  for (const effort of model?.efforts || []) {
    choice(select, effort, effort === "default" ? ui("Model default") : effort);
  }
  select.disabled = !(model?.efforts?.length);
  const requested = preferred === undefined ? model?.default_effort : preferred;
  select.value = model?.efforts?.includes(requested) ? requested : "";
}

export function compactionInputs(images, model) {
  const options = model?.compaction_options;
  images.disabled = options?.images === false;
  images.min = String(options?.min_images ?? 1);
  images.removeAttribute("max");
}

export function modelStatus(model, effort) {
  if (!model) return "unverified";
  const status = model.validation_status;
  if (status === "verified") {
    return !effort || model.verified_efforts.includes(effort) ? "verified" : "unverified";
  }
  if (status === "no_image_input" || model.image_input === false) return "no_image_input";
  return "unverified";
}

// A model has one of three statuses on its connection, named by the server. Only "no_image_input" cannot be selected.
export function statusText(status) {
  return ui(workspaceState.options.model_statuses[status]);
}

export function selectableModel(model) {
  return !!model && modelStatus(model) !== "no_image_input";
}

// Bedrock offers one model under several IDs: the model itself and its inference profiles (us., global., ...).
function routeScope(model) {
  const prefix = workspaceState.options.region_prefixes.find(item => model.startsWith(item));
  return prefix ? prefix.slice(0, -1).toUpperCase() : ui("In region");
}

// Rows that share a display name are told apart by their route scope.
function modelName(row, rows) {
  const name = row.display_name || row.model;
  const shared = rows && rows.filter(other => (other.display_name || other.model) === name).length > 1;
  return shared ? `${name} · ${routeScope(row.model)}` : name;
}

function modelOptionLabel(model, rows) {
  return modelName(model, rows) + " · " + statusText(modelStatus(model));
}

// What an empty model field says: its list is being read, cannot be shown (the line below says why)
// or waits for an account.
export function modelListText(list) {
  return ui(list === "reading" ? "Reading models…" : list === "unavailable" ? "Model list unavailable" : "Connect an account first");
}

export function modelOptions(select, rows) {
  select.replaceChildren();
  for (const row of rows) {
    choice(select, row.model, modelOptionLabel(row, rows));
    const option = select.children[select.children.length - 1];
    if (!option) continue;
    // Summaries show the model's name; the option text also carries its status.
    option.dataset.name = modelName(row, rows);
    if (!selectableModel(row)) option.disabled = true;
  }
}

export function preferredModel(rows, preferred) {
  const selectable = rows.filter(selectableModel);
  return selectable.some(row => row.model === preferred) ? preferred : selectable[0]?.model || "";
}

// Where a route's image limits come from.
const CAPACITY_SOURCES = {
  connection: "set on the connection",
  chatgpt: "ChatGPT's limit",
  measured: "measured on this connection",
  refused: "shown by a refusal",
};

// A limit in words: its value and, when known, where it comes from and whether the route took at least that much.
// The texts: the value alone, with its source, and with its source when the route took at least that much.
function limitText(source, atLeast, [plain, sourced, sourcedAtLeast], values) {
  const named = CAPACITY_SOURCES[source];
  if (!named) return ui(plain, values);
  return ui(atLeast ? sourcedAtLeast : sourced, {...values, source: ui(named)});
}

// The status line of a selection; checkButton names the panel's button that qualifies it.
export function selectionSummary(model, effort, images, checkButton = "Verify model") {
  if (!model) return ui("Select an available model.");
  const options = model.compaction_options;
  const cap = model.image_capacity;
  const max = options?.max_images ?? cap;
  const status = modelStatus(model, effort);
  const parts = [statusText(status)];
  if (status === "no_image_input") {
    if (model.validation_detail) parts.push(model.validation_detail);
    return parts.join(" · ");
  }
  parts.push(Number.isInteger(cap)
    ? limitText(model.image_capacity_source, model.image_capacity_at_least, [
      "Image capacity {cap}", "Image capacity {cap} ({source})", "Image capacity {cap} ({source}), at least",
    ], {cap})
    : ui("No known image limit"));
  if (Number.isInteger(model.image_bytes_limit)) {
    const size = (model.image_bytes_limit / 1048576).toFixed(1);
    parts.push(limitText(model.image_bytes_limit_source, model.image_bytes_limit_at_least, [
      "Image bytes {size} MiB", "Image bytes {size} MiB ({source})", "Image bytes {size} MiB ({source}), at least",
    ], {size}));
  }
  if (status === "verified" && model.qualified_client) {
    parts.push(ui("Qualified with {client}", {client: `${model.qualified_client.name} ${model.qualified_client.version}`}));
  }
  if (options?.images === false) parts.push(ui("Image threshold unavailable"));
  else if (Number.isInteger(max)) parts.push(ui("Larger thresholds compact at {max} images; blank or null for native compaction", {max}));
  if (status === "unverified") {
    parts.push(ui("{button} qualifies the installed client with it; the first run does otherwise", {button: ui(checkButton)}));
  }
  if (model.validation_detail) parts.push(model.validation_detail);
  if (!effort && !model.default_effort) {
    parts.push(ui("This model has no default Thinking effort. Choose one it supports."));
  }
  if (options?.images !== false && Number.isInteger(max) && Number(images) > max) {
    parts.push(ui("{images} is above the {max}-image limit; compaction happens at {max}.", {images, max}));
  }
  return parts.join(" · ");
}

export function checkedModel(catalog, requested) {
  const selected = catalog.models.find(row => row.model === requested)
    || catalog.models.find(row => row.model === catalog.defaults?.model);
  if (!selected) throw new Error(ui("The inference host did not return the selected model."));
  return selected;
}

// Replace one row after a verification; a model entered by ID joins the list.
export function mergeCheckedModel(rows, selected) {
  const current = rows.find(row => row.model === selected.model);
  return [...rows.filter(row => row.model !== selected.model), {...current, ...selected}];
}
