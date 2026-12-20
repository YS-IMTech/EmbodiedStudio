import { api } from "../../core/api.js";
import { $, choice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { activeStates } from "../../core/runs.js";
import { reviewOptionsState, workspaceState } from "../../core/state.js";
import { updateQueue } from "../../core/workflow.js";

function qualityReviewValues() {
  const {defaults, physical_validation_modes: modes, limits: {quality: limits}} = reviewOptionsState.options;
  const value = {
    enabled: $("quality-enabled").checked,
    max_repair_rounds: $("quality-rounds").value.trim() === "" ? null : Number($("quality-rounds").value),
    max_seconds: Number($("quality-seconds").value),
    physical_validation: $("quality-physical").value,
    physical_checks: ($("quality-physical-checks").value || "").split("\n").map(s => s.trim()).filter(Boolean),
    max_validation_rounds: Number($("quality-validation-rounds").value || defaults.max_validation_rounds),
  };
  if ((value.max_repair_rounds !== null &&
      (!Number.isSafeInteger(value.max_repair_rounds) || value.max_repair_rounds < limits.min_repair_rounds)) ||
      !Number.isSafeInteger(value.max_seconds) || value.max_seconds < limits.min_seconds) {
    throw new Error(ui("Use whole numbers: at least {rounds} repair rounds and {seconds} s of review time.",
      {rounds: limits.min_repair_rounds, seconds: limits.min_seconds}));
  }
  if (value.physical_validation !== "custom") value.physical_checks = [];
  if (!modes.includes(value.physical_validation) ||
      (value.physical_validation === "custom" && !value.physical_checks.length) ||
      value.physical_checks.length > limits.checks || value.physical_checks.some(s => s.length > limits.check_chars) ||
      new Set(value.physical_checks).size !== value.physical_checks.length ||
      !Number.isSafeInteger(value.max_validation_rounds) || value.max_validation_rounds < limits.min_validation_rounds) {
    throw new Error(ui("Choose a validation mode and distinct custom checks; use at least {rounds} validation rounds.",
      {rounds: limits.min_validation_rounds}));
  }
  return value;
}

function qualityReviewOverride(job) {
  // A clarification continues the existing cycle. It is not a new budget.
  if (job?.result?.status === "needs_user" ||
      job?.result?.quality_review?.status === "awaiting_user") return {};
  const seconds = $("workflow-seconds").value.trim();
  const max_seconds = seconds === "" ? null : Number(seconds);
  if (max_seconds !== null && (!Number.isFinite(max_seconds) || max_seconds <= 0))
    throw new Error(ui("Total build time must be positive."));
  return {quality_review: qualityReviewValues(), workflow:{
    appearance_critic:$("workflow-appearance").checked,
    author_self_review:$("workflow-self-review").checked, max_seconds}};
}

function syncQualityOptions(job) {
  const options = reviewOptionsState.options;
  if (!options) return;
  const author = job?.kind === "authoring" && job.project_id === workspaceState.project ? job : null;
  const key = `${workspaceState.project || ""}:${author?.id || "new"}`;
  if (reviewOptionsState.qualityForm.key !== key) {
    reviewOptionsState.qualityForm = {key};
    const value = {...options.defaults, ...(author?.request?.quality_review ||
      author?.result?.quality_review?.options || {})};
    const workflow = {...options.workflow_defaults, ...(author?.request?.workflow || {})};
    $("workflow-appearance").checked = workflow.appearance_critic;
    $("workflow-self-review").checked = workflow.author_self_review;
    $("workflow-seconds").value = workflow.max_seconds ?? "";
    $("quality-enabled").checked = value.enabled;
    $("quality-rounds").value = value.max_repair_rounds === null ? "" : String(value.max_repair_rounds);
    $("quality-seconds").value = String(value.max_seconds);
    $("quality-physical").value = value.physical_validation;
    $("quality-physical-checks").value = (value.physical_checks || []).join("\n");
    $("quality-validation-rounds").value = String(value.max_validation_rounds);
  }
  const pending = author?.result?.status === "needs_user" ||
    author?.result?.quality_review?.status === "awaiting_user";
  const running = !!author && activeStates.includes(author.state);
  $("quality-physical-custom").hidden = $("quality-physical").value !== "custom";
  for (const id of ["workflow-appearance", "workflow-self-review", "workflow-seconds"]) $(id).disabled = !!(pending || running);
  $("quality-enabled").disabled = !!(pending || running);
  $("quality-fields").disabled = !!(pending || running || !$("quality-enabled").checked);
  $("quality-options-status").textContent = pending
    ? ui("Answer the pending question first. The existing budget and completed rounds stay unchanged.")
    : running ? ui("This run keeps its submitted settings.")
    : ui("Applies to the next build or edit. The optional total build time covers all stages.");
}

function setupQualityReview() {
    for (const id of ["workflow-appearance", "workflow-self-review", "workflow-seconds", "quality-enabled", "quality-rounds", "quality-seconds", "quality-physical", "quality-physical-checks", "quality-validation-rounds"]) {
      $(id).onchange = () => {
        syncQualityOptions(workspaceState.jobs.find(job => job.id === workspaceState.selected));
      };
    }
    // The server owns every default and limit, so Build waits for them.
    return api("authoring/review-options").then(options => {
      reviewOptionsState.options = options;
      const [lowest, highest] = options.limits.refinement.rounds;
      for (let rounds = lowest; rounds <= highest; rounds++) choice($("refinement-rounds"), rounds, rounds);
      [$("refinement-seconds").min, $("refinement-seconds").max] = options.limits.refinement.seconds;
      const job = workspaceState.jobs.find(item => item.id === workspaceState.selected);
      syncQualityOptions(job); syncRefinement(job); updateQueue();
    }).catch(() => {
      $("quality-options-status").textContent = ui("Review defaults could not be refreshed; settings are validated on submit.");
    });
}

function refinementValues() {
  const limits = reviewOptionsState.options.limits.refinement;
  const [lowest, highest] = limits.rounds, [shortest, longest] = limits.seconds;
  const value = {
    rounds: Number($("refinement-rounds").value),
    max_seconds: Number($("refinement-seconds").value),
    allow_early_finish: $("refinement-early-finish").checked,
    focus: $("refinement-focus").value.split("\n").map(s=>s.trim()).filter(Boolean),
  };
  if (!Number.isInteger(value.rounds) || value.rounds<lowest || value.rounds>highest ||
      !Number.isInteger(value.max_seconds) || value.max_seconds<shortest || value.max_seconds>longest ||
      value.focus.length>limits.focus || value.focus.some(s=>s.length>limits.focus_chars))
    throw new Error(ui("Use {lowest}–{highest} rounds, {shortest}–{longest} seconds and up to {focus} focus items of up to {focus_chars} characters.",
      {lowest, highest, shortest, longest, focus: limits.focus, focus_chars: limits.focus_chars}));
  return value;
}

function refinementOverride() {
  return $("refinement-override").checked ? {appearance_refinement: refinementValues()} : {};
}

function showRefinementValues(value) {
  const defaults = reviewOptionsState.options.refinement_defaults;
  $("refinement-rounds").value = String(value?.rounds ?? defaults.rounds);
  $("refinement-seconds").value = String(value?.max_seconds ?? defaults.max_seconds);
  $("refinement-early-finish").checked = value?.allow_early_finish ?? defaults.allow_early_finish;
  $("refinement-focus").value = (value?.focus ?? defaults.focus).join("\n");
}

function syncRefinement(job, artifacts) {
  if (!reviewOptionsState.options) return;
  const author = job?.kind==="authoring" && job.project_id===workspaceState.project ? job : null;
  const key = `${workspaceState.project || ""}:${author?.id || "new"}`;
  if (key!==reviewOptionsState.refinementForm.key) {
    reviewOptionsState.refinementForm = {key, inherited:null};
    $("refinement-override").checked = false;
    showRefinementValues(null);
  }
  const inherited = author?.request?.appearance_refinement || author?.result?.appearance_options ||
    artifacts?.find(item=>item.kind==="appearance_settings")?.options ||
    artifacts?.filter(item=>item.kind==="appearance_refinement").at(-1)?.refinement?.options;
  if (inherited) reviewOptionsState.refinementForm.inherited = inherited;
  if (!$("refinement-override").checked) showRefinementValues(reviewOptionsState.refinementForm.inherited);
  const pending = author?.result?.status==="needs_user";
  const running = author && activeStates.includes(author.state);
  $("refinement-override").disabled = !!(pending || running);
  $("refinement-fields").disabled = !!(pending || running || !$("refinement-override").checked);
  $("refinement-help").textContent = ui(pending ?
    "Answer the pending question first. Its settings and completed rounds stay unchanged." : running ?
    "This run is in progress. Its review settings are fixed." :
    $("refinement-override").checked ?
    "Applies to the next build or scene edit. Existing runs keep their settings." :
    author ?
    "Using this run's settings. Check Customize to change them for the next scene edit." :
    "Uses the task package settings. Check Customize to set your own values.");
  $("refinement-summary").textContent = reviewOptionsState.refinementForm.inherited ?
    `${ui("Previous settings")}: ${reviewOptionsState.refinementForm.inherited.rounds} ${ui("rounds")} · ${reviewOptionsState.refinementForm.inherited.max_seconds} s` : "";
}

function setupRefinement() {
    $("refinement-override").onchange = () => syncRefinement(workspaceState.jobs.find(j=>j.id===workspaceState.selected));
}

export { qualityReviewOverride, refinementOverride, setupQualityReview, setupRefinement, syncQualityOptions, syncRefinement };
