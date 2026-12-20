import { $, node } from "../../core/dom.js";
import { formatNumber, ui } from "../../core/i18n.js";
import { policyState } from "../../core/state.js";
import { currentPolicyChoice } from "../evaluation/policy.js";

function budgetLimitText(limit, unit = "") {
  if (limit?.source === "task_unlimited") return ui("Unlimited");
  if (limit?.value == null) return limit?.source === "policy_profile"
    ? ui("From policy configuration") : ui("Not set");
  return formatNumber(limit.value) + (unit ? " " + unit : "");
}

function budgetSource(limit) {
  return ({task_unlimited:ui("Explicit task declaration"), task:ui("Task version"), policy_profile:ui("Policy configuration"),
    not_set:ui("No independent cap")})[limit?.source] || "";
}

function budgetRow(label, limit, unit = "", note = "") {
  const row = node("div", undefined, "budget-row"), words = node("div");
  words.append(node("span", label));
  if (note) words.append(node("small", note));
  const value = node("div", undefined, "budget-value");
  value.append(node("strong", budgetLimitText(limit, unit)), node("small", budgetSource(limit)));
  row.append(words, value); return row;
}

function budgetPolicyRows(limits) {
  return [
    budgetRow(ui("limit|Decision cycles"), limits.decision_cycles, ui("cycles")),
    budgetRow(ui("limit|Policy calls"), limits.policy_calls, ui("calls"),
      ui("Includes output repairs; transport retries are counted separately")),
    budgetRow(ui("Single motion duration"), limits.motion_seconds, ui("s")),
    budgetRow(ui("Total tokens"), limits.tokens),
  ];
}

function renderEvaluationBudget() {
  const panel = $("evaluation-execution-budget"); if (!panel) return;
  panel.replaceChildren(); panel.hidden = !policyState.policyOptions.task;
  if (!policyState.policyOptions.task) return;
  panel.append(node("h3", ui("Effective budget")));
  const selected = currentPolicyChoice();
  const budget = selected?.service?.execution_budget || selected?.strategy?.execution_budget;
  if (!budget) {
    panel.append(node("p", ui("Choose a policy to see its limits for this task version."), "budget-note")); return;
  }
  panel.append(node("p", `MLLM · ${budget.task.id} @ ${budget.task.version} · ` +
    ui("per episode"), "budget-intro"),
    budgetRow(ui("Executed actions"), budget.common.actions, ui("actions")),
    budgetRow(ui("Simulation time"), budget.common.simulation_seconds, ui("s")),
    ...(budget.common.wall_seconds?.value != null ? [budgetRow(ui("Episode wall guard"), budget.common.wall_seconds, ui("s"))] : []),
    ...budgetPolicyRows(budget.limits));
  panel.append(node("p", ui("Task limits take priority. This budget will be retained with the run."), "budget-note"));
}

function renderResultBudget(episode) {
  const panel = $("result-execution-budget"); if (!panel) return;
  panel.replaceChildren(); panel.hidden = !episode;
  if (!episode) return;
  panel.append(node("h3", ui("Budget usage · selected episode")));
  const budget = episode.execution_budget;
  const rows = [
    ["Executed actions", episode.actions, budget.common.actions],
    ["Simulation seconds", episode.simulation_seconds, budget.common.simulation_seconds],
    ...(budget.common.wall_seconds?.value != null ? [["Episode wall seconds", episode.wall_seconds, budget.common.wall_seconds]] : []),
    ["Decision cycles", episode.decision_cycles, budget.limits.decision_cycles],
    ["Policy calls", episode.policy_calls, budget.limits.policy_calls],
    ["Provider request attempts", episode.model_calls, budget.limits.request_attempts],
    ["Tokens", episode.tokens?.total, budget.limits.tokens],
  ];
  const table = node("div", undefined, "budget-usage-table");
  const header = node("div", undefined, "budget-usage-row budget-table-heading");
  header.append(node("span", ui("Metric")), node("span", ui("Used")),
    node("span", ui("Limit"))); table.append(header);
  for (const [label, used, limit] of rows) {
    const row = node("div", undefined, "budget-usage-row");
    const partialCalls = label === "Policy calls" && episode.policy_calls_status === "partial" && used != null;
    row.append(node("span", ui(label)), node("strong", (partialCalls ? "≥ " : "") + formatNumber(used)),
      node("span", budgetLimitText(limit))); table.append(row);
  }
  panel.append(table, node("p", ui("Limits come from this run's snapshot. Provider retries are separate from strategy calls; — means missing, and ≥ marks a retained partial counter."), "budget-note"));
}

export { renderEvaluationBudget, renderResultBudget };
