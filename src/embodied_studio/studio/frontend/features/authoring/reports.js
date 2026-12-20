import { api } from "../../core/api.js";
import { $, markdown, node, notice, uiNode } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { authorSelection, continuedJob, refreshRuns, selectSubmittedJob } from "../../core/runs.js";
import { authoringState } from "../../core/state.js";
import { qualityReportFromJob, qualityReviewPanel } from "./quality-review.js";

function renderBuildReports(job, events, artifacts, refinement, refinementStatus) {
    $("scene-reports").replaceChildren();
    const quality = qualityReportFromJob(job, events);
    if (quality) $("scene-reports").append(qualityReviewPanel(quality));
    if (refinement) {
      const panel = node("div");
      panel.append(node("strong", ui("Extra review rounds")));
      const earlyFinish = refinement.options?.allow_early_finish;
      panel.append(node("p", `${ui("Allow early finish")}: ${ui(earlyFinish === true ? "On" : earlyFinish === false ? "Off" : "Not recorded")} · ${ui(refinementStatus)}`));
      const decisions = node("details");
      decisions.append(node("summary", ui("Round decisions")));
      for (const event of refinement.events || []) {
        if (!Number.isInteger(event.round) && event.decision !== "finish") continue;
        const label = {keep: "Change kept", revert: "Change reverted", reviewed: "Reviewed unchanged", finish: "Finished early"}[event.decision] || event.decision;
        decisions.append(node("strong", `${Number.isInteger(event.round) ? ui("Round {n}", {n: event.round}) + " · " : ""}${ui(label)}`));
        decisions.append(markdown(event.comparison || event.reason || ""));
      }
      panel.append(decisions);
      $("scene-reports").append(panel);
    }
    const latestCheckpoint = [...events].reverse().find(
      (event) => event.kind === "progress.authoring_artifacts" && event.details?.completion,
    )?.details?.completion;
    const completion = job.result?.construction_completion || job.result?.completion || latestCheckpoint;
    for (const [id, decision] of Object.entries(completion?.requirement_decisions || {})) {
      const panel = node("div");
      const label = {
        satisfied: "Required outcome evidenced",
        unmet: "Inspect actual functional defect",
        insufficient_evidence: "Additional observation needed",
        configured_and_loaded: "Configured and loaded",
      }[decision.status] || decision.status;
      panel.append(node("strong", `${id} · ${ui(label)}`));
      if (decision.observation_stage) {
        panel.append(node("p", ui("Observation stage: {stage}", {stage: decision.observation_stage})));
      }
      if (decision.diagnostics?.length) {
        panel.append(node("p", ui("{count} diagnostic notices retained; these alone do not request a repair.",
          {count: decision.diagnostics.length})));
      }
      $("scene-reports").append(panel);
    }
    const runtimeChecks = job.result?.runtime_obligations;
    for (const item of completion?.pending_runtime_obligations || []) {
      const checked = runtimeChecks?.[item.id];
      const panel = node("div");
      panel.append(node("strong", `${item.id} · ${ui(checked?.status === "satisfied" ? "Runtime checked" : "Runtime check pending")}`));
      panel.append(node("p", ui("{description}. Checks: {checks}.", {description: item.description, checks: item.checks.join(", ")})));
      if (!checked) panel.append(node("p", ui("This runs after scene review and is not an appearance repair.")));
      $("scene-reports").append(panel);
    }
    if (job.result?.construction_readiness) {
      const panel = node("div");
      panel.append(node("strong", ui("Runtime, appearance, required interactions and reload evidence prepared")));
      panel.append(node("p", ui("Ready for task review. Policy success and optional robot operation validation are separate.")));
      $("scene-reports").append(panel);
    }
    const critic = completion?.independent_appearance_review;
    if (critic) {
      const panel = node("div");
      panel.append(node("strong", `${ui("Appearance Critic")} · ${critic.status.replaceAll("_", " ")}`));
      if (critic.status === "needs_classification") {
        panel.append(node("p", ui("Correct verification scope while retaining the user requirements and valid scene evidence.")));
      }
      panel.append(node("p", ui("{model} · {effort} · Independent read-only session",
        {model: critic.inference.model, effort: critic.inference.effort})));
      for (const item of critic.requirements) {
        panel.append(markdown(`${item.id} — ${item.status.replaceAll("_", " ")}: ${item.observation}`));
      }
      for (const note of critic.optional_notes) {
        panel.append(markdown(ui("Optional suggestion: {note}", {note})));
      }
      $("scene-reports").append(panel);
    }
    const question = job.result?.completion?.question;
    if (job.result?.status === "needs_user" && question && !continuedJob(job)) {
      $("decision-panel").hidden = false;
      const panel = node("div");
      panel.append(uiNode("h2", "Waiting for your decision"));
      panel.append(markdown(question.question));
      for (const option of question.options) {
        const button = node("button", option);
        button.type = "button";
        button.disabled = authoringState.decisionSubmitting === job.id;
        button.onclick = async () => {
          if (authoringState.decisionSubmitting === job.id) return;
          authoringState.decisionSubmitting = job.id;
          panel.querySelectorAll("button").forEach((b) => b.disabled = true);
          try {
            const next = await api(`projects/${job.project_id}/authoring`, {
              prompt: `Answer to the pending question: ${question.question}\nUser choice: ${option}`,
              resume: job.result.id, ...authorSelection(job.request.config),
            });
            selectSubmittedJob(next);
            await refreshRuns(); notice(ui("Decision received. The build will continue."));
          } catch (error) {
            authoringState.decisionSubmitting = null;
            // A run-history poll may have redrawn the panel (disabled) while the request was pending.
            for (const root of [panel, $("decision-panel")]) root.querySelectorAll("button").forEach((b) => b.disabled = false);
            notice(error);
          }
        };
        panel.append(button);
      }
      panel.append(node("p", ui("For a different answer, use the build prompt and select Continue selected scene conversation.")));
      $("decision-panel").replaceChildren(panel);
    }
    artifacts.filter((a) => a.kind === "report").forEach((item) => {
      if (item.available === false) {
        $("scene-reports").append(node("p", `${item.name}: ${item.unavailable_reason}`));
        return;
      }
      const link = node("a", ui(item.label));
      link.href = item.url; link.target = "_blank"; link.rel = "noopener";
      $("scene-reports").append(link);
    });
}

export { renderBuildReports };
