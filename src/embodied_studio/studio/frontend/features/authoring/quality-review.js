import { $, markdown, node } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { taskStateStore, workspaceState } from "../../core/state.js";

function qualityReportFromJob(job, events = []) {
  if (job?.kind !== "authoring" || job.project_id !== workspaceState.project) return null;
  if (job.result?.quality_review) return job.result.quality_review;
  const event = [...events].reverse().find(item =>
    item.kind?.replace(/^progress\./, "").startsWith("task_quality_") &&
    item.details?.quality_review);
  return event?.details.quality_review || null;
}

function qualityReportForReview(review) {
  if (!review) return null;
  const saved = review.quality_review;
  if (saved?.selected_review_id === review.id && saved.selected_task_digest === review.task.digest) return saved;
  const reports = workspaceState.jobs.filter(job => job.project_id === workspaceState.project && job.kind === "authoring")
    .sort((a, b) => (b.updated_at || b.created_at || 0) - (a.updated_at || a.created_at || 0))
    .map(job => job.result?.quality_review);
  return reports.find(report => report?.selected_review_id === review.id &&
    typeof report.selected_task_digest === "string" && report.selected_task_digest.length > 0 &&
    report.selected_task_digest === review.task.digest) || null;
}

function qualityPhaseLabel(report) {
  const labels = {
    not_requested: "Independent review not requested",
    completed_with_warnings: "Task build completed · deliverable with warnings",
    needs_repair: "Confirmed implementation defects",
    not_verified: "Basic review completed · physical proof not requested",
    validation_pending: "Selected verification incomplete",
    evidence_pending: "Existing evidence awaiting delivery",
    review_incomplete: "Review incomplete",
    validating: "Collecting selected verification evidence",
    supplementing_evidence: "Supplying existing evidence to the critic",
    passed: "Task review completed",
    platform_blocked: "Basic evaluation contract blocked",
    basic_checks_only: "Basic checks · no completed quality review",
    returned_qualified: "Qualified version returned · review findings retained",
    awaiting_user: "Waiting for your decision",
    reviewing: "Reviewing the qualified version",
    repairing: "Repairing a separate candidate",
  };
  return ui(labels[report?.status] || "Task quality review");
}

function qualityStopLabel(reason) {
  const labels = {
    physical_validation_not_requested: "Optional physical proof was not requested; no repair was assigned.",
    validation_round_limit: "Selected verification allowance reached; missing proof remains explicit.",
    evidence_delivery_limit: "Evidence delivery allowance reached; existing originals remain unread.",
    platform_review_unresolved: "Platform evidence resolution or targeted review is incomplete; no author repair was assigned.",
    time_limit: "Review time budget reached",
    quality_passed: "No unresolved findings in this review",
    interrupted_cycle: "Interrupted attempt retained; qualified version returned",
    quality_review_error: "Review could not finish; qualified version returned",
    user_stopped: "Stopped at your request; qualified version retained",
    human_question: "Your decision is needed before further repair",
    repair_round_limit: "Repair-round limit reached",
    author_admission_failed: "Author could not start; qualified version retained",
  };
  return reason ? (labels[reason] ? ui(labels[reason]) : String(reason).replaceAll("_", " ")) : "";
}

// A finding's first line is its title; the rest of its text shows when it is opened.
function findingText(item, text) {
  const [title, ...rest] = String(text).split("\n");
  item.append(markdown(title, "summary"));
  if (rest.join("\n").trim()) item.append(markdown(rest.join("\n")));
}

function qualityReviewPanel(report, {review = null} = {}) {
  const panel = node("section");
  panel.setAttribute?.("aria-label", ui("Task quality review"));
  panel.append(node("h3", qualityPhaseLabel(report)));
  const deliverableWarnings = report.status === "completed_with_warnings" && report.delivery_status === "deliverable";
  const warningIds = new Set(deliverableWarnings ? (report.warnings || []).map(w => w.finding_id) : []);
  if (deliverableWarnings) panel.append(node("p", ui("Basic checks passed. Unconfirmed concerns are retained as warnings and do not block delivery. This is not a claim that every quality concern has been resolved.")));
  const options = report.options || {};
  const sections = report.delivery_sections;
  if (sections) {
    panel.append(node("h4", ui("Basic runtime and interfaces")));
    panel.append(node("p", sections.basic?.status === "passed" && !sections.basic_defects?.length
      ? ui("Passed for the bound version. This does not require a policy to solve the task.")
      : ui("The current basic contract is incomplete or invalidated. Inspect retained evidence.")));
    for (const check of sections.basic?.checks || []) panel.append(node("p",
      `${checkLabel(check)}: ` +
      `${check.status === "passed" ? ui("Passed") : ui("Needs attention")}` +
      `${check.error ? " · " + check.error : ""}`, "small"));
    panel.append(node("h4", ui("Task capability and quality")));
    panel.append(node("p", report.status === "basic_checks_only"
      ? ui("No completed independent task review is available; no task-quality verdict is implied.")
      : ui("{count} unresolved task findings; physical unknowns remain explicit.", {count: sections.task_warnings?.length || 0})));
    panel.append(node("h4", ui("Platform delivery and basic defects")));
    panel.append(node("p", ui("{gaps} evidence-delivery gaps; {defects} basic defects. These are not ordinary task-capability warnings.",
      {gaps: sections.platform_pending?.length || 0, defects: sections.basic_defects?.length || 0})));
  }
  const elapsed = Number.isFinite(report.elapsed_seconds) ? Math.round(report.elapsed_seconds) : "—";
  panel.append(node("p",
    `${ui("Repair rounds")}: ${report.repair_rounds ?? "—"} / ${options.max_repair_rounds ?? "—"} · ` +
    `${ui("Elapsed review time")}: ${elapsed} / ${options.max_seconds ?? "—"} s`, "muted small"));
  if (report.evidence_supplements !== undefined) panel.append(node("p",
    `${ui("Platform evidence supplements")}: ${report.evidence_supplements} / ` +
    `${options.max_evidence_supplements === null
      ? ui("No count limit") : options.max_evidence_supplements ?? "—"} · ` +
    ui("Counts toward the same elapsed-time limit and API-token totals; does not consume author repair rounds."), "muted small"));
  if (report.delivery?.status === "pending") panel.append(node("p", ui("Some existing evidence has not reached a completed critic call. These gaps remain with the platform.")));
  if (report.review_summary) {
    const summary = report.review_summary;
    const labels = {
      no_confirmed_defects: "No confirmed defects",
      defects_found: "summary|Confirmed defects",
      inconclusive: "Inconclusive",
      not_verified: "Not verified",
      validation_pending: "Selected validation pending",
      verified_selected_scope: "Verified within selected scope",
      defect_found: "Confirmed physical defect",
    };
    const label = value => labels[value] ? ui(labels[value]) : value;
    panel.append(node("p", `${ui("Implementation review")}: ${label(summary.implementation)} · ` +
      `${ui("Physical verification")}: ${label(summary.physical_validation)}`));
    panel.append(node("p", `${ui("Validation rounds")}: ${report.validation_rounds ?? 0} / ${options.max_validation_rounds ?? "—"}`));
  }
  if (report.stop_reason) panel.append(node("p", deliverableWarnings
    ? ui("Automatic investigation has ended; the remaining concerns and next steps are retained below.")
    : qualityStopLabel(report.stop_reason)));
  if (report.round_outcomes?.length) {
    panel.append(node("h4", ui("Repair and independent recheck outcomes")));
    for (const round of report.round_outcomes) {
      const item = node("details");
      const closed = round.resolved_findings || [];
      item.append(node("summary",
        `${ui("repair|Round {n}", {n: round.round})} · ${ui("Independently confirmed fixes")}: ${closed.length}`));
      item.append(node("p", `${ui("Assigned issues")}: ${(round.assigned_findings || []).join(", ") || "—"}`));
      item.append(node("p", `${ui("Confirmed resolved")}: ${closed.join(", ") || "—"}`));
      item.append(node("p", `${ui("Still unconfirmed")}: ${(round.unconfirmed_assigned_findings || []).join(", ") || "—"}`));
      item.append(node("p", `${ui("New findings")}: ${(round.new_findings || []).join(", ") || "—"}`));
      item.append(node("p", `${ui("Previously known, still open")}: ${(round.persisted_findings || []).join(", ") || "—"}`));
      if (round.reclassified_findings?.length) item.append(node("p",
        `${ui("Responsibility or evidence classification changed")}: ${round.reclassified_findings.join(", ")}`));
      if (round.rejection) item.append(node("p", String(round.rejection)));
      item.append(node("p", ui("This is the historical outcome for that candidate; current unresolved issues remain listed below."), "muted small"));
      panel.append(item);
    }
  }
  if (report.selected_review_id) {
    panel.append(node("p",
      report.fallback
        ? ui("Automatic improvement ended without a final quality pass. The returned version passed basic runtime checks; remaining findings are shown below.")
        : ui("This report applies only to the selected task version.")));
    const identity = node("details");
    identity.append(node("summary", ui("Version identity")),
      node("p", `${ui("First qualified review")}: ${report.baseline_review_id || "—"}`),
      node("p", `${ui("Returned review")}: ${report.selected_review_id}`));
    panel.append(identity);
  }
  const exclusions = (report.resolved_findings || []).filter(row => row.recheck?.investigation?.outcome === "ruled_out");
  if (exclusions.length) {
    panel.append(node("h4", ui("Claims excluded by existing evidence")));
    for (const row of exclusions) {
      const item = node("details");
      findingText(item, row.prior?.observation || row.recheck.id);
      item.append(markdown(row.recheck.investigation.conclusion));
      for (const checked of row.recheck.investigation.checked || [])
        item.append(markdown(`${checked.claim} · ${(checked.evidence || []).join(", ")}`));
      panel.append(item);
    }
  }
  const findings = Array.isArray(report.findings) ? report.findings : [];
  if (findings.length) {
    panel.append(node("h4", deliverableWarnings
      ? ui("Warnings retained with delivery")
      : ui("Unresolved issues in this version")));
    for (const finding of findings) {
      const item = node("details");
      findingText(item, finding.observation || finding.id || ui("Review finding"));
      const warning = warningIds.has(finding.id);
      if (finding.domain || finding.status)
        item.append(node("p", [finding.domain, warning ? ui("warning") : finding.status].filter(Boolean).join(" · "), "muted small"));
      const triage = {
        platform_evidence_delivery: "Platform: supply existing originals and recheck this finding",
        implementation_defect: "Implementation defect: retained author repairs an isolated candidate and runs affected checks",
      };
      const uncertainty = report.review_summary?.finding_uncertainties?.[finding.id];
      if (!warning && !uncertainty && triage[finding.triage]) item.append(node("p", ui(triage[finding.triage])));
      if (finding.requirement_source) item.append(node("p",
        `${ui("Requirement source")}: ${finding.requirement_source}`));
      if (finding.requirement_quote) item.append(node("blockquote", finding.requirement_quote));
      if (!warning && report.review_summary?.finding_statuses?.[finding.id]) {
        item.append(node("p", qualityPhaseLabel({status: report.review_summary.finding_statuses[finding.id]})));
      }
      if (uncertainty) {
        item.append(node("p", ui("Unconfirmed claim: no automatic repair. The rule or counterexample needs clarification.")));
        const reasons = {
          ambiguous_requirement: "Rule interpretation is unresolved",
          unproven_runtime_path: "Runtime reachability is unproven",
          unproven_premises: "Counterexample premises are unproven",
          unproven_trace: "Counterexample steps are unproven",
        };
        item.append(node("p", ui(reasons[uncertainty] || "The defect claim lacks complete supporting evidence")));
      } else if (!warning && finding.repair_hint) item.append(markdown(finding.repair_hint));
      const investigation = finding.investigation_progress;
      if (investigation) {
        const phases = {queued: "investigation|Queued", investigating: "Investigating",
          blocked: "Blocked", confirmed: "Confirmed defect"};
        item.append(node("p", `${ui("Read-only investigation")}: ` +
          `${phases[investigation.status] ? ui(phases[investigation.status]) : investigation.status} · ` +
          `${ui("Follow-ups")}: ${investigation.attempts || 0}`));
        if (investigation.reason) item.append(markdown(`${ui("Reason")}: ${investigation.reason}`));
        if (investigation.missing) item.append(markdown(`${ui("Unresolved premise")}: ${investigation.missing}`));
        if (investigation.next_step) item.append(markdown(`${ui("Next step")}: ${investigation.next_step}`));
        if (investigation.checked_sources?.length) item.append(node("pre", investigation.checked_sources.join("\n")));
        for (const checked of finding.investigation?.checked || [])
          item.append(markdown(`${checked.claim} · ${(checked.evidence || []).join(", ")}`));
      }
      if (finding.evidence?.length) item.append(node("pre",
        typeof finding.evidence === "string" ? finding.evidence : JSON.stringify(finding.evidence, null, 2)));
      panel.append(item);
    }
  } else {
    panel.append(node("p", report.status === "passed"
      ? ui("No unresolved issues were reported in this review. This is not a guarantee that a policy will solve the task.")
      : ui("No final issue list is available yet. An empty list is not a completed quality verdict.")));
  }
  if (Array.isArray(report.history) && report.history.length) {
    const history = node("details");
    history.append(node("summary", ui("Repair history")), node("p",
      ui("Recorded attempts may include rejected candidates. Only the returned version is offered for saving.")));
    for (const entry of report.history) {
      const item = node("details");
      item.append(node("summary", [
        entry.round === undefined ? null : ui("Round {n}", {n: entry.round}),
        entry.status || entry.decision || entry.phase || ui("Recorded step"),
      ].filter(Boolean).join(" · ")));
      if (entry.summary || entry.reason) item.append(markdown(entry.summary || entry.reason));
      item.append(node("pre", JSON.stringify(entry, null, 2)));
      history.append(item);
    }
    panel.append(history);
  }
  if (review?.qualification?.status === "passed") panel.append(node("p",
    ui("Basic runtime checks passed for this version. You decide whether to save and adopt it; review findings remain visible.")));
  else if (review) panel.append(node("p",
    ui("This displayed version still needs its basic runtime checks. Quality review cannot enable saving.")));
  return panel;
}

const checkLabels = {
  native_runtime: "Loading, controls, cameras and reset",
  policy_inputs: "Permitted policy inputs",
  budget_and_termination: "Budgets, shared cadence and termination",
  scoring_interface: "Scoring execution and reset",
  package_binding: "Package sources and runtime dependencies",
};

// A basic check shows its short label, or the requirement it states when it has none.
function checkLabel(check) {
  return checkLabels[check.id] ? ui(checkLabels[check.id]) : check.requirement;
}

function renderTaskQualityReview(review) {
  const container = $("task-quality-summary");
  if (!container) return;
  const key = JSON.stringify([workspaceState.project, review?.id, review?.digest]);
  const sameReview = container.dataset.review === key;
  const openEvidence = sameReview && [...container.children].some(child => child.className === "review-evidence" && child.open);
  const openUsage = sameReview && [...container.children].some(child => child.className === "review-usage" && child.open);
  container.dataset.review = key;
  container.replaceChildren();
  let report = qualityReportForReview(review);
  if (!report && review?.basic_contract && review.basic_contract.task_digest === review?.task?.digest) {
    report = {status: "basic_checks_only", findings: [],
      selected_review_id: review.id, selected_task_digest: review.task.digest,
      delivery_sections: {basic: review.basic_contract, task_warnings: [],
        platform_pending: [], basic_defects: []}};
  }
  const accounting = taskStateStore.taskStateProject === workspaceState.project ? taskStateStore.taskState.token_accounting : null;
  // A project that has made no build request yet has no usage to show.
  const usage = accounting?.total?.expected_requests ? accounting : null;
  container.hidden = !report && !usage;
  if (report) {
    container.append(node("h3", qualityPhaseLabel(report)));
    const sections = report.delivery_sections;
    const passed = sections?.basic?.checks?.filter(check => check.status === "passed") || [];
    if (passed.length) {
      container.append(node("h4", ui("Passed · {count}", {count: passed.length})));
      const list = node("ul", undefined, "review-passes");
      for (const check of passed) list.append(node("li", checkLabel(check)));
      container.append(list);
    }
    const defects = [...(sections?.basic_defects || []), ...(sections?.confirmed_defects || [])];
    const defectIds = new Set(defects.map(item => item.id).filter(Boolean));
    const groups = [
      [ui("Confirmed defects"), defects, "blocked"],
      [ui("Evidence pending"), sections?.platform_pending || [], ""],
    ];
    const findings = sections?.task_warnings ?? report.findings ?? [];
    const categories = new Map();
    for (const item of [...findings, ...(report.warnings || [])]) {
      if (defectIds.has(item.id) || item.status === "satisfied") continue;
      const category = item.dimension || item.category || "";
      if (!categories.has(category)) categories.set(category, []);
      categories.get(category).push(item);
    }
    for (const [category, items] of categories) groups.push([
      [ui("Warnings"), category].filter(Boolean).join(" · "), items, ""
    ]);
    for (const [title, items, severity] of groups) {
      const messages = new Set(items.map(item => typeof item === "string" ? item :
        item.observation || item.title || item.message || item.finding_id || item.id).filter(Boolean));
      if (!messages.size) continue;
      const group = node("section", undefined, "review-group " + severity);
      const list = node("ul");
      for (const message of messages) list.append(markdown(message, "li"));
      group.append(node("strong", title + " · " + messages.size), list);
      container.append(group);
    }
    const details = node("details", undefined, "review-evidence");
    details.open = !!openEvidence;
    details.append(node("summary", ui("Inspect review evidence")), qualityReviewPanel(report, {review}));
    container.append(details);
  }
  if (usage) {
    const details = node("details", undefined, "review-usage");
    details.open = !!openUsage;
    details.append(node("summary", ui("Build usage")), constructionUsagePanel(usage));
    container.append(details);
  }
}

function constructionUsagePanel(usage) {
  const panel = node("section");
  panel.append(node("h3", ui("Build API tokens")));
  const line = (label, value = {}, parent = panel) => {
    const number = key => Number.isFinite(value[key]) ? value[key].toLocaleString() : "UNKNOWN";
    parent.append(node("p", `${label} · ${ui("Input")}: ${number("input")} · ` +
      `${ui("Output")}: ${number("output")} · ${ui("Total")}: ${number("total")} · ` +
      (value.status === "complete" ? ui("Complete") : ui("UNKNOWN / incomplete"))));
  };
  line(ui("Build lifetime"), usage.total);
  const details = node("details");
  details.append(node("summary", ui("Stages and retained attempts")));
  panel.append(details);
  line("Stage A", usage.stage_a, details);
  line(ui("Stage B cumulative"), usage.stage_b, details);
  if (usage.evidence_delivery) line(ui("Platform evidence supplements · included in Stage B"), usage.evidence_delivery, details);
  line(ui("Initial critics · all cycles"), usage.first_critic, details);
  for (const item of usage.rounds || []) {
    if (item.stage === "B") {
      const label = `${ui("Cycle")} ${(item.cycle_id || "UNKNOWN").slice(0, 8)} · ` +
        (item.round === 0 ? ui("First independent critic") :
          `${ui("Repair round")} ${item.round}`);
      line(label, item.tokens, details);
      line(label + " · " + ui("B cumulative through this round"), item.cumulative_b, details);
    }
  }
  panel.append(node("p", ui("Includes failed and unselected attempts. Edits and rollback retain earlier cost. Cache and reasoning are already included."), "muted small"));
  return panel;
}

export { qualityReportFromJob, qualityReviewPanel, renderTaskQualityReview };
