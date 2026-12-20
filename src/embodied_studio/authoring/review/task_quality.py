"""Two-stage public construction: qualified baseline, then bounded improvement.

The Stage A loop is uncapped. Every Stage B mutation happens in
the editable working copy, with a host-owned qualified copy outside that root.
Nothing in this module grants human confirmation or benchmark designation.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import time

from embodied_studio.authoring.checks.basic_delivery import completion_with_warnings, delivery_sections
from embodied_studio.authoring.construction.pipeline import TIME_SLICE_ISSUE
from embodied_studio.authoring.review.critics.task_quality_critic import (
    EvidenceDeadline,
    RepairReady,
    TaskQualityCritic,
)
from embodied_studio.authoring.review.critics.task_quality_scope import (
    domain_summary,
    merge_partial_review,
    merge_review,
    plan_review,
)
from embodied_studio.authoring.review.defect_gate import prioritize_domains
from embodied_studio.authoring.review.qualified_versions import QualifiedVersions
from embodied_studio.authoring.review.quality_budget import QualityBudget, QualityOptions
from embodied_studio.authoring.review.quality_feedback import (
    author_prompt,
    author_work,
    prepare_feedback,
    round_outcome,
)
from embodied_studio.authoring.review.quality_issues import KnownIssues
from embodied_studio.authoring.review.quality_policy import (
    DOMAINS,
    finding_status,
    require_unchanged_validation_task,
    review_summary,
)
from embodied_studio.authoring.tools.native import identity
from embodied_studio.authoring.tools.process import blocking_checkpoint
from embodied_studio.json_files import write_json
from embodied_studio.models.token_accounting import (
    account_author,
    bind_usage,
    construction_ledger,
    in_usage_scope,
)
from embodied_studio.tasks.packages.lifecycle.task_setting import inspect_review


class CandidateRejected(Exception):
    pass


class AuthorAdmissionFailed(Exception):
    def __init__(self, result):
        self.result = result
        super().__init__("Author session failed before any turn was requested")


class QualityDeadline(Exception):
    pass


def retained_author_result(workspace, latest, previous_requests):
    """Follow only this cycle's actual host-written author lineage after drain.

    A deadline can interrupt the first turn before the pipeline returns its
    author ID. author_scene still retains the request and interrupted result.
    Modification time is not authority to select a different conversation.
    """
    evidence = workspace.root / "evidence"
    requests = {}
    for path in evidence.glob("author-*-request.json"):
        if path.name in previous_requests:
            continue
        request = json.loads(path.read_text())
        run_id = identity(request["id"])
        if path.name != f"author-{run_id}-request.json":
            raise ValueError("Retained author request identity changed")
        requests.setdefault(request.get("resume_from"), []).append(run_id)
    visited = set()
    while latest["id"] in requests:
        children = requests[latest["id"]]
        if len(children) != 1 or latest["id"] in visited:
            raise ValueError("Ambiguous retained author lineage; do not guess a resume context")
        visited.add(latest["id"])
        run_id = children[0]
        result = json.loads((evidence / f"author-{run_id}-result.json").read_text())
        if result.get("id") != run_id:
            raise ValueError("Retained author result identity changed")
        if result.get("author_turn_requested") is False:
            # A failed session admission is not a new author context. Retain
            # its files, but never silently resume it as a fresh conversation.
            break
        latest = result
    return latest


async def _bounded(operation, seconds):
    if seconds is not None and seconds <= 0:
        operation.close()
        raise QualityDeadline("Task quality time budget exhausted")
    # wait_for waits for cancellation cleanup, including owned native/model
    # children. Returning a fallback must not race a still-mutating candidate.
    timer = asyncio.timeout(seconds)
    try:
        async with timer:
            return await operation
    except TimeoutError as error:
        if timer.expired():
            deadline = QualityDeadline("Task quality time budget exhausted")
            # asyncio.timeout translates the critic's CancelledError. Keep its
            # durable partial receipt through that translation for recovery.
            cause = error
            while cause is not None:
                notice = getattr(cause, "task_quality_receipt", None)
                if notice is not None:
                    deadline.task_quality_receipt = notice
                    break
                cause = cause.__cause__
            raise deadline from error
        raise


def pending_cycle(workspace, reviews, resume_id):
    """Only a real outstanding human question inherits a previous cycle."""
    pointer = workspace.root / "quality-review.json"
    if not pointer.is_file():
        return None
    value = json.loads(pointer.read_text())
    cycle = identity(value["cycle_id"])
    path = Path(reviews) / ".quality" / cycle / "state.json"
    if not path.is_file():
        return None
    state = json.loads(path.read_text())
    if state["phase"] == "awaiting_user" and resume_id in state["author_run_ids"]:
        return cycle
    return None


def saved_quality_summary(workspace, reviews, review):
    """Portable advice for the exact returned version, without private raw logs."""
    pointer = workspace.root / "quality-review.json"
    if not pointer.is_file():
        return None
    cycle = identity(json.loads(pointer.read_text())["cycle_id"])
    state_path = Path(reviews) / ".quality" / cycle / "state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text())
    report = state.get("returned_result", {}).get("quality_review")
    returned_review = state.get("returned_result", {}).get("task_review", {})
    if (
        state.get("phase") not in {"complete", "awaiting_user"}
        or not report
        or returned_review.get("digest") != review["digest"]
        or report.get("selected_review_id") != review["id"]
        or report.get("selected_task_digest") != review["task"]["digest"]
    ):
        return None
    return {
        key: report[key]
        for key in (
            "cycle_id",
            "status",
            "stop_reason",
            "options",
            "elapsed_seconds",
            "repair_rounds",
            "baseline_review_id",
            "selected_review_id",
            "selected_task_digest",
            "fallback",
            "findings",
            "basic_runtime",
            "designation",
            "token_accounting",
            "evidence_supplements",
            "delivery",
            "resolved_findings",
            "domain_results",
            "review_scope",
            "round_outcomes",
            "delivery_sections",
            "review_summary",
            "validation_rounds",
            "construction_status",
            "delivery_status",
            "review_status",
            "warnings",
            "next_action",
        )
        if key in report
    }


@account_author
async def run_quality_cycle(
    workspace,
    result,
    *,
    author_options,
    prompt,
    reviews,
    progress,
    quality_review,
    cycle_id,
    selection=None,
    draft_prompt=None,
):
    return await QualityCycle(
        workspace,
        result,
        author_options=author_options,
        prompt=prompt,
        reviews=reviews,
        progress=progress,
        selection=selection,
        draft_prompt=draft_prompt,
        quality_review=quality_review,
        cycle_id=cycle_id,
    ).run()


class QualityCycle:
    """One quality cycle: review the qualified baseline, then repair or validate within its fixed limits."""

    def __init__(
        self,
        workspace,
        result,
        *,
        author_options,
        prompt,
        reviews,
        progress,
        selection,
        draft_prompt,
        quality_review,
        cycle_id,
    ):
        from embodied_studio.authoring.review.prerequisite_routing import route_task_setting

        self.workspace, self.result, self.author_options, self.prompt = workspace, result, author_options, prompt
        self.reviews, self.progress, self.selection, self.draft_prompt = reviews, progress, selection, draft_prompt
        self.quality_review, self.cycle_id, self.base = quality_review, cycle_id, route_task_setting

    async def run(self):
        """Review, then repair or validate until the cycle passes or a limit returns a qualified version."""
        finished = await self.open()
        if finished is not None:
            return finished
        # A process restart is not permission to retry a half-executed candidate.
        # Return the preserved version; a new explicit user edit can create a cycle.
        if self.existing is not None and self.state["phase"] != "awaiting_user":
            return await self.return_qualified("interrupted_cycle")
        self.continuing_answer = self.existing is not None and self.state["phase"] == "awaiting_user"
        if self.continuing_answer:
            await self.continue_answer()
        self.event(
            "task_quality_started", options=self.options.document(), baseline_review_id=self.state["baseline_review_id"]
        )
        try:
            if not self.continuing_answer:
                reviewed = await self.review_candidate()
                if reviewed["status"] == "passed":
                    return await self.return_qualified("quality_passed")
            while True:
                stop_reason, author_findings, work_kind = self.choose_work()
                if stop_reason:
                    return await self.return_qualified(stop_reason)
                if not self.continuing_answer:
                    await self.hand_off(author_findings, work_kind)
                returned = await self.author_round(author_findings, work_kind)
                if returned is not None:
                    return returned
        except (QualityDeadline, EvidenceDeadline):
            return await self.return_qualified("time_limit")
        except asyncio.CancelledError:
            # A stopped worker still leaves a qualified recoverable version.
            # Repeated stop requests must not detach restoration from the worker's
            # lifetime and release its ownership while files are still changing.
            restoration = asyncio.create_task(self.return_qualified("user_stopped"))
            while not restoration.done():
                try:
                    await asyncio.shield(restoration)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            with suppress(Exception):
                restoration.result()
            raise
        except Exception as error:
            self.state["history"].append({"phase": self.state["phase"], "error": f"{type(error).__name__}: {error}"})
            return await self.return_qualified("quality_review_error")

    async def open(self):
        """Fix the options, load or start the cycle and bind the critic; return a result when nothing is reviewed."""
        self.options = QualityOptions.parse(self.quality_review)
        self.reviews = Path(self.reviews)
        self.cycle_id = identity(self.cycle_id)
        bind_usage(cycle_id=self.cycle_id)
        self.directory = self.reviews / ".quality" / self.cycle_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "state.json"
        self.existing = json.loads(self.state_path.read_bytes()) if self.state_path.exists() else None
        # Limits are immutable within a cycle. A retry/answer cannot reset them.
        if self.existing is not None:
            self.options = QualityOptions.parse(self.existing["options"])
        if not self.options.enabled and self.existing is None:
            completed = await self.base(
                self.workspace,
                self.result,
                author_options=self.author_options,
                prompt=self.prompt,
                reviews=self.reviews,
                progress=self.progress,
                selection=self.selection,
                draft_prompt=self.draft_prompt,
            )
            completed["quality_review"] = {
                "status": "not_requested",
                "options": self.options.document(),
                "findings": [],
            }
            selected = completed.get("task_review")
            if selected:
                snapshot = await blocking_checkpoint(inspect_review, self.reviews / selected["id"])
                completed["quality_review"].update(
                    selected_review_id=snapshot["id"],
                    selected_task_digest=snapshot["task"]["digest"],
                    delivery_sections=delivery_sections(snapshot, []),
                    **completion_with_warnings(snapshot, completed["quality_review"]),
                )
            return completed
        self.versions = QualifiedVersions(self.workspace, self.directory / "versions", self.reviews)

        if self.existing is None:
            # No QualityBudget exists yet. Initial authoring and actual basic
            # qualification have neither this deadline nor a repair-round cap.
            baseline = await self.base(
                self.workspace,
                self.result,
                author_options=self.author_options,
                prompt=self.prompt,
                reviews=self.reviews,
                progress=self.progress,
                selection=self.selection,
                draft_prompt=self.draft_prompt,
            )
            if baseline.get("status") != "ready_for_review" or not baseline.get("task_review"):
                return baseline
            version = await blocking_checkpoint(self.versions.retain, baseline)
            self.state = {
                "cycle_id": self.cycle_id,
                "options": self.options.document(),
                "started_at": time.time(),
                "phase": "reviewing",
                "repair_rounds": 0,
                "validation_rounds": 0,
                "work_sequence": 0,
                "qualified_versions": [version],
                "evidence_supplements": 0,
                "human_wait_seconds": 0,
                "baseline_version": version,
                "selected_version": version,
                "baseline_review_id": baseline["task_review"]["id"],
                "request_text": self.prompt,
                "author_run_ids": [baseline["id"]],
                "previous_author_requests": sorted(
                    path.name for path in (self.workspace.root / "evidence").glob("author-*-request.json")
                ),
                "findings": [],
                "history": [],
                "latest_result": baseline,
            }
        else:
            self.state = self.existing
        state = self.state
        if self.existing is not None and state["phase"] == "complete":
            # Restoring a completed record keeps its options, counters, findings and status as saved.
            restored, _ = await blocking_checkpoint(self.versions.activate, state["selected_version"])
            return {**restored, **state["returned_result"]}
        self.budget = QualityBudget(self.state_path, state)
        from embodied_studio.models.agents.registry import bind_agent_model

        # The Studio configuration resolves the critic selection (AuthoringConfig.critic_model).
        author_options = self.author_options
        connection, provider = author_options.get("connection"), author_options.get("provider")
        self.critic = TaskQualityCritic(
            executable=author_options["agent_executable"],
            backend=author_options.get("agent_runtime"),
            model=bind_agent_model(author_options["critic_model"], connection=connection, provider=provider),
            effort=author_options["critic_effort"],
            connection=connection,
            provider=provider,
        )
        self.latest = state["latest_result"]
        self.current = await blocking_checkpoint(self.versions.result, state["selected_version"])
        self.issues = KnownIssues(self.reviews, self.current["task_review"]["task"]["id"])
        from embodied_studio.authoring.review.quality_claims import merge_open_findings

        state["findings"] = merge_open_findings(
            self.issues.findings(self.current["task_review"]), state["findings"], []
        )
        self.budget.save()
        write_json(self.workspace.root / "quality-review.json", {"cycle_id": self.cycle_id}, durable=True)

    def current_summary(self):
        """The review summary of the current findings and domain results."""
        domains = domain_summary(self.state.get("domain_reviews", {}))
        return review_summary(
            self.state["findings"],
            domains,
            policy=self.options.document(),
            delivery=self.state.get("delivery"),
            complete=len(domains) == len(DOMAINS),
        )

    def cycle_summary(self, status):
        """The cycle keys the progress event and the returned report share."""
        state = self.state
        return {
            "token_accounting": construction_ledger(self.workspace).report(cycle_id=self.cycle_id),
            "cycle_id": self.cycle_id,
            "status": status,
            "options": self.options.document(),
            "elapsed_seconds": self.budget.elapsed(),
            "repair_rounds": state["repair_rounds"],
            "validation_rounds": state["validation_rounds"],
            "review_summary": self.current_summary(),
            "baseline_review_id": state["baseline_review_id"],
            "selected_review_id": self.current["task_review"]["id"],
            "selected_task_digest": self.current["task_review"]["task"]["digest"],
            "findings": state["findings"],
            "history": state["history"],
            "evidence_supplements": state["evidence_supplements"],
            "delivery": state.get("delivery"),
            "resolved_findings": state.get("resolved_findings", []),
            "domain_results": domain_summary(state.get("domain_reviews", {})),
            "review_scope": state.get("review_scope"),
            "round_outcomes": state.get("round_outcomes", []),
            "delivery_sections": delivery_sections(self.current["task_review"], state["findings"]),
        }

    def event(self, kind, **fields):
        """Report progress with the cycle's current saved-quality summary."""
        self.progress(
            kind,
            {
                "cycle_id": self.cycle_id,
                "repair_rounds": self.state["repair_rounds"],
                "elapsed_seconds": self.budget.elapsed(),
                "quality_review": self.cycle_summary(self.state["phase"]),
                **fields,
            },
        )

    async def return_qualified(self, reason, *, question=None):
        """Activate the selected qualified version and record the cycle's report, or pause for a question."""
        state = self.state
        self.latest = await blocking_checkpoint(
            retained_author_result, self.workspace, self.latest, state["previous_author_requests"]
        )
        if self.latest["id"] not in state["author_run_ids"]:
            state["author_run_ids"].append(self.latest["id"])
        # A later finding can invalidate a candidate that passed its earlier
        # basic checks. Search actual retained versions, never relabel that
        # candidate or erase the finding when the quality budget expires.
        if delivery_sections(self.current["task_review"], state["findings"])["basic_defects"]:
            for version in reversed(state["qualified_versions"]):
                if version == state["selected_version"]:
                    continue
                try:
                    fallback = await blocking_checkpoint(self.versions.result, version)
                    prior_findings = self.issues.findings(fallback["task_review"])
                    if delivery_sections(fallback["task_review"], prior_findings)["basic_defects"]:
                        continue
                except (OSError, ValueError, KeyError):
                    continue
                state["history"].append(
                    {
                        "phase": "basic_defect_fallback",
                        "rejected_review_id": self.current["task_review"]["id"],
                        "findings": state["findings"],
                        "selected_review_id": fallback["task_review"]["id"],
                    }
                )
                state["selected_version"] = version
                state["findings"] = prior_findings
                # Earlier receipts stay in history; they do not judge this fallback.
                state["domain_reviews"] = {}
                state["review_scope"] = {"status": "returned_prior_basic_version"}
                reason = "basic_defect_fallback"
                break
        self.current, retained = await blocking_checkpoint(
            self.versions.activate, state["selected_version"], preserve_attempt=question is not None
        )
        if question is not None:
            state["pending_attempt"] = retained
            state["pending_result"] = self.latest
            self.budget.pause_for_human()
        else:
            state["phase"] = "complete"
            state["finished_at"] = time.time()
        report = {
            **self.cycle_summary(
                "awaiting_user"
                if question is not None
                else "passed"
                if reason == "quality_passed"
                else "returned_qualified"
            ),
            "stop_reason": reason,
            "fallback": reason != "quality_passed",
            "basic_runtime": "passed_for_selected_version",
            "designation": "human_decides",
        }
        if question is None:
            report["status"] = report["review_summary"]["status"]
            report["fallback"] = reason in {"basic_defect_fallback", "candidate_rejected", "interrupted_cycle"}
        if report["delivery_sections"]["basic_defects"]:
            report.update(status="platform_blocked", basic_runtime="invalidated_by_known_defect", fallback=False)
        if question is not None:
            report["pending_question"] = question
        if question is None:
            report.update(completion_with_warnings(self.current["task_review"], report))
        returned = {**self.current, "quality_review": report}
        if report.get("delivery_status") == "blocked" or report["status"] == "platform_blocked":
            returned.update(
                status="interrupted_or_failed",
                runtime_error={
                    "message": "Confirmed defects or required verification block delivery.",
                    "recovery": "The project and original checks are retained. Fix or independently clear the "
                    "recorded basic defect; budget expiry cannot qualify it.",
                },
            )
        # Retain the modifying author's latest real context rather than claim
        # that returning V0 rolled its encrypted conversation back in time.
        returned["id"] = self.latest["id"]
        if question is not None:
            returned.update(status="needs_user", completion={"question": question})
        state["returned_result"] = returned
        state["latest_result"] = self.latest
        self.budget.save()
        write_json(self.workspace.root / "quality-review.json", {"cycle_id": self.cycle_id}, durable=True)
        self.event("task_quality_returned", quality_review=report)
        return returned

    async def continue_answer(self):
        """Reopen the pending attempt with the explicit human answer added to the request."""
        if not isinstance(self.draft_prompt, str) or not self.draft_prompt.strip():
            raise ValueError("Continue the pending quality question with an explicit human answer")
        await blocking_checkpoint(self.versions.resume_pending, self.state["pending_attempt"])
        self.latest = self.state["pending_result"]
        self.state.setdefault("clarifications", []).append(self.draft_prompt)
        self.state["request_text"] += (
            "\n\nExplicit human clarification for the pending question (takes precedence where it "
            "specifically revises the earlier request; do not infer unrelated changes):\n" + self.draft_prompt
        )
        self.budget.resume_from_human()

    async def review_candidate(self, *, candidate_changed=False):
        """Plan the review scope of the selected version and run the independent critic on it."""
        state = self.state
        state["phase"] = "reviewing"
        resume_receipt = state.get("pending_delivery_resume")
        if candidate_changed:
            state.pop("pending_delivery_resume", None)
            resume_receipt = None
        try:
            plan = await blocking_checkpoint(
                plan_review,
                self.reviews / self.current["task_review"]["id"],
                state["request_text"],
                state.get("domain_reviews", {}),
                state["findings"],
                review_policy=self.options.document(),
            )
        except BaseException:
            if candidate_changed:
                state["findings"] = [
                    {
                        **f,
                        "status": "insufficient_evidence",
                        "observation": "Candidate dependencies not verified. " + f["observation"],
                    }
                    for f in state["findings"]
                ]
                state["domain_reviews"] = {
                    d: {**value, "status": "not_rechecked"} for d, value in state.get("domain_reviews", {}).items()
                }
                state["review_scope"] = {
                    "review_id": self.current["task_review"]["id"],
                    "status": "dependencies_not_verified",
                }
                self.budget.save()
            raise
        # Repair targets are independently rechecked before unrelated coverage.
        # Keep every requested domain and the original shared time allowance.
        plan["requested_domains"] = prioritize_domains(
            plan["requested_domains"], state.get("repair_plan", {}).get("findings", []) + state["findings"]
        )
        selected = set(plan["requested_domains"])
        state["review_scope"] = {
            k: v for k, v in plan.items() if k not in {"reused", "review_digest", "task_digest", "request_sha256"}
        }
        # Persist the exact pending scope before dispatch. A timeout must not
        # present an old domain PASS as a judgment of changed dependencies.
        state["domain_reviews"] = {
            **plan["reused"],
            **{d: {"domain": d, "status": "not_rechecked", "review_id": plan["review_id"]} for d in selected},
        }
        if candidate_changed:
            state["findings"] = [
                {
                    **f,
                    "status": "insufficient_evidence",
                    "observation": "Not yet rechecked on this qualified candidate. " + f["observation"],
                }
                if f["domain"] in selected
                else f
                for f in state["findings"]
            ]
        self.budget.save()
        if self.budget.expired():
            raise QualityDeadline("Quality scope verification exhausted the cycle deadline")
        if not selected:
            # No model call and no new inference receipt. All six judgments
            # retain their original receipt and verified unchanged dependencies.
            state["delivery"] = {
                "status": "complete_for_selected_checks",
                "reused_domains": plan["reused_domains"],
                "semantics": "No new critic call; reuse refers to unchanged evidence and original receipts.",
            }
            state["history"].append(
                {"phase": "critic_reuse", "review_id": plan["review_id"], "reused_domains": plan["reused_domains"]}
            )
            self.budget.save()
            return {"status": self.current_summary()["status"], "findings": state["findings"]}

        try:
            reviewed = await in_usage_scope(
                _bounded(
                    self.critic.review(
                        self.reviews / self.current["task_review"]["id"],
                        request_text=state["request_text"],
                        output=self.directory / "critic",
                        timeout=self.budget.remaining(),
                        cancel=self.author_options.get("cancel"),
                        previous=state["findings"],
                        domains=plan["requested_domains"],
                        max_supplements=(
                            None
                            if self.options.max_evidence_supplements is None
                            else max(0, self.options.max_evidence_supplements - state["evidence_supplements"])
                        ),
                        resume_receipt=resume_receipt,
                        related_scope_receipts=list(plan["reused"].values()),
                        review_policy=self.options.document(),
                        on_supplement=self.supplement,
                    ),
                    self.budget.remaining(),
                ),
                stage="B",
                round=state["repair_rounds"],
                component="independent_critic",
            )
        except BaseException as error:
            notice = getattr(error, "task_quality_receipt", None)
            if notice is not None:
                repair = await self.retain_partial(plan, error, notice)
                if repair is not None:
                    return repair
            state["delivery"] = {**(state.get("delivery") or {}), "status": "pending", "review_interrupted": True}
            self.budget.save()
            raise
        return await self.record_review(plan, reviewed)

    def supplement(self, domain, batch):
        """Reserve one platform evidence supplement before the critic dispatches it."""
        admitted = self.budget.begin_supplement(domain, batch)
        if admitted:
            self.event("task_quality_evidence_supplement_started", domain=domain, batch=batch)
        return admitted

    async def retain_partial(self, plan, error, notice):
        """Keep the verified part of an interrupted critic review; a yield for repair returns its status."""
        state = self.state
        try:
            partial = await blocking_checkpoint(
                merge_partial_review, self.reviews / self.current["task_review"]["id"], plan, notice, state["findings"]
            )
            state["findings"] = self.issues.record(
                self.current["task_review"],
                partial["findings"],
                receipt=partial["receipt"],
                resolved=partial["resolved_findings"],
            )
            state["domain_reviews"] = partial["domain_reviews"]
            state["delivery"] = partial["delivery"]
            state["pending_delivery_resume"] = notice
            state.setdefault("resolved_findings", []).extend(partial["resolved_findings"])
            state["history"].append({"phase": "critic_partial_retained", "receipt": partial["receipt"]})
            if isinstance(error, RepairReady):
                state["history"].append(
                    {
                        "phase": "critic_yielded_for_repair",
                        "receipt": partial["receipt"],
                        "findings": [
                            f["id"]
                            for f in author_work(state["findings"])
                            if f.get("evidence_state") == "implementation_defect"
                        ],
                    }
                )
                self.budget.save()
                return {
                    "status": "needs_repair",
                    "findings": state["findings"],
                    "resolved_findings": partial["resolved_findings"],
                }
        except (OSError, ValueError, KeyError, TypeError) as rejected:
            state["history"].append({"phase": "critic_partial_rejected", "error_type": type(rejected).__name__})
        return None

    async def record_review(self, plan, reviewed):
        """Bind the critic's findings to the selected version and record them."""
        state = self.state
        # Bind findings to the selected runtime; rejected-candidate findings
        # must never be displayed as if they belonged to a returned baseline.
        if reviewed["task_digest"] != self.current["task_review"]["task"]["digest"]:
            raise ValueError("Task quality findings belong to another task version")
        state.pop("pending_delivery_resume", None)
        reviewed = await blocking_checkpoint(merge_review, plan, reviewed, state["findings"])
        state["findings"] = self.issues.record(
            self.current["task_review"],
            reviewed["findings"],
            receipt=reviewed.get("receipt"),
            resolved=reviewed.get("resolved_findings", []),
        )
        state["domain_reviews"] = reviewed["domain_reviews"]
        state["delivery"] = reviewed.get("delivery")
        reviewed = {**reviewed, "status": self.current_summary()["status"], "findings": state["findings"]}
        state.setdefault("resolved_findings", []).extend(reviewed.get("resolved_findings", []))
        state["history"].append(
            {
                "phase": "critic",
                "review_id": self.current["task_review"]["id"],
                "receipt": reviewed.get("receipt"),
                "status": reviewed["status"],
                "scoped_status": reviewed["scoped_status"],
                "requested_domains": plan["requested_domains"],
                "reused_domains": plan["reused_domains"],
            }
        )
        self.budget.save()
        self.event("task_quality_reviewed", status=reviewed["status"], findings=state["findings"])
        return reviewed

    def choose_work(self):
        """The reason to stop, or None with the findings and kind of the next author round."""
        state, options = self.state, self.options
        cancel = self.author_options.get("cancel")
        if cancel is not None and cancel.is_set():
            return "user_stopped", None, None
        if self.budget.expired():
            return "time_limit", None, None
        author_findings = author_work(state["findings"])
        work_kind = "repair"
        if not author_findings and not self.continuing_answer:
            summary = self.current_summary()
            if summary["status"] in {"passed", "not_verified"}:
                reason = "quality_passed" if summary["status"] == "passed" else "physical_validation_not_requested"
                return reason, None, None
            # Existing missing sources must be delivered before new experiments.
            if summary["status"] not in {"evidence_pending", "review_incomplete"}:
                author_findings = [
                    f for f in state["findings"] if finding_status(f, options.document()) == "validation_pending"
                ]
                work_kind = "validation"
        if self.continuing_answer:
            work_kind = state["active_work_kind"]
        if not self.continuing_answer and author_findings:
            if work_kind == "repair" and self.budget.stop_reason():
                return self.budget.stop_reason(), None, None
            if work_kind == "validation" and state["validation_rounds"] >= options.max_validation_rounds:
                return "validation_round_limit", None, None
        if not self.continuing_answer and not author_findings:
            exhausted = (
                options.max_evidence_supplements is not None
                and state["evidence_supplements"] >= options.max_evidence_supplements
            )
            return ("evidence_delivery_limit" if exhausted else "platform_review_unresolved"), None, None
        return None, author_findings, work_kind

    async def hand_off(self, author_findings, work_kind):
        """Charge the round and stage the version-bound feedback the author reads."""
        state = self.state
        if work_kind == "validation":
            self.budget.begin_validation()
        else:
            self.budget.begin_repair()
        state["active_work_kind"] = work_kind
        state["work_sequence"] += 1
        state["repair_has_author_work"] = False
        state["repair_plan"] = await blocking_checkpoint(
            prepare_feedback,
            self.workspace,
            self.reviews / self.current["task_review"]["id"],
            self.directory / f"{work_kind}-{state['work_sequence']}",
            state["findings"],
            round_number=state["work_sequence"],
            include_validation=work_kind == "validation",
            policy=self.options.document(),
        )
        state["repair_plan"]["work_kind"] = work_kind
        state["history"].append(
            {
                "phase": "author_handoff",
                "work_kind": work_kind,
                "round": state["work_sequence"],
                "review_id": self.current["task_review"]["id"],
                "assigned_findings": [f["id"] for f in author_findings],
                "author_manifest": state["repair_plan"]["author_manifest"],
            }
        )
        self.budget.save()

    async def author_round(self, author_findings, work_kind):
        """One author round and the recheck of its candidate; returns a result when the cycle ends."""
        state = self.state
        feedback = (
            self.draft_prompt
            if self.continuing_answer
            else author_prompt(
                work_kind,
                author_findings,
                request=state["request_text"],
                manifest=state["repair_plan"]["author_manifest"],
                history=state["history"],
            )
        )
        resumed_stage = state.get("pending_stage") if self.continuing_answer else None
        if not self.continuing_answer:
            state.pop("repair_selection", None)
        self.continuing_answer = False
        self.event("task_quality_validation_started" if work_kind == "validation" else "task_quality_repair_started")
        try:
            selected = state.get("repair_selection", self.current["task_selection"])
            needs_scene = work_kind == "repair" and any(
                f.get("repair_scope") == "scene" and f["status"] != "satisfied" for f in author_findings
            )
            if resumed_stage == "scene" or (resumed_stage is None and needs_scene):
                from embodied_studio.authoring.construction import pipeline

                state["pending_stage"] = "scene"
                self.budget.save()
                scene = await in_usage_scope(
                    _bounded(
                        pipeline.author_scene(
                            self.workspace,
                            feedback + "\nReopen construction only for the cited scene defect. "
                            "Any change to the task definition itself requires human clarification. "
                            "This host-requested repair consumes this SAME quality round and deadline.",
                            **{
                                **self.author_options,
                                "resume": self.latest["id"],
                                "task_selection": None,
                                "scene_revision": selected,
                                "new_scene_edit": resumed_stage != "scene",
                                "image_paths": [],
                                "appearance_refinement": {"rounds": 0},
                            },
                        ),
                        self.budget.remaining(),
                    ),
                    stage="B",
                    round=state["repair_rounds"],
                    component="repair",
                )
                if scene.get("author_turn_requested") is False:
                    raise AuthorAdmissionFailed(scene)
                state["repair_has_author_work"] = True
                self.latest = scene
                state["latest_result"] = self.latest
                state["author_run_ids"].append(scene["id"])
                if scene["status"] == "needs_user":
                    return await self.return_qualified("human_question", question=scene["completion"]["question"])
                if scene["status"] != "ready_for_review":
                    raise CandidateRejected("Changed scene did not finish its required build checks")
                selected = pipeline.task_selection_from_delivery(self.workspace, scene)
                state["repair_selection"] = selected
                feedback = (
                    "Integrate the just-reviewed scene repair into this same task. "
                    "Preserve original semantics, budget and scorer; perform affected checks. "
                    "Do not confirm or save.\n" + feedback
                )
            state["pending_stage"] = "runtime"
            self.budget.save()
            candidate = await in_usage_scope(
                _bounded(
                    self.base(
                        self.workspace,
                        self.latest,
                        author_options=self.author_options,
                        prompt=state["request_text"],
                        reviews=self.reviews,
                        progress=self.candidate_progress,
                        selection=selected,
                        draft_prompt=feedback,
                    ),
                    self.budget.remaining(),
                ),
                stage="B",
                round=state["work_sequence"],
                component=work_kind + "_and_recheck",
            )
            if candidate.get("author_turn_requested") is False:
                raise AuthorAdmissionFailed(candidate)
            state["repair_has_author_work"] = True
            self.latest = candidate
            state["latest_result"] = self.latest
            if self.latest["id"] not in state["author_run_ids"]:
                state["author_run_ids"].append(self.latest["id"])
            if candidate["status"] == "needs_user":
                return await self.return_qualified("human_question", question=candidate["completion"]["question"])
            if candidate["status"] != "ready_for_review" or not candidate.get("task_review"):
                raise CandidateRejected("Candidate did not finish basic runtime qualification")
            if self.budget.expired():
                return await self.return_qualified("time_limit")
            if work_kind == "validation":
                before = await blocking_checkpoint(inspect_review, self.reviews / self.current["task_review"]["id"])
                after = await blocking_checkpoint(inspect_review, self.reviews / candidate["task_review"]["id"])
                try:
                    require_unchanged_validation_task(
                        before,
                        after,
                        json.loads((self.reviews / before["id"] / "task/task.json").read_text()),
                        json.loads((self.reviews / after["id"] / "task/task.json").read_text()),
                    )
                except ValueError as error:
                    raise CandidateRejected(str(error)) from error
            version = await blocking_checkpoint(self.versions.retain, candidate)
            state["qualified_versions"].append(version)
            state["selected_version"] = version
            self.current = candidate
            self.budget.save()
            reviewed = await self.review_candidate(candidate_changed=True)
            state.setdefault("round_outcomes", []).append(round_outcome(state["repair_plan"], reviewed, self.current))
            self.budget.save()
            if reviewed["status"] == "passed":
                return await self.return_qualified("quality_passed")
        except AuthorAdmissionFailed as error:
            return await self.admission_failed(error, work_kind)
        except CandidateRejected as error:
            await self.reject_candidate(error, work_kind)
        return None

    def candidate_progress(self, kind, data):
        """Forward the candidate's progress; a failed check rejects the candidate."""
        if data.get("run_id") and data["run_id"] not in self.state["author_run_ids"]:
            self.state["author_run_ids"].append(data["run_id"])
        if kind == "task_setting_continuing" and data.get("issue") != TIME_SLICE_ISSUE:
            # Exactly ONE repair/recheck per round. The uncapped Stage A
            # loop must not silently swallow Stage B failures.
            raise CandidateRejected(str(data.get("issue", "Candidate check failed")))
        self.progress(kind, data)

    async def admission_failed(self, error, work_kind):
        """Record a round whose author session never started, then return the qualified version."""
        state = self.state
        # This explicit host marker proves no turn was dispatched.
        # Missing turns/usage alone do not prove this. Do not retry
        # automatically, erase cost, or substitute a fresh context.
        counter = "validation_rounds" if work_kind == "validation" else "repair_rounds"
        reserved_round = state[counter]
        consumed = state["repair_has_author_work"]
        if not consumed:
            state[counter] -= 1
        state["history"].append(
            {
                "phase": "author_admission_failed",
                "work_kind": work_kind,
                "reserved_round": reserved_round,
                "author_round_consumed": consumed and work_kind == "repair",
                "validation_round_consumed": consumed and work_kind == "validation",
                "failed_run_id": error.result["id"],
                "retained_author_id": self.latest["id"],
                "automatic_retry": False,
                "error": str(error),
                "usage": "Retained under the reserved round; not discarded",
            }
        )
        self.budget.save()
        return await self.return_qualified("author_admission_failed")

    async def reject_candidate(self, error, work_kind):
        """Record a rejected candidate and reactivate the selected version for the next round."""
        state = self.state
        state.setdefault("round_outcomes", []).append(
            round_outcome(state["repair_plan"], None, None, rejected=str(error))
        )
        state["history"].append(
            {
                "phase": "candidate_rejected",
                "work_kind": work_kind,
                "round": state["work_sequence"],
                "error": str(error),
            }
        )
        self.budget.save()
        self.current, retained = await blocking_checkpoint(self.versions.activate, state["selected_version"])
        state["history"][-1]["retained_attempt"] = retained
        # Keep the real newest author request for the next targeted fix.
        ids = state["author_run_ids"]
        if ids:
            source = self.workspace.root / "evidence" / f"author-{ids[-1]}-result.json"
            if source.exists():
                self.latest = json.loads(source.read_text())
                state["latest_result"] = self.latest
        self.event("task_quality_candidate_rejected", error=str(error))
