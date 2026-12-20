"""Evidence-bound authoring checkpoints, distinct from independent acceptance.

The host retains requirements, recomputes selected functional checks and retains
diagnostics separately. Provisional methods can be revised with evidence; user
requirements cannot.
"""

from __future__ import annotations

import copy
import json

from embodied_studio.authoring.checks.checkers import CHECKERS
from embodied_studio.authoring.construction.blender.blender import inspect_build
from embodied_studio.authoring.construction.build_readiness import (
    require_surface_observation,
    validate_bindings,
    verify_delivery,
)
from embodied_studio.authoring.construction.readiness import (
    RUNTIME_CHECKS,
    assess_measurements,
    preserve_requirements,
    runtime_obligations,
    text,
    validate_gates,
    verification_items,
)
from embodied_studio.authoring.construction.reference_structure import validate_structure, verify_sources
from embodied_studio.authoring.tools.native import changed_scene, identity, inspect_native
from embodied_studio.models.agents.tools import Tool, ToolResult
from embodied_studio.simulation.physics.physics import require_fields
from embodied_studio.tasks.core import inventory, safe_path

# The finish condition, shared by the session instructions and the continuation prompt.
COMPLETION_RULE = (
    "Finish when main appearance, actual physical configuration, short native initial-state execution, "
    "readable state and independent reload have evidence. Robot, controller, camera and scorer loading "
    "is checked afterwards in Task Setting; construction never validates robot operation. Keep complete "
    "interaction goals and scoring, while recording operation sequences not_run_in_build unless "
    "specifically checked; successful folding/threading/assembly is not a default build gate."
)


def validate_plan(plan):
    require_fields(
        plan,
        "schema_version requirements verification omitted_detail",
        "construction plan",
        optional=("revision", "reference_structure"),
    )
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("Unsupported construction plan version")
    if not isinstance(plan["requirements"], list) or not plan["requirements"]:
        raise ValueError("List required appearance and physical behavior")
    user_ids = set()
    for requirement in plan["requirements"]:
        require_fields(requirement, "id description source", "retained user requirement")
        for key in ("id", "description", "source"):
            text(requirement[key], key)
        if requirement["id"] in user_ids:
            raise ValueError("Use unique retained requirement IDs")
        user_ids.add(requirement["id"])
    if not isinstance(plan["verification"], list) or not plan["verification"]:
        raise ValueError("Assign separate verification entries to every retained requirement")
    covered = set()
    for item in plan["verification"]:
        if not isinstance(item, dict):
            raise ValueError("Each verification assignment is an object")
        kind, stage = item.get("kind"), item.get("stage")
        fields = "id requirement_ids stage kind description"
        fields += (
            " checker criteria gates observation_stage"
            if kind == "physical"
            else " checks"
            if kind == "runtime"
            else " bindings"
            if kind == "configuration"
            else ""
        )
        require_fields(item, fields, "verification assignment")
        refs = item["requirement_ids"]
        if (
            not isinstance(refs, list)
            or not refs
            or any(not isinstance(key, str) for key in refs)
            or len(refs) != len(set(refs))
            or not set(refs) <= user_ids
        ):
            raise ValueError("Verification must reference distinct retained requirement IDs")
        covered.update(refs)
        if (
            (kind in {"appearance", "physical", "configuration"} and stage != "scene")
            or (kind == "runtime" and stage != "task_runtime")
            or (kind == "interaction" and stage != "task_evaluation")
        ):
            raise ValueError("Visible/physical checks belong to scene; runtime configuration belongs to Task Setting")
        if kind == "runtime":
            checks = item["checks"]
            if (
                not isinstance(checks, list)
                or not checks
                or any(not isinstance(key, str) for key in checks)
                or len(checks) != len(set(checks))
                or not set(checks) <= RUNTIME_CHECKS
            ):
                raise ValueError("Select supported runtime checks: robots, controllers, cameras, scorer, reset")
    if covered != user_ids:
        raise ValueError("Every retained user requirement needs a verification assignment")
    ids, kinds = set(), set()
    for requirement in verification_items(plan):
        kind = requirement["kind"]
        name = text(requirement["id"], "requirement ID")
        text(requirement["description"], "requirement description")
        if name in ids or kind not in {"appearance", "physical", "runtime", "configuration", "interaction"}:
            raise ValueError("Use unique verification IDs and supported kinds")
        ids.add(name)
        kinds.add(kind)
        if kind == "configuration":
            validate_bindings(requirement["bindings"])
        if kind == "physical":
            checker = requirement["checker"]
            if checker not in CHECKERS:
                raise ValueError("No host checker for that behavior yet; do not substitute a weaker check")
            CHECKERS[checker].validate(requirement["criteria"])
        validate_gates(requirement)
    if "appearance" not in kinds or not ({"physical", "configuration"} & kinds):
        raise ValueError("A runnable scene needs main appearance and physical behavior requirements")
    if not isinstance(plan["omitted_detail"], list):
        raise ValueError("List only nonessential omitted detail with a reason")
    for detail in plan["omitted_detail"]:
        require_fields(detail, "detail reason", "omitted detail")
        text(detail["detail"], "detail")
        text(detail["reason"], "reason it does not affect requested behavior or main appearance")
    if "revision" in plan:
        require_fields(plan["revision"], "reason evidence", "method revision")
        text(plan["revision"]["reason"], "why the provisional method needs correction")
        if not isinstance(plan["revision"]["evidence"], list) or not plan["revision"]["evidence"]:
            raise ValueError("A method revision needs retained evidence, not just a weaker number")
        for item in plan["revision"]["evidence"]:
            require_fields(item, "observation", "revision evidence", optional=("operation_id", "file"))
            if ("operation_id" in item) == ("file" in item):
                raise ValueError("Select one retained native operation or input/evidence file for a revision")
            if "operation_id" in item:
                identity(item["operation_id"])
            else:
                text(item["file"], "retained input or review evidence path")
            text(item["observation"], "how the observation supports this method revision")
    if "reference_structure" in plan:
        validate_structure(
            plan["reference_structure"],
            {r["id"] for r in verification_items(plan, "scene") if r["kind"] == "appearance"},
        )
    return plan


class ConstructionCompletion:
    """One user request, retained semantics and revisable evidence methods."""

    def __init__(self, workspace, *, critic_required=False, structure_required=False, revision_base=None):
        self.workspace = workspace
        self.revision_base = revision_base
        self.persist = None
        self.plan = None
        self.state = "working"
        self.delivery = None
        self.question = None
        self.feedback = []
        self.history = []
        self.verified = None
        self.source_snapshot = None
        self.critic_required = critic_required
        self.critic_review = None
        self.requirement_decisions = {}
        self.structure_required = structure_required
        self.reference_structure = None
        self.tools = [
            self._file_tool(
                "studio_record_reference_structure",
                self.set_reference_structure,
                "Record the visible main geometry and reference image hashes before first Blender construction. "
                "Read construction_library/guides/construction/reference-geometry.md. "
                "This does not freeze physical criteria before geometry exists. "
                "Attach the interpretation to the later construction plan and verify it against real views.",
            ),
            self._file_tool(
                "studio_revise_geometry_checks",
                self.revise_geometry_checks,
                "Propose an auditable coordinate update after a retained geometry build changes. "
                "Keep task requirements, checker types, check identities, force limits, tolerances and "
                "timing unchanged. Only regions, reference poses and geometric planes can be revised. "
                "Read construction_library/guides/construction/reference-geometry.md. "
                "A revision invalidates prior checked delivery and "
                "does not approve rules or count old observations as a new check.",
            ),
            self._file_tool(
                "studio_plan_construction",
                self.set_plan,
                "Retain the construction plan: immutable user requirements, configuration bindings and basic "
                "native readiness, visible appearance, deferred runtime checks, and separate untested full "
                "interactions. "
                "Read construction_library/guides/tasks/construction-continuation.md. "
                "Correct misclassified stages or methods with a reason and retained "
                "input/review evidence; preserve user "
                "requirements and explicit precision. This is not user approval or task acceptance.",
            ),
            self._file_tool(
                "studio_finish_construction",
                self.finish,
                "Submit a delivery JSON for host recomputation of required outcomes, reload evidence "
                "and source/preview integrity. Diagnostic limits alone do not block delivery. "
                "Actual unmet outcomes or missing evidence keep the request working. "
                "A successful result is followed by the host's independent appearance Critic before "
                "user review; it never grants task acceptance.",
            ),
            Tool(
                "studio_request_clarification",
                "Pause this construction request for a consequential user decision. Provide a self-contained "
                "question and 2-3 choices; never use this for routine technical repair or a model-turn timeout.",
                {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "minLength": 1},
                        "options": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 2,
                            "maxItems": 3,
                        },
                    },
                    "required": ["question", "options"],
                    "additionalProperties": False,
                },
                self.ask,
            ),
        ]

    def _file_tool(self, name, callback, description):
        async def invoke(arguments):
            try:
                require_fields(arguments, "file", "checkpoint arguments")
                # Checkpoint files record the plan and delivery for the host; they live in scratch/, apart from
                # the editable sources in authoring/ that a Full package carries.
                path = safe_path(self.workspace.root / "scratch", arguments["file"])
                if not path.is_file():
                    raise ValueError(f"Write {arguments['file']} in scratch/; checkpoint tools read their files there")
                data = json.loads(path.read_text())
                result = callback(data)
                self._save()
                return ToolResult.text(result)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.state = "working" if self.question is None else "needs_user"
                self.feedback = [str(exc)]
                self._save()
                return ToolResult.text({"status": self.state, "issues": self.feedback}, success=False)

        return Tool(
            name,
            description,
            {
                "type": "object",
                "properties": {"file": {"type": "string", "minLength": 1}},
                "required": ["file"],
                "additionalProperties": False,
            },
            invoke,
        )

    def set_plan(self, data):
        if self.question is not None:
            raise ValueError("A user decision is pending")
        data = copy.deepcopy(data)
        if isinstance(data, dict) and "reference_structure" not in data and self.reference_structure is not None:
            data["reference_structure"] = copy.deepcopy(self.reference_structure)
        validate_plan(data)
        if self.structure_required and "reference_structure" not in data:
            raise ValueError(
                "Record reference_structure before "
                "first construction; read construction_library/guides/construction/reference-geometry.md"
            )
        if "reference_structure" in data:
            verify_sources(self.workspace, data["reference_structure"])
        structure_only = self.plan is not None and {
            k: v for k, v in self.plan.items() if k != "reference_structure"
        } == {k: v for k, v in data.items() if k != "reference_structure"}
        if self.plan is not None and data != self.plan and structure_only:
            self.history.append(
                {
                    "kind": "reference_structure_revised",
                    "previous": copy.deepcopy(self.plan.get("reference_structure")),
                    "current": copy.deepcopy(data.get("reference_structure")),
                }
            )
            self.state = "working"
            self.delivery = self.verified = self.source_snapshot = self.critic_review = None
        elif self.plan is not None and data != self.plan:
            preserve_requirements(self.plan, data)
            if "revision" not in data:
                raise ValueError("Record a reason and evidence for revising provisional methods")
            for item in data["revision"]["evidence"]:
                if "operation_id" in item:
                    inspect_native(self.workspace, item["operation_id"])
                else:
                    path = safe_path(self.workspace.root, item["file"])
                    if not path.is_file() or not any(
                        path.resolve().is_relative_to(self.workspace.root / prefix)
                        for prefix in ("inputs", "evidence", "scratch/appearance-critic", "scratch/native")
                    ):
                        raise ValueError("Classification evidence must be retained input, native or Critic evidence")
            self.history.append(
                {
                    "kind": "method_revised",
                    "previous_plan": copy.deepcopy(self.plan),
                    "replacement_plan": copy.deepcopy(data),
                }
            )
            self.state, self.delivery, self.verified, self.critic_review = "working", None, None, None
            self.requirement_decisions = {}
        self.plan = copy.deepcopy(data)
        self.reference_structure = copy.deepcopy(data.get("reference_structure"))
        self.feedback = []
        return {
            "status": "plan_retained",
            "requirements": self.plan,
            "scope": "Author-proposed coverage/criteria; not user approval or independent acceptance",
        }

    def measurement_feedback(self, report):
        """Explain successful diagnostic execution without inventing a repair order."""
        decisions = {}
        if self.plan:
            for requirement in verification_items(self.plan, "scene"):
                if requirement.get("criteria") == report.get("criteria"):
                    decisions[requirement["id"]] = assess_measurements(requirement, report)
        for name, decision in decisions.items():
            previous = self.requirement_decisions.get(name)
            self.requirement_decisions[name] = {**decision, "probe_id": report["probe_id"]}
            if previous and (
                [
                    (i.get("check_id"), i.get("code"))
                    for i in previous.get("unmet", []) + previous.get("diagnostics", [])
                ]
                == [(i.get("check_id"), i.get("code")) for i in decision["unmet"] + decision["diagnostics"]]
            ):
                decision["repeat_guidance"] = (
                    "Recheck relevance and observation stage before rerunning. "
                    "Repair only an actual defect with a different, evidence-supported hypothesis."
                )
        self._save()
        return {
            **report,
            "construction_decisions": decisions,
            "interpretation": (
                "Raw limits are diagnostic unless selected for a retained user outcome. "
                "Inspect actual native views and the complete action/withdrawal before deciding. "
                "An unrelated excursion is not a repair request; unmet real behavior still needs correction."
            ),
        }

    def set_reference_structure(self, data):
        if self.question is not None:
            raise ValueError("A user decision is pending")
        appearance_ids = (
            {r["id"] for r in verification_items(self.plan, "scene") if r["kind"] == "appearance"}
            if self.plan
            else {f.get("requirement_id") for f in data.get("features", []) if isinstance(f, dict)}
            if isinstance(data, dict)
            else set()
        )
        validate_structure(data, appearance_ids)
        verify_sources(self.workspace, data)
        if self.plan:
            revised = copy.deepcopy(self.plan)
            revised["reference_structure"] = copy.deepcopy(data)
            self.set_plan(revised)
        else:
            self.history.append({"kind": "reference_structure_recorded", "value": copy.deepcopy(data)})
            self.reference_structure = copy.deepcopy(data)
        return {"status": "reference_structure_retained", "physical_criteria_frozen": self.plan is not None}

    def revise_geometry_checks(self, data):
        if self.question is not None:
            raise ValueError("A user decision is pending")
        if self.plan is None:
            raise ValueError("Retain a construction plan before revising derived coordinates")
        require_fields(data, "old_build_id new_build_id reason criteria", "geometry check revision")
        text(data["reason"], "geometry-derived reason; identify preserved margins and task meaning")
        before = inspect_build(self.workspace, identity(data["old_build_id"]))
        after = inspect_build(self.workspace, identity(data["new_build_id"]))
        if before["artifacts"]["scene.usdc"] == after["artifacts"]["scene.usdc"]:
            raise ValueError("Coordinate revision requires a changed retained build")
        if not isinstance(data["criteria"], dict) or not data["criteria"]:
            raise ValueError("Name the physical requirement criteria to revise")
        revised = copy.deepcopy(self.plan)
        requirements = {r["id"]: r for r in revised["verification"]}

        def fixed_parts(value):
            if isinstance(value, list):
                return [fixed_parts(x) for x in value]
            if isinstance(value, dict):
                return {
                    k: (
                        "geometry-coordinate"
                        if k in {"min_m", "max_m", "reference_pose", "plane_z_m"}
                        else fixed_parts(v)
                    )
                    for k, v in value.items()
                }
            return value

        for key, criteria in data["criteria"].items():
            requirement = requirements.get(key)
            if requirement is None or requirement["kind"] != "physical":
                raise ValueError("Revise only retained physical requirement coordinates")
            if fixed_parts(criteria) != fixed_parts(requirement["criteria"]):
                raise ValueError("Geometry revision cannot change check identities, thresholds, timing or tolerances")
            if any(gate["basis"] == "user_precision" for gate in requirement["gates"]):
                raise ValueError("Explicit user precision cannot be changed by a geometry coordinate revision")
            requirement["criteria"] = copy.deepcopy(criteria)
        validate_plan(revised)
        if revised == self.plan:
            raise ValueError("No geometry-derived coordinates changed")
        self.history.append(
            {
                "kind": "geometry_check_coordinates_revised",
                "reason": data["reason"],
                "old_build_id": before["build_id"],
                "new_build_id": after["build_id"],
                "previous_criteria": {
                    k: next(r["criteria"] for r in verification_items(self.plan) if r["id"] == k)
                    for k in data["criteria"]
                },
                "proposed_criteria": copy.deepcopy(data["criteria"]),
                "origin": "author_proposal_requires_review",
                "task_acceptance": False,
            }
        )
        self.plan = revised
        self.state, self.feedback = "working", []
        self.delivery = self.verified = self.source_snapshot = self.critic_review = None
        return {
            "status": "geometry_coordinates_revised",
            "task_acceptance": False,
            "instruction": "Run affected checks against the changed candidate; expose the revision for review.",
        }

    def before_build(self):
        """Mandatory reference understanding is independent of optional polishing."""
        if self.structure_required:
            if self.reference_structure is None:
                raise ValueError(
                    "Retain main reference geometry with studio_record_reference_structure before building"
                )
            verify_sources(self.workspace, self.reference_structure)

    async def ask(self, data):
        try:
            require_fields(data, "question options", "clarification")
            text(data["question"], "self-contained consequential question")
            options = data["options"]
            if not isinstance(options, list) or not 2 <= len(options) <= 3:
                raise ValueError("Provide 2-3 distinct choices")
            for option in options:
                text(option, "choice")
            if len(set(options)) != len(options):
                raise ValueError("Choices must be distinct")
            self.question = copy.deepcopy(data)
            self.state = "needs_user"
            self._save()
            return ToolResult.text({"status": "needs_user", "instruction": "Do no further work; wait for the user."})
        except (ValueError, TypeError) as exc:
            return ToolResult.text({"error": str(exc)}, success=False)

    def finish(self, data):
        if self.question is not None:
            raise ValueError("A user decision is pending")
        if self.plan is None:
            raise ValueError("Retain requirement coverage and criteria before submitting delivery")
        if self.revision_base is not None:
            changed_scene(self.workspace, self.revision_base, data["candidate_id"])
        self.before_build()
        verified = verify_delivery(self.workspace, self.plan, data)
        require_surface_observation(self.workspace, data)
        self.delivery = copy.deepcopy(data)
        self.source_snapshot = inventory(self.workspace.root / "authoring")
        self.verified = verified
        self.requirement_decisions = copy.deepcopy(verified.get("requirement_decisions", {}))
        self.critic_review = None
        self.state, self.feedback = ("awaiting_critic" if self.critic_required else "ready_for_review"), []
        self.history.append({"kind": "delivery_checked", "result": copy.deepcopy(verified)})
        return {"status": self.state, **verified}

    def recheck(self):
        if self.state in {"awaiting_critic", "ready_for_review"}:
            try:
                if inventory(self.workspace.root / "authoring") != self.source_snapshot:
                    raise ValueError(
                        "Authoring sources changed after delivery check; submit and check the current candidate"
                    )
                current = verify_delivery(self.workspace, self.plan, self.delivery)
                if current != self.verified:
                    raise ValueError("Delivery evidence changed after the host checked it")
                if self.critic_required and self.state == "ready_for_review":
                    from embodied_studio.authoring.construction.appearance.critic import verify_critic_receipt

                    verify_critic_receipt(self.workspace, self.critic_review, self.plan, current)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.state, self.feedback = "working", [str(exc)]
        self._save()
        return self.state

    def record_critic(self, receipt):
        from embodied_studio.authoring.construction.appearance.critic import verify_critic_receipt

        if self.recheck() != "awaiting_critic":
            raise ValueError("Appearance review requires an unchanged checked candidate")
        verify_critic_receipt(self.workspace, receipt, self.plan, self.verified, require_pass=False)
        self.critic_review = copy.deepcopy(receipt)
        self.history.append({"kind": "independent_appearance_review", "receipt": copy.deepcopy(receipt)})
        if receipt["status"] == "passed":
            self.state, self.feedback = "ready_for_review", []
        else:
            self.state = "working"
            self.feedback = [
                f"Appearance {f['id']} ({f['status']}): {f['observation']}; images={f['evidence_images']}"
                for f in receipt["findings"]
            ]
            if receipt["status"] == "needs_classification":
                self.feedback.append(
                    "Correct the verification classification using the retained Critic/input evidence. "
                    "Keep every user requirement. Nonvisual runtime checks belong to task_runtime; split mixed "
                    "visual/runtime assignments. Do not rebuild assets or ask the "
                    "user about this internal classification."
                )
        self._save()
        return self.state

    def restore(self, snapshot):
        """Continue an unfinished request from its retained checkpoint; its delivery is checked again."""
        self.plan = copy.deepcopy(snapshot["plan"])
        self.history = copy.deepcopy(snapshot["history"])
        self.requirement_decisions = copy.deepcopy(snapshot["requirement_decisions"])
        self.reference_structure = copy.deepcopy(snapshot["reference_structure"])

    def snapshot(self):
        return {
            "state": self.state,
            "plan": self.plan,
            "delivery": self.delivery,
            "question": self.question,
            "feedback": self.feedback,
            "history": self.history,
            "verified": self.verified,
            "task_acceptance": False,
            "coverage_origin": "author_proposal",
            "visual_judgment_origin": "author_review",
            "critic_required": self.critic_required,
            "reference_structure_required": self.structure_required,
            "reference_structure": self.reference_structure,
            "independent_appearance_review": self.critic_review,
            "requirement_decisions": self.requirement_decisions,
            "phase": "scene",
            "pending_runtime_obligations": runtime_obligations(self.plan) if self.plan else [],
        }

    def _save(self):
        if self.persist is not None:
            self.persist(self.snapshot())

    def continuation(self):
        return (
            "Continue the SAME construction request. A model turn ending or reaching its per-turn timeout "
            "does not end this request. No aggregate repair cap applies. Meet the original main appearance "
            "and basic physical/interaction requirements. A failed diagnostic is not automatically a "
            "functional defect. Separate satisfied outcomes, actual unmet outcomes and missing evidence. "
            "Revise mistaken provisional methods with retained evidence; do not weaken user requirements "
            "or explicit precision. Observe after the relevant action and withdrawal finish. "
            "Do not repeat an unchanged failed approach or tune assets to unrelated transient limits. "
            + COMPLETION_RULE
            + " The construction plan separates preserved user requirements from "
            "configuration, runtime and task-evaluation verification assignments; "
            "correct wrong stage/kind classifications with retained input or Critic evidence. "
            "Incidental detail and nonessential configuration "
            "outside the robot workspace may be omitted. Retain a plan with studio_plan_construction, then "
            "submit actual evidence with studio_finish_construction. Only a consequential ambiguity merits "
            "studio_request_clarification. Current host checkpoint:\n" + json.dumps(self.snapshot())
        )
