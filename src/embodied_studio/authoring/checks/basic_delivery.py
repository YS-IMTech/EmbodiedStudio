"""Finite host-owned evaluation contract, separate from task-solving evidence.

Each prepared review binds the sources, selected input, configuration and
measured native result. No model prose or
file inventory alone establishes a measured capability.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from embodied_studio import __version__
from embodied_studio.authoring.review.quality_policy import confirmed_defect

PLATFORM_SOURCES = (
    "src/embodied_studio/evaluation/runner/eval_env.py",
    "src/embodied_studio/simulation/episode_guard.py",
    "src/embodied_studio/tasks/execution_budget.py",
    "src/embodied_studio/resources/runtime/runtime_config.py",
    "src/embodied_studio/tasks/runtime_instruction.py",
    "src/embodied_studio/policies/policy_context.py",
    "src/embodied_studio/policies/control/robot_evaluation.py",
    "src/embodied_studio/policies/control/desktop_group.py",
    "src/embodied_studio/policies/control/mobile_execution.py",
    "src/embodied_studio/policies/control/shared_execution.py",
    "src/embodied_studio/policies/decisions/team_policy.py",
    "src/embodied_studio/policies/decisions/vlm.py",
    "src/embodied_studio/models/service/remote.py",
    "src/embodied_studio/models/service/server.py",
)
BASIC_CLAIMS = {
    "native_runtime": "Load, control all declared robot components, observe cameras and reset",
    "policy_inputs": "Use selected instruction, permitted references and robot observation interfaces",
    "budget_and_termination": "Preserve declared limits/null, shared cadence and lawful terminal settlement",
    "scoring_interface": "Execute success/failure/violation checks and reset scoring state",
    "package_binding": "Bind editable source, runtime dependencies and immutable package inventory",
}


def build_basic_contract(directory, review):
    """Prepare after real native qualification; failures remain explicit pending checks."""
    from embodied_studio.authoring.checks.task_qualification import require_qualified_review
    from embodied_studio.policies.policy_context import validate_context
    from embodied_studio.tasks.execution_budget import task_definition
    from embodied_studio.tasks.runtime_instruction import check_runtime_instruction

    directory = Path(directory)
    report = {
        "schema_version": 1,
        "task_digest": review["task"]["digest"],
        "status": "pending",
        "checks": [],
        "quality_acceptance": False,
        "scope": "Finite evaluation prerequisites; no complete-policy or loaded-task success claim",
    }

    def check(identity, function, evidence):
        item = {
            "id": identity,
            "requirement": BASIC_CLAIMS[identity],
            "method": "host_deterministic_and_bound_native",
            "evidence": evidence,
        }
        try:
            item["result"] = function()
            item["status"] = "passed"
        except (ValueError, KeyError, OSError, TypeError) as error:
            item.update(status="pending", error=str(error))
        report["checks"].append(item)

    native = review.get("runtime_verification", {}).get("report", {})

    def runtime():
        require_qualified_review({k: v for k, v in review.items() if k != "basic_contract"})
        return {"native_id": native["id"], "receipt_sha256": review["runtime_verification"]["receipt_sha256"]}

    def binding():
        if native.get("platform_version") != __version__:
            raise ValueError("Native measurement ran on another platform version")
        for name in PLATFORM_SOURCES:
            if not (directory / "evidence/platform-runtime" / name).is_file():
                raise ValueError("Required platform original is not in the review: " + name)
        return {
            "platform_version": __version__,
            "semantics": "Captured platform sources of the measured release and actual task native measurements",
        }

    def inputs():
        instruction = check_runtime_instruction(directory / "task")
        context = review.get("policy_context")
        selected = directory / "editable/inputs/instruction-selection.json"
        if selected.is_file():
            selection = json.loads(selected.read_text()).get("selection", {})
            if context is None or context.get("input_digest") != selection.get("digest"):
                raise ValueError("Permitted policy context is not bound to the selected task input")
            if review.get("input_binding", {}).get("policy_inputs", {}).get("status") != "passed":
                raise ValueError("Permitted policy input comparison did not pass")
        return {
            "instruction": instruction,
            "context": validate_context(directory / "task", context)
            if context is not None
            else "no_supplementary_context",
            "scope": "Declaration/binding plus source-qualified adapter; not a guarantee for arbitrary plugins",
        }

    def budgets():
        value = task_definition(directory / "task")
        if value.get("warnings"):
            raise ValueError("Saved execution declarations disagree: " + str(value["warnings"]))
        # The selected-request check is run before the immutable review is
        # prepared; retain its actual result, not only current YAML declarations.
        checked = review.get("input_binding", {}).get("budget")
        result = native.get("result", {})
        resolved = result["resolved_config"]
        frequency = resolved["eval_cfg"]["observation"]["collect_freq"]
        dt = resolved["sim"]["dt"]
        common = value["common"]
        if not math.isclose(frequency, common["control_frequency_hz"], rel_tol=1e-9) or not math.isclose(
            1 / dt, common["physics_frequency_hz"], rel_tol=1e-9
        ):
            raise ValueError("Native resolved cadence differs from the saved task")
        hold = result["explicit_hold"]
        actions = hold["executed_control_actions"]
        if (
            type(actions) is not int
            or actions < 1
            or not math.isclose(hold["native_steps"] * dt, actions / frequency, rel_tol=1e-8)
            or not math.isclose(hold["physics_dt"], dt, rel_tol=1e-9)
        ):
            raise ValueError("Measured shared interval does not match the selected cadence")
        import yaml

        from embodied_studio.tasks.optional_budget import episode_limits

        declared = yaml.safe_load((directory / "task/task.yml").read_text())["evaluation"]
        if episode_limits(declared, require_actions=True) != episode_limits(
            resolved["task_env"]["evaluation"], require_actions=True
        ):
            raise ValueError("Native budget limits/null differ from the saved task")
        return {
            "definition": value,
            "selected_input_check": checked,
            "measured_control_frequency_hz": frequency,
            "measured_physics_dt": dt,
            "measured_shared_actions": actions,
            "measured_physics_steps": hold["native_steps"],
        }

    def scoring():
        if review["behavior_verification"]["report"]["status"] != "passed":
            raise ValueError("Executed scorer behavior checks did not pass")
        return {"receipt_sha256": review["behavior_verification"]["receipt_sha256"]}

    check("native_runtime", runtime, ["evidence/task-runtime/receipt.json"])
    check(
        "policy_inputs",
        inputs,
        ["task/task.yml", "task/policy_context.json", "task/rules.json", "editable/inputs/instruction-selection.json"],
    )
    check(
        "budget_and_termination",
        budgets,
        ["task/task.yml", "evidence/task-runtime/receipt.json#/result/resolved_config"],
    )
    check("scoring_interface", scoring, ["evidence/rule-checks/report.json"])
    check("package_binding", binding, ["evidence/platform-runtime/index.json"])
    report["status"] = "passed" if all(c["status"] == "passed" for c in report["checks"]) else "pending"
    return report


def require_basic_contract(review):
    """A review whose basic contract is still being built has none; a recorded contract must be complete and passed."""
    contract = review.get("basic_contract")
    if contract is None:
        return
    if (
        contract.get("schema_version") != 1
        or contract.get("task_digest") != review["task"]["digest"]
        or contract.get("status") != "passed"
        or len(contract.get("checks", [])) != len(BASIC_CLAIMS)
        or {c["id"] for c in contract["checks"]} != set(BASIC_CLAIMS)
        or any(c.get("status") != "passed" for c in contract["checks"])
    ):
        raise ValueError(
            "Mandatory basic evaluation contract is incomplete; retain the project, not a qualified delivery"
        )


def delivery_sections(review, findings):
    """Keep host gaps out of ordinary task warnings without silently closing them."""
    platform, quality, defects = [], [], []
    for finding in findings:
        if finding.get("status") == "satisfied":
            continue
        if finding.get("evidence_state") == "existing_not_supplied":
            platform.append(finding)
        elif finding.get("basic_contract") in BASIC_CLAIMS and confirmed_defect(finding):
            defects.append(finding)
        else:
            quality.append(finding)
    contract = review.get("basic_contract", {})
    return {
        "basic": contract,
        "task_warnings": quality,
        "platform_pending": platform,
        "basic_defects": defects,
        "confirmed_defects": [f for f in findings if confirmed_defect(f)],
        "qualified_delivery": contract.get("status") == "passed" and not any(confirmed_defect(f) for f in findings),
        "designation": "human_decides",
    }


def completion_with_warnings(review, report):
    """Preserve raw review status and expose the common delivery decision."""
    from embodied_studio.authoring.review.delivery import delivery_decision

    decision = delivery_decision(review, report)
    if decision["delivery_status"] != "deliverable":
        return decision
    if decision.get("warnings"):
        decision["status"] = "completed_with_warnings"
    return decision
