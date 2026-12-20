"""Finite claim scopes of a quality review, with exact source dependencies.

The plan selects material, not outcomes. Only actual independent responses can
close findings; a bounded packet may still leave a claim incomplete.
"""

import json

from embodied_studio.authoring.review.evidence.evidence_reader import IMAGE_SUFFIXES
from embodied_studio.authoring.review.evidence.quality_evidence import CAPTURED_INDEX
from embodied_studio.authoring.review.evidence.sources import EVALUATION_SOURCES, NATIVE_RECEIPT, PLATFORM_RUNTIME


def claim_plan(files, read):
    names = set(files)

    def present(*sources):
        return sorted({s for s in sources if s.split("#", 1)[0] in names})

    def matching(prefix, suffix=None):
        return sorted(n for n in names if n.startswith(prefix) and (suffix is None or n.endswith(suffix)))

    configurations = matching("task/env_cfg/", ".yml")
    sources = matching("task/", ".py")
    editable_sources = matching("editable/source/authoring/", ".py")
    physics = matching("task/assets/", ".yml") + matching("task/assets/", ".yaml")
    build_records = [
        name for name in matching("evidence/quality-indexed/originals/", ".json") if "/evidence/blender-" in name
    ]
    robot_sources = (
        matching(PLATFORM_RUNTIME + "src/embodied_studio/simulation/environment/robot_manager/", ".py")
        + matching("additional/qualified-robot-config/")
        + present(
            PLATFORM_RUNTIME + "src/embodied_studio/simulation/environment/camera_manager/camera_manager.py",
            PLATFORM_RUNTIME + "src/embodied_studio/simulation/environment/observation_manager/obs_manager.py",
            PLATFORM_RUNTIME + "src/embodied_studio/simulation/environment/env_config.py",
            "task/env_cfg/camera/template.py",
        )
        + present(PLATFORM_RUNTIME + "src/embodied_studio/simulation/robot_groups.py")
    )
    evaluation_sources = present(*(PLATFORM_RUNTIME + name for name in EVALUATION_SOURCES))
    references = [name for name in names if "/package/" in name and name.lower().endswith(tuple(IMAGE_SUFFIXES))]
    discovery = []
    if CAPTURED_INDEX in names:
        value = json.loads(read(CAPTURED_INDEX))
        if isinstance(value, dict) and isinstance(value.get("discovery"), dict):
            discovery = [CAPTURED_INDEX + "#/discovery"]

    def native(*keys):
        return [NATIVE_RECEIPT + "#/result/" + key for key in keys]

    return [
        {
            "id": "input-fidelity",
            "domain": "input_fidelity",
            "sources": present(
                "task/task.yml",
                "task/rules.json",
                "task/construction.json",
                "evidence/candidate.json",
                "evidence/build.json",
                *build_records,
                PLATFORM_RUNTIME + "index.json",
                *robot_sources,
                *references,
                *matching("evidence/appearance-critic/"),
                *matching("evidence/task-runtime/output/initial-camera-"),
                *[n for n in matching("evidence/construction/") if n.endswith((".png", ".jpg", ".jpeg"))],
                *editable_sources,
            ),
        },
        {
            "id": "scoring-and-settlement",
            "domain": "scoring",
            "sources": present(
                "task/task.yml",
                "task/rules.json",
                *sources,
                "task/detector_parameters.json",
                *discovery,
                *evaluation_sources,
                *matching("evidence/rule-checks/"),
                "evidence/basic-contract.json",
                *native("initial_scoring", "held_scoring", "restored_scoring", "scoring_reset_passed"),
                PLATFORM_RUNTIME + "src/embodied_studio/evaluation/runner/eval_env.py",
                PLATFORM_RUNTIME + "src/embodied_studio/resources/runtime/runtime_config.py",
                PLATFORM_RUNTIME + "src/embodied_studio/simulation/episode_guard.py",
            ),
        },
        {
            "id": "policy-observation-boundary",
            "domain": "observations",
            "sources": present(
                "task/task.yml",
                "task/policy_context.json",
                "task/rules.json",
                "evidence/basic-contract.json",
                *references,
                *robot_sources,
                *configurations,
                *native("initial_cameras", "camera_qualification"),
                *matching("evidence/task-runtime/output/initial-camera-"),
                *[
                    PLATFORM_RUNTIME + p
                    for p in (
                        "src/embodied_studio/policies/control/robot_evaluation.py",
                        "src/embodied_studio/policies/control/desktop_group.py",
                        "src/embodied_studio/policies/control/mobile_execution.py",
                        "src/embodied_studio/policies/policy_context.py",
                        "src/embodied_studio/evaluation/runner/eval_env.py",
                    )
                ],
            ),
        },
        {
            "id": "representative-physical-capabilities",
            "domain": "physical_capabilities",
            "sources": present(
                "task/task.yml",
                CAPTURED_INDEX,
                "evidence/probe.json",
                "evidence/construction/index.json",
                *editable_sources,
                *physics,
                *robot_sources,
                "task/task.py",
                "task/control.py",
                *native(
                    "resolved_config", "control_roster", "control_checks", "initial_cameras", "camera_qualification"
                ),
            ),
        },
        {
            "id": "budget-and-shared-controls",
            "domain": "control_and_budget",
            "sources": present(
                "task/task.yml",
                *configurations,
                "task/test_score.py",
                "task/task.py",
                "task/score.py",
                *matching("evidence/rule-checks/"),
                *robot_sources,
                *evaluation_sources,
                "evidence/basic-contract.json",
                *native("resolved_config", "control_roster", "executed_actions", "explicit_hold"),
                *[
                    PLATFORM_RUNTIME + p
                    for p in (
                        "src/embodied_studio/simulation/episode_guard.py",
                        "src/embodied_studio/tasks/execution_budget.py",
                        "src/embodied_studio/resources/runtime/runtime_config.py",
                        "src/embodied_studio/policies/decisions/team_policy.py",
                        "src/embodied_studio/policies/control/robot_evaluation.py",
                        "src/embodied_studio/policies/control/shared_execution.py",
                        "src/embodied_studio/evaluation/runner/eval_env.py",
                    )
                ],
            ),
        },
        {
            "id": "package-and-dependency-binding",
            "domain": "portability",
            "sources": present(
                "task/task.yml",
                "task/task.json",
                *editable_sources,
                "evidence/basic-contract.json",
                "task/construction.json",
                *configurations,
                *evaluation_sources,
                "evidence/build.json",
                "evidence/candidate.json",
                PLATFORM_RUNTIME + "index.json",
                *native("resolved_config", "final_reset"),
            ),
        },
    ]


def merge_open_findings(previous, current, resolved):
    """Omission is not closure; verify the exact prior identity and requirement."""
    result = {f["id"]: f for f in previous if f.get("status") != "satisfied"}
    for row in resolved:
        prior, recheck = row.get("prior", {}), row.get("recheck", {})
        old = result.get(prior.get("id"))
        if (
            old
            and recheck.get("id") == old["id"]
            and recheck.get("status") == "satisfied"
            and recheck.get("requirement_quote") == old.get("requirement_quote")
            and row.get("receipt")
        ):
            result.pop(old["id"])
    result.update({f["id"]: f for f in current if f.get("status") != "satisfied"})
    return list(result.values())
