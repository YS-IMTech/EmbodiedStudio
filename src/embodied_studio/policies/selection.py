"""Task compatibility, independent of which model services are deployed.

This module only reads saved task metadata. It never imports a task, starts a
simulator, contacts a model, or uses task names to predict model performance.
"""

from dataclasses import asdict, dataclass
from types import SimpleNamespace

from embodied_studio.simulation.robot_groups import MAX_EMBODIMENTS, TEAM_PRESETS, saved_robot_groups


@dataclass(frozen=True)
class Strategy:
    id: str
    title: str
    environment: str
    route: str

    def public(self):
        return asdict(self)


DESKTOP_ROUTE, MOBILE_ROUTE, CENTRALIZED_ROUTE = "single-desktop-policy", "single-mobile-policy", "centralized"
STRATEGIES = (
    Strategy("vlm", "MLLM · ARX", "arx_x5", DESKTOP_ROUTE),
    Strategy("mobile-vlm", "MLLM · R1 Pro", "r1pro", MOBILE_ROUTE),
    # "r1pro" is the deployed centralized profile's placeholder env_config; the saved task supplies the environment.
    Strategy("centralized", "Centralized MLLM", "r1pro", CENTRALIZED_ROUTE),
)
ROUTES = tuple(item.route for item in STRATEGIES)
# How Studio names each strategy's route.
ROUTE_TITLES = {
    DESKTOP_ROUTE: "Single desktop",
    MOBILE_ROUTE: "Single mobile",
    CENTRALIZED_ROUTE: "Centralized team",
}


def strategy_by_id(identity):
    return next((item for item in STRATEGIES if item.id == identity), None)


def strategy_for_config(config):
    # Each route has one strategy; the saved task supplies the environment on submission.
    return next((item for item in STRATEGIES if item.route == config.vlm_route), None)


def validate_route(route):
    if route not in ROUTES:
        raise ValueError("Select an MLLM route from " + ", ".join(ROUTES))


def route_for(presets):
    """The MLLM route of a saved robot configuration, given its robot presets."""
    if len(presets) == 2:
        return CENTRALIZED_ROUTE
    return MOBILE_ROUTE if presets[0] == "r1pro" else DESKTOP_ROUTE


def saved_groups(package, manifest):
    """The robot groups of a saved task; MLLM evaluation needs its static robot configuration."""
    groups = saved_robot_groups(package, manifest)
    if not groups:
        raise ValueError("Saved task must declare a static robot configuration")
    return groups


def validate_robot_selection(config, groups):
    """Shared by the evaluator, GUI matching, and CLI preflight."""
    validate_route(config.vlm_route)
    presets = [group.preset for group in groups]
    if len(groups) == 2 and config.vlm_route != CENTRALIZED_ROUTE:
        raise ValueError("Two-robot tasks require centralized MLLM evaluation")
    if config.vlm_route == CENTRALIZED_ROUTE and len(groups) != 2:
        raise ValueError("Centralized MLLM requires exactly two saved robot embodiments")
    if config.vlm_route == CENTRALIZED_ROUTE and any(preset not in TEAM_PRESETS for preset in presets):
        raise ValueError("Centralized MLLM supports ARX and R1 Pro embodiments")
    if config.vlm_route == MOBILE_ROUTE and presets != ["r1pro"]:
        raise ValueError(MOBILE_ROUTE + " requires one saved R1 Pro")
    if config.vlm_route == DESKTOP_ROUTE and presets != ["arx_x5"]:
        raise ValueError(DESKTOP_ROUTE + " requires one saved ARX embodiment")


def inspect_requirements(package):
    from embodied_studio.tasks.core import inspect_task

    manifest = inspect_task(package)
    groups = saved_groups(package, manifest)
    robots = [{"id": group.identity, "preset": group.preset, "arms": len(group.arm_indices)} for group in groups]
    if not 1 <= len(robots) <= MAX_EMBODIMENTS or any(r["preset"] not in TEAM_PRESETS for r in robots):
        raise ValueError("Policy selection supports tasks with one or two ARX X5 or R1 Pro robots")
    if any(robot["arms"] != 2 for robot in robots):
        raise ValueError("The registered ARX and R1 Pro policies require two arm views per embodiment")
    return {
        "id": manifest["id"],
        "version": manifest["version"],
        "task_name": manifest["task_name"],
        "environment": manifest["environment"],
        "action_types": manifest["action_types"],
        "robots": robots,
        "layouts": len(manifest["layouts"]),
    }


def match_strategy(strategy, task):
    if not task:
        return {"compatible": False, "reason": "select_task"}
    config = SimpleNamespace(vlm_route=strategy.route)
    groups = [SimpleNamespace(preset=robot["preset"]) for robot in task["robots"]]
    try:
        validate_robot_selection(config, groups)
    except ValueError:
        return {"compatible": False, "reason": "robot_configuration"}
    return {"compatible": True, "reason": None}
