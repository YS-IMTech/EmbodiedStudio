"""Compose existing experimental PBD particles and finite-force tree joints."""

from embodied_studio.simulation.physics.articulation.mechanism import (
    ADAPTER as MECHANISM_ADAPTER,
    apply_joint_graph,
    validate_mechanism,
    validate_probe_plan,
)
from embodied_studio.simulation.physics.particles.liquid import (
    ADAPTER as LIQUID_ADAPTER,
    apply_liquid,
    validate_liquid,
    validate_regions,
)
from embodied_studio.simulation.physics.physics import RIGID_FIELDS, RIGID_OPTIONAL, require_fields, rigid_config

ADAPTER = "actuated_liquid"
LIMITATIONS = [
    "Experimental PBD material and finite-force fixture, not calibrated liquid or robot pouring.",
    "One fixed particle population; spills are retained, never removed or teleported.",
    "World-space region fractions measure particle occupancy, not watertightness or contact forces.",
]


def component_configs(config):
    require_fields(
        config,
        RIGID_FIELDS + " adapter experimental liquid articulations joints",
        "actuated liquid",
        optional=RIGID_OPTIONAL,
    )
    if config["adapter"] != ADAPTER or config["experimental"] is not True:
        raise ValueError("Explicitly select experimental actuated_liquid")
    base = rigid_config(config)
    mechanism = {
        **base,
        "adapter": MECHANISM_ADAPTER,
        "experimental": True,
        "articulations": config["articulations"],
        "joints": config["joints"],
    }
    liquid = {**base, "adapter": LIQUID_ADAPTER, "experimental": True, "liquid": config["liquid"]}
    return mechanism, liquid


def validate_actuated_liquid(config):
    mechanism, liquid = component_configs(config)
    validate_mechanism(mechanism)
    validate_liquid(liquid)
    return config


def apply_actuated_liquid(stage, config):
    mechanism, liquid = component_configs(validate_actuated_liquid(config))
    authored = apply_liquid(stage, liquid)
    apply_joint_graph(stage, mechanism)
    return {
        "liquid_authoring": authored,
        "joint_count": len(mechanism["joints"]),
    }


def validate_actuation_plan(plan, config, dt):
    require_fields(plan, "schema_version phases regions", "liquid actuation plan")
    mechanism, _ = component_configs(validate_actuated_liquid(config))
    validate_regions({k: plan[k] for k in ("schema_version", "regions")})
    return validate_probe_plan({k: plan[k] for k in ("schema_version", "phases")}, mechanism, dt)
