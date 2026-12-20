"""Experimental composition of finite-force joints with surface and/or volume deformables.

The same explicit rigid configuration is applied once. Declared permanent local
surface/hardware bonds are supported; robot grasp anchors and state writes are not.
"""

from embodied_studio.simulation.physics.articulation.mechanism import (
    ADAPTER as MECHANISM_ADAPTER,
    apply_joint_graph,
    validate_mechanism,
    validate_probe_plan,
)
from embodied_studio.simulation.physics.articulation.slender import (
    ADAPTER as SLENDER_ADAPTER,
    apply_chain_graph,
    validate_slender,
)
from embodied_studio.simulation.physics.deformable.surface import (
    ADAPTER as SURFACE_ADAPTER,
    apply_surface,
    author_surface,
    prepare_surface,
    validate_surface,
)
from embodied_studio.simulation.physics.deformable.volume import (
    ADAPTER as VOLUME_ADAPTER,
    apply_volume,
    author_volume,
    prepare_volume,
    validate_volume,
)
from embodied_studio.simulation.physics.physics import (
    RIGID_FIELDS,
    RIGID_OPTIONAL,
    apply_physics,
    region,
    reject_inherited_joints,
    require_fields,
    require_prim,
    rigid_config,
)

ADAPTER = "deformable_contact_beta"
FAMILIES = {
    "surface": (validate_surface, apply_surface),
    "volume": (validate_volume, apply_volume),
}
LIMITATIONS = [
    "Experimental native finite-force fixtures, not a robot policy or task result.",
    "Explicit surface/volume families; optional permanent surface/hardware "
    "bonds, without robot anchors or state writes.",
    "Region observations do not measure contact forces or prove every contact surface is penetration-free.",
    "Material values and production representations remain unqualified.",
]


def deformable_kinds(config):
    kind = config.get("deformable_kind")
    if kind == "mixed":
        return ("surface", "volume")
    if kind in FAMILIES:
        return (kind,)
    raise ValueError("Select surface, volume or mixed deformable_kind")


def all_component_configs(config):
    kinds = deformable_kinds(config)
    require_fields(
        config,
        RIGID_FIELDS
        + " adapter experimental deformable_kind articulations joints "
        + " ".join(kind + "_materials " + kind + "_bodies" for kind in kinds)
        + (" flexible_chains" if "flexible_chains" in config else ""),
        "deformable contact physics",
        optional=(*RIGID_OPTIONAL, "surface_rigid_bonds"),
    )
    if config["adapter"] != ADAPTER or config["experimental"] is not True:
        raise ValueError("Select explicit experimental deformable_contact_beta")
    base = rigid_config(config)
    mechanism = {
        **base,
        "adapter": MECHANISM_ADAPTER,
        "experimental": True,
        "articulations": config["articulations"],
        "joints": config["joints"],
    }
    deformables = {
        kind: {
            **base,
            "adapter": SURFACE_ADAPTER if kind == "surface" else VOLUME_ADAPTER,
            "experimental": True,
            kind + "_materials": config[kind + "_materials"],
            kind + "_bodies": config[kind + "_bodies"],
        }
        for kind in kinds
    }
    return mechanism, deformables


def chain_config(config):
    return {
        **rigid_config(config),
        "adapter": SLENDER_ADAPTER,
        "experimental": True,
        "flexible_chains": config["flexible_chains"],
    }


def validate_contact_chains(config):
    strand = validate_slender(chain_config(config))
    connected = {j[key] for j in config["joints"].values() for key in ("body0", "body1")}
    links = {p for c in strand["flexible_chains"].values() for p in c["links"]}
    paths = {j["path"] for c in strand["flexible_chains"].values() for j in c["joints"]}
    if links.intersection(connected | set(config["articulations"])) or paths.intersection(config["joints"]):
        raise ValueError("Flexible chains must stay separate from mechanism joints and articulations")
    return strand


def validate_contact(config):
    mechanism, deformables = all_component_configs(config)
    if not (config.get("surface_rigid_bonds") and mechanism["articulations"] == {} and mechanism["joints"] == {}):
        validate_mechanism(mechanism)
    paths = []
    for kind, deformable in deformables.items():
        FAMILIES[kind][0](deformable)
        paths.extend(deformable[kind + "_bodies"])
    if any(
        a == b or a.startswith(b + "/") or b.startswith(a + "/") for i, a in enumerate(paths) for b in paths[i + 1 :]
    ):
        raise ValueError("Deformable bodies across all families must be separate")
    if "flexible_chains" in config:
        validate_contact_chains(config)
    from embodied_studio.simulation.physics.deformable.surface_rigid_bonds import validate_bonds

    validate_bonds(config)
    return config


def apply_contact(stage, config):
    validate_contact(config)
    mechanism, deformables = all_component_configs(config)
    if len(deformables) == 1:
        kind, deformable = next(iter(deformables.items()))
        authored = FAMILIES[kind][1](stage, deformable)
    else:
        # Preflight both families while the stage still has unconfigured geometry.
        prepare_surface(stage, deformables["surface"])
        prepare_volume(stage, deformables["volume"])
        apply_physics(stage, rigid_config(config))
        authored = {
            "surface": author_surface(stage, deformables["surface"]),
            "volume": author_volume(stage, deformables["volume"]),
        }
    if mechanism["joints"] or mechanism["articulations"]:
        apply_joint_graph(stage, mechanism)
    else:
        reject_inherited_joints(stage)
    if "flexible_chains" in config:
        apply_chain_graph(stage, chain_config(config))
    from embodied_studio.simulation.physics.deformable.surface_rigid_bonds import author_bonds

    bonds = author_bonds(stage, config)
    return {
        "structural_bonds": bonds,
        "deformable_kind": config["deformable_kind"],
        "deformable_authoring": authored,
        "joint_count": len(mechanism["joints"]),
    }


def validate_contact_plan(plan, config, dt):
    from embodied_studio.simulation.measurements.contact_geometry import validate_penetration_pairs

    require_fields(
        plan,
        "schema_version phases node_selections"
        + (" penetration_pairs" if "penetration_pairs" in plan else "")
        + (" deformable_pairs" if "deformable_pairs" in plan else "")
        + (" passages" if "passages" in plan else "")
        + (" abort_on_invalid_tetrahedra" if "abort_on_invalid_tetrahedra" in plan else "")
        + (" rigid_observations" if "rigid_observations" in plan else ""),
        "contact probe plan",
    )
    if type(plan.get("abort_on_invalid_tetrahedra", False)) is not bool:
        raise ValueError("abort_on_invalid_tetrahedra must be an explicit boolean")
    if "penetration_pairs" in plan:
        validate_penetration_pairs(plan["penetration_pairs"], config)
    if "deformable_pairs" in plan:
        from embodied_studio.simulation.measurements.deformable_overlap import validate_deformable_pairs

        validate_deformable_pairs(plan["deformable_pairs"], config)
    if "passages" in plan:
        from embodied_studio.simulation.measurements.node_passage import validate_passages

        validate_passages(plan["passages"], config)
    mechanism, deformables = all_component_configs(validate_contact(config))
    if "rigid_observations" in plan:
        from embodied_studio.simulation.physics.rigid.rigid_interaction import validate_observations

        validate_observations(plan["rigid_observations"], mechanism)
    bodies = {path for kind, family in deformables.items() for path in family[kind + "_bodies"]}
    phases = validate_probe_plan({k: plan[k] for k in ("schema_version", "phases")}, mechanism, dt)
    selections = plan["node_selections"]
    if not isinstance(selections, dict) or not selections:
        raise ValueError("Declare fixed initial node selections to observe during interaction")
    for name, selection in selections.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Node selection needs a name")
        require_fields(
            selection,
            "body initial_region" + (" node_source" if "node_source" in selection else ""),
            "fixed node selection",
        )
        if selection.get("node_source", "simulation") not in ("simulation", "collision"):
            raise ValueError("Node selection source must be simulation or collision")
        require_prim(selection["body"])
        if selection["body"] not in bodies:
            raise ValueError("Node selection must name a configured deformable")
        region(selection["initial_region"])
    return phases


def invalid_element_failure(state, enabled):
    """Early failure only; never converts partial simulation into acceptance."""
    if not enabled:
        return None
    for path, quality in state.get("tet_quality", {}).items():
        if quality["inverted_elements"] or quality["minimum_ratio"] <= 0:
            return {
                "code": "invalid_native_tetrahedra",
                "body": path,
                "observed": quality,
                "expected": "Positive native element volumes",
                "step": state.get("step"),
                "time_s": state.get("time_s"),
            }
    return None
