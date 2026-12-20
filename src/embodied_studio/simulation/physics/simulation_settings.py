"""Preserve explicit scene controls across construction, reset and fixed loading."""

import math

SCENE_ATTRIBUTES = {
    "enable_external_forces_every_iteration": "enableExternalForcesEveryIteration",
    "friction_offset_threshold": "frictionOffsetThreshold",
    "friction_correlation_distance": "frictionCorrelationDistance",
}


def scene_overrides(config):
    """Optional IsaacLab controls; absent fields keep existing runtime defaults."""
    settings = config.get("scene", {})
    if not isinstance(settings, dict) or set(settings) - SCENE_ATTRIBUTES.keys():
        raise ValueError("scene accepts only explicit TGS external-force and friction-distance controls")
    for key, value in settings.items():
        if key == "enable_external_forces_every_iteration":
            if type(value) is not bool:
                raise ValueError(f"{key} must be boolean")
        elif (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or key == "friction_correlation_distance"
            and value == 0
        ):
            raise ValueError(f"{key} must be a finite distance in metres; correlation distance must be positive")
    return dict(settings)


def physx_overrides(config):
    return {"enable_ccd": scene_ccd_required(config), **scene_overrides(config)}


def apply_simulation_settings(physx, config):
    for name, value in physx_overrides(config).items():
        setattr(physx, name, value)


def scene_ccd_required(config):
    return any(body["enable_ccd"] for body in config["bodies"].values())


def simulation_config(config, **kwargs):
    import isaaclab.sim as sim_utils

    return sim_utils.SimulationCfg(physx=sim_utils.PhysxCfg(**physx_overrides(config)), **kwargs)


def inspect_scene_settings(sim, config):
    """Read back authored stage values; not a claim of C++ solver introspection."""
    import omni.usd
    from pxr import PhysxSchema

    stage = omni.usd.get_context().get_stage()
    scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(sim.cfg.physics_prim_path))
    enabled = scene.GetEnableCCDAttr().Get()
    if enabled != scene_ccd_required(config):
        raise ValueError(
            "Scene CCD setting differs from explicit body requirements. Isaac Sim 5.1 ignores sweep CCD requests with "
            "CUDA tensors. Run the scene with CPU tensors (Studio checks and rigid contact-task evaluation do this), "
            "or choose enable_ccd: false explicitly and validate discrete contacts at the selected timestep. CCD is "
            "never switched off silently."
        )
    observed = {key: scene.GetPrim().GetAttribute("physxScene:" + attr).Get() for key, attr in SCENE_ATTRIBUTES.items()}
    for key, expected in scene_overrides(config).items():
        actual = observed[key]
        matches = (
            actual is expected
            if type(expected) is bool
            else type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)
        )
        if not matches:
            raise ValueError(f"Native scene setting differs from requested {key}: {actual!r} != {expected!r}")
    return {
        "scene_ccd_enabled": enabled,
        "solver_type": scene.GetSolverTypeAttr().Get(),
        "solve_articulation_contact_last": (
            scene.GetPrim().GetAttribute("physxScene:solveArticulationContactLast").Get()
        ),
        "external_forces_every_iteration": observed["enable_external_forces_every_iteration"],
        "gpu_max_deformable_surface_contacts": (
            scene.GetPrim().GetAttribute("physxScene:gpuMaxDeformableSurfaceContacts").Get()
        ),
        "scene_controls": observed,
        "requested_scene_controls": scene_overrides(config),
        "source": "Effective native USD scene attributes; not C++ solver introspection",
    }


def inspect_simulation_settings(sim, config):
    import omni.usd
    from pxr import PhysxSchema

    from embodied_studio.simulation.physics.articulation.mechanism import (
        articulation_prim_paths,
        articulation_solver_settings,
    )

    report = inspect_scene_settings(sim, config)
    stage = omni.usd.get_context().get_stage()
    counts = {}
    if config.get("articulations"):
        expected = articulation_solver_settings(config)
        for root, path in articulation_prim_paths(config).items():
            api = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(path))
            observed = {
                "position_iterations": api.GetSolverPositionIterationCountAttr().Get(),
                "velocity_iterations": api.GetSolverVelocityIterationCountAttr().Get(),
            }
            if observed != expected[root]:
                raise ValueError(f"Articulation solver budget differs from explicit link requirements: {root}")
            counts[root] = observed
    return {**report, "articulation_solver_iterations": counts}
