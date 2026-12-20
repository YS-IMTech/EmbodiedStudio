"""Experimental native PBD liquid authoring from a closed Blender fill mesh.

The fill mesh defines the initial volume; fixed native particles are saved for
reload. It is hidden only after asynchronous sampler cleanup completes.
"""

import re

from embodied_studio.simulation.physics.deformable.volume import validate_closed_mesh
from embodied_studio.simulation.physics.physics import (
    RIGID_FIELDS,
    RIGID_OPTIONAL,
    apply_physics,
    region,
    reject_inherited_soft_physics,
    require_fields,
    require_number,
    require_prim,
    rigid_config,
    validate_physics,
)

ADAPTER = "pbd_liquid"
LIMITATIONS = [
    "Experimental pinned 107.3 PBD API, not a calibrated water/material model.",
    "One liquid and rigid surroundings; no mixing, phase change or robot/pouring qualification.",
    "Particle counts approximate material amount; region occupancy does not measure contact forces.",
    "Spills remain physical particles and must not be discarded from the observations.",
]


def validate_liquid(config):
    require_fields(
        config,
        RIGID_FIELDS + " adapter experimental liquid",
        "liquid physics",
        optional=RIGID_OPTIONAL,
    )
    if config["adapter"] != ADAPTER or config["experimental"] is not True:
        raise ValueError("Explicitly select pbd_liquid with experimental: true")
    validate_physics(rigid_config(config))
    liquid = config["liquid"]
    require_fields(liquid, "source_mesh material sampling system isosurface", "liquid")
    require_prim(liquid["source_mesh"])
    path = liquid["source_mesh"]
    if path.startswith("/Scene/Liquid/") or any(
        path == p or path.startswith(p + "/") or p.startswith(path + "/")
        for p in [*config["bodies"], *config["colliders"]]
    ):
        raise ValueError("Fill mesh must be separate from rigid bodies/colliders and reserved Liquid namespace")
    material = liquid["material"]
    require_fields(
        material,
        "density_kg_m3 friction damping viscosity vorticity_confinement surface_tension cohesion adhesion",
        "PBD material",
    )
    for name, value in material.items():
        require_number(value, name, minimum=0)
    if material["density_kg_m3"] == 0:
        raise ValueError("Liquid density must be positive")
    sampling = liquid["sampling"]
    require_fields(sampling, "distance_m max_particles", "liquid sampling")
    require_number(sampling["distance_m"], "sampling distance", minimum=0)
    if sampling["distance_m"] == 0:
        raise ValueError("Sampling distance must be positive")
    if type(sampling["max_particles"]) is not int or not 1 <= sampling["max_particles"] <= 1000000:
        raise ValueError("Sampling resource bound must be an integer in 1..1000000")
    system = liquid["system"]
    require_fields(
        system,
        "contact_offset_m rest_offset_m particle_contact_offset_m solid_rest_offset_m fluid_rest_offset_m "
        "position_iterations max_neighborhood max_velocity_m_s enable_ccd",
        "particle system",
    )
    for name in (
        "contact_offset_m",
        "rest_offset_m",
        "particle_contact_offset_m",
        "solid_rest_offset_m",
        "fluid_rest_offset_m",
        "max_velocity_m_s",
    ):
        require_number(system[name], name, minimum=0)
    if not (
        system["contact_offset_m"] > system["rest_offset_m"] > 0
        and system["particle_contact_offset_m"] > system["solid_rest_offset_m"] > 0
        and system["particle_contact_offset_m"] > system["fluid_rest_offset_m"] > 0
        and system["max_velocity_m_s"] > 0
    ):
        raise ValueError("Contact offsets must exceed positive rest offsets; velocity bound must be positive")
    for name, high in (("position_iterations", 255), ("max_neighborhood", 1024)):
        if type(system[name]) is not int or not 1 <= system[name] <= high:
            raise ValueError(f"Invalid {name}")
    if type(system["enable_ccd"]) is not bool:
        raise ValueError("Specify particle CCD explicitly")
    visual = liquid["isosurface"]
    require_fields(visual, "grid_spacing_m surface_distance_m max_vertices max_triangles max_subgrids", "isosurface")
    for name in ("grid_spacing_m", "surface_distance_m"):
        require_number(visual[name], name, minimum=0)
        if visual[name] == 0:
            raise ValueError("Isosurface distances must be positive")
    for name in ("max_vertices", "max_triangles", "max_subgrids"):
        if type(visual[name]) is not int or visual[name] < 1:
            raise ValueError("Isosurface capacity must be a positive integer")
    return config


def validate_regions(plan):
    require_fields(plan, "schema_version regions", "liquid measurement regions")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("Unsupported liquid region schema")
    if not isinstance(plan["regions"], dict) or not plan["regions"]:
        raise ValueError("Provide named world-space measurement regions")
    for name, bounds in plan["regions"].items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Region names must be identifiers")
        region(bounds)
    return plan


def particle_measurements(positions, velocities, regions):
    import numpy as np

    x, v = np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or v.shape != x.shape:
        raise ValueError("Missing particle position/velocity arrays")
    if not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError("Nonfinite native particles")
    validate_regions({"schema_version": 1, "regions": regions})
    speed = np.linalg.norm(v, axis=1)
    fastest, lowest = int(speed.argmax()), int(x[:, 2].argmin())
    occupancy = {}
    for name, box in regions.items():
        mask = np.all((x >= box["min_m"]) & (x <= box["max_m"]), axis=1)
        outside = np.flatnonzero(~mask)
        occupancy[name] = {
            "count": int(mask.sum()),
            "outside_witness": None
            if not len(outside)
            else {
                "index": int(outside[0]),
                "position_m": x[outside[0]].tolist(),
            },
        }
    return {
        "count": len(x),
        "min_m": x.min(0).tolist(),
        "max_m": x.max(0).tolist(),
        # A floating mean of equal coordinates can land one ULP outside a
        # zero-width axis. Enforce the mathematical bound without a tolerance.
        "centroid_m": np.clip(x.mean(0), x.min(0), x.max(0)).tolist(),
        "max_speed_m_s": float(speed[fastest]),
        "regions": occupancy,
        "fastest": {"index": fastest, "position_m": x[fastest].tolist(), "velocity_m_s": v[fastest].tolist()},
        "lowest": {"index": lowest, "position_m": x[lowest].tolist()},
    }


def apply_liquid(stage, config):
    import numpy as np
    import omni.kit.app
    from omni.physx.scripts import particleUtils, physicsUtils
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

    validate_liquid(config)
    if stage.GetPrimAtPath("/Scene/Liquid"):
        raise ValueError("Reserved Liquid namespace exists")
    reject_inherited_soft_physics(stage)
    liquid = config["liquid"]
    seed = UsdGeom.Mesh(stage.GetPrimAtPath(liquid["source_mesh"]))
    if not seed:
        raise ValueError("Missing Blender liquid fill mesh")
    validate_closed_mesh(
        seed.GetPointsAttr().Get(), seed.GetFaceVertexCountsAttr().Get(), seed.GetFaceVertexIndicesAttr().Get()
    )
    visual_material = UsdShade.MaterialBindingAPI(seed.GetPrim()).ComputeBoundMaterial()[0]
    if not visual_material:
        raise ValueError("Author the liquid appearance on the Blender fill mesh")
    apply_physics(stage, rigid_config(config))
    scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateEnableGPUDynamicsAttr(True)
    settings = liquid["system"]
    system_path, sampled, fixed = "/Scene/Liquid/System", "/Scene/Liquid/Sampled", "/Scene/Liquid/Particles"
    system = particleUtils.add_physx_particle_system(
        stage,
        system_path,
        simulation_owner=Sdf.Path("/physicsScene"),
        contact_offset=settings["contact_offset_m"],
        rest_offset=settings["rest_offset_m"],
        particle_contact_offset=settings["particle_contact_offset_m"],
        solid_rest_offset=settings["solid_rest_offset_m"],
        fluid_rest_offset=settings["fluid_rest_offset_m"],
        enable_ccd=settings["enable_ccd"],
        solver_position_iterations=settings["position_iterations"],
        max_neighborhood=settings["max_neighborhood"],
        max_velocity=settings["max_velocity_m_s"],
        global_self_collision_enabled=True,
        non_particle_collision_enabled=True,
    )
    density = liquid["material"]["density_kg_m3"]
    temporary = UsdGeom.Points.Define(stage, sampled)
    particleUtils.configure_particle_set(temporary.GetPrim(), system_path, True, True, 0, mass=0, density=density)
    sampler = PhysxSchema.PhysxParticleSamplingAPI.Apply(seed.GetPrim())
    sampler.CreateParticlesRel().SetTargets([Sdf.Path(sampled)])
    sampler.CreateSamplingDistanceAttr(liquid["sampling"]["distance_m"])
    sampler.CreateMaxSamplesAttr(liquid["sampling"]["max_particles"])
    sampler.CreateVolumeAttr(True)
    app = omni.kit.app.get_app()
    for _ in range(120):
        app.update()
        if len(temporary.GetPointsAttr().Get() or []):
            break
    positions = np.asarray(temporary.GetPointsAttr().Get() or [], dtype=np.float32)
    if len(positions) < 1 or len(positions) >= liquid["sampling"]["max_particles"] or not np.isfinite(positions).all():
        raise ValueError("Native sampler returned no finite points or hit its capacity; adjust sampling resources")
    points = particleUtils.add_physx_particleset_points(
        stage,
        fixed,
        positions.tolist(),
        np.zeros_like(positions).tolist(),
        [2 * settings["fluid_rest_offset_m"]] * len(positions),
        system_path,
        True,
        True,
        0,
        0,
        density,
    )
    seed.GetPrim().RemoveAPI(PhysxSchema.PhysxParticleSamplingAPI)
    stage.RemovePrim(sampled)
    for _ in range(5):
        app.update()
    # Sampler removal asynchronously restores source visibility. Hide AFTER cleanup.
    seed.MakeInvisible()
    if len(points.GetPointsAttr().Get() or []) != len(positions):
        raise ValueError("Sampler cleanup changed the fixed particle set")
    material = {k: v for k, v in liquid["material"].items() if k != "density_kg_m3"}
    particleUtils.add_pbd_particle_material(stage, "/Scene/Liquid/Material", density=density, **material)
    physicsUtils.add_physics_material_to_prim(stage, system.GetPrim(), "/Scene/Liquid/Material")
    iso = liquid["isosurface"]
    particleUtils.add_physx_particle_isosurface(
        stage,
        system_path,
        enabled=True,
        grid_spacing=iso["grid_spacing_m"],
        surface_distance=iso["surface_distance_m"],
        max_vertices=iso["max_vertices"],
        max_triangles=iso["max_triangles"],
        max_subgrids=iso["max_subgrids"],
    )
    UsdShade.MaterialBindingAPI.Apply(system.GetPrim()).Bind(visual_material)
    UsdShade.MaterialBindingAPI.Apply(points.GetPrim()).Bind(visual_material)
    return {
        "particle_count": len(positions),
        "source_visibility": str(seed.ComputeVisibility()),
    }
