"""Explicit development adapter for the installed PhysX surface-deformable Beta.

Input-specific Blender triangle meshes are required. This is not a calibrated
fabric model, a task loader, or evidence of grasping/folding support.
"""

import re

from embodied_studio.simulation.physics.deformable.fabric import resolve_surface_material
from embodied_studio.simulation.physics.deformable.fabric_visual import create_render_hierarchy, validate_render_surface
from embodied_studio.simulation.physics.physics import (
    RIGID_FIELDS,
    RIGID_OPTIONAL,
    apply_physics,
    reject_inherited_soft_physics,
    require_fields,
    require_number,
    require_prim,
    rigid_config,
    validate_physics,
)

ADAPTER = "surface_deformable_beta"
LIMITATIONS = [
    "Development adapter; production cloth representation and material values are not frozen.",
    "One simulation/collision triangle mesh per sheet; optional native-skinned render shell.",
    "Grasp attachments only on a surface that declares grasp_attachment (R1 Pro and ARX X5 jaws), with no slip limit.",
    "Beside a grasp attachment, solver node velocities read up to metres per second without matching motion.",
    "Passive observations do not qualify contact holding, folding, robot manipulation or task scoring.",
    "Post-release ground penetration varied across fixtures on the current runtime.",
]


def validate_surface(config):
    require_fields(
        config,
        RIGID_FIELDS + " adapter experimental surface_materials surface_bodies",
        "surface physics",
        optional=RIGID_OPTIONAL,
    )
    if config["adapter"] != ADAPTER or config["experimental"] is not True:
        raise ValueError("Explicitly select surface_deformable_beta with experimental: true")
    validate_physics(rigid_config(config))
    for field in ("surface_materials", "surface_bodies"):
        if not isinstance(config[field], dict) or not config[field]:
            raise ValueError(f"Provide nonempty {field}")
    for name, material in config["surface_materials"].items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Surface material names must be USD identifiers")
        resolve_surface_material(material)
    for path, body in config["surface_bodies"].items():
        require_prim(path)
        if (
            path == "/Scene"
            or path in config["colliders"]
            or any(
                path == other or path.startswith(other + "/") or other.startswith(path + "/")
                for other in config["bodies"]
            )
        ):
            raise ValueError("Surface meshes must be separate from rigid bodies and rigid colliders")
        require_fields(
            body,
            "material mass_kg contact_offset_m rest_offset_m position_iterations "
            "self_collision speculative_ccd collision_pair_update_frequency collision_iteration_multiplier"
            + (" linear_damping_per_s" if "linear_damping_per_s" in body else "")
            + (" self_collision_filter_distance_m" if "self_collision_filter_distance_m" in body else "")
            + (" max_linear_velocity_m_s" if "max_linear_velocity_m_s" in body else ""),
            "surface body",
            optional=("render_surface", "grasp_attachment"),
        )
        if "render_surface" in body:
            validate_render_surface(body["render_surface"])
        if "grasp_attachment" in body and type(body["grasp_attachment"]) is not bool:
            raise ValueError("grasp_attachment must be an explicit boolean")
        if "linear_damping_per_s" in body:
            require_number(body["linear_damping_per_s"], "surface linear damping", minimum=0)
        if "max_linear_velocity_m_s" in body:
            value = body["max_linear_velocity_m_s"]
            require_number(value, "surface maximum velocity")
            if value != -1 and value <= 0:
                raise ValueError("Surface maximum velocity must be positive, or -1 for native adaptive limiting")
        if body["material"] not in config["surface_materials"]:
            raise ValueError("Unknown surface material")
        require_number(body["mass_kg"], "surface mass", minimum=0)
        if body["mass_kg"] == 0:
            raise ValueError("Surface mass must be positive")
        require_number(body["rest_offset_m"], "surface rest offset", minimum=0)
        require_number(body["contact_offset_m"], "surface contact offset", minimum=0)
        if body["contact_offset_m"] <= body["rest_offset_m"]:
            raise ValueError("Surface contact offset must exceed rest offset")
        if "self_collision_filter_distance_m" in body:
            require_number(
                body["self_collision_filter_distance_m"],
                "surface self collision filter distance",
                minimum=2 * body["rest_offset_m"],
            )
        for key in ("self_collision", "speculative_ccd"):
            if type(body[key]) is not bool:
                raise ValueError(f"{key} must be an explicit boolean")
        for key in ("position_iterations", "collision_pair_update_frequency", "collision_iteration_multiplier"):
            if type(body[key]) is not int or not 1 <= body[key] <= 255:
                raise ValueError(f"{key} must be an integer within 1..255")
        if body["collision_pair_update_frequency"] > body["position_iterations"]:
            raise ValueError("Surface collision pair updates cannot exceed position iterations")
        if body["collision_iteration_multiplier"] > body["position_iterations"] // 2:
            raise ValueError("Surface collision multiplier cannot exceed half the position iterations")
    return config


def validate_triangle_mesh(points, counts, indices):
    """Reject invalid input before the native helper can cook different geometry."""
    import numpy as np

    from embodied_studio.simulation.geometry.collision_world import edge_counts

    xyz = np.asarray(points, dtype=float)
    faces = np.asarray(indices)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3 or not np.isfinite(xyz).all():
        raise ValueError("Surface mesh needs finite 3D vertices")
    if not len(counts) or any(count != 3 for count in counts) or len(faces) != len(counts) * 3:
        raise ValueError("Surface mesh must already be triangulated in Blender")
    if faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(xyz):
        raise ValueError("Invalid surface triangle indices")
    triangles = faces.reshape(-1, 3)
    if len(np.unique(faces)) != len(xyz):
        raise ValueError("Surface mesh contains unused vertices")
    area = np.linalg.norm(
        np.cross(xyz[triangles[:, 1]] - xyz[triangles[:, 0]], xyz[triangles[:, 2]] - xyz[triangles[:, 0]]), axis=1
    )
    if (area <= 0).any():
        raise ValueError("Surface mesh contains degenerate triangles")
    if edge_counts(triangles)[1].max() > 2:
        raise ValueError("Surface mesh contains nonmanifold edges")


def prepare_surface(stage, config):
    """Validate geometry before any composed physics is authored."""
    from pxr import UsdGeom

    validate_surface(config)
    if stage.GetPrimAtPath("/Scene/SurfaceMaterials"):
        raise ValueError("Reserved SurfaceMaterials namespace already exists")
    reject_inherited_soft_physics(stage)
    for path in config["surface_bodies"]:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError(f"Surface triangle mesh missing: {path}")
        mesh = UsdGeom.Mesh(prim)
        try:
            validate_triangle_mesh(
                mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc


def apply_surface(stage, config):
    prepare_surface(stage, config)
    apply_physics(stage, rigid_config(config))
    return author_surface(stage, config)


def author_surface(stage, config):
    """Author a previously validated family after common rigid setup."""
    from omni.physx.scripts import deformableUtils, physicsUtils
    from pxr import PhysxSchema

    resolved_materials = {
        name: resolve_surface_material(material) for name, material in config["surface_materials"].items()
    }
    for name, material in resolved_materials.items():
        if not deformableUtils.add_surface_deformable_material(
            stage,
            f"/Scene/SurfaceMaterials/{name}",
            dynamic_friction=material["dynamic_friction"],
            youngs_modulus=material["youngs_modulus_pa"],
            poissons_ratio=material["poissons_ratio"],
            surface_thickness=material["thickness_m"],
            surface_bend_stiffness=material["bend_stiffness"],
        ):
            raise ValueError(f"Installed runtime cannot create surface material: {name}")
    for path, body in config["surface_bodies"].items():
        prim = stage.GetPrimAtPath(path)
        if "render_surface" in body:
            sim_prim = create_render_hierarchy(stage, path, body["render_surface"])
        else:
            if not deformableUtils.set_physics_surface_deformable_body(stage, prim.GetPath()):
                raise ValueError(f"Installed runtime cannot create surface body: {path}")
            sim_prim = prim
        if not prim.ApplyAPI("PhysxSurfaceDeformableBodyAPI"):
            raise ValueError("Installed runtime lacks PhysxSurfaceDeformableBodyAPI")
        attributes = {
            "omniphysics:mass": body["mass_kg"],
            "physxDeformableBody:selfCollision": body["self_collision"],
            "physxDeformableBody:enableSpeculativeCCD": body["speculative_ccd"],
            "physxDeformableBody:solverPositionIterationCount": body["position_iterations"],
            "physxDeformableBody:collisionPairUpdateFrequency": body["collision_pair_update_frequency"],
            "physxDeformableBody:collisionIterationMultiplier": body["collision_iteration_multiplier"],
        }
        if "linear_damping_per_s" in body:
            attributes["physxDeformableBody:linearDamping"] = body["linear_damping_per_s"]
        if "max_linear_velocity_m_s" in body:
            attributes["physxDeformableBody:maxLinearVelocity"] = body["max_linear_velocity_m_s"]
        if "self_collision_filter_distance_m" in body:
            attributes["physxDeformableBody:selfCollisionFilterDistance"] = body["self_collision_filter_distance_m"]
        for name, value in attributes.items():
            attribute = prim.GetAttribute(name)
            if not attribute or not attribute.Set(value):
                raise ValueError(f"Cannot set {path} {name}")
        collision = PhysxSchema.PhysxCollisionAPI.Apply(sim_prim)
        collision.CreateContactOffsetAttr(body["contact_offset_m"])
        collision.CreateRestOffsetAttr(body["rest_offset_m"])
        physicsUtils.add_physics_material_to_prim(stage, prim, f"/Scene/SurfaceMaterials/{body['material']}")
    return {"resolved_surface_materials": resolved_materials}


def node_measurements(initial, positions, velocities):
    """World-space metrics with float64 reduction and best-fit rigid motion removed."""
    import numpy as np

    original = np.asarray(initial, dtype=np.float64)
    x = np.asarray(positions, dtype=np.float64)
    velocity = np.asarray(velocities, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or len(x) < 3
        or x.shape != original.shape
        or velocity.shape != x.shape
        or not all(np.isfinite(v).all() for v in (original, x, velocity))
    ):
        raise ValueError("Invalid native surface node arrays")
    origin = original - original.mean(0)
    centered = x - x.mean(0)
    u, _, vt = np.linalg.svd(origin.T @ centered)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    residual = centered - origin @ (u @ correction @ vt)
    lo, hi = x.min(0), x.max(0)
    # A mean is inside its coordinate bounds mathematically. Float64 reduction
    # can exceed a zero-thickness axis by one ULP (e.g. three z=0.1 nodes).
    centroid = np.clip(x.mean(0), lo, hi)
    return {
        "min_m": lo.tolist(),
        "max_m": hi.tolist(),
        "centroid_m": centroid.tolist(),
        "max_speed_m_s": float(np.linalg.norm(velocity, axis=1).max()),
        "shape_residual_rms_m": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
        "max_displacement_m": float(np.linalg.norm(x - original, axis=1).max()),
    }


def node_diagnostics(positions, velocities):
    """Locate measured motion/clearance extrema without inferring contact causes.

    Native simulation node IDs refer to the triangle arrays retained in nodes.npz,
    not necessarily the original Blender vertex ordering.
    """
    import numpy as np

    x = np.asarray(positions, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not len(x)
        or v.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid native surface node arrays")
    speeds = np.linalg.norm(v, axis=1)

    def witness(index):
        return {"node_index": int(index), "position_m": x[index].tolist(), "velocity_m_s": v[index].tolist()}

    return {
        "node_count": len(x),
        "fastest_node": witness(int(np.argmax(speeds))),
        "lowest_node": witness(int(np.argmin(x[:, 2]))),
        "rms_speed_m_s": float(np.sqrt(np.mean(speeds**2))),
        "centroid_velocity_m_s": v.mean(0).tolist(),
    }
