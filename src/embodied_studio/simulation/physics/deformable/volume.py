"""Explicit experimental volume-deformable adapter for pinned PhysX 107.3 Beta.

Blender owns the visible watertight mesh. Native cooking supplies separate
simulation and collision tetrahedra. Their nodes are not interchangeable.
"""

import re

from embodied_studio.simulation.physics.deformable.surface import validate_triangle_mesh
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

ADAPTER = "volume_deformable_beta"
LIMITATIONS = [
    "Experimental pinned-runtime adapter; no production representation or calibrated material is frozen.",
    "Closed Blender triangle meshes only; no tearing, plasticity, attachments or robot qualification.",
    "Simulation cage nodes may differ from the contact surface; measure both independently.",
    "Large concentrated loads can invert tetrahedra; retain failures and inspect volume-quality checks.",
]


def validate_volume(config):
    require_fields(
        config,
        RIGID_FIELDS + " adapter experimental volume_materials volume_bodies",
        "volume physics",
        optional=RIGID_OPTIONAL,
    )
    if config["adapter"] != ADAPTER or config["experimental"] is not True:
        raise ValueError("Explicitly select volume_deformable_beta with experimental: true")
    validate_physics(rigid_config(config))
    for key in ("volume_materials", "volume_bodies"):
        if not isinstance(config[key], dict) or not config[key]:
            raise ValueError(f"Provide nonempty {key}")
    for name, material in config["volume_materials"].items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Volume material names must be USD identifiers")
        require_fields(
            material, "youngs_modulus_pa poissons_ratio dynamic_friction elasticity_damping", "volume material"
        )
        for key in ("youngs_modulus_pa", "dynamic_friction", "elasticity_damping"):
            require_number(material[key], key, minimum=0)
        if material["youngs_modulus_pa"] == 0:
            raise ValueError("Young's modulus must be positive")
        require_number(material["poissons_ratio"], "Poisson ratio", minimum=0, maximum=0.499)
    for path, body in config["volume_bodies"].items():
        require_prim(path)
        if path == "/Scene" or any(
            path == p or path.startswith(p + "/") or p.startswith(path + "/")
            for p in [*config["bodies"], *config["colliders"], *(p for p in config["volume_bodies"] if p != path)]
        ):
            raise ValueError("Volume roots must be separate from rigid bodies/colliders and other volumes")
        require_fields(
            body,
            "mesh material mass_kg contact_offset_m rest_offset_m position_iterations "
            "self_collision speculative_ccd hex_resolution linear_damping_per_s"
            + (" collision_mesh" if "collision_mesh" in body else ""),
            "volume body",
        )
        if "collision_mesh" in body:
            cooking = body["collision_mesh"]
            require_fields(
                cooking, "remeshing_resolution target_triangle_count force_conforming", "collision remeshing"
            )
            for key in ("remeshing_resolution", "target_triangle_count"):
                if type(cooking[key]) is not int or not 0 <= cooking[key] <= 2**32 - 1:
                    raise ValueError("Collision mesh counts must be nonnegative native uint values; zero is automatic")
            if type(cooking["force_conforming"]) is not bool:
                raise ValueError("Collision mesh force_conforming must be an explicit boolean")
        require_prim(body["mesh"])
        if not body["mesh"].startswith(path + "/"):
            raise ValueError("Visible Blender mesh must be inside its volume root")
        if body["material"] not in config["volume_materials"]:
            raise ValueError("Unknown volume material")
        for key in ("mass_kg", "contact_offset_m", "rest_offset_m", "linear_damping_per_s"):
            require_number(body[key], key, minimum=0)
        if body["mass_kg"] == 0 or body["contact_offset_m"] <= body["rest_offset_m"]:
            raise ValueError("Positive mass and contact offset greater than rest offset are required")
        for key in ("self_collision", "speculative_ccd"):
            if type(body[key]) is not bool:
                raise ValueError(f"{key} must be an explicit boolean")
        if type(body["position_iterations"]) is not int or not 1 <= body["position_iterations"] <= 255:
            raise ValueError("Position iterations must be in 1..255")
        if type(body["hex_resolution"]) is not int or not 1 <= body["hex_resolution"] <= 128:
            raise ValueError("Choose explicit hexahedral resolution in 1..128")
    return config


def validate_closed_mesh(points, counts, indices):
    import numpy as np

    validate_triangle_mesh(points, counts, indices)
    triangles = np.asarray(indices).reshape(-1, 3)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    unique, inverse, count = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    orientation = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1), minlength=len(unique))
    if (count != 2).any() or (orientation != 0).any():
        raise ValueError("Volume mesh must be closed with consistently oriented faces")


def prepare_volume(stage, config):
    """Validate geometry before any composed physics is authored."""
    from pxr import Usd, UsdGeom

    validate_volume(config)
    if stage.GetPrimAtPath("/Scene/VolumeMaterials"):
        raise ValueError("Reserved VolumeMaterials namespace already exists")
    reject_inherited_soft_physics(stage)
    for path, body in config["volume_bodies"].items():
        root = stage.GetPrimAtPath(path)
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(body["mesh"]))
        if not root or not root.IsA(UsdGeom.Xform) or not mesh:
            raise ValueError(f"Missing volume Xform/visible mesh: {path}")
        meshes = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)]
        if meshes != [body["mesh"]]:
            raise ValueError("Each volume root must contain exactly its declared visible mesh")
        validate_closed_mesh(
            mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
        )
        for child in ("Simulation", "Collision"):
            if stage.GetPrimAtPath(path + "/" + child):
                raise ValueError("Reserved native tet mesh path already exists")


def apply_volume(stage, config):
    prepare_volume(stage, config)
    apply_physics(stage, rigid_config(config))
    return author_volume(stage, config)


def author_volume(stage, config):
    """Author a previously validated family after common rigid setup."""
    from omni.physx import get_physx_cooking_interface
    from omni.physx.scripts import deformableUtils, physicsUtils
    from pxr import PhysxSchema, UsdGeom

    for name, material in config["volume_materials"].items():
        path = f"/Scene/VolumeMaterials/{name}"
        if not deformableUtils.add_deformable_material(
            stage,
            path,
            dynamic_friction=material["dynamic_friction"],
            youngs_modulus=material["youngs_modulus_pa"],
            poissons_ratio=material["poissons_ratio"],
        ):
            raise ValueError("Installed runtime cannot create volume material")
        prim = stage.GetPrimAtPath(path)
        if not prim.ApplyAPI("PhysxDeformableMaterialAPI"):
            raise ValueError("Installed runtime lacks Beta material API")
        if not prim.GetAttribute("physxDeformableMaterial:elasticityDamping").Set(material["elasticity_damping"]):
            raise ValueError("Cannot set material damping")
    for path, body in config["volume_bodies"].items():
        simulation, collision = path + "/Simulation", path + "/Collision"
        if not deformableUtils.create_auto_volume_deformable_hierarchy(
            stage, path, simulation, collision, body["mesh"], True, "collision_mesh" in body, True
        ):
            raise ValueError(f"Cannot create native volume hierarchy: {path}")
        prim = stage.GetPrimAtPath(path)
        if "collision_mesh" in body:
            # Distinct from the hexahedral simulation resolution; without collision_mesh nothing is remeshed.
            cooking = body["collision_mesh"]
            for name, value in {
                "autoDeformableMeshSimplificationEnabled": True,
                "remeshingEnabled": True,
                "remeshingResolution": cooking["remeshing_resolution"],
                "targetTriangleCount": cooking["target_triangle_count"],
                "forceConforming": cooking["force_conforming"],
            }.items():
                if not prim.GetAttribute("physxDeformableBody:" + name).Set(value):
                    raise ValueError(f"Installed runtime cannot configure collision mesh: {name}")
        if not prim.ApplyAPI("PhysxBaseDeformableBodyAPI"):
            raise ValueError("Installed runtime lacks Beta body API")
        for name, value in {
            "omniphysics:mass": body["mass_kg"],
            "physxDeformableBody:resolution": body["hex_resolution"],
            "physxDeformableBody:selfCollision": body["self_collision"],
            "physxDeformableBody:enableSpeculativeCCD": body["speculative_ccd"],
            "physxDeformableBody:solverPositionIterationCount": body["position_iterations"],
            "physxDeformableBody:linearDamping": body["linear_damping_per_s"],
        }.items():
            if not prim.GetAttribute(name).Set(value):
                raise ValueError(f"Cannot set {path} {name}")
        contact = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(collision))
        contact.CreateContactOffsetAttr(body["contact_offset_m"])
        contact.CreateRestOffsetAttr(body["rest_offset_m"])
        physicsUtils.add_physics_material_to_prim(stage, prim, f"/Scene/VolumeMaterials/{body['material']}")
        # Cooking requires this stage to be the current USD context (see worker).
        get_physx_cooking_interface().cook_auto_deformable_body(path)
        for mesh_path in (simulation, collision):
            cooked = UsdGeom.TetMesh(stage.GetPrimAtPath(mesh_path))
            if not cooked or not len(cooked.GetPointsAttr().Get() or []):
                raise ValueError(f"Native tetrahedral cooking failed: {mesh_path}")


def tetrahedral_measurements(initial, positions, elements):
    """Signed volume ratios and a localized worst element; never hide inversion."""
    import numpy as np

    original, x = np.asarray(initial, dtype=float), np.asarray(positions, dtype=float)
    cells = np.asarray(elements)
    if (
        original.ndim != 2
        or original.shape[1] != 3
        or x.shape != original.shape
        or not np.isfinite(original).all()
        or not np.isfinite(x).all()
        or cells.ndim != 2
        or cells.shape[1] != 4
        or len(cells) == 0
        or cells.dtype.kind not in "iu"
        or cells.min() < 0
        or cells.max() >= len(x)
    ):
        raise ValueError("Invalid native tetrahedral arrays")

    def signed_volume(points):
        t = points[cells]
        return np.einsum("ij,ij->i", t[:, 1] - t[:, 0], np.cross(t[:, 2] - t[:, 0], t[:, 3] - t[:, 0])) / 6

    rest = signed_volume(original)
    if (rest == 0).any():
        raise ValueError("Degenerate initial native tetrahedra")
    ratios = signed_volume(x) / rest
    worst = int(np.argmin(ratios))
    return {
        "minimum_ratio": float(ratios[worst]),
        "maximum_ratio": float(ratios.max()),
        "inverted_elements": int(np.sum(ratios <= 0)),
        "element_count": len(cells),
        "worst_element": {
            "index": worst,
            "node_indices": cells[worst].tolist(),
            "positions_m": x[cells[worst]].tolist(),
        },
    }
