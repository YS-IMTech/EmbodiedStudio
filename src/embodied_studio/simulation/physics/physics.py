"""Explicit rigid parameters shared by the native physics adapters."""

from __future__ import annotations

import json
import math
import re

RIGID_FIELDS = "schema_version materials collision_profiles bodies colliders"
# Optional rigid fields that every adapter passes through to this module.
RIGID_OPTIONAL = ("scene", "implicit_spheres", "runtime_constraints")

# A physics.yml file holds JSON text.
parse_physics_config = json.loads


def require_fields(value, fields, label, *, optional=()):
    required = set(fields.split())
    if not isinstance(value, dict) or not required <= value.keys() or set(value) - required - set(optional):
        raise ValueError(f"{label} requires exactly: {fields}")


# The largest finite float32, the range of native USD float attributes.
FLOAT32_MAX = 3.4028234663852886e38


def require_number(value, label, *, minimum=None, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"{label} out of range")


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def require_prim(path):
    if not isinstance(path, str) or not re.fullmatch(r"/Scene(?:/[A-Za-z_][A-Za-z0-9_]*)*", path):
        raise ValueError("Select an absolute prim path under /Scene")


def rigid_config(config):
    """The shared rigid part of an adapter configuration whose exact fields were checked."""
    return {key: config[key] for key in (*RIGID_FIELDS.split(), *RIGID_OPTIONAL) if key in config}


def region(value):
    require_fields(value, "min_m max_m", "region")
    for key in ("min_m", "max_m"):
        if not isinstance(value[key], list) or len(value[key]) != 3:
            raise ValueError("Region bounds need three metre coordinates")
        for number in value[key]:
            require_number(number, "region coordinate")
    if any(a >= b for a, b in zip(value["min_m"], value["max_m"])):
        raise ValueError("Each region minimum must be below its maximum")


def duration_steps(duration_s, dt):
    """Whole timesteps spanning duration_s; 1e-10 absorbs the float error of the division.

    A final observation window over these steps holds one sample more, and is short
    when fewer samples were observed.
    """
    return math.ceil(duration_s / dt - 1e-10)


INITIAL_VELOCITIES = ("initial_linear_velocity_m_s", "initial_angular_velocity_rad_s")
# Joint prim types a task may create under a declared runtime constraint scope.
RUNTIME_JOINT_TYPES = (
    "PhysicsFixedJoint",
    "PhysicsRevoluteJoint",
    "PhysicsPrismaticJoint",
    "PhysicsJoint",
    "PhysxPhysicsGearJoint",
    "PhysxPhysicsRackAndPinionJoint",
)


def initial_velocities(body):
    """Validate SI input and convert only USD's degree-valued angular attribute.

    Values are authored once for initialization, never reapplied while executing.
    Frames follow UsdPhysicsRigidBodyAPI: the same space as the body's xform.
    """
    result = []
    for name in INITIAL_VELOCITIES:
        value = body.get(name, [0.0, 0.0, 0.0])
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError(f"{name} must contain three finite components")
        converted = []
        for component in value:
            require_number(component, name)
            native = math.degrees(component) if name == INITIAL_VELOCITIES[1] else component
            if not math.isfinite(native) or abs(native) > FLOAT32_MAX:
                raise ValueError(f"{name} cannot be represented by the native float32 attribute")
            converted.append(float(native))
        result.append(converted)
    return tuple(result)


def validate_physics(config: dict) -> dict:
    """Validate configuration shape only; this is not physical acceptance."""
    require_fields(config, RIGID_FIELDS, "physics", optional=RIGID_OPTIONAL)
    from embodied_studio.simulation.physics.rigid.body_controls import BODY_ATTRIBUTES, body_overrides, mass_properties
    from embodied_studio.simulation.physics.simulation_settings import scene_overrides

    scene_overrides(config)
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported rigid physics schema")
    for field in ("materials", "collision_profiles", "bodies", "colliders"):
        if not isinstance(config[field], dict):
            raise ValueError(f"{field} must be a mapping")
    if not config["colliders"]:
        raise ValueError("Declare scene colliders")
    for name, material in config["materials"].items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Material names must be USD identifiers")
        require_fields(
            material, "static_friction dynamic_friction restitution friction_combine restitution_combine", "material"
        )
        for key in ("static_friction", "dynamic_friction", "restitution"):
            require_number(material[key], key, minimum=0, maximum=1 if key == "restitution" else None)
        if material["dynamic_friction"] > material["static_friction"]:
            raise ValueError("Use dynamic friction no greater than static friction")
        for key in ("friction_combine", "restitution_combine"):
            if material[key] not in ("average", "min", "multiply", "max"):
                raise ValueError("Unknown material combination rule")
    for name, profile in config["collision_profiles"].items():
        if not isinstance(name, str) or not name:
            raise ValueError("Name each collision profile")
        require_fields(
            profile,
            "approximation material contact_offset_m rest_offset_m sdf_resolution",
            "collision profile",
            optional=("shrink_wrap",),
        )
        if profile["approximation"] not in ("none", "convexHull", "convexDecomposition", "boundingSphere", "sdf"):
            raise ValueError("Unsupported collision approximation")
        if "shrink_wrap" in profile and (
            type(profile["shrink_wrap"]) is not bool or profile["approximation"] != "convexDecomposition"
        ):
            raise ValueError("shrink_wrap is a boolean for convexDecomposition profiles only")
        if profile["material"] not in config["materials"]:
            raise ValueError("Unknown physics material")
        require_number(profile["contact_offset_m"], "contact offset", minimum=0)
        require_number(profile["rest_offset_m"], "rest offset")
        if profile["contact_offset_m"] <= max(0, profile["rest_offset_m"]):
            raise ValueError("Contact offset must exceed zero and the rest offset")
        resolution = profile["sdf_resolution"]
        if profile["approximation"] == "sdf":
            if type(resolution) is not int or not 16 <= resolution <= 1024:
                raise ValueError("Explicit SDF resolution must be within 16..1024")
        elif resolution is not None:
            raise ValueError("Only SDF colliders use an SDF resolution")
    for path, body in config["bodies"].items():
        require_prim(path)
        if path == "/Scene" or any(path.startswith(other + "/") for other in config["bodies"]):
            raise ValueError("Rigid bodies cannot nest or replace the entire scene")
        require_fields(
            body,
            "mass_kg position_iterations velocity_iterations enable_ccd",
            "rigid body",
            optional=(*BODY_ATTRIBUTES, "mass_properties", "kinematic", *INITIAL_VELOCITIES),
        )
        body_overrides(body)
        linear, angular = initial_velocities(body)
        kinematic = body.get("kinematic", False)
        if type(kinematic) is not bool:
            raise ValueError("kinematic must be an explicit boolean")
        if kinematic and any(v != 0 for v in (*linear, *angular)):
            raise ValueError("Kinematic bodies cannot use dynamic initial velocities")
        inertia = mass_properties(body)
        require_number(body["mass_kg"], "mass", minimum=0)
        if body["mass_kg"] == 0 or type(body["enable_ccd"]) is not bool:
            raise ValueError("Dynamic bodies need positive mass and explicit CCD selection")
        for key, minimum in (("position_iterations", 1), ("velocity_iterations", 0)):
            if type(body[key]) is not int or not minimum <= body[key] <= 255:
                raise ValueError("Invalid solver iteration count")
        shapes = [*config["colliders"], *config.get("implicit_spheres", {})]
        if not inertia and not any(p == path or p.startswith(path + "/") for p in shapes):
            raise ValueError("A body without colliders needs explicit mass_properties")
    for path, name in config["colliders"].items():
        require_prim(path)
        if name not in config["collision_profiles"]:
            raise ValueError("Unknown collider profile")
        dynamic = any(path == p or path.startswith(p + "/") for p in config["bodies"])
        if dynamic and config["collision_profiles"][name]["approximation"] == "none":
            raise ValueError("Dynamic concave meshes require SDF or convex decomposition; no silent hull fallback")
    validate_implicit_spheres(config)
    validate_runtime_constraints(config)
    return config


def validate_implicit_spheres(config):
    """A true sphere collider in its body's frame; the body's mesh stays the visual geometry."""
    if "implicit_spheres" not in config:
        return
    spheres = config["implicit_spheres"]
    if not isinstance(spheres, dict) or not spheres:
        raise ValueError("implicit_spheres must be a nonempty mapping")
    for path, sphere in spheres.items():
        require_prim(path)
        if path.rsplit("/", 1)[0] not in config["bodies"] or path in config["colliders"]:
            raise ValueError("An implicit sphere is a new direct child of a declared rigid body")
        require_fields(sphere, "material radius_m center_m contact_offset_m rest_offset_m", "implicit sphere")
        if sphere["material"] not in config["materials"]:
            raise ValueError("Unknown physics material")
        require_number(sphere["radius_m"], "sphere radius", minimum=0)
        if sphere["radius_m"] == 0:
            raise ValueError("Sphere radius must be positive")
        if not isinstance(sphere["center_m"], list) or len(sphere["center_m"]) != 3:
            raise ValueError("Sphere center needs three coordinates")
        for value in sphere["center_m"]:
            require_number(value, "sphere center")
        require_number(sphere["contact_offset_m"], "contact offset", minimum=0)
        require_number(sphere["rest_offset_m"], "rest offset")
        if sphere["contact_offset_m"] <= max(0, sphere["rest_offset_m"]):
            raise ValueError("Contact offset must exceed zero and the rest offset")


def validate_runtime_constraints(config):
    """Scopes where the task creates constraints between declared bodies while it runs.

    The saved scene never contains them; every reset removes them before the
    initial state is restored.
    """
    if "runtime_constraints" not in config:
        return
    scopes = config["runtime_constraints"]
    if not isinstance(scopes, dict) or not scopes:
        raise ValueError("runtime_constraints must be a nonempty mapping")

    def overlaps(a, b):
        return a == b or a.startswith(b + "/") or b.startswith(a + "/")

    shapes = [*config["bodies"], *config["colliders"], *config.get("implicit_spheres", {})]
    for scope, declared in scopes.items():
        require_prim(scope)
        if scope == "/Scene" or any(overlaps(scope, other) for other in shapes):
            raise ValueError("Runtime constraint scopes stay outside rigid bodies and colliders")
        if any(other != scope and overlaps(scope, other) for other in scopes):
            raise ValueError("Runtime constraint scopes cannot nest")
        require_fields(declared, "joint_types bodies", "runtime constraint scope")
        types, bodies = declared["joint_types"], declared["bodies"]
        if (
            not isinstance(types, list)
            or not types
            or len(set(types)) != len(types)
            or any(t not in RUNTIME_JOINT_TYPES for t in types)
        ):
            raise ValueError(f"Runtime constraint joint types are a nonempty subset of {RUNTIME_JOINT_TYPES}")
        if (
            not isinstance(bodies, list)
            or len(bodies) < 2
            or len(set(bodies)) != len(bodies)
            or any(b not in config["bodies"] for b in bodies)
        ):
            raise ValueError("A runtime constraint scope names at least two declared rigid bodies")


def apply_physics(stage, config: dict):
    """Author in the initialized Isaac runtime. Leave source geometry untouched.

    Existing physics is rejected so a stale or inherited setup cannot silently
    override this configuration. Native simulation checks remain separate.
    """
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    from embodied_studio.simulation.physics.rigid.body_controls import (
        apply_mass_properties,
        inspect_body_controls,
        inspect_kinematic_bodies,
    )

    validate_physics(config)
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Expected metre / Z-up geometry")
    if not stage.GetPrimAtPath("/Scene") or stage.GetPrimAtPath("/Scene/PhysicsMaterials"):
        raise ValueError("Expected an unconfigured /Scene with no PhysicsMaterials namespace collision")
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("Geometry already contains physics; start from the exact unconfigured build")
    # Resolve everything before making changes.
    for path in config["bodies"]:
        if not stage.GetPrimAtPath(path).IsA(UsdGeom.Xform):
            raise ValueError(f"Rigid body needs a geometry assembly Xform: {path}")
    for path in config["colliders"]:
        if not stage.GetPrimAtPath(path).IsA(UsdGeom.Mesh):
            raise ValueError(f"Collider mesh missing: {path}")
    for path in [*config.get("implicit_spheres", {}), *config.get("runtime_constraints", {})]:
        if stage.GetPrimAtPath(path):
            raise ValueError(f"Configured physics would replace existing geometry: {path}")
    for path in config.get("implicit_spheres", {}):
        body = UsdGeom.Xformable(stage.GetPrimAtPath(path.rsplit("/", 1)[0]))
        axes = body.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractRotationMatrix()
        product = axes * axes.GetTranspose()
        if any(abs(product[i][j] - (i == j)) > 1e-6 for i in range(3) for j in range(3)):
            raise ValueError(f"An implicit sphere needs an unscaled, unsheared body frame: {path}")
    materials = {}
    for name, params in config["materials"].items():
        material = UsdShade.Material.Define(stage, f"/Scene/PhysicsMaterials/{name}")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(params["static_friction"])
        api.CreateDynamicFrictionAttr(params["dynamic_friction"])
        api.CreateRestitutionAttr(params["restitution"])
        physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        physx.CreateFrictionCombineModeAttr(params["friction_combine"])
        physx.CreateRestitutionCombineModeAttr(params["restitution_combine"])
        materials[name] = material
    for path, params in config["bodies"].items():
        prim = stage.GetPrimAtPath(path)
        api = UsdPhysics.RigidBodyAPI.Apply(prim)
        api.CreateRigidBodyEnabledAttr(True)
        api.CreateKinematicEnabledAttr(params.get("kinematic", False))
        linear, angular_degrees = initial_velocities(params)
        api.CreateVelocityAttr(Gf.Vec3f(*linear))
        api.CreateAngularVelocityAttr(Gf.Vec3f(*angular_degrees))
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(params["mass_kg"])
        apply_mass_properties(mass, params)
        physx = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        physx.CreateSolverPositionIterationCountAttr(params["position_iterations"])
        physx.CreateSolverVelocityIterationCountAttr(params["velocity_iterations"])
        physx.CreateEnableCCDAttr(params["enable_ccd"])
        if "contact_slop_coefficient" in params:
            physx.CreateContactSlopCoefficientAttr(params["contact_slop_coefficient"])
    inspect_body_controls(stage, config)
    inspect_kinematic_bodies(stage, config)
    for path, name in config["colliders"].items():
        prim = stage.GetPrimAtPath(path)
        params = config["collision_profiles"][name]
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(params["approximation"])
        if params["approximation"] == "sdf":
            PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(params["sdf_resolution"])
        if params.get("shrink_wrap"):
            # Pieces fitted to the mesh. The applied API also brings its fallbacks (32 hulls, 500,000 voxels),
            # which replace the cooker's no-API values (16, 100,000).
            PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim).CreateShrinkWrapAttr(True)
        physx = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        physx.CreateContactOffsetAttr(params["contact_offset_m"])
        physx.CreateRestOffsetAttr(params["rest_offset_m"])
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[params["material"]], materialPurpose="physics")
    for path, params in config.get("implicit_spheres", {}).items():
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.CreateRadiusAttr(params["radius_m"])
        UsdGeom.Xformable(sphere).AddTranslateOp().Set(Gf.Vec3d(*params["center_m"]))
        # Collision only: the body's own mesh stays the rendered geometry.
        UsdGeom.Imageable(sphere).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim()).CreateCollisionEnabledAttr(True)
        physx = PhysxSchema.PhysxCollisionAPI.Apply(sphere.GetPrim())
        physx.CreateContactOffsetAttr(params["contact_offset_m"])
        physx.CreateRestOffsetAttr(params["rest_offset_m"])
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(
            materials[params["material"]], materialPurpose="physics"
        )


def reject_inherited_joints(stage):
    from pxr import UsdPhysics

    if any(prim.IsA(UsdPhysics.Joint) or prim.HasAPI(UsdPhysics.ArticulationRootAPI) for prim in stage.Traverse()):
        raise ValueError("Start from Blender geometry without inherited joints or articulations")


def reject_inherited_soft_physics(stage):
    if any(any("Deformable" in s or "Particle" in s for s in prim.GetAppliedSchemas()) for prim in stage.Traverse()):
        raise ValueError("Start from unconfigured Blender geometry")
