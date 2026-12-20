"""Analytic sphere geometry from the installed PhysX property parser.

The native collider pose includes mesh fitting offsets. Its local AABB includes
inverse authored scale; neither the visual mesh bounds nor its origin is the
physical sphere. Property queries do not advance the simulation.
"""

import math
import threading

import numpy as np

from embodied_studio.simulation.geometry.collision_world import owning_body


def sphere_from_properties(info, world_transform):
    """Validate a native sphere's scaled bounds, volume and body-local center."""
    matrix = np.asarray(world_transform, dtype=float)
    lo, hi = (np.asarray(info[k], dtype=float) for k in ("aabb_local_min", "aabb_local_max"))
    center = np.asarray(info["local_pos"], dtype=float)
    if (
        matrix.shape != (4, 4)
        or lo.shape != (3,)
        or hi.shape != (3,)
        or center.shape != (3,)
        or not all(np.isfinite(v).all() for v in (matrix, lo, hi, center))
        or np.any(hi <= lo)
    ):
        raise ValueError("Invalid native sphere property response")
    scale = np.linalg.norm(matrix[:3, :3], axis=0)
    if (scale <= 0).any():
        raise ValueError("Degenerate sphere transform")
    rotation = matrix[:3, :3] / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise ValueError("Apply sphere frame shear/reflection before collision authoring")
    radii = (hi - lo) * 0.5 * scale
    radius = float(np.mean(radii))
    if not np.allclose(radii, radius, rtol=1e-5, atol=1e-8):
        raise ValueError("Native collider bounds do not describe a sphere")
    if not np.allclose((hi + lo) * scale, 0, atol=1e-7):
        raise ValueError("Unsupported native sphere geometry-center convention")
    volume = float(info["volume"])
    if not math.isfinite(volume) or not np.isclose(volume, 4 / 3 * math.pi * radius**3, rtol=1e-5, atol=1e-12):
        raise ValueError("Native sphere bounds and volume disagree")
    return {"center": center.tolist(), "radius": radius}


def _query(stage, body, collider):
    from omni.physx import get_physx_property_query_interface
    from omni.physx.bindings._physx import PhysxPropertyQueryMode, PhysxPropertyQueryResult
    from pxr import PhysicsSchemaTools, UsdUtils

    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    if stage_id < 0:
        raise ValueError("Native sphere query requires a registered stage")
    collider_id = PhysicsSchemaTools.sdfPathToInt(collider.GetPath())
    received, errors = [], []
    finished = threading.Event()

    def receive(info):
        try:
            if info.result != PhysxPropertyQueryResult.VALID:
                errors.append(f"Native collider query failed: {info.result}")
            elif info.path_id == collider_id and info.stage_id == stage_id:
                received.append(
                    {
                        "aabb_local_min": list(info.aabb_local_min),
                        "aabb_local_max": list(info.aabb_local_max),
                        "local_pos": list(info.local_pos),
                        "volume": float(info.volume),
                    }
                )
        except Exception as exc:
            errors.append(str(exc))

    get_physx_property_query_interface().query_prim(
        stage_id=stage_id,
        prim_id=PhysicsSchemaTools.sdfPathToInt(body.GetPath()),
        query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS,
        timeout_ms=2000,
        finished_fn=finished.set,
        collider_fn=receive,
    )
    # No app.update/render/step: geometry/model waiting must not move physics.
    if not finished.wait(2.25) or errors or len(received) != 1:
        raise ValueError(f"Native sphere query unavailable: {errors or 'missing unique collider response'}")
    return received[0]


def native_sphere(stage, prim):
    """Return center in the owning unscaled rigid frame, or world for statics.

    Static colliders are parsed in a separate anonymous stage with the same
    flattened shape attributes and world transform. Only that query stage gets
    a kinematic owner, because the installed property API requires a rigid body.
    The live stage and its physical representation remain unchanged.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

    if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
        raise ValueError("Native sphere query requires an enabled collider")
    if not prim.IsA(UsdGeom.Sphere) and not (
        prim.IsA(UsdGeom.Mesh) and UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "boundingSphere"
    ):
        raise ValueError("Select a native sphere primitive or boundingSphere approximation")
    body = owning_body(prim)
    world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
    if body is not None:
        data = sphere_from_properties(_query(stage, body, prim), world)
        return {**data, "body": str(body.GetPath()), "source": "native_property_sphere"}

    shadow = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(shadow, 1)
    UsdGeom.SetStageUpAxis(shadow, "Z")
    owner = UsdGeom.Xform.Define(shadow, "/Query")
    UsdPhysics.RigidBodyAPI.Apply(owner.GetPrim()).CreateKinematicEnabledAttr(True)
    Sdf.CopySpec(stage.Flatten(), prim.GetPath(), shadow.GetRootLayer(), "/Query/Collider")
    copy = shadow.GetPrimAtPath("/Query/Collider")
    xform = UsdGeom.Xformable(copy)
    xform.ClearXformOpOrder()
    for attribute in list(copy.GetAttributes()):
        if attribute.GetName().startswith("xformOp:"):
            copy.RemoveProperty(attribute.GetName())
    xform.AddTransformOp(opSuffix="nativeQuery").Set(Gf.Matrix4d(world.T.tolist()))
    cache = UsdUtils.StageCache.Get()
    identity = cache.Insert(shadow)
    try:
        data = sphere_from_properties(_query(shadow, owner.GetPrim(), copy), world)
        return {**data, "body": None, "source": "native_parsed_static_sphere"}
    finally:
        cache.Erase(identity)
