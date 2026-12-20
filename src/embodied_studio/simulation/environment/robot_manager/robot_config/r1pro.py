"""Galaxea R1 Pro preset using the pinned OmniGibson robot asset.

The six virtual base joints belong to the official asset. The planar adapter
commands x/y/yaw; z/roll/pitch remain passive as in the upstream controller.
Grasping is native contact; a surface that declares grasp_attachment also holds the
nodes pinched between a closed jaw's fingers (simulation/physics/deformable/surface_grasp.py).
"""

from pathlib import Path

BASE_JOINTS = (
    "base_footprint_x_joint",
    "base_footprint_y_joint",
    "base_footprint_rz_joint",
)
PASSIVE_BASE_JOINTS = (
    "base_footprint_z_joint",
    "base_footprint_rx_joint",
    "base_footprint_ry_joint",
)
TORSO_JOINTS = tuple(f"torso_joint{i}" for i in range(1, 5))
ARM_JOINTS = {side: tuple(f"{side}_arm_joint{i}" for i in range(1, 8)) for side in ("left", "right")}
GRIPPER_JOINTS = {side: tuple(f"{side}_gripper_finger_joint{i}" for i in (1, 2)) for side in ("left", "right")}
# Finger joint travel of an R1 Pro gripper; a normalized gripper value scales it.
GRIPPER_TRAVEL_M = 0.05
# The motor finger first, as in GRIPPER_JOINTS.
FINGER_LINKS = {side: tuple(f"{side}_gripper_finger_link{i}" for i in (1, 2)) for side in ("left", "right")}
# The pinned upstream cuRobo sphere preset, relative to the robot asset folder.
CUROBO_PRESET = "curobo/r1pro_description_curobo_default.yaml"
WHEEL_LINKS = tuple(f"wheel_motor_link{i}" for i in (1, 2, 3))
# Vendor URDF torque ceilings: arm joints 1-7 and each torso joint.
ARM_EFFORT_NM = (55.0, 55.0, 25.0, 25.0, 18.0, 18.0, 18.0)
TORSO_EFFORT_NM = 100.0
# Base drive cap, N on x/y and N m on yaw; the vendor publishes no thrust. The pinned wheel spheres slide
# on the floor: 333 N at 0.3 m/s on the highest-friction C01-C05 floor (dynamic friction 0.70), plus the
# 98.4 kg that moves with the base at an assumed 1 m/s^2, gives 432 N. Yaw needs 109 N m on that floor.
BASE_EFFORT = 440.0
# That assumed x/y acceleration, m/s^2: the executor stretches a short base move so it asks no more.
BASE_ACCELERATION = 1.0
# The executor bounds every commanded speed (arm paths 1.5 rad/s, torso 0.5 rad/s, fingers 0.05 m/s).
# The PhysX joint velocity limit stays far above them: near those speeds it also caps the torque a
# blocked joint applies, to about 2 N m at the wrists and 7 N at the fingers.
ENGINE_SPEED_LIMIT = 100.0
# Rubber finger pads, the same contact material the ARX asset binds to its fingers.
FINGER_PAD = {"static_friction": 0.9, "dynamic_friction": 0.7, "restitution": 0.0}


def get_robot_config():
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets.articulation import ArticulationCfg
    import isaaclab.sim as sim_utils

    from embodied_studio.simulation.environment.paths import ROBOTS_PATH

    usd_path = (Path(ROBOTS_PATH) / "r1pro/usd/r1pro.usda").resolve(strict=True)
    defaults = {name: 0.0 for name in (*BASE_JOINTS, *PASSIVE_BASE_JOINTS)}
    defaults.update(dict(zip(TORSO_JOINTS, (1.025, -1.45, -0.47, 0.0))))
    for side in ARM_JOINTS:
        defaults.update(dict.fromkeys(ARM_JOINTS[side], 0.0))
        defaults.update(dict.fromkeys(GRIPPER_JOINTS[side], 0.05))
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=True,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=defaults),
        actuators={
            "base": ImplicitActuatorCfg(
                joint_names_expr=list(BASE_JOINTS),
                effort_limit_sim=BASE_EFFORT,
                velocity_limit_sim=1.0,
                stiffness=0.0,
                # Upstream BaseController.DEFAULT_ISAAC_KP is also its default
                # velocity-drive damping when use_impedances=False.
                damping=1e7,
            ),
            "passive_base": ImplicitActuatorCfg(
                joint_names_expr=list(PASSIVE_BASE_JOINTS),
                effort_limit_sim=0.0,
                stiffness=0.0,
                damping=0.0,
            ),
            "torso": ImplicitActuatorCfg(
                joint_names_expr=list(TORSO_JOINTS),
                effort_limit_sim=TORSO_EFFORT_NM,
                velocity_limit_sim=ENGINE_SPEED_LIMIT,
                stiffness=1e7,
                damping=1e5,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=[name for names in ARM_JOINTS.values() for name in names],
                effort_limit_sim={
                    name: ARM_EFFORT_NM[i] for names in ARM_JOINTS.values() for i, name in enumerate(names)
                },
                velocity_limit_sim=ENGINE_SPEED_LIMIT,
                stiffness=1e7,
                damping=1e5,
            ),
            "grippers": ImplicitActuatorCfg(
                joint_names_expr=[name for names in GRIPPER_JOINTS.values() for name in names],
                effort_limit_sim=100.0,
                velocity_limit_sim=ENGINE_SPEED_LIMIT,
                stiffness=1e7,
                damping=1e5,
            ),
        },
    )


def configure_native_collisions(stage, prim_path, definition_path):
    """Apply the asset's declared adjacent-link exclusions, finger pads and coupled fingers, without grasp aids."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
    import yaml

    definition = yaml.safe_load(Path(definition_path).read_text())
    root = stage.GetPrimAtPath(prim_path)
    if not root:
        raise ValueError("Spawn the R1 Pro articulation before configuring contacts")
    # Match the upstream gravity-compensation boundary: arm/trunk gravity is
    # compensated, while the base and its fixed wheel subtree retain weight.
    # Disabling gravity on the base as well causes it to float after contact.
    gravity_links = ["base_link", *(f"steer_motor_link{i}" for i in (1, 2, 3)), *WHEEL_LINKS]
    for name in gravity_links:
        link = stage.GetPrimAtPath(f"{prim_path}/{name}")
        if not link:
            raise ValueError(f"Missing R1 Pro base gravity link: {name}")
        PhysxSchema.PhysxRigidBodyAPI.Apply(link).CreateDisableGravityAttr(False)
    # Use the pinned wheel spheres explicitly. PhysX's mesh boundingSphere
    # encloses the mesh AABB (about 102 mm radius for a 70 mm wheel), lifting
    # the chassis by about 33 mm. That differs from both the visible tread
    # and the upstream planner's 75 mm support sphere.
    planner_path = Path(definition_path).parent / CUROBO_PRESET
    wheel_spheres = yaml.safe_load(planner_path.read_text())["robot_cfg"]["kinematics"]["collision_spheres"]
    for name in WHEEL_LINKS:
        records = wheel_spheres[name]
        if len(records) != 1 or records[0]["radius"] <= 0:
            raise ValueError(f"R1 Pro preset must define one positive wheel sphere: {name}")
        source_colliders = []
        for prim in list(Usd.PrimRange(stage.GetPrimAtPath(f"{prim_path}/{name}"))):
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                source_colliders.append(prim)
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if not source_colliders:
            raise ValueError(f"R1 Pro wheel has no source collision geometry: {name}")
        spec = records[0]
        sphere = UsdGeom.Sphere.Define(stage, f"{prim_path}/{name}/native_wheel_contact")
        sphere.CreateRadiusAttr(float(spec["radius"]))
        transform = UsdGeom.Xformable(sphere)
        transform.ClearXformOpOrder()
        transform.AddTranslateOp().Set(Gf.Vec3d(*map(float, spec["center"])))
        UsdGeom.Imageable(sphere).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim()).CreateCollisionEnabledAttr(True)
        # Preserve the original contact offsets and any explicit material.
        source = source_colliders[0]
        for attribute in ("physxCollision:contactOffset", "physxCollision:restOffset"):
            value = source.GetAttribute(attribute)
            if value and value.HasAuthoredValueOpinion():
                PhysxSchema.PhysxCollisionAPI.Apply(sphere.GetPrim())
                sphere.GetPrim().GetAttribute(attribute).Set(value.Get())
        material, _ = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial(materialPurpose="physics")
        if material:
            UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material, materialPurpose="physics")
    # The asset has no physics materials; give the finger colliders rubber pads.
    pad = UsdShade.Material.Define(stage, f"{prim_path}/finger_pad_material")
    pad_physics = UsdPhysics.MaterialAPI.Apply(pad.GetPrim())
    pad_physics.CreateStaticFrictionAttr(FINGER_PAD["static_friction"])
    pad_physics.CreateDynamicFrictionAttr(FINGER_PAD["dynamic_friction"])
    pad_physics.CreateRestitutionAttr(FINGER_PAD["restitution"])
    pad_combine = PhysxSchema.PhysxMaterialAPI.Apply(pad.GetPrim())
    pad_combine.CreateFrictionCombineModeAttr("average")
    pad_combine.CreateRestitutionCombineModeAttr("average")
    for side in ("left", "right"):
        for link in FINGER_LINKS[side]:
            colliders = [
                p
                for p in Usd.PrimRange(stage.GetPrimAtPath(f"{prim_path}/{link}"))
                if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            if not colliders:
                raise ValueError(f"R1 Pro finger has no collision geometry: {link}")
            for prim in colliders:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(pad, materialPurpose="physics")
    # Each gripper has one motor, so its second finger mirrors the first (joint2 - joint1 = 0, both opening
    # positive). Two independent force-limited fingers would let a sideways load push a held object across.
    for side, (first, second) in GRIPPER_JOINTS.items():
        joint = stage.GetPrimAtPath(f"{prim_path}/{side}_gripper_link/{second}")
        reference = stage.GetPrimAtPath(f"{prim_path}/{side}_gripper_link/{first}")
        if not joint or not reference:
            raise ValueError(f"Missing R1 Pro finger joints: {side}")
        mimic = PhysxSchema.PhysxMimicJointAPI.Apply(joint, "rotX")
        mimic.CreateReferenceJointRel().SetTargets([reference.GetPath()])
        mimic.CreateGearingAttr(-1.0)
        mimic.CreateOffsetAttr(0.0)
    for first, second in definition.get("disabled_collision_pairs", []):
        a = stage.GetPrimAtPath(f"{prim_path}/{first}")
        b = stage.GetPrimAtPath(f"{prim_path}/{second}")
        if not a or not b:
            raise ValueError(f"Missing R1 Pro collision link: {first}, {second}")
        UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel().AddTarget(b.GetPath())
    # EEF marker volumes are not physical fingers. These markers are retained
    # for pose lookup and must not introduce grasping contact surfaces.
    for side in ("left", "right"):
        marker = stage.GetPrimAtPath(f"{prim_path}/{side}_eef_link")
        if marker:
            # Upstream Robot._initialize hides this diagnostic grasp frame.
            # Keep the real gripper/fingers visible and physically unchanged.
            UsdGeom.Imageable(marker).MakeInvisible()
            for prim in Usd.PrimRange(marker):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
