"""Explicit tree articulations for development construction and native checks.

All distances are metres, angles radians, masses kilograms and efforts N/Nm.
Drive stiffness/damping use N/m, Ns/m or Nm/rad, Nms/rad. USD angular
coordinates use degrees, so angular drive gains need the inverse conversion.
A joint's optional friction is PhysX static/dynamic friction effort (N or Nm).
A preloaded spring drive rests on one limit and still presses into it with its
preload effort, so its native target lies preload/stiffness beyond that limit.
No object-name inference, pose snapping, infinite drives or grasp attachments.
"""

import math

from embodied_studio.simulation.physics.physics import (
    RIGID_FIELDS,
    RIGID_OPTIONAL,
    apply_physics,
    reject_inherited_joints,
    require_fields,
    require_number,
    require_prim,
    rigid_config,
    validate_physics,
)

ADAPTER = "jointed_rigid"
# PhysxJointAxisAPI instance per joint kind; its friction efforts are N (linear) or N m (angular).
AXIS_INSTANCE = {"revolute": "angular", "prismatic": "linear"}
LIMITATIONS = [
    "Development tree articulations: fixed, revolute and prismatic joints only.",
    "No closed loops, breakable connections, cloth attachments or automatic task qualification.",
    "A driven fixture is a mechanism diagnostic, not a robot policy or manipulation result.",
]


def vector(value, size, label):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{label} needs {size} coordinates")
    for number in value:
        require_number(number, label)


def validate_joint_frames(joint):
    for key in ("position0_m", "position1_m"):
        vector(joint[key], 3, key)
    for key in ("rotation0_wxyz", "rotation1_wxyz"):
        vector(joint[key], 4, key)
        if not math.isclose(sum(v * v for v in joint[key]), 1, abs_tol=1e-6):
            raise ValueError("Joint frame quaternion must be normalized")


def require_zero_frames(path, joint, transforms):
    """Both joint frames must coincide in the world: the native engine must not snap assembly poses."""
    from pxr import Gf

    frames = []
    for index, transform in enumerate(transforms):
        local = Gf.Matrix4d(1)
        q = joint[f"rotation{index}_wxyz"]
        local.SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        local.SetTranslateOnly(Gf.Vec3d(*joint[f"position{index}_m"]))
        frames.append(local * transform)
    gap = (frames[0].ExtractTranslation() - frames[1].ExtractTranslation()).GetLength()
    rotation_gap = max(abs(frames[0][i][j] - frames[1][i][j]) for i in range(3) for j in range(3))
    if gap > 1e-5 or rotation_gap > 1e-5:
        raise ValueError(
            f"Joint zero frames disagree: {path}; position gap {gap} m, rotation matrix gap {rotation_gap}"
        )


def author_joint_frame(joint, spec, index):
    """Author one side's local joint frame: position first, then rotation."""
    from pxr import Gf

    getattr(joint, f"CreateLocalPos{index}Attr")(Gf.Vec3f(*spec[f"position{index}_m"]))
    q = spec[f"rotation{index}_wxyz"]
    getattr(joint, f"CreateLocalRot{index}Attr")(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))


def validate_mechanism(config):
    require_fields(
        config,
        RIGID_FIELDS + " adapter experimental articulations joints",
        "mechanism physics",
        optional=RIGID_OPTIONAL,
    )
    if config["adapter"] != ADAPTER or config["experimental"] is not True:
        raise ValueError("Select jointed_rigid with experimental: true")
    validate_physics(rigid_config(config))
    for key in ("articulations", "joints"):
        if not isinstance(config[key], dict) or not config[key]:
            raise ValueError(f"Provide nonempty {key}")
    for root, settings in config["articulations"].items():
        if root not in config["bodies"]:
            raise ValueError("Articulation root must be a declared rigid body")
        require_fields(settings, "self_collision", "articulation")
        if type(settings["self_collision"]) is not bool:
            raise ValueError("Explicit articulation self-collision selection required")
    parent, names = {}, set()
    for path, joint in config["joints"].items():
        require_prim(path)
        if path == "/Scene" or any(
            path == p or path.startswith(p + "/") or p.startswith(path + "/") for p in config["bodies"]
        ):
            raise ValueError("Keep joint definitions outside rigid body assemblies")
        name = path.rsplit("/", 1)[-1]
        if name in names:
            raise ValueError("Joint leaf names must be unique for native DoF mapping")
        names.add(name)
        if not isinstance(joint, dict) or joint.get("kind") not in {"fixed", "revolute", "prismatic"}:
            raise ValueError("Unsupported joint kind")
        fields = "kind body0 body1 position0_m position1_m rotation0_wxyz rotation1_wxyz collision_enabled"
        if joint["kind"] != "fixed":
            fields += " axis limits drive"
        require_fields(joint, fields, "joint", optional=("friction",) if joint["kind"] != "fixed" else ())
        a, b = joint["body0"], joint["body1"]
        if b not in config["bodies"] or a is not None and a not in config["bodies"] or a == b:
            raise ValueError("Joint endpoints must be distinct declared bodies; body0 may be world/null")
        if any(config["bodies"][x].get("kinematic", False) for x in (a, b) if x is not None):
            raise ValueError("Articulation joint endpoints must be dynamic, not kinematic")
        if b in parent:
            raise ValueError("A body cannot have multiple parent joints")
        parent[b] = a
        if a is None and (joint["kind"] != "fixed" or b not in config["articulations"]):
            raise ValueError("Only an explicit fixed articulation mount can connect to world")
        if b in config["articulations"] and a is not None:
            raise ValueError("Articulation roots cannot nest")
        if type(joint["collision_enabled"]) is not bool:
            raise ValueError("Explicit joint collision selection required")
        validate_joint_frames(joint)
        if joint["kind"] == "fixed":
            continue
        if joint["axis"] not in ("X", "Y", "Z"):
            raise ValueError("Joint axis must be X, Y or Z")
        vector(joint["limits"], 2, "joint limits")
        lo, hi = joint["limits"]
        if not lo < hi or not lo <= 0 <= hi:
            raise ValueError("Finite ordered limits must contain the authored zero configuration")
        if "friction" in joint:
            friction = joint["friction"]
            require_fields(friction, "static_effort dynamic_effort", "joint friction")
            for key in ("static_effort", "dynamic_effort"):
                require_number(friction[key], key, minimum=0)
            if friction["static_effort"] == 0 or friction["dynamic_effort"] > friction["static_effort"]:
                raise ValueError("Joint friction needs a positive static effort no smaller than its dynamic effort")
        drive = joint["drive"]
        if drive is not None:
            require_fields(
                drive,
                "stiffness damping max_effort target_position target_velocity",
                "force drive",
                optional=("preload_effort",),
            )
            for key in ("stiffness", "damping", "max_effort"):
                require_number(drive[key], key, minimum=0)
            if drive["max_effort"] <= 0:
                raise ValueError("Drive effort must be finite and positive")
            require_number(drive["target_position"], "drive position", minimum=lo, maximum=hi)
            require_number(drive["target_velocity"], "drive velocity")
            if "preload_effort" in drive:
                require_number(drive["preload_effort"], "preload effort", minimum=0)
                if drive["target_position"] not in (lo, hi) or drive["stiffness"] == 0 or drive["target_velocity"]:
                    raise ValueError("A preloaded spring rests on one limit, with stiffness and no target velocity")
                if not 0 < drive["preload_effort"] <= drive["max_effort"]:
                    raise ValueError("Preload effort must be positive and within the drive effort limit")
    for body in parent:
        node, seen = body, set()
        while node is not None and node not in config["articulations"]:
            if node in seen or node not in parent:
                raise ValueError("Joint graph must be a tree connected to one declared articulation root")
            seen.add(node)
            node = parent[node]
        if node is None and body not in config["articulations"]:
            raise ValueError("Joint has no articulation root")
    for root in config["articulations"]:
        if not any(a == root for a in parent.values()):
            raise ValueError("Articulation needs at least one child joint")
    return config


def usd_joint_scale(kind):
    """USD units per SI joint unit: degrees per radian for a revolute joint, 1 otherwise."""
    return 180 / math.pi if kind == "revolute" else 1


def drive_target(joint):
    """The drive's native SI target: the authored target, moved past its limit by any spring preload."""
    d = joint["drive"]
    if "preload_effort" not in d:
        return d["target_position"]
    toward = 1 if d["target_position"] == joint["limits"][1] else -1
    return d["target_position"] + toward * d["preload_effort"] / d["stiffness"]


def usd_drive_values(joint):
    """Convert explicit SI coordinates/gains to USD's angular degree convention."""
    d = joint["drive"]
    angle = usd_joint_scale(joint["kind"])
    return {
        "stiffness": d["stiffness"] / angle,
        "damping": d["damping"] / angle,
        "max_effort": d["max_effort"],
        "target_position": drive_target(joint) * angle,
        "target_velocity": d["target_velocity"] * angle,
    }


def validate_probe_plan(plan, config, dt):
    """Explicit time/target sequence; no implicit physics budget or interventions."""
    require_fields(
        plan,
        "schema_version phases" + (" rigid_observations" if "rigid_observations" in plan else ""),
        "mechanism probe plan",
    )
    if "rigid_observations" in plan:
        from embodied_studio.simulation.physics.rigid.rigid_interaction import validate_observations

        validate_observations(plan["rigid_observations"], config)
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("Unsupported mechanism probe plan")
    require_number(dt, "probe timestep", minimum=0)
    if dt == 0 or not isinstance(plan["phases"], list) or not plan["phases"]:
        raise ValueError("Provide positive timestep and nonempty probe phases")
    targets = {
        path: drive_target(joint)
        for path, joint in config["joints"].items()
        if joint["kind"] != "fixed" and joint["drive"] is not None
    }
    phases = []
    for phase in plan["phases"]:
        require_fields(phase, "duration_s targets", "probe phase")
        require_number(phase["duration_s"], "phase duration", minimum=0)
        count = round(phase["duration_s"] / dt)
        if count < 1 or not math.isclose(count * dt, phase["duration_s"], rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError("Phase duration must contain an integer number of physics steps")
        if not isinstance(phase["targets"], dict) or set(phase["targets"]) - targets.keys():
            raise ValueError("Only explicitly driven joints may receive probe targets")
        if any("preload_effort" in config["joints"][path]["drive"] for path in phase["targets"]):
            raise ValueError("A preloaded spring is passive and takes no probe targets")
        for path, value in phase["targets"].items():
            lo, hi = config["joints"][path]["limits"]
            require_number(value, "probe target", minimum=lo, maximum=hi)
        end = {**targets, **phase["targets"]}
        phases.append({"steps": count, "start": dict(targets), "end": end})
        targets = end
    return phases


def apply_mechanism(stage, config):
    validate_mechanism(config)
    apply_physics(stage, rigid_config(config))
    apply_joint_graph(stage, config)


def articulation_prim_paths(config):
    """Keep user-facing root body names, but mount fixed-base APIs on world joints.

    RootAPI on a body creates a floating articulation even when that body has
    an external world constraint. Fixed-base topology requires RootAPI on the
    world joint itself (Omni Physics 107.3 articulation hierarchy rules).
    """
    mounts = {j["body1"]: path for path, j in config["joints"].items() if j["kind"] == "fixed" and j["body0"] is None}
    return {root: mounts.get(root, root) for root in config["articulations"]}


def articulation_solver_settings(config):
    """An articulation uses one solver budget: honor the largest link request."""
    children = {}
    for joint in config["joints"].values():
        children.setdefault(joint["body0"], []).append(joint["body1"])
    settings = {}
    for root in config["articulations"]:
        links, queue = set(), [root]
        while queue:
            body = queue.pop()
            if body in links:
                continue
            links.add(body)
            queue.extend(children.get(body, []))
        settings[root] = {
            key: max(config["bodies"][p][key] for p in links) for key in ("position_iterations", "velocity_iterations")
        }
    return settings


def apply_joint_graph(stage, config):
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

    validate_mechanism(config)
    reject_inherited_joints(stage)
    for path in config["bodies"]:
        if not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Configure declared rigid bodies before the joint graph: {path}")
    for path, joint in config["joints"].items():
        if stage.GetPrimAtPath(path):
            raise ValueError(f"Joint path already exists: {path}")
        transforms = []
        for index in (0, 1):
            body = joint[f"body{index}"]
            transforms.append(
                Gf.Matrix4d(1)
                if body is None
                else UsdGeom.Xformable(stage.GetPrimAtPath(body)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            )
        require_zero_frames(path, joint, transforms)
    classes = {
        "fixed": UsdPhysics.FixedJoint,
        "revolute": UsdPhysics.RevoluteJoint,
        "prismatic": UsdPhysics.PrismaticJoint,
    }
    for path, params in config["joints"].items():
        joint = classes[params["kind"]].Define(stage, path)
        for index in (0, 1):
            body = params[f"body{index}"]
            if body is not None:
                getattr(joint, f"CreateBody{index}Rel")().SetTargets([body])
            author_joint_frame(joint, params, index)
        joint.CreateCollisionEnabledAttr(params["collision_enabled"])
        if params["kind"] == "fixed":
            continue
        joint.CreateAxisAttr(params["axis"])
        factor = usd_joint_scale(params["kind"])
        joint.CreateLowerLimitAttr(params["limits"][0] * factor)
        joint.CreateUpperLimitAttr(params["limits"][1] * factor)
        if "friction" in params:
            # PhysxJointAxisAPI is codeless; its efforts are forces or torques, never per degree.
            instance = AXIS_INSTANCE[params["kind"]]
            joint.GetPrim().AddAppliedSchema(f"PhysxJointAxisAPI:{instance}")
            for key, name in (("static_effort", "staticFrictionEffort"), ("dynamic_effort", "dynamicFrictionEffort")):
                attribute = joint.GetPrim().CreateAttribute(
                    f"physxJointAxis:{instance}:{name}", Sdf.ValueTypeNames.Float
                )
                attribute.Set(params["friction"][key])
        if params["drive"] is not None:
            d = usd_drive_values(params)
            api = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular" if params["kind"] == "revolute" else "linear")
            api.CreateTypeAttr("force")
            api.CreateStiffnessAttr(d["stiffness"])
            api.CreateDampingAttr(d["damping"])
            api.CreateMaxForceAttr(d["max_effort"])
            api.CreateTargetPositionAttr(d["target_position"])
            api.CreateTargetVelocityAttr(d["target_velocity"])
    solvers = articulation_solver_settings(config)
    for root, path in articulation_prim_paths(config).items():
        prim = stage.GetPrimAtPath(path)
        UsdPhysics.ArticulationRootAPI.Apply(prim)
        api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
        api.CreateEnabledSelfCollisionsAttr(config["articulations"][root]["self_collision"])
        api.CreateSolverPositionIterationCountAttr(solvers[root]["position_iterations"])
        api.CreateSolverVelocityIterationCountAttr(solvers[root]["velocity_iterations"])
