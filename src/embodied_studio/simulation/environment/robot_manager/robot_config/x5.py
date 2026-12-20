# Real X5 actuator ceilings from arx5-sdk (joint_torque_max, joint_vel_max).
ARM_EFFORT_NM = {"joint1": 30.0, "joint2": 40.0, "joint3": 30.0, "joint4": 15.0, "joint5": 10.0, "joint6": 10.0}
ARM_VELOCITY_RAD_S = {"joint1": 5.0, "joint2": 5.0, "joint3": 5.5, "joint4": 5.5, "joint5": 5.0, "joint6": 5.0}
# Clamping force per finger.
GRIPPER_FORCE_N = 40.0
# The jaw's two prismatic fingers, the motor finger first (joint8 follows joint7): closed at 0, open at 0.044 m.
GRIPPER_JOINTS = ("joint7", "joint8")
FINGER_LINKS = ("link7", "link8")


def get_robot_config():
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets.articulation import ArticulationCfg
    import isaaclab.sim as sim_utils

    from embodied_studio.simulation.environment.paths import ROBOTS_PATH

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ROBOTS_PATH}/x5/ARX.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "joint1": 0.0,
                "joint2": 0.0,
                "joint3": 0.0,
                "joint4": 0.0,
                "joint5": 0.0,
                "joint6": 0.0,
                "joint7": 0.044,
                "joint8": 0.044,
            },
            pos=(0.25, -0.25, 0.0),
            rot=(0.707, 0, 0, 0.707),
        ),
        actuators={
            # An ideal high-gain position servo whose torque is capped at the real motor's ceiling.
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"],
                effort_limit_sim=ARM_EFFORT_NM,
                velocity_limit_sim=ARM_VELOCITY_RAD_S,
                stiffness=4400.0,
                damping=40.0,
                armature=0.01,
            ),
            # The force cap is the clamping force: the stiff drive reaches it within 0.04 mm of a
            # blocked jaw, so the grip is the same for any object width. The finger speed is applied
            # to the commanded jaw goals (eval_env.process_control_info), not as a PhysX joint
            # velocity limit: that limit also caps the force a blocked drive applies, to a few newtons
            # at 0.15 m/s. The asset's own limit, 1000 m/s, stays.
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=list(GRIPPER_JOINTS),
                effort_limit_sim=GRIPPER_FORCE_N,
                stiffness=1e6,
                damping=1e3,
            ),
        },
    )
