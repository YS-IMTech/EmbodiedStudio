"""Normalized gripper commands and the gripper drive targets they map to, in both directions."""

import numpy as np


def commanded_gripper_goals(task_env, arm_indices):
    """Return normalized drive goals without replacing measured observations."""
    manager = task_env.robot_manager
    goals = {}
    for side, index in arm_indices.items():
        robot = manager.robot_list[index]
        primary = float(manager.robot_key[index].data.joint_pos_target[0][robot.gripper_joint_indices[0]])
        low, high = robot.gripper_scale
        if not np.isfinite(primary) or not np.isfinite([low, high]).all() or high <= low:
            raise ValueError("Invalid existing gripper drive target or range")
        fraction = float(np.clip((primary - low) / (high - low), 0, 1))
        goals[side] = fraction if robot.gripper_move["sign"] == 1 else 1 - fraction
    return goals


def drive_positions(robot, fraction):
    """The [primary, mimic] drive targets of a normalized command; the caller clips it to [0, 1]."""
    low, high = robot.gripper_scale
    if robot.gripper_move["sign"] != 1:
        fraction = 1 - fraction
    return drive_pair(robot, fraction * (high - low) + low)


def drive_pair(robot, primary):
    """The [primary, mimic] drive targets of a primary gripper drive position."""
    return [primary, primary * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2]]
