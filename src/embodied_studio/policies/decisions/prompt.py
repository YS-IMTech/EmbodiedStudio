"""The one system prompt, reply format and per-decision message shared by every robot setup and model family.

The system prompt is fixed for the episode. Each decision sends one user message; the robot tools
are declared once, in the system prompt, and the reply names one tool per robot.
"""

import base64
from collections.abc import Sequence
import io
import json
import math

import numpy as np
from PIL import Image

from embodied_studio.policies import eef_pose as pose
from embodied_studio.policies.decisions.mobile_actions import BASE_LABELS, TORSO_LABELS
from embodied_studio.simulation.geometry.rotations import quat_to_matrix

ARX, R1 = "arx_x5", "r1pro"
TYPE_NAME = {ARX: "ARX X5", R1: "R1 Pro"}
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ROBOT_LINE = {
    ARX: f"ARX X5 dual-arm desktop robot (arms left_ and right_; cameras {', '.join(CAMERAS)})",
    R1: "R1 Pro dual-arm mobile manipulator with a mobile base and a torso "
    f"(arms left_ and right_; cameras {', '.join(CAMERAS)})",
}
REFERENCES_HEADER = "Task reference images (they show the goal or a demonstration, not the current physical state):"
UNCHANGED = "Nothing moved, so the observation is unchanged."
NOTE = {
    "type": "string",
    "description": "What you observe right now and why you chose this action, in one or two plain sentences.",
}
OBSERVATIONS = (
    "Observations:\n"
    "Each observation gives the task instruction, the env steps remaining and, for each robot, feedback on its "
    "previous action, its measured state and its camera images. State values are named like that robot's tool "
    "arguments; arm joint angles are reported as context and cannot be commanded. All robots share one world "
    "frame: positions are metres and +z is up. A hand pose is its grasp point plus three angles in degrees "
    "measured from a straight-down grasp, not absolute world angles: at pitch_deg = roll_deg = yaw_deg = 0 the "
    "outward tool axis points at world -z; pitch_deg turns about world +x (0 is straight down, +90 is horizontal "
    "pointing at world +y), roll_deg about world +y, and yaw_deg about world +z, which is the jaw rotation of a "
    "straight-down grasp. Cartesian targets must be estimated from RGB; no depth or world-coordinate query is "
    "available. Check the feedback before assuming an action landed."
)
ADVICE = """Operating advice:
- Every hand position, commanded and reported, is the point between the jaws where an object is held. To grasp something resting on a surface, name that object's own position: no tool offset is yours to add.
- Gripper 0 is fully closed, 1 is fully open, and commanding 0 always closes as far as the object allows.
- Each wrist camera rides its own arm, so which views you have is itself something you can command. When the head camera is blocked, or the working arm's own wrist sits too close to show what it is doing, move the idle arm until its wrist looks at the work: a motion that only buys a view is worth its env steps when the alternative is aiming blind.
- On anything that is not a simple block, where you take hold of it decides how hard the rest of the task is. Choose the grasp that leaves the part you still have to insert, pour from, hang or set down clear of the jaws and pointing the way it will need to go, rather than whichever face is easiest to close on.
- Scale every motion to how close it is to touching something. Full-size moves belong in free space; once the jaws are within about a centimetre of the object, the table, or wherever a held object is going down, keep corrections to a few millimetres per call and re-read the cameras between them. A carried object extends the hand, so measure that centimetre from the edges of whatever is held, not from the jaws.
- When a task is built from several placements, the order they are done in is part of the task rather than a detail. Work out which piece has to be in place before which, and do first whatever the rest will stand on, reach over, or need the room beside.
- The task instruction defines the required final object and robot states. Return a robot to an initial pose only when the task asks for it."""  # noqa: E501
# Embodiment notes: what the tools and observations cannot express. Numbers come from eef_pose.
ARX_CARD = f"""- Body: two identical 6-DoF arms on fixed bases, prefixed left_ and right_, each with a parallel-jaw gripper.
- Ranges: each grasp point has a coarse position limit of {pose.GRASP_REACH_M:.2f} m per axis from its own base; this box does not guarantee kinematic reachability. The per-dimension bounds of move_eef only reject gross magnitude errors: a pose inside them can still have no trajectory the planner can find.
- Gripper: the jaws are {pose.JAW_DEPTH_M * 1000:.0f} mm deep along the tool axis and the commanded point is their centre. Account for this jaw depth near a support surface, whose position must come from the supplied task information and current camera views.
- Cameras: cam_head is fixed.
- Planner: a refused pose spends a turn and gains no env steps, so keep targets near the current grasp point. A refusal is likelier the more one call asks for, so travel to the new position first and turn the tool in a later call rather than doing both at once. Large rotations are more reliable in two or three steps than in one. Both arms named in one call are planned as a unit and refused as one: a pose the planner will not take for either arm leaves the other standing still as well, so move one arm at a time whenever either target is uncertain. In EEF_STEP mode the solver uses local IK with no global obstacle detour, and a partial step does not mean arrival: repeat or revise from new images and measured feedback."""  # noqa: E501

R1_CARD = """- Body: a mobile base, a 4-joint torso and two 7-DoF arms, prefixed left_ and right_, each with a parallel-jaw gripper.
- Frames and directions: the reported base pose x_m, y_m and yaw_deg (heading about world +z) is in the world frame. Base motion is relative to the robot's heading at call start: dx_m is forward, dy_m left and dyaw_deg a left turn. Torso joint1_rad to joint4_rad are absolute joint positions.
- Gripper: no object is attached to a gripper automatically; grasping is by contact alone.
- Cameras: cam_head is on the head and moves with the torso and base.
- Planner: in EEF_STEP mode the hands are solved with local IK and no global obstacle detour; the per-call step limit applies only to the hands, so base and torso commands execute in full."""  # noqa: E501
STATUS = {
    "completed": "completed",
    "partial": "partial",
    "motion_time_limit": "partial",
    "refused": "refused",
    "planning_failed": "refused",
    "tracking_failed": "failed",
    "unsupported_action": "failed",
}


def _cardinal_axis(vector: np.ndarray, *, tolerance: float = 1e-3) -> str | None:
    """Name a world cardinal axis when a vector is sufficiently close to one."""
    for index, axis in enumerate("xyz"):
        for sign in (1.0, -1.0):
            expected = np.zeros(3)
            expected[index] = sign
            if np.allclose(vector, expected, atol=tolerance, rtol=0.0):
                return ("+" if sign > 0 else "-") + axis
    return None


def mount_description(raw_pose: Sequence[float]) -> str:
    """One fixed robot-root pose in world terms, e.g. for an ARX base."""
    values = np.asarray(raw_pose, dtype=np.float64).reshape(-1)
    if values.shape != (7,) or not np.all(np.isfinite(values)):
        raise ValueError("A robot base pose needs a finite position and quaternion")
    rotation = quat_to_matrix(values[3:])
    names = tuple(_cardinal_axis(rotation[:, index]) for index in range(3))
    origin = ", ".join(f"{value:.3f}" for value in values[:3])
    if all(name is not None for name in names):
        axes = f"base +x maps to world {names[0]}, base +y to world {names[1]}, base +z to world {names[2]}"
    else:
        columns = ", ".join("(" + ", ".join(f"{v:.3f}" for v in rotation[:, i]) + ")" for i in range(3))
        axes = f"base +x/+y/+z axes in world are {columns}"
    return f"origin ({origin}) m; {axes}"


def encoded(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _numbers(labels, description=None):
    schema = {
        "type": "object",
        "additionalProperties": False,
        "minProperties": 1,
        "properties": {label: {"type": "number"} for label in labels},
    }
    if description:
        schema["description"] = description
    return schema


def arx_bounds(mounts):
    """The move_eef per-dimension bounds of one ARX, from its live base poses."""
    return ", ".join(
        f"{label}: [{low:.4g}, {high:.4g}]"
        for label, (low, high) in ((label, pose.bounds(label, mounts)) for label in pose.labels())
    )


def _step_limit():
    from embodied_studio.policies.control.eef_step import MAX_ROTATION, MAX_TRANSLATION

    return f"{MAX_TRANSLATION * 100:g} cm and {math.degrees(MAX_ROTATION):g} degrees"


def move_eef_tool(bounds, *, motion_mode, max_motion_seconds):
    text = (
        "Move the arms to absolute world-frame grasp-point targets. Name only the dimensions you intend to change; "
        "every unnamed dimension holds its observed value, so lowering one hand 2 cm is a single entry. Positions "
        "are metres, angles degrees and grippers 0 to 1. Dimensions of both arms named in one call move "
        "simultaneously along time-aligned paths. The motion plays at a fixed safe speed, so its duration follows "
        "from how far it goes. A gripper value named alongside a pose moves the jaw only after the arm has "
        "arrived, so naming both in one call is a safe way to grasp at a pose. Per-dimension bounds: " + bounds + "."
    )
    if motion_mode == "eef_step":
        text += (
            f" In EEF_STEP mode one call advances at most {_step_limit()}; a longer target executes only a partial "
            "step and defers that arm's gripper change, so issue it again after arrival."
        )
    if max_motion_seconds:
        text += f" A move needing over {max_motion_seconds:g} s is refused and has to be split."
    labels = pose.labels()
    targets = _numbers(labels, "Map of dimension name to value. Valid names: " + ", ".join(labels) + ".")
    return {
        "name": "move_eef",
        "description": text,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["targets", "note"],
            "properties": {"targets": targets, "note": NOTE},
        },
    }


def move_eef_mobile_tool(*, motion_mode, max_motion_seconds):
    text = (
        "Move the base, torso and arms. base takes relative dx_m and dy_m in metres and dyaw_deg in degrees; "
        "torso takes absolute joint1_rad to joint4_rad in radians; targets takes absolute world-frame grasp-point "
        "dimensions named like the observed state (metres, degrees, grippers 0 to 1). Name only the components and "
        "dimensions you intend to change; do not supply null or zero as a placeholder. Base-only motion keeps the "
        "arm, torso and gripper joint targets, so the hands move with the base."
    )
    properties = {
        "base": _numbers(BASE_LABELS),
        "torso": _numbers(TORSO_LABELS),
        "targets": _numbers(pose.labels()),
        "note": NOTE,
    }
    if motion_mode == "eef_step":
        # Local stepping only executes the sequential order, so no mode is offered.
        text += (
            " The base, torso and arms move in that order, then a requested gripper change. In EEF_STEP mode one call "
            f"advances each hand at most {_step_limit()}; a partial hand step defers that hand's gripper change, so "
            "issue it again after arrival."
        )
    else:
        text += (
            " mode sequential (the default) moves the base, torso and arms in that order; coordinated moves them "
            "together. A requested gripper change follows the motion."
        )
        properties = {**properties, "mode": {"type": "string", "enum": ["sequential", "coordinated"]}}
    if max_motion_seconds:
        text += f" A motion still running after {max_motion_seconds:g} s stops there."
    return {
        "name": "move_eef_mobile",
        "description": text,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["note"],
            "anyOf": [{"required": [name]} for name in ("base", "torso", "targets")],
            "properties": properties,
        },
    }


def wait_tool(max_steps):
    """The wait tool; ``max_steps`` is the task's longest single wait."""
    return {
        "name": "wait",
        "description": (
            "Hold the robot still for the given number of env steps while physics and task scoring continue: every "
            "joint target is held and a mobile base stops."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["steps", "note"],
            "properties": {"steps": {"type": "integer", "minimum": 1, "maximum": max_steps}, "note": NOTE},
        },
    }


GIVE_UP_TOOL = {
    "name": "give_up",
    "description": "End the episode now, scored as failed, because the task cannot be completed.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["note"], "properties": {"note": NOTE}},
}


def robot_tools(robots, *, motion_mode, max_motion_seconds, max_wait_steps, give_up=False, extra=()):
    """robots: [(robot_id, kind, mounts)] -> {robot_id: [tool, ...]}; same-type robots share one tool list."""
    bounds = {rid: arx_bounds(mounts) for rid, kind, mounts in robots if kind == ARX}
    ids = [rid for rid, kind, _ in robots if kind == ARX]
    # Only the ARX bounds differ per robot; one shared move_eef lists them per id.
    text = bounds[ids[0]] if len(ids) == 1 else "; ".join(f"{rid}: {bounds[rid]}" for rid in ids)
    tools = {}
    for rid, kind, _ in robots:
        motion = (
            move_eef_tool(text, motion_mode=motion_mode, max_motion_seconds=max_motion_seconds)
            if kind == ARX
            else move_eef_mobile_tool(motion_mode=motion_mode, max_motion_seconds=max_motion_seconds)
        )
        tools[rid] = [motion, wait_tool(max_wait_steps), *([GIVE_UP_TOOL] if give_up else []), *extra]
    return tools


def reply_schema(tools):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(tools),
        "properties": {
            rid: {
                "type": "object",
                "additionalProperties": False,
                "required": ["tool", "arguments_json"],
                "properties": {
                    "tool": {"type": "string", "enum": [tool["name"] for tool in items]},
                    "arguments_json": {"type": "string"},
                },
            }
            for rid, items in tools.items()
        },
    }


def _example(robots):
    move = {
        ARX: {"targets": {"left_z": 0.84}, "note": "The left jaws are 2 cm above the tile; lowering onto it."},
        R1: {"base": {"dx_m": 0.3}, "note": "The table edge is 30 cm ahead; driving closer."},
    }
    wait = {"steps": 10, "note": "Holding while the other robot finishes its reach."}
    example = {}
    for index, (rid, kind, _) in enumerate(robots):
        if index and kind == robots[0][1]:
            example[rid] = {"tool": "wait", "arguments_json": encoded(wait)}
        else:
            tool = "move_eef" if kind == ARX else "move_eef_mobile"
            example[rid] = {"tool": tool, "arguments_json": encoded(move[kind])}
    return example


def system_prompt(robots, tools, *, max_calls=None):
    """robots: [(robot_id, kind, mounts)] in decision order; tools from robot_tools()."""
    one = len(robots) == 1
    rules = (
        "You are a robot-use agent: you control "
        + (
            "the robot described below through its robot tools. "
            if one
            else "the two robots described below through their robot tools. "
        )
        + "Use only the task instruction, named camera images, robot state, execution feedback and robot tool "
        "definitions supplied in this session. Each turn, choose exactly one robot tool for "
        + (
            "the robot and return it as one JSON object"
            if one
            else "each robot and return your choices as one JSON object"
        )
        + " in the decision format below, without commentary. The host executes and measures the decision after "
        "your reply; do not claim that it has executed. You have no filesystem, shell, browser, network, "
        "knowledge-retrieval or subagent tools. Do not invent observations, and do not seek privileged task state "
        "or scoring rules. Continue the same task after context compaction."
    )
    lines = ["Robots:"] + [f"- {rid}: {ROBOT_LINE[kind]}." for rid, kind, _ in robots]
    if not one:
        lines.append(
            "You control both robots as one team: each decision gives one action to each robot, both actions start "
            "together, and the next decision comes after both have finished."
        )
    limits = (
        "Limits:\n"
        "The episode ends when its env steps run out; each observation reports how many remain. A motion spends "
        "env steps in proportion to how far it travels, so a small correction is cheap and a long reach is not. "
        + ("" if one else "Both robots share one clock: a decision spends the env steps of its longer action. ")
        + (f"At most {max_calls} model calls are allowed." if max_calls else "Model calls have no fixed count limit.")
    )
    cards, listed = ["Embodiment notes:"], ["Robot tools:"]
    for kind in (ARX, R1):
        members = [(rid, mounts) for rid, k, mounts in robots if k == kind]
        if not members:
            continue
        ids = ", ".join(rid for rid, _ in members)
        card = f"{TYPE_NAME[kind]} ({ids}):\n" + (ARX_CARD if kind == ARX else R1_CARD)
        if kind == ARX:
            card += "\n- Fixed configuration (base poses in the world frame):" + "".join(
                f"\n  - {rid} {side} base: {mount_description(mounts[side])}."
                for rid, mounts in members
                for side in ("left", "right")
            )
        cards.append(card)
        listed += [f"{ids} ({TYPE_NAME[kind]}):", encoded(tools[members[0][0]])]
    decision = (
        "Decision format:\n"
        "Reply with one JSON object that has exactly one key per robot, the robot's id. Each value names one of that "
        'robot\'s tools in "tool" and gives the tool\'s arguments as a JSON-encoded string in "arguments_json". '
        "Example:\n" + encoded(_example(robots)) + "\nJSON schema of the reply:\n" + encoded(reply_schema(tools)) + "\n"
        'An invalid reply is answered with "invalid reply: <error>"; reply again with a corrected decision.'
    )
    return "\n\n".join(
        [rules, "\n".join(lines), OBSERVATIONS, limits, ADVICE, "\n".join(cards), "\n".join(listed), decision]
    )


def jpeg_data_uri(image):
    """Encode an RGB ndarray as a JPEG data URI without channel swapping."""
    array = np.asarray(image)
    if array.dtype.kind == "f":
        raise ValueError("expected an integer RGB image array, not floating point")
    array = array.astype(np.uint8, copy=False)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("expected an RGB image with shape (H, W, 3)")
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _round(value, digits):
    return None if value is None else round(float(value), digits)


def robot_state(observation):
    """Measured state named like the robot's tool arguments, rounded to a fixed precision per quantity."""
    state = {}
    if "base" in observation:
        base = observation["base"]
        state["base"] = {
            "x_m": _round(base["x_m"], 4),
            "y_m": _round(base["y_m"], 4),
            "yaw_deg": _round(base["yaw_deg"], 1),
        }
        state["torso"] = {name: _round(value, 3) for name, value in observation["torso"].items()}
    state["grasp_points"] = {
        f"{side}_{axis}": _round(
            observation["hands"][side].get(axis), 2 if axis == "gripper" else 1 if axis.endswith("_deg") else 4
        )
        for side in ("left", "right")
        for axis in pose.AXES
    }
    state["arm_joints_rad"] = {
        side: [_round(value, 3) for value in observation["arm_joints_rad"][side]] for side in ("left", "right")
    }
    return state


def previous_action(tool, result, env_steps):
    """Feedback on one robot's executed action: one of five statuses plus a reason."""
    status = result.get("status")
    action = {"tool": tool, "status": STATUS.get(status, "stopped")}
    if action["status"] != "completed":
        reason = result.get("reason") or status
        action["reason"] = reason["reason"] if isinstance(reason, dict) else str(reason)
    action["env_steps"] = int(env_steps)
    for key in ("arrival", "gripper_deferred"):
        if result.get(key):
            action[key] = result[key]
    return action


class _Parts:
    """Adjacent text lines become one text part; images stay separate parts."""

    def __init__(self):
        self.parts, self.lines = [], []

    def flush(self):
        if self.lines:
            self.parts.append({"type": "text", "text": "\n".join(self.lines)})
            self.lines = []

    def add(self, part):
        self.flush()
        self.parts.append(part)

    def done(self):
        self.flush()
        return self.parts


def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


def observation_message(instruction, steps_left, step_limit, robots, context=()):
    """robots: [(robot_id, previous_action, state, image data URIs in CAMERAS order)]."""
    message = _Parts()
    message.lines += [f"Instruction: {instruction}", f"Env steps remaining: {steps_left} of {step_limit}."]
    if context:
        # The model client expands this block on its first turn and after each compaction.
        message.add({"type": "reference_images", "parts": list(context)})
    for rid, action, state, images in robots:
        message.lines += [f"{rid}:", encoded({"previous_action": action, "state": state})]
        for camera, url in zip(CAMERAS, images, strict=True):
            message.lines.append(f"{rid} {camera}:")
            message.add(image_part(url))
    return message.done()


def unchanged_message(actions, extra=()):
    """Text-only turn when nothing moved: no new images of an unchanged scene."""
    message = _Parts()
    message.lines.append(UNCHANGED)
    for rid, action in actions.items():
        message.lines += [f"{rid}:", encoded({"previous_action": action})]
    for part in extra:
        if part.get("type") == "text":
            message.lines.append(part["text"])
        else:
            message.add(part)
    return message.done()
