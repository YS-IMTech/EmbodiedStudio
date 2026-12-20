"""Authoring tools: shares tools and project files with the authoring agent."""

import argparse
import asyncio
import json
from pathlib import Path

from embodied_studio.authoring.checks.checkers import CHECKERS
from embodied_studio.authoring.checks.rule_checks import verify_rules
from embodied_studio.authoring.construction.agent import author_scene
from embodied_studio.authoring.construction.blender.blender import BlenderBuilder, inspect_build
from embodied_studio.authoring.tools.media import (
    FFMPEG,
    FFPROBE,
    MAX_VIDEO_FRAMES,
    retain_reference,
    select_references,
)
from embodied_studio.authoring.tools.native import OPERATIONS, NativeRunner, NativeSettings, inspect_native
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.cli.arguments import ERROR_PREFIX
from embodied_studio.tasks.packages.lifecycle.task_setting import confirm_task, prepare_review, seed_runtime

# Help shared by several tools; files are relative to the scene workspace's authoring/ directory.
PROBE_ID_HELP = "Retained native probe ID"
CRITERIA_HELP = "Criteria JSON relative to authoring/"
BUILD_ID_HELP = "Retained Blender build ID"
CANDIDATE_ID_HELP = "Configured candidate ID from a configure operation"
STEPS_HELP = "Physics steps to simulate"
DT_HELP = "Physics time step in seconds"
EYE_HELP = "Camera position x y z in metres"
TARGET_HELP = "Camera look-at point x y z in metres"
CONFIG_HELP = "Physics JSON relative to authoring/"
PHASE_PLAN_HELP = "Joint phase plan JSON relative to authoring/"


def _agent_executable(args):
    from embodied_studio.models.agents.registry import agent_executable

    found = agent_executable(args.agent_executable, backend=args.agent_backend)
    if found is None:
        raise SystemExit(ERROR_PREFIX + "install the agent runtime or pass --agent-executable")
    return found


def init_workspace(workspace, args):
    return {"project": str(workspace.root)}


def add_reference(workspace, args):
    return retain_reference(
        workspace,
        args.file.name,
        args.file.read_bytes(),
        start=args.start,
        end=args.end,
        count=args.count,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
    )


def build_scene(workspace, args):
    return asyncio.run(
        BlenderBuilder(args.blender).build(
            workspace,
            args.script,
            timeout=args.timeout,
            render=not args.no_render,
        )
    )


def inspect_scene_build(workspace, args):
    return inspect_build(workspace, args.build_id)


def inspect_native_operation(workspace, args):
    return inspect_native(workspace, args.operation_id)


def check_probe(workspace, args):
    checker = CHECKERS[args.command.removeprefix("check-").replace("-", "_")]
    return checker.check(workspace, args.probe_id, args.criteria)


def start_task_source(workspace, args):
    return seed_runtime(workspace, args.package)


def run_rule_tests(workspace, args):
    return asyncio.run(verify_rules(workspace, args.python, args.test_file, timeout=args.timeout))


def prepare_task_review(workspace, args):
    return prepare_review(workspace, args.candidate_id, args.probe_id, args.reviews)


def confirm_task_review(workspace, args):
    return confirm_task(workspace, args.review, args.digest, args.output)


def export_task_package(workspace, args):
    from embodied_studio.tasks.packages.task_bundle import export_task_bundle

    return export_task_bundle(workspace, args.review, args.package, args.output, shared_root=args.assets_root)


def run_native_operation(workspace, args):
    return asyncio.run(
        NativeRunner(NativeSettings(args.sim_python, args.native_timeout, args.gpu)).run(
            workspace,
            args.operation,
            **{key: getattr(args, key) for key in OPERATIONS[args.operation].fields},
        )
    )


def run_agent(workspace, args):
    selected = select_references(workspace, args.reference)
    return asyncio.run(
        author_scene(
            workspace,
            args.prompt_file.read_text(),
            agent_executable=_agent_executable(args),
            agent_runtime=args.agent_backend,
            blender_binary=args.blender,
            timeout=args.timeout,
            build_timeout=args.build_timeout,
            model=args.model,
            connection=args.connection,
            provider=args.provider,
            effort=args.effort,
            critic_model=args.critic_model,
            critic_effort=args.critic_effort,
            image_paths=[workspace.root / "inputs" / name for name in selected["images"]],
            reference_records=selected["records"],
            resume=args.resume,
            native_settings=(
                NativeSettings(args.sim_python, args.native_timeout, args.gpu) if args.sim_python is not None else None
            ),
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="embodied-studio task tools", description="Run the authoring agent's tools directly on a scene workspace"
    )
    parser.add_argument("--project", type=Path, required=True, help="Scene workspace directory; init creates it")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_command(parent, name, summary):
        return parent.add_parser(name, help=summary, description=summary)

    add_command(sub, "init", "Create a new scene workspace at --project")
    media = add_command(sub, "reference", "Retain an image or timestamped video reference")
    media.add_argument("file", type=Path, help="Image, video or document to retain")
    media.add_argument("--start", type=float, default=0, help="Video interval start in seconds (default: 0)")
    media.add_argument("--end", type=float, help="Video interval end in seconds (default: end of the video)")
    media.add_argument(
        "--count", type=int, default=8, help=f"Video frames to sample, 1 to {MAX_VIDEO_FRAMES} (default: 8)"
    )
    media.add_argument("--ffmpeg", default=FFMPEG, help=f"ffmpeg executable (default: {FFMPEG})")
    media.add_argument("--ffprobe", default=FFPROBE, help=f"ffprobe executable (default: {FFPROBE})")
    build = add_command(sub, "build", "Run a Blender scene script and retain the build")
    build.add_argument("--blender", type=Path, required=True, help="Blender executable")
    build.add_argument("--script", required=True, help="Python script relative to authoring/")
    build.add_argument("--timeout", type=float, required=True, help="Build timeout in seconds")
    build.add_argument("--no-render", action="store_true", help="Skip the preview render")
    inspect = add_command(sub, "inspect", "Verify a retained Blender build and print its record")
    inspect.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    native_inspect = add_command(sub, "inspect-native", "Print the record of a retained native operation")
    native_inspect.add_argument("--operation-id", required=True, help="Native operation ID")
    motion = add_command(sub, "check-motion", "Check observed rigid motion against explicit diagnostic criteria")
    motion.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    motion.add_argument(
        "--criteria", required=True, help="JSON relative to authoring/; proposals do not grant acceptance"
    )
    surface_check = add_command(sub, "check-surface", "Check observed development surface measurements")
    surface_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    surface_check.add_argument("--criteria", required=True, help="Diagnostic JSON relative to authoring/")
    transfer_check = add_command(sub, "check-actuated-liquid", "Check native actuated liquid phases")
    transfer_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    transfer_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    contact_check = add_command(sub, "check-contact", "Check combined joint/deformable behavior")
    contact_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    contact_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    mechanism_check = add_command(sub, "check-mechanism", "Check measured native joint phase behavior")
    mechanism_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    mechanism_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    slender_check = add_command(sub, "check-slender", "Check native strand connection/motion measurements")
    slender_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    slender_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    volume_check = add_command(sub, "check-volume", "Check native volume/contact/element measurements")
    volume_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    volume_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    liquid_check = add_command(sub, "check-liquid", "Check native liquid/contact/element measurements")
    liquid_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    liquid_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    seed = add_command(sub, "task-source", "Start an empty runtime draft from a trusted saved task")
    seed.add_argument("--package", type=Path, required=True, help="Trusted saved task package directory")
    rules = add_command(sub, "verify-rules", "Run authored scoring behavior tests; no native/user acceptance")
    rules.add_argument("--python", type=Path, required=True, help="Python interpreter that runs the tests")
    rules.add_argument(
        "--test-file",
        action="append",
        required=True,
        help="Test file relative to runtime/ or validation/; repeat for several",
    )
    rules.add_argument("--timeout", type=float, required=True, help="Test timeout in seconds")
    review = add_command(sub, "prepare-task", "Prepare a review; does not confirm or register")
    review.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    review.add_argument("--probe-id", required=True, help="Native probe of that candidate")
    review.add_argument("--reviews", type=Path, required=True, help="Directory that receives the prepared review")
    confirm = add_command(sub, "confirm-task", "User-only confirmation of reviewed rules and content")
    confirm.add_argument("--review", type=Path, required=True, help="Prepared review directory")
    confirm.add_argument("--digest", required=True, help="Digest of the review being confirmed")
    confirm.add_argument("--output", type=Path, required=True, help="New directory for the saved task")
    confirm.add_argument(
        "--confirm-rules", action="store_true", required=True, help="Confirm the reviewed rules and content"
    )
    bundle = add_command(sub, "export-task", "Export a confirmed task with its editable source")
    bundle.add_argument("--review", type=Path, required=True, help="Prepared review directory")
    bundle.add_argument("--package", type=Path, required=True, help="Saved task package from confirm-task")
    bundle.add_argument("--assets-root", type=Path, help="Shared assets declared by the task")
    bundle.add_argument("--output", type=Path, required=True, help="New task bundle path")
    native = add_command(sub, "native", "Run the native operations the authoring agent uses")
    native.add_argument("--sim-python", type=Path, required=True, help="Python of the simulator environment")
    native.add_argument("--native-timeout", type=float, required=True, help="Timeout per operation in seconds")
    native.add_argument("--gpu", required=True, help="GPU index for the simulator")
    interaction_check = add_command(
        sub, "check-rigid-interaction", "Check a mechanism probe's free-body and contact observations"
    )
    interaction_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    interaction_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    robot_check = add_command(sub, "check-robot", "Check a retained robot approach probe against criteria")
    robot_check.add_argument("--probe-id", required=True, help=PROBE_ID_HELP)
    robot_check.add_argument("--criteria", required=True, help=CRITERIA_HELP)
    operations = native.add_subparsers(dest="operation", required=True)
    reset_probe = add_command(operations, "probe-reset", "Reload, archive initial state, reset and replay")
    reset_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    reset_probe.add_argument("--steps", type=int, required=True, help=STEPS_HELP)
    reset_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    reset_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    reset_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    robot_probe = add_command(operations, "probe-robot", "Load a scene with real robot presets and run a robot plan")
    robot_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    robot_probe.add_argument("--plan", required=True, help="Robot plan JSON relative to authoring/")
    robot_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    robot_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    robot_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    collisions = add_command(
        operations, "inspect-collisions", "Inspect configured collision geometry in a robot planner's frame"
    )
    collisions.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    collisions.add_argument(
        "--robot-pose",
        type=float,
        nargs=7,
        required=True,
        help="Robot pose: x y z in world metres, then quaternion w x y z",
    )
    collisions.add_argument(
        "--frame-bias", type=float, nargs=3, required=True, help="Arm-base bias x y z of the robot's planner"
    )
    preview = add_command(operations, "preview", "Load a retained Blender build natively and render a camera image")
    preview.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    preview.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    preview.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    configure = add_command(operations, "configure", "Apply rigid physics JSON to a retained Blender build")
    configure.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    configure.add_argument("--config", required=True, help=CONFIG_HELP)
    probe = add_command(operations, "probe", "Reload a configured candidate and observe passive rigid physics")
    probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    probe.add_argument("--steps", type=int, required=True, help=STEPS_HELP)
    probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    surface_config = add_command(
        operations, "configure-surface", "Configure an experimental surface-deformable candidate"
    )
    surface_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    surface_config.add_argument("--config", required=True, help=CONFIG_HELP)
    surface_probe = add_command(operations, "probe-surface", "Observe passive native motion of a surface candidate")
    surface_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    surface_probe.add_argument("--steps", type=int, required=True, help=STEPS_HELP)
    surface_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    surface_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    surface_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    contact_config = add_command(
        operations, "configure-contact", "Configure finite-force joints together with one deformable family"
    )
    contact_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    contact_config.add_argument("--config", required=True, help=CONFIG_HELP)
    contact_probe = add_command(operations, "probe-contact", "Run explicit joint phases on a contact candidate")
    contact_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    contact_probe.add_argument("--plan", required=True, help=PHASE_PLAN_HELP)
    contact_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    contact_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    contact_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    planar_config = add_command(operations, "configure-planar", "Configure passive world-XY planar rigid joints")
    planar_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    planar_config.add_argument("--config", required=True, help=CONFIG_HELP)
    mechanism_config = add_command(
        operations, "configure-mechanism", "Configure an experimental jointed rigid mechanism"
    )
    mechanism_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    mechanism_config.add_argument("--config", required=True, help=CONFIG_HELP)
    mechanism_probe = add_command(operations, "probe-mechanism", "Run a joint phase plan on a configured mechanism")
    mechanism_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    mechanism_probe.add_argument("--plan", required=True, help=PHASE_PLAN_HELP)
    mechanism_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    mechanism_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    mechanism_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    slender_config = add_command(operations, "configure-slender", "Configure an experimental segmented strand")
    slender_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    slender_config.add_argument("--config", required=True, help=CONFIG_HELP)
    slender_probe = add_command(operations, "probe-slender", "Observe passive motion of a strand candidate")
    slender_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    slender_probe.add_argument("--steps", type=int, required=True, help=STEPS_HELP)
    slender_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    slender_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    slender_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    volume_config = add_command(operations, "configure-volume", "Configure an experimental deformable volume body")
    volume_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    volume_config.add_argument("--config", required=True, help=CONFIG_HELP)
    volume_probe = add_command(operations, "probe-volume", "Observe deformation of a volume candidate")
    volume_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    volume_probe.add_argument("--steps", type=int, required=True, help=STEPS_HELP)
    volume_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    volume_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    volume_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    liquid_config = add_command(
        operations, "configure-liquid", "Configure experimental particle liquid from a closed fill mesh"
    )
    liquid_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    liquid_config.add_argument("--config", required=True, help=CONFIG_HELP)
    liquid_probe = add_command(operations, "probe-liquid", "Observe liquid particles in the plan's measurement boxes")
    liquid_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    liquid_probe.add_argument("--steps", type=int, required=True, help=STEPS_HELP)
    liquid_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    liquid_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    liquid_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    liquid_probe.add_argument("--plan", required=True, help="Measurement-box plan JSON relative to authoring/")
    transfer_config = add_command(
        operations, "configure-actuated-liquid", "Configure finite-force joints together with particle liquid"
    )
    transfer_config.add_argument("--build-id", required=True, help=BUILD_ID_HELP)
    transfer_config.add_argument("--config", required=True, help=CONFIG_HELP)
    transfer_probe = add_command(
        operations, "probe-actuated-liquid", "Run joint phases on a combined liquid and rigid candidate"
    )
    transfer_probe.add_argument("--candidate-id", required=True, help=CANDIDATE_ID_HELP)
    transfer_probe.add_argument("--plan", required=True, help=PHASE_PLAN_HELP)
    transfer_probe.add_argument("--dt", type=float, required=True, help=DT_HELP)
    transfer_probe.add_argument("--eye", nargs=3, type=float, required=True, help=EYE_HELP)
    transfer_probe.add_argument("--target", nargs=3, type=float, required=True, help=TARGET_HELP)
    agent = add_command(sub, "agent", "Developer scene authoring session")
    agent.add_argument("--blender", type=Path, required=True, help="Blender executable for scene builds")
    agent.add_argument(
        "--agent-executable",
        type=Path,
        help="Agent runtime executable (default: EMBODIED_STUDIO_AGENT_EXECUTABLE, deployment or PATH)",
    )
    agent.add_argument("--agent-backend", help="Agent runtime backend (default: configs/agent.json)")
    agent.add_argument("--model", help="Registry selector or native ID (default: configs/agent.json)")
    agent.add_argument("--effort", help="Reasoning effort (default: configs/agent.json)")
    agent.add_argument("--connection", help="Model connection; `models connections list` shows the available ones")
    agent.add_argument("--provider", help="Provider route of the connection")
    agent.add_argument("--critic-model", help="Independent appearance model; defaults to the author model")
    agent.add_argument("--critic-effort", help="Independent appearance effort; defaults to the author effort")
    agent.add_argument("--prompt-file", type=Path, required=True, help="Text file with the scene request")
    agent.add_argument(
        "--reference", action="append", default=[], help="Retained reference file from the reference command"
    )
    agent.add_argument("--resume", help="Prior authoring run ID in this workspace; preserves its conversation")
    agent.add_argument(
        "--timeout",
        type=float,
        required=True,
        help="Per-turn hang protection; an unfinished build continues automatically",
    )
    agent.add_argument("--build-timeout", type=float, required=True, help="Seconds per Blender build")
    agent.add_argument("--sim-python", type=Path, help="Enable native tools on this simulation host")
    agent.add_argument("--native-timeout", type=float, help="Seconds per native operation; required with --sim-python")
    agent.add_argument("--gpu", help="GPU index for native tools; required with --sim-python")
    args = parser.parse_args(argv)
    if args.command == "agent" and any(v is not None for v in (args.sim_python, args.native_timeout, args.gpu)):
        if any(v is None for v in (args.sim_python, args.native_timeout, args.gpu)):
            parser.error("Native tools require --sim-python, --native-timeout and --gpu together")
    handler = (
        check_probe
        if args.command.startswith("check-")
        else {
            "init": init_workspace,
            "reference": add_reference,
            "build": build_scene,
            "inspect": inspect_scene_build,
            "inspect-native": inspect_native_operation,
            "task-source": start_task_source,
            "verify-rules": run_rule_tests,
            "prepare-task": prepare_task_review,
            "confirm-task": confirm_task_review,
            "export-task": export_task_package,
            "native": run_native_operation,
            "agent": run_agent,
        }[args.command]
    )
    workspace = SceneWorkspace.create(args.project) if args.command == "init" else SceneWorkspace.open(args.project)
    result = handler(workspace, args)
    print(json.dumps(result, indent=2))
    return 1 if result.get("status") in {"failed", "timed_out", "stopped", "cancelled", "interrupted_or_failed"} else 0
