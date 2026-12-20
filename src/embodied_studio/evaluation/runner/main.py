"""The simulator process of one evaluation: run the saved task's episodes and stop on the first native failure."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", type=str)
parser.add_argument(
    "--env_cfg_type",
    type=str,
    required=True,
    help="config file name for evaluation",
)
parser.add_argument("--seed", type=int, required=True, help="seed of the saved task; it must match its manifest")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Safe before AppLauncher: these modules import no simulator code.
from embodied_studio.evaluation.runner.continuation import stop_without_reset
from embodied_studio.evaluation.runner.physx_warning_monitor import PhysXBrokenError, PhysXFatalError, get_monitor
from embodied_studio.tasks import loading as task_registry

# One run id for the whole invocation.
if not os.environ.get("EMBODIED_STUDIO_RUN_ID"):
    os.environ["EMBODIED_STUDIO_RUN_ID"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# Start the PhysX monitor before AppLauncher so Kit inherits the redirected stdout/stderr fds.
get_monitor().start()

# Camera frames must not lag physics: make each Kit update wait for its frame.
from embodied_studio.simulation.environment.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args_cli)

# launch omniverse app
from embodied_studio.resources.runtime.runtime_config import native_tensor_device

args_cli.device = native_tensor_device(task_registry.task_config_path(), args_cli.device)
# Simulators starting together on a fresh host must not race to unpack Kit's extensions.
from embodied_studio.simulation.kit_first_start import first_start

with first_start(args_cli):
    app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from omegaconf import OmegaConf

from embodied_studio.evaluation.runner.eval_env import create_eval_env
from embodied_studio.simulation.environment.env_config import process_config
from embodied_studio.simulation.environment.io.load_file import load_yaml
from embodied_studio.simulation.environment.paths import ENV_CONFIG_PATH


def _reset_phase_recordings(env, directories):
    """Inventory only videos created by this reset, after its cleanup closed them."""
    from embodied_studio.evaluation.records.partial_recordings import probe_video

    recordings = []
    for directory in sorted(directories):
        for path in sorted(directory.glob("*.mp4")):
            stream = probe_video(path)
            if stream is None:
                raise RuntimeError("Could not inspect retained reset recording: " + str(path))
            if stream["frames"] < 1 or stream["fps"] <= 0:
                raise ValueError("Retained reset recording has no measured frames")
            recordings.append(
                {
                    "camera": path.stem,
                    "file": str(path.relative_to(Path(env.save_dir))),
                    "frames": stream["frames"],
                    "fps": stream["fps"],
                    "width": stream["width"],
                    "height": stream["height"],
                    "bytes": path.stat().st_size,
                    "phase": "reset_environment_observation",
                    "phase_complete": False,
                }
            )
    return recordings


def _settle_reset_wall_guard(env, recording_directories):
    """Settle a task-owned prelude cutoff without entering policy or scoring again."""
    import math

    from embodied_studio.json_files import write_json
    from embodied_studio.resources.runtime.runtime_config import episode_score_fraction
    from embodied_studio.simulation.episode_guard import EpisodeGuard

    # A prelude can raise before run_eval creates its guard. Its first observed
    # frame already owns the start timestamp; never restart that wall budget.
    guard = env._episode_budget_guard
    if guard is None:
        guard = EpisodeGuard(env._execution_budget_snapshot)
        guard.started = getattr(env, "_formal_observation_started", None)
    if (
        guard.started is None
        or not math.isfinite(guard.started)
        or guard.wall_limit is None
        or guard.elapsed() < guard.wall_limit
    ):
        raise RuntimeError("Reset wall expiry lacks an elapsed task-owned wall budget")
    if getattr(env, "environment_phase_active", False):
        raise RuntimeError("Expired reset did not release environment driving")
    active = sorted(env.current_env_seed_map)
    if len(active) != 1:
        raise RuntimeError("Reset-phase wall settlement requires one measured task instance")
    guard.wall_fired = True
    env._episode_budget_guard = guard
    # Read only the legitimate current points. run_reward/step/init_state would
    # resample or discard evidence from the interrupted task-owned phase.
    scores = env.reward_manager.get_score()
    env_idx = active[0]
    score = episode_score_fraction(False, scores, env_idx)
    success = score == 1.0
    index = env.success_nums + env.fail_nums
    detail = {
        "layout_id": int(env.current_env_seed_map[env_idx]),
        "success": success,
        "score": score,
        "executed_actions": int(env.take_action_cnt[env_idx]),
        "control_frequency_hz": float(env.obs_manager.collect_freq),
        "termination_reason": "success" if success else "wall_guard",
        "episode_guard": guard.report(),
        "termination_phase": "reset",
        "reset_completed": False,
        "policy_started": False,
        "recordings": [],
    }
    prelude = getattr(env, "prelude", None)
    if prelude is not None:
        detail["task_metrics"] = {
            "incomplete_environment_phase_measurements": getattr(prelude, "summary", {}),
            "environment_driving_released": not prelude.active,
        }
    # Persist the scored cutoff even if a retained video is damaged. Media
    # failure remains explicit and downstream media gates still apply.
    try:
        detail["recordings"] = _reset_phase_recordings(env, recording_directories)
    except Exception as error:
        detail["recording_error"] = {"type": type(error).__name__, "message": str(error)}
    env.success[env_idx] = success
    env.end_flag[env_idx] = True
    env.policy_termination_reason = detail["termination_reason"]
    env.eval_result["details"][index] = detail
    env.total_score += score
    env.success_nums += int(success)
    env.fail_nums += int(not success)
    count = env.success_nums + env.fail_nums
    env.eval_result.update(eval_time=count, success_rate=env.success_nums / count, score=env.total_score / count * 100)
    write_json(Path(env.save_dir) / "_result.json", env.eval_result, ensure_ascii=False)


def _reset_for_evaluation(env):
    """Return false after a normally settled prelude cutoff, true when ready."""
    from embodied_studio.simulation.episode_guard import EpisodeWallGuardExpired

    recordings = Path(env.save_dir) / "environment-observation"
    previous = set(recordings.glob("*"))
    try:
        env.reset(seed=env.env_seeds)
    except EpisodeWallGuardExpired:
        _settle_reset_wall_guard(env, set(recordings.glob("*")) - previous)
        return False
    return True


def main():
    """Run the selected episodes; a PhysX failure stops the run without restarting."""
    from embodied_studio.tasks.core import active_task

    if active_task() is None:
        raise RuntimeError("Evaluation requires a saved task package")
    task_name = args_cli.task_name
    eval_cfg_name = args_cli.env_cfg_type
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, eval_cfg_name + ".yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = 1
    eval_cfg["seed"] = args_cli.seed
    eval_cfg["physx_monitor_enabled"] = True

    from embodied_studio.resources.runtime.runtime_config import assemble_environment

    env_cfg = assemble_environment(eval_cfg, device=args_cli.device)
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)

    if os.environ.get("EVAL_NUM"):
        eval_num = min(int(os.environ["EVAL_NUM"]), int(eval_num))

    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )

    env_cfg.sim.seed = [0]
    env = create_eval_env(env_cfg, simulation_app)
    env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num)
    while env.env_seeds is not None:
        get_monitor().reset()
        try:
            if _reset_for_evaluation(env):
                env.run_eval()
        except PhysXFatalError as e:
            stop_without_reset(env, "Native process failure: " + str(e))
        except PhysXBrokenError as e:
            stop_without_reset(env, "Native state invalid: " + str(e))
        except Exception as e:
            import traceback

            print(f"[Eval] unhandled exception during reset/run_eval: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            stop_without_reset(env, f"Unclassified episode failure: {type(e).__name__}: {e}")

        print(f"Success nums: {env.success_nums}, Fail nums: {env.fail_nums}")
        eval_time = env.success_nums + env.fail_nums
        if eval_time >= eval_num:
            break
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
        if env.env_seeds is None:
            print("No more seeds to run, exiting.")
            break

    if env.video_writers:
        raise RuntimeError("Fixed evaluation still has unfinished recording streams")
    # Results and videos are finalized by run_eval. Skip the Isaac Sim 5.1 camera
    # teardown, which can hang; every task package runs in its own process.
    sys.stdout.flush()
    sys.stderr.flush()
    simulation_app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        # Policy infrastructure failures are BaseExceptions, so the episode handler in main() lets them through.
        # Kit's interpreter-exit callbacks can hang after such failures. Preserve
        # the traceback and exit so the owning evaluator/worker can finish cleanup;
        # never turn this into a scored episode or retry another model.
        import traceback

        # Kit replaces sys.stderr with a buffered logger that os._exit can cut short;
        # write the complete traceback straight to the inherited log descriptor.
        text = traceback.format_exc()
        trace = os.environ.get("EMBODIED_STUDIO_POLICY_TRACE")
        if trace:
            try:
                (Path(trace).parent / "simulator-failure.txt").write_text(text, encoding="utf-8")
            except OSError:
                pass
        try:
            os.write(2, text.encode("utf-8", "replace"))
        except OSError:
            traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 1
        os._exit(code if code else 1)
