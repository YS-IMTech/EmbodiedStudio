"""Explicit native environment phases, outside the robot-action budget.

Only task-supplied driving callbacks may move the declared environment bodies.
Observation reads, video encoding and model inference cannot advance the clock.
Task-specific path/contact/concealment checks belong to its private verifier.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import numpy as np

from embodied_studio.policies.observations.recorded_observation import RecordedObservation


def run_recorded_environment_phase(env, *, output, physics_steps, fps, before_step, after_step, capture, release):
    if type(physics_steps) is not int or physics_steps <= 0 or type(fps) not in (float, int) or fps <= 0:
        raise ValueError("Choose a positive explicit environment phase duration and capture cadence")
    native = env.sim.sim
    dt = float(native.get_physics_dt())
    stride = 1 / (dt * fps)
    if not math.isfinite(stride) or abs(stride - round(stride)) > 1e-8 or physics_steps % round(stride):
        raise ValueError("Video cadence and duration must align exactly with native physics steps")
    stride = round(stride)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = int(native.current_time_step_index)

    def budget():
        value = getattr(env, "take_action_cnt", None)
        if value is None:
            raise ValueError("Environment phase requires an explicit executed-action ledger")
        return json.loads(json.dumps(list(value)))

    action_before = budget()
    writers = {}
    counts = {}
    shapes = {}
    success = False

    def recorded_frame():
        clock = int(native.current_time_step_index)
        images = capture()
        if int(native.current_time_step_index) != clock or budget() != action_before:
            raise RuntimeError("Recording a phase frame advanced physics or consumed robot actions")
        if not isinstance(images, dict) or not images:
            raise ValueError("Capture must return actual named camera RGB arrays")
        if writers and set(images) != set(writers):
            raise ValueError("Camera inventory changed within the recording")
        for camera, pixels in images.items():
            if not isinstance(camera, str) or not camera.replace("_", "").isalnum():
                raise ValueError("Use ordinary actual camera names")
            array = np.asarray(pixels)
            if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
                raise ValueError("Capture actual uint8 RGB frames")
            height, width, _ = array.shape
            if camera not in writers:
                path = output / (camera + ".mp4")
                error = (output / (camera + ".encoder.log")).open("wb")
                process = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        f"{width}x{height}",
                        "-r",
                        str(fps),
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                        str(path),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=error,
                )
                writers[camera] = (process, error)
                counts[camera] = 0
                shapes[camera] = array.shape
            if array.shape != shapes[camera]:
                raise ValueError("Recording resolution changed")
            writers[camera][0].stdin.write(array.tobytes())
            counts[camera] += 1

    try:
        for step in range(physics_steps):
            clock = int(native.current_time_step_index)
            if step % stride == 0:
                recorded_frame()
            before_step(step + 1, (step + 1) * dt)
            if int(native.current_time_step_index) != clock:
                raise RuntimeError("Driving callback advanced the clock")
            env.sim_step(render=False)
            if int(native.current_time_step_index) != clock + 1:
                raise RuntimeError("Environment phase did not advance exactly one native step")
            after_step(step + 1, (step + 1) * dt)
            if int(native.current_time_step_index) != clock + 1 or budget() != action_before:
                raise RuntimeError("Environment phase callback consumed actions or advanced extra physics")
        success = True
    finally:
        # Release is mandatory on success and failure; it cannot run settling steps.
        clock = int(native.current_time_step_index)
        try:
            release(success)
        finally:
            # Finish every writer, and keep an earlier error, even when one writer fails or hangs.
            for process, error in writers.values():
                try:
                    process.stdin.close()
                    code = process.wait(timeout=180)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait()
                    code = None
                finally:
                    error.close()
                if code != 0:
                    success = False
        if int(native.current_time_step_index) != clock or budget() != action_before:
            raise RuntimeError("Drive release advanced physics or consumed robot actions")
    if not success:
        raise RuntimeError("Environment phase or recording failed; retain diagnostics")
    expected = physics_steps // stride
    if not counts or any(n != expected for n in counts.values()):
        raise ValueError("Incomplete chronological camera recording")
    manifest = {
        "schema_version": 1,
        "streams": [
            {
                "camera": name,
                "file": name + ".mp4",
                "bytes": (output / (name + ".mp4")).stat().st_size,
                "fps": fps,
                "frame_count": counts[name],
                "duration_s": physics_steps * dt,
            }
            for name in counts
        ],
    }
    video = RecordedObservation(output, manifest)
    if int(native.current_time_step_index) != start + physics_steps or budget() != action_before:
        raise RuntimeError("Video finalization changed the environment clock or robot-action ledger")
    receipt = {
        "schema_version": 1,
        "native_step_before": start,
        "native_step_after": int(native.current_time_step_index),
        "physics_dt": dt,
        "physics_steps": physics_steps,
        "action_before": action_before,
        "action_after": budget(),
        "frame_stride_native_steps": stride,
        "streams": manifest["streams"],
        "release_callback_completed": True,
    }
    (output / "observation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "phase-clock.json").write_text(json.dumps(receipt, indent=2) + "\n")
    # A reset verifier may distinguish an explicit recorded phase from hidden settling.
    env.last_recorded_environment_phase = {**json.loads(json.dumps(receipt)), "artifact_root": str(output.resolve())}
    return video, receipt
