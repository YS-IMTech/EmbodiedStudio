"""Preserve usable video fragments after cancellation or a native process crash."""

import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from embodied_studio.evaluation.records.evaluation_results import read_json, safe_file
from embodied_studio.json_files import write_json

# How long the encoder of a stopped run's recording may take to finish its file.
ENCODER_EXIT_SECONDS = 10.0


def probe_video(path):
    """Measured frames, frame rate and size of a video, or None when ffprobe cannot read it."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_read_frames,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if result.returncode:
        return None
    streams = json.loads(result.stdout).get("streams")
    if not streams:
        return None
    stream = streams[0]
    fps = stream["avg_frame_rate"].split("/")
    return {
        "frames": int(stream.get("nb_read_frames", 0)),
        "fps": float(fps[0]) / (float(fps[1]) if len(fps) > 1 else 1),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }


def wait_for_encoder(pid, timeout=ENCODER_EXIT_SECONDS):
    """Return once the encoder process has exited, or after ``timeout`` seconds.

    A cancelled run's encoder can still be finishing its file; read earlier, a good recording looks broken.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            if os.waitpid(pid, os.WNOHANG)[0]:
                return
        except ChildProcessError:
            # Not a child of this process: a vanished or foreign process ID means the encoder has exited.
            try:
                os.kill(pid, 0)
            except (ProcessLookupError, PermissionError):
                return
        if time.monotonic() >= deadline:
            return
        time.sleep(0.05)


def preserve_partial_recordings(directory, *, env_indices=None):
    directory = Path(directory)
    partial = directory / "partial-recordings"
    preserved = []
    for metadata in sorted((directory / "_stream").glob("*.json")):
        data = read_json(metadata, {}) or {}
        if env_indices is not None and data.get("env_index") not in env_indices:
            continue
        name, pid = data.get("file"), data.get("encoder_pid")
        if (
            not isinstance(name, str)
            or not isinstance(data.get("layout_id"), int)
            or not isinstance(data.get("camera"), str)
            or type(pid) is not int
            or pid < 1
        ):
            continue
        wait_for_encoder(pid)
        try:
            source = safe_file(directory, name)
            video = probe_video(source)
            if video is None or video["frames"] < 1 or video["fps"] <= 0:
                continue
        except (ValueError, OSError, KeyError, ZeroDivisionError, subprocess.TimeoutExpired):
            continue
        partial.mkdir(exist_ok=True)
        identity = uuid4().hex
        target = partial / f"{identity}.mp4"
        source.replace(target)
        record = {
            "layout_id": data["layout_id"],
            "camera": data["camera"],
            "file": str(target.relative_to(directory)),
            "frames": video["frames"],
            "fps": video["fps"],
            "width": video["width"],
            "height": video["height"],
            "bytes": target.stat().st_size,
            "partial": True,
        }
        write_json(partial / f"{identity}.json", record, ensure_ascii=False)
        metadata.unlink(missing_ok=True)
        preserved.append(record)
    return preserved
