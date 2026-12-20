"""Latest real observation images; no rendering, policy calls or physics steps."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from embodied_studio.json_files import write_json
from embodied_studio.simulation.robot_groups import ROBOT_ID
from embodied_studio.simulation.scene_view import PUBLISH_INTERVAL_S

CAMERA = re.compile(rf"(?:{ROBOT_ID.pattern}_)?cam_[a-z_]+")


class ObservationPreview:
    """Bounded per-run image history committed by one atomic metadata update."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.last = float("-inf")
        self.sequence = 0
        self.retained = []

    def publish(self, vision, *, action_step, simulation_time_s):
        now = time.monotonic()
        if now - self.last < PUBLISH_INTERVAL_S:
            return False
        images = {}
        for name, camera in vision.items():
            if not CAMERA.fullmatch(name) or not isinstance(camera, dict):
                continue
            array = camera.get("color")
            if not isinstance(array, np.ndarray) or array.dtype != np.uint8 or array.ndim != 3:
                continue
            if array.shape[2] not in (3, 4):
                continue
            images[name] = array[:, :, :3]
        if not images:
            return False
        self.directory.mkdir(parents=True, exist_ok=True)
        identity = uuid4().hex
        snapshot = self.directory / identity
        snapshot.mkdir()
        try:
            for name, array in images.items():
                Image.fromarray(array).save(snapshot / (name + ".jpg"), quality=80)
            self.sequence += 1
            record = {
                "snapshot": identity,
                "sequence": self.sequence,
                "captured_at": time.time(),
                "action_step": int(action_step),
                "simulation_time_s": float(simulation_time_s),
                "cameras": sorted(images),
                "scope": "Latest actual observation; waiting for a model does not advance physics",
            }
            write_json(self.directory / "latest.json", record)
        except BaseException:
            shutil.rmtree(snapshot)
            raise
        self.last = now
        self.retained.append(snapshot)
        # Keep eight seconds at the default rate for in-flight browser requests.
        if len(self.retained) > 32:
            shutil.rmtree(self.retained.pop(0))
        return True


def read_preview(directory):
    directory = Path(directory).resolve()
    path = directory / "_live/latest.json"
    if not path.resolve().is_relative_to(directory) or path.is_symlink():
        raise ValueError("Invalid observation metadata path")
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if not re.fullmatch(r"[a-f0-9]{32}", record["snapshot"]):
        raise ValueError("Invalid observation snapshot")
    if any(not CAMERA.fullmatch(name) for name in record["cameras"]):
        raise ValueError("Invalid observation camera")
    return record
