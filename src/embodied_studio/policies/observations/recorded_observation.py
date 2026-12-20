"""Read-only, model-selected access to complete recorded RGB observations.

The task supplies camera recordings only. No scene states, object identities,
assignments, paths or task-specific answer metadata cross this interface.
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
import re
import subprocess
import tempfile

from embodied_studio.policies.decisions.prompt import NOTE
from embodied_studio.policies.failures import InvalidReply

MAX_FRAMES_PER_REQUEST = 30


class RecordedObservationArgumentError(InvalidReply):
    """A model supplied an invalid selection; it is asked to correct it."""


class RecordedObservationError(RuntimeError):
    """Source/decoder failure must invalidate infrastructure, never settle a score."""


class RecordedObservation:
    def __init__(self, directory, manifest):
        self.directory = Path(directory).resolve(strict=True)
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema_version", "streams"}
            or manifest["schema_version"] != 1
        ):
            raise ValueError("Recorded observation requires schema_version 1 and camera streams only")
        if not isinstance(manifest["streams"], list) or not manifest["streams"]:
            raise ValueError("Record at least one actual camera stream")
        self.streams = {}
        for item in manifest["streams"]:
            if not isinstance(item, dict) or set(item) != {
                "camera",
                "file",
                "bytes",
                "fps",
                "frame_count",
                "duration_s",
            }:
                raise ValueError("Unexpected recorded observation fields")
            name = item["camera"]
            relative = Path(item["file"])
            if (
                not isinstance(name, str)
                or not name
                or name in self.streams
                or relative.is_absolute()
                or ".." in relative.parts
            ):
                raise ValueError("Use distinct camera names and relative recording files")
            path = (self.directory / relative).resolve(strict=True)
            if not path.is_relative_to(self.directory) or not path.is_file():
                raise ValueError("Recording escapes observation directory")
            if type(item["bytes"]) is not int or path.stat().st_size != item["bytes"]:
                raise ValueError("Recorded observation changed")
            fps = item["fps"]
            count = item["frame_count"]
            duration = item["duration_s"]
            if (
                type(count) is not int
                or count < 1
                or type(fps) not in (float, int)
                or not math.isfinite(fps)
                or fps <= 0
            ):
                raise ValueError("Invalid video cadence")
            if type(duration) not in (float, int) or not math.isfinite(duration) or abs(duration - count / fps) > 1e-6:
                raise ValueError("Video duration must describe the complete recorded frame timeline")
            decoded = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-v",
                    "info",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-vf",
                    "showinfo",
                    "-c:v",
                    "rawvideo",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=180,
                check=True,
            )
            times = [
                float(value)
                for value in re.findall(r"\bn:\s*\d+.*?pts_time:([0-9.eE+-]+)", decoded.stderr.decode(errors="replace"))
            ]
            if len(times) != count or any(abs(t - n / fps) > max(1e-5, 1e-5 * duration) for n, t in enumerate(times)):
                raise ValueError("Declared recording timeline differs from the complete decoded video")
            self.streams[name] = {**item, "path": path}

    def inspection_tool(self):
        """Advertise exactly the per-camera ranges accepted by inspect()."""
        cameras_by_count = {}
        for camera, item in self.streams.items():
            cameras_by_count.setdefault(item["frame_count"], []).append(camera)
        branches = []
        for count, cameras in cameras_by_count.items():
            maximum = count - 1
            branches.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "camera": {"type": "string", "enum": cameras},
                        "frame_indices": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0, "maximum": maximum},
                            "minItems": 1,
                            "maxItems": MAX_FRAMES_PER_REQUEST,
                            "description": f"Zero-based frame indices for the selected camera: "
                            f"0..{maximum}, inclusive. Selected order and repeats are preserved.",
                        },
                        "note": NOTE,
                    },
                    "required": ["camera", "frame_indices", "note"],
                }
            )
        return {
            "name": "inspect_recorded_observation",
            "description": "Read any frames of the complete RGB recording made before manipulation, without "
            "executing robot actions. Choose a camera and zero-based indices within its declared inclusive range, "
            "in any order including repeats. Further requests remain available. No hidden task state or identity "
            "mapping is supplied, so keep your own tracking notes in note.",
            # Equal-length cameras share one schema. Uneven lengths need full alternatives, never a global
            # maximum that permits nonexistent frames of a shorter stream.
            "parameters": branches[0] if len(branches) == 1 else {"type": "object", "anyOf": branches},
        }

    def _frame_range_text(self, camera):
        return (
            f"Camera {camera} uses zero-based integer frame indices "
            f"0..{self.streams[camera]['frame_count'] - 1}, inclusive"
        )

    def inspect(self, arguments):
        if not isinstance(arguments, dict) or set(arguments) - {"camera", "frame_indices", "note"}:
            raise RecordedObservationArgumentError("Choose camera, frame_indices and note")
        camera = arguments.get("camera")
        indices = arguments.get("frame_indices")
        if not isinstance(camera, str) or camera not in self.streams:
            ranges = "; ".join(self._frame_range_text(name) for name in self.streams)
            raise RecordedObservationArgumentError("Select a declared camera. " + ranges)
        if not isinstance(indices, list) or not 1 <= len(indices) <= MAX_FRAMES_PER_REQUEST:
            raise RecordedObservationArgumentError(
                self._frame_range_text(camera)
                + f". Select between 1 and {MAX_FRAMES_PER_REQUEST} frame indices per request; further requests "
                "remain available"
            )
        if "note" in arguments and not isinstance(arguments["note"], str):
            raise RecordedObservationArgumentError("note must be text")
        item = self.streams[camera]
        if any(type(n) is not int or not 0 <= n < item["frame_count"] for n in indices):
            raise RecordedObservationArgumentError(
                self._frame_range_text(camera)
                + ". Frame selection is outside the complete recording; no frames were returned"
            )
        content = [
            {
                "type": "text",
                "text": f"Recorded RGB observation. {self._frame_range_text(camera)}. "
                f"Frames selected by the policy; simulation remains paused.",
            }
        ]
        if item["path"].stat().st_size != item["bytes"]:
            raise RecordedObservationError("Recorded RGB source changed after verification")
        unique = sorted(set(indices))
        expression = "+".join(f"eq(n\\,{index})" for index in unique)
        with tempfile.TemporaryDirectory(prefix="recorded-rgb-") as directory:
            pattern = str(Path(directory) / "%06d.png")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(item["path"]),
                    "-vf",
                    "select=" + expression,
                    "-vsync",
                    "0",
                    "-frames:v",
                    str(len(unique)),
                    pattern,
                ],
                capture_output=True,
                timeout=180,
                check=True,
            )
            files = sorted(Path(directory).glob("*.png"))
            if len(files) != len(unique):
                raise RecordedObservationError("Decoder did not return all requested observed frames")
            frames = {index: path.read_bytes() for index, path in zip(unique, files)}
            for index in indices:
                content += [
                    {"type": "text", "text": f"Frame {index}, timestamp {index / item['fps']:.9f}s"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(frames[index]).decode()},
                    },
                ]
        return content
