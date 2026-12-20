"""Validate completed execution records before accepting or serving a result."""

from copy import deepcopy
import json
import math
from pathlib import Path

from embodied_studio.json_files import write_json


def recorded_file(directory, record):
    name = record.get("file")
    relative = Path(name) if isinstance(name, str) and name else Path("/")
    if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("Recorded artifact must be a relative file inside its result directory")
    directory = Path(directory).resolve()
    path = directory / relative
    if any(item.is_symlink() for item in (path, *path.parents) if item != directory and directory in item.parents):
        raise ValueError("Recorded artifact cannot traverse symbolic links")
    if not path.is_file() or not path.resolve().is_relative_to(directory):
        raise ValueError(f"Recorded artifact is missing: {name}")
    if type(record.get("bytes")) is not int or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Recorded artifact size mismatch: {name}")
    return path


def _nonfinite(value):
    raise ValueError(f"Nonfinite execution record value: {value}")


def _step(state):
    value = state.get("native_step")
    if type(value) is not int or value < 0:
        raise ValueError("Invalid native execution step")
    return value


def persist_terminal_outcome(directory, index, detail, *, ended):
    """Commit a confirmed native outcome before fallible trace/media cleanup."""
    if ended is not True:
        raise ValueError("An unfinished episode cannot acquire a terminal outcome")
    _validate_terminal_detail(detail)
    if type(index) is not int or index < 0:
        raise ValueError("Invalid terminal episode index")
    path = Path(directory) / "_terminal" / f"episode-{index:07d}.json"
    payload = {
        "schema_version": 1,
        "status": "confirmed_normal_terminal",
        "episode_index": index,
        "detail": deepcopy(detail),
    }
    if path.exists():
        data = path.read_bytes()
        if json.loads(data) != payload:
            raise ValueError("A confirmed terminal outcome cannot be replaced")
    else:
        data = write_json(path, payload, canonical=True, durable=True)
    return {"file": str(path.relative_to(directory)), "bytes": len(data)}


def _validate_terminal_detail(detail):
    if not isinstance(detail, dict):
        raise ValueError("Terminal detail must be an object")
    score = detail.get("score")
    if (
        type(detail.get("layout_id")) is not int
        or detail["layout_id"] < 0
        or type(detail.get("success")) is not bool
        or type(score) not in (int, float)
        or not math.isfinite(score)
        or not 0 <= score <= 1
        or type(detail.get("executed_actions")) is not int
        or detail["executed_actions"] < 0
        or not isinstance(detail.get("termination_reason"), str)
        or not detail["termination_reason"]
    ):
        raise ValueError("Incomplete confirmed terminal outcome")
    json.dumps(detail, allow_nan=False)


def confirmed_terminal_outcome(directory, detail):
    """Verify the durable pre-cleanup result without claiming complete media."""
    path = recorded_file(directory, detail["terminal_outcome"])
    payload = json.loads(path.read_bytes(), parse_constant=_nonfinite)
    if (
        payload.get("schema_version") != 1
        or payload.get("status") != "confirmed_normal_terminal"
        or type(payload.get("episode_index")) is not int
        or payload["episode_index"] < 0
    ):
        raise ValueError("Unknown terminal outcome record")
    original = payload["detail"]
    _validate_terminal_detail(original)
    if any(detail.get(key) != value for key, value in original.items()):
        raise ValueError("Episode differs from its confirmed terminal outcome")
    return payload


def validate_trace(directory, detail):
    record = detail["execution_trace"]
    path = recorded_file(directory, record)
    expected = detail.get("executed_actions")
    if type(expected) is not int or expected < 0 or record.get("executed_actions") != expected:
        raise ValueError("Execution trace action count does not match the episode")
    last, first, count, terminal = None, None, 0, False
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line, parse_constant=_nonfinite)
            if terminal:
                raise ValueError("Execution trace contains rows after its terminal record")
            if index == 0:
                if row.get("event") != "initial" or row.get("layout_id") != detail["layout_id"]:
                    raise ValueError("Execution trace initial layout does not match the episode")
                first = last = _step(row["state"])
            elif row.get("event") == "executed_action":
                count += 1
                after = _step(row["after"])
                if (
                    row.get("action_index") != count
                    or row.get("native_step_before") != last
                    or after <= last
                    or row.get("native_steps") != after - last
                ):
                    raise ValueError("Execution trace has inconsistent actions or uncommanded physics steps")
                last = after
            elif row.get("event") == "terminal":
                if row.get("executed_actions") != count or _step(row["state"]) != last:
                    raise ValueError("Execution trace terminal state does not match its actions")
                terminal = True
            else:
                raise ValueError("Unknown execution trace event")
    if (
        not terminal
        or count != expected
        or record.get("native_steps") != last - first
        or record.get("no_uncommanded_steps_between_actions") is not True
    ):
        raise ValueError("Execution trace is incomplete or inconsistent")
    return path


def validate_episode_records(directory, detail, *, required=False):
    """Size checks are separate from native encoder/frame verification."""
    recordings = detail.get("recordings")
    if required and (not recordings or "execution_trace" not in detail):
        raise ValueError("A fixed-task episode requires recordings and an execution trace")
    paths, cameras = [], set()
    if recordings is not None:
        if not isinstance(recordings, list) or not recordings:
            raise ValueError("Invalid episode recordings")
        for record in recordings:
            camera = record.get("camera")
            if not isinstance(camera, str) or not camera or camera in cameras:
                raise ValueError("Duplicate or invalid recording camera")
            for name in ("frames", "width", "height"):
                if type(record.get(name)) is not int or record[name] < 1:
                    raise ValueError(f"Invalid recording {name}")
            fps = record.get("fps")
            if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid recording frame rate")
            paths.append(recorded_file(directory, record))
            cameras.add(camera)
    if "execution_trace" in detail:
        paths.append(validate_trace(directory, detail))
    return paths
