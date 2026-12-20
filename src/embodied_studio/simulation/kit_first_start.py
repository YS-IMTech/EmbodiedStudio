"""Serialize the first start of each Isaac Sim app configuration on this host.

The first time an app configuration starts, Kit unpacks its bundled extensions (``omni.kit.pip_archive`` among
them) into the user's Kit data folder. Simulators that start together for the first time race on that unpacking;
the ones that lose stop with ``FileExistsError`` and "dependency solver failure". The first start of a configuration
therefore waits for a per-user lock; once a configuration has started, its line in started.jsonl lets later starts go
ahead without waiting. A problem with the lock or that list never stops a start.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

# Kit's user data folder on Linux, and this guard's lock and started list next to it.
KIT_DATA = Path.home() / ".local/share/ov/data"
STATE = Path.home() / ".local/share/ov/embodied-studio"
# AppLauncher options that choose the experience file and the extensions Kit loads.
KEYS = ("headless", "enable_cameras", "experience", "kit_args", "livestream", "xr")


def configuration(launcher_args) -> str:
    """The simulator version and the extension-relevant AppLauncher options, as one JSON line."""
    values = vars(launcher_args)
    try:
        from importlib.metadata import version

        simulator = version("isaacsim")
    except Exception:
        simulator = "unknown"
    return json.dumps({"isaacsim": simulator, **{key: values.get(key) for key in KEYS}}, sort_keys=True, default=str)


def _started(key):
    try:
        lines = (STATE / "started.jsonl").read_text().splitlines()
    except OSError:
        return False
    return key in lines and (KIT_DATA / "exts").is_dir()


@contextmanager
def first_start(launcher_args):
    """Wrap ``AppLauncher(args)``: hold the per-user lock unless this configuration has started before."""
    lock = key = None
    try:
        key = configuration(launcher_args)
        if _started(key):
            key = None
        else:
            STATE.mkdir(parents=True, exist_ok=True)
            lock = (STATE / "first-start.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("[simulator] Waiting for another first simulator start on this host", flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            if _started(key):
                # The configuration started while this one waited; its extensions are unpacked.
                lock.close()
                lock = key = None
    except OSError:
        if lock is not None:
            lock.close()
        lock = key = None
    try:
        yield
        if key is not None:
            try:
                with (STATE / "started.jsonl").open("a") as stream:
                    stream.write(key + "\n")
            except OSError:
                pass
    finally:
        if lock is not None:
            lock.close()
