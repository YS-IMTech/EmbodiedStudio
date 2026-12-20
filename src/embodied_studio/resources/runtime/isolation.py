"""Launch a Linux service with only one project tree writable.

Existing dependency environments remain readable and cannot be edited by child
processes. This is an opt-in deployment boundary, not task qualification. Run the
whole service inside it so its workers inherit the same mount namespace.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def _inside(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Runtime path escapes the project: {relative}")
    return path


# The host device directory; only its GPU character devices are exposed.
HOST_DEVICES = Path("/dev")


def native_devices() -> list[Path]:
    """Expose GPU character devices, never host disks or host /dev/shm."""
    devices = []
    for pattern in ("nvidia*", "nvidia-caps/*", "dri/card*", "dri/renderD*"):
        for path in HOST_DEVICES.glob(pattern):
            if not path.is_symlink() and path.is_char_device():
                devices.append(path)
    return sorted(set(devices))


def isolation_plan(
    root: Path, command: list[str], *, checkout: Path | None = None, resources: Path | None = None
) -> dict:
    root = Path(root).absolute()
    if root != root.resolve() or not root.is_dir() or root == Path("/"):
        raise ValueError("Select an existing project directory without symlink components")
    if resources is not None and checkout is not None:
        raise ValueError("Select either a source checkout or installed resources")
    if resources is not None:
        resources = Path(resources).absolute()
        if (
            resources != resources.resolve()
            or not all((resources / name).is_dir() for name in ("configs", "construction_library", "examples/template"))
            or root.is_relative_to(resources)
        ):
            raise ValueError("Select real installed resources separate from the writable workspace")
        working_directory = root
    else:
        checkout = Path(checkout).absolute() if checkout is not None else root
        if (
            checkout != checkout.resolve()
            or not checkout.is_relative_to(root)
            or not (checkout / "pyproject.toml").is_file()
        ):
            raise ValueError("The checkout must be a real directory inside the write root containing pyproject.toml")
        working_directory = checkout
    if not command or any(not isinstance(item, str) or "\0" in item for item in command):
        raise ValueError("Provide an executable and its arguments")
    runtime = _inside(root, "runtime/isolated")
    paths = {
        "TMPDIR": runtime / "tmp",
        "XDG_CACHE_HOME": runtime / "cache",
        "XDG_CONFIG_HOME": runtime / "config",
        "XDG_DATA_HOME": runtime / "data",
        "XDG_STATE_HOME": runtime / "state",
        "XDG_RUNTIME_DIR": runtime / "run",
        "PYTHONPYCACHEPREFIX": runtime / "pycache",
        "CUDA_CACHE_PATH": runtime / "cache/cuda",
        "OPTIX_CACHE_PATH": runtime / "cache/optix",
        "TORCH_HOME": runtime / "cache/torch",
        "TORCH_EXTENSIONS_DIR": runtime / "cache/torch-extensions",
        "HF_HOME": runtime / "cache/huggingface",
        "NUMBA_CACHE_DIR": runtime / "cache/numba",
        "MPLCONFIGDIR": runtime / "config/matplotlib",
    }
    directories = [*paths.values(), runtime / "kit", runtime / "vartmp"]
    for path in directories:
        _inside(root, str(path.relative_to(root)))
    environment = {key: str(value) for key, value in paths.items()}
    environment.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        EMBODIED_STUDIO_ISOLATED_ROOT=str(root),
        EMBODIED_STUDIO_KIT_ROOT=str(runtime / "kit"),
    )
    arguments = [
        "bwrap",
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-ipc",
        "--ro-bind",
        "/",
        "/",
        "--bind",
        str(root),
        str(root),
        "--proc",
        "/proc",
        "--dev",
        "/dev",
    ]
    if resources is not None:
        # Protect the resources even when the wheel's venv is under write_root.
        arguments += ["--ro-bind", str(resources), str(resources)]
        from embodied_studio.resources.paths import resource_root, source_root

        if resources == resource_root():
            installed_source = source_root(resources)
            arguments += ["--ro-bind", str(installed_source), str(installed_source)]
    for device in native_devices():
        # A normal bind is nodev in bubblewrap; CUDA/Vulkan need real device access.
        arguments += ["--dev-bind", str(device), str(device)]
    arguments += [
        # Separate PID namespaces can assign the same PID to two Kit processes.
        # Their process-local POSIX queues must not share a persistent backing
        # directory; child workers within one launch still share this tmpfs.
        "--tmpfs",
        "/dev/shm",
        "--bind",
        str(runtime / "tmp"),
        "/tmp",
        "--bind",
        str(runtime / "vartmp"),
        "/var/tmp",
        "--chdir",
        str(working_directory),
    ]
    for key, value in environment.items():
        arguments += ["--setenv", key, value]
    arguments += ["--", *command]
    return {
        "schema_version": 1,
        "write_root": str(root),
        "checkout": str(checkout) if checkout is not None else None,
        "resources": str(resources) if resources is not None else None,
        "environment_overrides": environment,
        "directories": sorted({str(p) for p in directories}),
        "command": arguments,
        "status": "planned",
        "qualification": "filesystem_boundary_only",
    }


def kit_arguments() -> list[str]:
    """Kit portable output follows the operator-selected deployment boundary."""
    value = os.environ.get("EMBODIED_STUDIO_KIT_ROOT")
    if not value:
        return []
    root_value = os.environ.get("EMBODIED_STUDIO_ISOLATED_ROOT")
    if not root_value:
        raise ValueError("A Kit output root requires an isolated project root")
    root = Path(root_value).resolve()
    kit = Path(value).resolve()
    if not kit.is_relative_to(root):
        raise ValueError("Kit output must stay inside the isolated project")
    # AppLauncher passes this string to Kit using whitespace splitting.
    if any(char.isspace() for char in str(kit)):
        raise ValueError("The current AppLauncher requires a Kit path without whitespace")
    return ["--portable-root", str(kit)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    application = parser.add_mutually_exclusive_group()
    application.add_argument(
        "--checkout", type=Path, help="Actual source checkout inside --root; independent of its directory name"
    )
    application.add_argument(
        "--resources", type=Path, help="Read-only installed wheel resources; commands run in --root"
    )
    parser.add_argument("--plan", action="store_true", help="Print the launch without creating directories")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    plan = isolation_plan(args.root, command, checkout=args.checkout, resources=args.resources)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    if sys.platform != "linux" or not shutil.which("bwrap"):
        raise RuntimeError("Linux with bubblewrap is required; no uncontained fallback is allowed")
    for value in plan["directories"]:
        directory = Path(value)
        # Recheck immediately before creating each nested path.
        _inside(Path(plan["write_root"]), str(directory.relative_to(plan["write_root"])))
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.execvp(plan["command"][0], plan["command"])


if __name__ == "__main__":
    main()
