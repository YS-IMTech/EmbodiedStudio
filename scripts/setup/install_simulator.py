"""Install the simulator: the pinned Isaac Sim and Isaac Lab runtime in runtime/native-env (Python 3.11, Linux).

Run through scripts/install_simulator.sh. Does not change drivers, system packages, existing environments or
submodules. It asks once whether you accept the NVIDIA Omniverse License Agreement (--accept-eula answers yes
without a prompt) and records your answer where Isaac Sim reads it; it never accepts the license for you.
"""

import argparse
import filecmp
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

# The pinned submodules and the runtime patch each one gets in its staged copy.
PATCHES = {
    "third_party/IsaacLab": "third_party/patches/isaaclab-headless-camera.patch",
    "third_party/curobo": "third_party/patches/curobo-warp-1.8.patch",
}
METADATA = "third_party/IsaacLab/source/isaaclab/setup.py"
# The Starlette requirement in the pinned metadata, and the one of the exercised Isaac Sim 5.1 runtime.
PINNED_STARLETTE, RUNTIME_STARLETTE = '"starlette==0.49.1"', '"starlette==0.45.3"'
# The cuRobo module that the planner's mesh_sdf_compat adapts; the runtime patch must leave it unchanged.
DATA_MESH = "curobo/_src/geom/data/data_mesh.py"


def check_submodules(parser, repo):
    """Stop unless both submodules are checked out at their pinned commits without local changes."""
    status = subprocess.run(
        ["git", "-C", str(repo), "submodule", "status", "--", *PATCHES], capture_output=True, text=True
    )
    lines = status.stdout.splitlines()
    if status.returncode or len(lines) != len(PATCHES) or not all(line.startswith(" ") for line in lines):
        parser.error("Initialize the pinned submodules: git submodule update --init")
    for submodule in PATCHES:
        command = ["git", "-C", str(repo / submodule), "status", "--porcelain", "--untracked-files=no"]
        if subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip():
            parser.error("Submodule has local changes: " + submodule)


def apply_patches(repo, staged, patch):
    """Apply one runtime patch to a staged copy, then check that all of it is in place."""
    # The staged copy lies inside the checkout. Without a ceiling, git apply resolves the patch against the
    # enclosing repository and skips every file as outside the current directory, still exiting 0.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(staged.parent)}
    for options in (["--check"], [], ["--check", "--reverse"]):
        if subprocess.run(["git", "apply", *options, "-p1", str(repo / patch)], cwd=staged, env=env).returncode:
            raise ValueError(f"{patch} did not apply to the staged copy")


def stage_sources(repo, sources):
    """Copy each submodule, patch the copy, then move it into place; every run replaces the earlier copies."""
    sources.mkdir(parents=True, exist_ok=True)
    for submodule, patch in PATCHES.items():
        name = Path(submodule).name
        partial = sources / f".{name}.partial"
        if partial.exists():
            shutil.rmtree(partial)
        shutil.copytree(
            repo / submodule, partial, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.egg-info")
        )
        apply_patches(repo, partial, patch)
        if submodule == "third_party/IsaacLab":
            # The pinned metadata requests a different Starlette from Isaac Sim 5.1.
            # Match the exercised 5.1 runtime without changing simulation code and
            # retain the exact metadata change.
            setup = partial / Path(METADATA).relative_to(submodule)
            original = setup.read_text()
            if original.count(PINNED_STARLETTE) != 1:
                raise ValueError("Unexpected IsaacLab dependency metadata; review before patching")
            setup.write_text(original.replace(PINNED_STARLETTE, RUNTIME_STARLETTE))
        elif not filecmp.cmp(partial / DATA_MESH, repo / submodule / DATA_MESH, shallow=False):
            raise ValueError(
                "Staged cuRobo data_mesh.py differs from the submodule original; revalidate mesh_sdf_compat"
            )
        if (sources / name).exists():
            shutil.rmtree(sources / name)
        partial.rename(sources / name)
    change = f"{PINNED_STARLETTE} -> {RUNTIME_STARLETTE}; runtime code unchanged"
    (sources / "metadata-patch.json").write_text(json.dumps({"source": METADATA, "change": change}, indent=2) + "\n")


# Host libraries Isaac Sim loads when it starts and many server and container images lack:
# (soname, Debian/Ubuntu package, RHEL/Fedora package).
SYSTEM_LIBRARIES = (("libGLU.so.1", "libglu1-mesa", "mesa-libGLU"), ("libXt.so.6", "libxt6", "libXt"))


def missing_system_libraries():
    """The required sonames the dynamic loader cannot open here (LD_LIBRARY_PATH included)."""
    import ctypes

    missing = []
    for library in SYSTEM_LIBRARIES:
        try:
            ctypes.CDLL(library[0])
        except OSError:
            missing.append(library)
    return missing


def library_help(missing, os_release=Path("/etc/os-release")):
    """What to install for the missing libraries, with this distribution's package names."""
    fields = {}
    try:
        for line in os_release.read_text().splitlines():
            key, _, value = line.partition("=")
            fields[key] = value.strip().strip('"')
    except OSError:
        pass
    debian = [package for _, package, _ in missing]
    if fields.get("ID") == "ubuntu" and fields.get("VERSION_ID", "") >= "24.04":
        debian = ["libxt6t64" if package == "libxt6" else package for package in debian]
    return "\n".join(
        [
            "Isaac Sim needs host libraries that cannot be loaded here: " + ", ".join(name for name, _, _ in missing),
            "Install them, then run this script again:",
            "  Debian/Ubuntu: sudo apt-get install " + " ".join(debian),
            "  RHEL/Fedora:   sudo dnf install " + " ".join(package for _, _, package in missing),
            "Without root, put the libraries in a directory on LD_LIBRARY_PATH; --skip-library-check installs anyway.",
        ]
    )


EULA_URL = "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html"


def eula_record(target):
    """Isaac Sim's own record of the user's answer; with it, Isaac Sim starts without asking again."""
    return target / "lib/python3.11/site-packages/isaacsim/kit/EULA_ACCEPTED"


def ask_eula(parser, args, target):
    """The user's acceptance of the NVIDIA Omniverse License Agreement, asked before anything is installed."""
    record = eula_record(target)
    if record.is_file() and record.read_text().strip().lower() in ("y", "yes", "1"):
        return "recorded earlier"
    print("Isaac Sim is licensed under the NVIDIA OMNIVERSE LICENSE AGREEMENT (EULA):")
    print("  " + EULA_URL)
    if args.accept_eula:
        print("Accepted with --accept-eula.")
        return "--accept-eula"
    if not sys.stdin.isatty():
        parser.error("Read the license, then run again with --accept-eula to accept it (no terminal to ask)")
    if input("Do you accept the EULA? (Yes/No): ").strip().lower() not in ("y", "yes"):
        parser.error("The EULA was not accepted; nothing was installed")
    return "prompt"


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=repo / "runtime/native-env")
    parser.add_argument(
        "--accept-eula",
        action="store_true",
        help="Accept the NVIDIA Omniverse License Agreement without a prompt, after reading it",
    )
    parser.add_argument(
        "--skip-library-check",
        action="store_true",
        help="Install even if libGLU.so.1 or libXt.so.6 cannot be loaded on this host",
    )
    args = parser.parse_args()
    if sys.platform != "linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 11):
        parser.error("Run with Python 3.11 on Linux x86_64")
    missing = [] if args.skip_library_check else missing_system_libraries()
    if missing:
        parser.error(library_help(missing))
    target = args.venv.absolute()
    marker = target / ".embodied-studio-native"
    if target.exists() and not marker.is_file():
        parser.error("Choose a new directory or an environment created by this installer")
    if shutil.which("git") is None:
        parser.error("git is required to apply the runtime patches")
    check_submodules(parser, repo)
    acceptance = ask_eula(parser, args, target)
    if not target.exists():
        parent = target.parent
        parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(parent).free < 35 * 1024**3:
            parser.error("At least 35 GiB free space is required for the isolated runtime")
        subprocess.run([sys.executable, "-m", "venv", str(target)], check=True)
        marker.write_text("Embodied Studio native runtime\n")
    python = target / "bin/python"
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PIP_USER": "0", "PIP_CONFIG_FILE": os.devnull}
    for name in ("PYTHONPATH", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL"):
        env.pop(name, None)

    def run(*args):
        subprocess.run([str(python), *map(str, args)], cwd=repo, env=env, check=True)

    run("-m", "pip", "install", "--index-url", "https://pypi.org/simple", "pip==26.2.1", "setuptools==81.0.0")
    run(
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--no-deps",
        "--index-url",
        "https://pypi.org/simple",
        "--extra-index-url",
        "https://pypi.nvidia.com",
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu128",
        "-r",
        repo / "requirements/simulator.txt",
    )
    sources = target / "sources"
    stage_sources(repo, sources)
    packages = sorted((sources / "IsaacLab/source").glob("isaaclab*/setup.py"))
    for setup in packages:
        run("-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", setup.parent)
    env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO"] = "0.0.0"
    run("-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", sources / "curobo")
    run("-m", "pip", "check")
    freeze = subprocess.check_output([str(python), "-m", "pip", "freeze"], env=env, text=True)
    (target / "installed-packages.txt").write_text(freeze)
    (target / "installation.json").write_text(
        json.dumps(
            {
                "python": str(python),
                "eula": {"accepted_by": "user", "how": acceptance},
            },
            indent=2,
        )
        + "\n"
    )
    record = eula_record(target)
    if not record.parent.is_dir():
        raise SystemExit("Isaac Sim is not installed where expected: " + str(record.parent))
    record.write_text("yes")
    print("Native environment:", python)
    print("Your acceptance of the NVIDIA Omniverse License Agreement is recorded for Isaac Sim.")
    print("Next: bash scripts/download_robocha40.sh")


if __name__ == "__main__":
    main()
