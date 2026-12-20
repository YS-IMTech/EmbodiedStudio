"""Install Studio: its environment, the Claude Agent SDK, the dataset client and the pinned tools.

Run through scripts/install_studio.sh. Creates runtime/control-env, installs requirements/studio.txt, the newest
Claude Agent SDK in the verified range (configs/agent-clients.json) with its dependencies
(requirements/model-clients.txt) in its own directory and the Hugging Face client, then downloads the Blender archive
(configs/resources.json) and the newest Codex in the verified range, unpacks them in runtime/tools and checks the
Codex runtime without signing in or calling a model.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

# Optional native client SDKs of evaluated model families, each in its own dependency directory.
CLIENT_SDKS = {
    "claude": {
        "requirements": "requirements/model-clients.txt",
        "check": (
            "from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, get_session_messages; "
            "assert callable(ClaudeSDKClient.get_context_usage); print('Client SDK imports passed; no API call')"
        ),
    },
}


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=repo / "runtime/control-env")
    parser.add_argument(
        "--no-model-clients", action="store_true", help="Skip the model client SDKs (installed by default)"
    )
    parser.add_argument("--no-tools", action="store_true", help="Skip downloading Codex and Blender")
    parser.add_argument("--editable", action="store_true", help="Install an editable development checkout")
    args = parser.parse_args()
    if sys.version_info[:2] < (3, 11):  # noqa: UP036 -- guard the bootstrap interpreter
        parser.error("Use Python 3.11 or newer")
    destination = args.venv.absolute()
    marker = destination / ".embodied-studio-control"
    if destination.exists() and not marker.is_file():
        parser.error("Choose a new directory or an environment created by this installer")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", str(destination)], check=True)
        marker.write_text("Embodied Studio control environment\n")
    python = destination / "bin/python"
    requirements = repo / "requirements/studio.txt"
    environment = {
        **os.environ,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    }
    for name in ("VIRTUAL_ENV", "PYTHONPATH", "PIP_TARGET", "PIP_PREFIX", "PIP_EXTRA_INDEX_URL"):
        environment.pop(name, None)
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--index-url",
            "https://pypi.org/simple",
            "-r",
            str(requirements),
        ],
        env=environment,
        check=True,
    )
    subprocess.run([str(python), "-m", "pip", "check"], env=environment, check=True)
    for name in [] if args.no_model_clients else sorted(CLIENT_SDKS):
        # An SDK may require a newer pydantic/MCP stack. It runs in its own
        # subprocess with a private dependency path; Studio pins stay intact.
        sdk_directory = destination / "client-sdk" / name
        sdk_directory.parent.mkdir(exist_ok=True)
        # The SDK goes into a fresh folder that replaces the old one once its check passes, so no file of
        # an earlier version stays beside the new ones; a folder an interrupted run left is removed first.
        for leftover in sdk_directory.parent.glob(f".{name}-*"):
            shutil.rmtree(leftover)
        staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=sdk_directory.parent))
        staging.chmod(0o755)
        entry = client_entry(repo, name)
        try:
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    "--target",
                    str(staging),
                    "--index-url",
                    "https://pypi.org/simple",
                    f"{entry['package']}>={entry['minimum']},<={entry['maximum']}",
                    "-r",
                    str(repo / CLIENT_SDKS[name]["requirements"]),
                ],
                env=environment,
                check=True,
            )
            subprocess.run(
                [str(python), "-c", CLIENT_SDKS[name]["check"]],
                env={**environment, "PYTHONPATH": str(staging)},
                cwd=destination,
                check=True,
            )
        except BaseException:
            shutil.rmtree(staging)
            raise
        previous = staging.with_name(staging.name + "-previous")
        if sdk_directory.exists():
            sdk_directory.rename(previous)
        staging.rename(sdk_directory)
        shutil.rmtree(previous, ignore_errors=True)
    site_packages = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            env=environment,
            text=True,
        ).strip()
    )
    if not site_packages.resolve().is_relative_to(destination.resolve()):
        raise ValueError("The selected interpreter's packages must be inside the owned environment")
    install = [str(python), "-m", "pip", "install", "--no-deps"]
    if args.editable:
        install.append("--editable")
    install.append(str(repo))
    subprocess.run(install, env=environment, check=True)
    # The RoboCha-40 download client, the project's huggingface extra.
    import tomllib

    extras = tomllib.loads((repo / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    subprocess.run(
        [str(python), "-m", "pip", "install", "--index-url", "https://pypi.org/simple", *extras["huggingface"]],
        env=environment,
        check=True,
    )
    subprocess.run([str(python), "-m", "embodied_studio", "--help"], cwd=destination, env=environment, check=True)
    subprocess.run(
        [str(python), "-m", "embodied_studio", "task", "--help"],
        cwd=destination,
        env=environment,
        check=True,
    )
    subprocess.run(
        [
            str(python),
            "-c",
            "from embodied_studio.transport.client import ServiceClient; "
            "from embodied_studio.transport.server import ServiceServer; "
            "from embodied_studio.models.service.server import VLMModel; "
            "print('Model service and client imports passed; model access not tested')",
        ],
        cwd=destination,
        env=environment,
        check=True,
    )
    versions = subprocess.check_output([str(python), "-m", "pip", "freeze"], env=environment, text=True)
    (destination / "installed-packages.txt").write_text(versions)
    (destination / "installation.json").write_text(
        json.dumps(
            {
                "status": "installed_imports_checked",
                "python": str(python),
                "project_install_mode": "editable" if args.editable else "wheel",
            },
            indent=2,
        )
        + "\n"
    )
    if not args.no_tools:
        install_tools(repo, python, environment)
    print("Studio environment:", python)
    print("Next: bash scripts/install_simulator.sh")


def version(text):
    """A dotted release number as a tuple of integers, so 4.10 sorts after 4.5."""
    return tuple(int(part) for part in text.split("."))


def client_entry(repo, family):
    """The verified client of a model family, from configs/agent-clients.json."""
    return json.loads((repo / "configs/agent-clients.json").read_text())["clients"][family]


def install_codex(repo, archives, tools):
    """Download the newest Codex release in the verified range from the npm registry, unpacked in its own folder."""
    import re
    import tarfile
    import urllib.request

    entry = client_entry(repo, "gpt")
    low, high = version(entry["minimum"]), version(entry["maximum"])
    request = urllib.request.Request(
        "https://registry.npmjs.org/" + entry["package"], headers={"Accept": "application/vnd.npm.install-v1+json"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        releases = json.load(response)["versions"]
    builds = [name for name in releases if re.fullmatch(r"\d+\.\d+\.\d+-linux-x64", name)]
    builds = [name for name in builds if low <= version(name.removesuffix("-linux-x64")) <= high]
    if not builds:
        raise SystemExit(f"No Codex release between {entry['minimum']} and {entry['maximum']} on the npm registry")
    chosen = max(builds, key=lambda name: version(name.removesuffix("-linux-x64")))
    target = tools / ("codex-" + chosen.removesuffix("-linux-x64"))
    executable = target / "package/vendor/x86_64-unknown-linux-musl/bin/codex"
    if executable.is_file():
        return executable
    dist = releases[chosen]["dist"]
    archive = archives / dist["tarball"].rsplit("/", 1)[-1]
    archives.mkdir(parents=True, exist_ok=True)
    written = 0
    with urllib.request.urlopen(dist["tarball"], timeout=600) as response, archive.open("wb") as stream:
        size = response.headers.get("Content-Length", "")
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            written += len(chunk)
            stream.write(chunk)
    # An incomplete download is never unpacked.
    if not size.isdigit() or written != int(size):
        archive.unlink()
        raise SystemExit("The Codex download is incomplete; run the installer again")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as stream:
        stream.extractall(target, filter="tar")
    return executable


def install_tools(repo, python, environment):
    """Download Blender and Codex, unpack them in runtime/tools and check the Codex runtime."""
    import tarfile

    archives, tools = repo / "runtime/tool-archives", repo / "runtime/tools"
    subprocess.run(
        [
            str(python),
            str(repo / "scripts/setup/fetch_resources.py"),
            "--group",
            "tools-linux-x64",
            "--destination",
            str(archives),
        ],
        env=environment,
        check=True,
    )
    manifest = json.loads((repo / "configs/resources.json").read_text())
    for item in manifest["groups"]["tools-linux-x64"]["files"]:
        name = item["path"]
        marker = tools / (".unpacked-" + name)
        if marker.exists():
            continue
        tools.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archives / name) as archive:
            archive.extractall(tools, filter="tar")
        marker.write_text(name + "\n")
    codex = install_codex(repo, archives, tools)
    subprocess.run(
        [
            str(python),
            str(repo / "scripts/setup/check_agent_runtime.py"),
            "--agent-executable",
            str(codex),
            "--agent-backend",
            "codex",
        ],
        env=environment,
        check=True,
    )
    blender = max(
        tools.glob("blender-*-linux-x64/blender"),
        key=lambda path: version(path.parent.name.removeprefix("blender-").removesuffix("-linux-x64")),
    )
    print("Tools:", codex, "and", blender)


if __name__ == "__main__":
    main()
