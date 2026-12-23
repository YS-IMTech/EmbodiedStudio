"""Install Studio: its environment, the agent clients, the dataset client and Blender.

Run through scripts/install_studio.sh. Creates runtime/control-env with requirements/studio.txt and
requirements/model-clients.txt, installs the Claude Agent SDK with requirements/model-clients.txt in its own
directory and the Hugging Face client, then downloads the Blender archive (configs/resources.json) and the Codex,
Kimi Code, Grok and Antigravity CLIs to runtime/tools and checks the Codex runtime without signing in or calling a
model. Each agent client (configs/agent-clients.json) gets its newest release unless --client names one. The installer
ends with the active and the installed releases of every client, and says so when deploy/ names another Codex program.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from embodied_studio.models.client_settings import agent_clients, command_version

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
# Studio's tools are Linux x86_64 builds: the Codex build on npm and the Antigravity CLI download.
CODEX_BUILD = "linux-x64"
AGY_PLATFORM = "linux_amd64"
# A release number as --client takes it; it also names the release's folder in runtime/tools.
RELEASE = re.compile(r"\d[0-9A-Za-z.+-]*")


def main():
    repo = Path(__file__).resolve().parents[2]
    names = ", ".join(entry["name"] for entry in agent_clients().values())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=repo / "runtime/control-env")
    parser.add_argument(
        "--client",
        action="append",
        default=[],
        metavar="NAME=VERSION",
        help=f"Install or select this release of one agent client ({names}) and leave the other clients as they "
        "are; repeatable (default: the newest release of every client)",
    )
    parser.add_argument(
        "--no-model-clients", action="store_true", help="Skip the Claude Agent SDK (installed by default)"
    )
    parser.add_argument(
        "--no-tools", action="store_true", help="Skip Blender and the Codex, Kimi Code, Grok and Antigravity CLIs"
    )
    parser.add_argument("--editable", action="store_true", help="Install an editable development checkout")
    args = parser.parse_args()
    if sys.version_info[:2] < (3, 11):  # noqa: UP036 -- guard the bootstrap interpreter
        parser.error("Use Python 3.11 or newer")
    releases = requested_releases(parser, args)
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
            "-r",
            str(repo / "requirements/model-clients.txt"),
        ],
        env=environment,
        check=True,
    )
    subprocess.run([str(python), "-m", "pip", "check"], env=environment, check=True)
    for name in sorted(CLIENT_SDKS.keys() & releases):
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
        package = agent_clients()[name]["package"]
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
                    # The newest release on the index unless --client names one.
                    package + (f"=={releases[name]}" if releases[name] else ""),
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
        install_blender(repo, python, environment)
    install_clients(repo, releases, python, environment)
    report_clients(repo / "runtime/tools", destination)
    report_deployment(repo)
    print("Studio environment:", python)
    print("Next: bash scripts/install_simulator.sh")


def requested_releases(parser, args):
    """The release each agent client gets: the --client ones, else the newest (None) of every client."""
    clients = agent_clients()
    families = {entry["name"]: family for family, entry in clients.items()}
    requested = {}
    for value in args.client:
        name, _, release = value.partition("=")
        if name not in families or families[name] in requested or not RELEASE.fullmatch(release):
            parser.error("--client takes NAME=VERSION once per client, with NAME one of " + ", ".join(families))
        requested[families[name]] = release
    skipped = {family for family in clients if (args.no_model_clients if family in CLIENT_SDKS else args.no_tools)}
    if skipped & requested.keys():
        parser.error("--client names a client that --no-model-clients or --no-tools skips")
    selected = requested or dict.fromkeys(clients)
    return {family: release for family, release in selected.items() if family not in skipped}


def version(text):
    """The numbers of a release as a tuple of integers, so 4.10 sorts after 4.5."""
    return tuple(int(part) for part in re.findall(r"\d+", text))


def download(url, path, client):
    """Download ``url`` to ``path``; an incomplete download, or one without Content-Length, is never unpacked."""
    import urllib.request

    written = 0
    with urllib.request.urlopen(url, timeout=600) as response, path.open("wb") as stream:
        size = response.headers.get("Content-Length", "")
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            written += len(chunk)
            stream.write(chunk)
    if not size.isdigit() or written != int(size):
        raise SystemExit(f"The {client} download is incomplete; run the installer again")


def npm_release(package, release):
    """The npm registry's manifest of ``package`` at a version or dist-tag, or None when it has none."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"https://registry.npmjs.org/{package}/{release}", timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def codex_source(entry, release):
    """The Codex release, by default the one npm's ``latest`` dist-tag names, and how to unpack its build."""
    release = release or npm_release(entry["package"], "latest")["version"]
    build = npm_release(entry["package"], f"{release}-{CODEX_BUILD}")
    if build is None:
        raise SystemExit(f"Codex {release} has no {CODEX_BUILD} build on the npm registry")

    def unpack(folder):
        import tarfile

        archive = folder / "package.tgz"
        download(build["dist"]["tarball"], archive, entry["client"])
        with tarfile.open(archive) as stream:
            stream.extractall(folder, filter="tar")
        archive.unlink()
        # The build's folders differ between releases; its program is the one file named after the command.
        programs = [path for path in (folder / "package").rglob(entry["command"]) if path.is_file()]
        if len(programs) != 1:
            raise SystemExit(f"Codex {release}'s {CODEX_BUILD} build has {len(programs)} files named codex, not one")
        (folder / entry["command"]).symlink_to(programs[0].relative_to(folder))

    return release, unpack


def npm_source(entry, release):
    """A Kimi Code or Grok CLI release, by default the one npm's ``latest`` dist-tag names, and how to install it."""
    manifest = npm_release(entry["package"], release or "latest")
    if manifest is None:
        raise SystemExit(f"{entry['client']} {release} is not on the npm registry")

    def install(folder):
        # A project install keeps the client in its folder; in a global one, the clients' own install scripts also
        # write to the user's home and PATH.
        package = f"{entry['package']}@{manifest['version']}"
        options = ["--prefix", str(folder), "--no-save", "--no-audit", "--no-fund", "--no-update-notifier"]
        subprocess.run(["npm", "install", *options, package], check=True)
        (folder / entry["command"]).symlink_to("node_modules/.bin/" + entry["command"])

    return manifest["version"], install


def manifest_source(entry, release):
    """The Antigravity CLI release its official manifest names, the newest and the only one it offers."""
    import urllib.request

    with urllib.request.urlopen(entry["manifest"].format(platform=AGY_PLATFORM), timeout=120) as response:
        manifest = json.load(response)
    if release not in (None, manifest["version"]):
        raise SystemExit(
            f"Antigravity CLI {release} is not installed, and its download offers only the newest release, "
            f"{manifest['version']}"
        )

    def unpack(folder):
        import tarfile

        archive = folder / "archive.tar.gz"
        download(manifest["url"], archive, entry["client"])
        with tarfile.open(archive) as stream:
            stream.extract(entry["member"], folder, filter="tar")
        archive.unlink()
        (folder / entry["member"]).rename(folder / entry["command"])

    return manifest["version"], unpack


# How each install method of configs/agent-clients.json finds a client program's release and installs it.
SOURCES = {"npm-binary": codex_source, "npm": npm_source, "manifest": manifest_source}


def check_release(folder, entry, release, check):
    """A client program reports the release it is installed as, and passes its own ``check``, if any.

    ``check`` takes the program and returns whether it passed; it prints why it did not.
    """
    program = folder / entry["command"]
    reported = command_version(program)
    if reported != release:
        raise SystemExit(
            f"{entry['client']} {release} failed its start check: "
            f"{entry['command']} --version reported {reported or 'no version'}"
        )
    if check and not check(program):
        raise SystemExit(f"{entry['client']} {release} failed its runtime check; the active release is unchanged")


def install_client(tools, entry, release=None, check=None):
    """Make a release of a client program the active one, by default its newest, and return its folder.

    Each release has its own folder, runtime/tools/<name>-<release>, and the link runtime/tools/<name> names the
    active one. An installed release is selected without a download. A new one is installed in a staging folder that
    becomes its folder once it is complete and passes its checks. Earlier releases stay installed.
    """
    name = entry["name"]
    fill = None
    if release is None or not (tools / f"{name}-{release}").is_dir():
        release, fill = SOURCES[entry["install"]](entry, release)
    folder = tools / f"{name}-{release}"
    if folder.is_dir():
        check_release(folder, entry, release, check)
    else:
        tools.mkdir(parents=True, exist_ok=True)
        for leftover in tools.glob(f".{name}-*"):  # a folder an interrupted run left
            shutil.rmtree(leftover)
        staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=tools))
        try:
            fill(staging)
            check_release(staging, entry, release, check)
        except BaseException:
            shutil.rmtree(staging)
            raise
        staging.chmod(0o755)
        staging.rename(folder)
    link = tools / f".{name}.link"
    link.unlink(missing_ok=True)
    link.symlink_to(folder.name, target_is_directory=True)
    os.replace(link, tools / name)
    return folder


def install_clients(repo, releases, python, environment):
    """Install or select the requested release of each client program in runtime/tools; check the Codex runtime."""
    clients = {family: agent_clients()[family] for family in releases if family not in CLIENT_SDKS}
    with_npm = [family for family, entry in clients.items() if entry["install"] == "npm"]
    if with_npm and shutil.which("npm") is None:
        skipped = " and ".join(clients.pop(family)["client"] for family in with_npm)
        print(f"Skipped {skipped}: npm is missing; install Node.js with npm, then run the installer again")

    def check_codex(program):
        command = [str(python), str(repo / "scripts/setup/check_agent_runtime.py"), "--agent-executable", str(program)]
        return subprocess.run([*command, "--agent-backend", "codex"], env=environment).returncode == 0

    for family, entry in clients.items():
        install_client(repo / "runtime/tools", entry, releases[family], check_codex if family == "gpt" else None)


def report_clients(tools, venv):
    """Print each agent client's active release and its installed ones."""
    print("Agent clients, active release (installed releases):")
    for family, entry in agent_clients().items():
        name = entry["name"]
        if family in CLIENT_SDKS:
            package = entry["package"].replace("-", "_")
            found = (venv / "client-sdk" / family).glob(f"{package}-*.dist-info")
            installed = [path.name[len(package) + 1 : -len(".dist-info")] for path in found]
            active = installed[0] if installed else None
        else:
            found = (path.name[len(name) + 1 :] for path in tools.glob(f"{name}-*") if path.is_dir())
            installed = sorted(found, key=version)
            link = tools / name
            active = os.readlink(link)[len(name) + 1 :] if link.is_symlink() else None
        print(f"  {name:<17}", f"{active or 'none'} ({' '.join(installed)})" if installed else "not installed")


def report_deployment(repo):
    """Say so when deploy/ names another Codex program than the active release: Studio keeps running that one."""
    profile, active = repo / "deploy/environment.sh", repo / "runtime/tools/codex/codex"
    prefix = "export EMBODIED_STUDIO_AGENT_EXECUTABLE="
    lines = profile.read_text(encoding="utf-8").splitlines() if profile.is_file() else []
    named = [Path(shlex.split(line[len(prefix) :])[0]) for line in lines if line.startswith(prefix)]
    if named and active.exists() and named[-1].resolve() != active.resolve():
        print(
            f"deploy/ names another Codex program, which Studio keeps running: {named[-1]}. To run the active "
            "release, remove deploy/ and write it again; bash scripts/start_studio.sh writes the defaults"
        )


def install_blender(repo, python, environment):
    """Download Blender and unpack it in runtime/tools."""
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
    blender = max(
        tools.glob("blender-*-linux-x64/blender"),
        key=lambda path: version(path.parent.name.removeprefix("blender-").removesuffix("-linux-x64")),
    )
    print("Blender:", blender)


if __name__ == "__main__":
    main()
