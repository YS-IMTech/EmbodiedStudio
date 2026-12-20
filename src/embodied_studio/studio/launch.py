"""Run the configured Studio, worker and optional local model service together."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from embodied_studio.cli.arguments import STATE_DIRECTORY, STATE_HELP
from embodied_studio.evaluation.evaluation import EvaluationConfig
from embodied_studio.models.connections import ConnectionStore
from embodied_studio.resources.paths import source_root
from embodied_studio.resources.runtime.deployment import HOST, STUDIO_PORT
from embodied_studio.studio.backend.state import JobStore

# Names shown for the started services; the role ids name their logs and plan entries.
SERVICE_NAMES = {"vlm": "Model service"}


def launch_plan(deployment, state, port=STUDIO_PORT):
    deployment, state = Path(deployment).absolute(), Path(state).absolute()
    profiles = deployment / "profiles.json"
    if not profiles.is_file():
        raise ValueError("Configure a deployment first; profiles.json was not found")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Choose a Studio port between 1 and 65535")
    if not isinstance(json.loads(profiles.read_text()).get("profiles"), list):
        raise ValueError("Invalid deployment profiles")
    commands = []
    local = deployment / "vlm-server.json"
    if local.is_file():
        EvaluationConfig.load(local)
        commands.append(("vlm", [sys.executable, "-m", "embodied_studio", "models", "serve", "--config", str(local)]))
    commands += [
        (
            "worker",
            [
                sys.executable,
                "-m",
                "embodied_studio",
                "studio",
                "worker",
                "--state",
                str(state),
                "--profiles",
                str(profiles),
            ],
        ),
        (
            "web",
            [
                sys.executable,
                "-m",
                "embodied_studio",
                "studio",
                "web",
                "--state",
                str(state),
                "--profiles",
                str(profiles),
                "--port",
                str(port),
            ],
        ),
    ]
    return commands


def main(argv=None):
    workspace = Path.cwd()
    args = _arguments(argv, workspace)
    commands = launch_plan(args.deployment, args.state, args.port)
    if args.plan:
        print(json.dumps(dict(commands), indent=2))
        return 0
    return _run_services(commands, workspace, args.state, args.port)


def _arguments(argv, workspace):
    parser = argparse.ArgumentParser(
        prog="embodied-studio studio start", description="Start Studio, its worker and the optional local model service"
    )
    parser.add_argument(
        "--deployment",
        type=Path,
        default=workspace / "deploy",
        help="Deployment profile directory from environment configure (default: deploy)",
    )
    parser.add_argument("--state", type=Path, default=workspace / STATE_DIRECTORY, help=STATE_HELP)
    parser.add_argument(
        "--port", type=int, default=STUDIO_PORT, help=f"Studio web port on {HOST} (default: {STUDIO_PORT})"
    )
    parser.add_argument("--plan", action="store_true", help="Print the service commands as JSON without starting them")
    return parser.parse_args(argv)


def _run_services(commands, workspace, state, port):
    """Start each service with its own log, then stop them all when one exits or the user stops Studio."""
    # WAL setup and schema creation must finish before worker/web open a fresh
    # database concurrently. Each service still owns its normal connections.
    JobStore(state / "studio.sqlite3")
    logs = state.absolute() / "service-logs"
    logs.mkdir(parents=True, exist_ok=True)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    children, streams = [], []
    # Services import the same installation as this launcher.
    environment = {**os.environ, "PYTHONPATH": str(source_root()), "PYTHONDONTWRITEBYTECODE": "1"}
    environment.setdefault("EMBODIED_STUDIO_CONNECTIONS", str(ConnectionStore().root))
    result = 0
    try:
        for role, command in commands:
            stream = (logs / (role + ".log")).open("ab")
            streams.append(stream)
            child = subprocess.Popen(
                command,
                cwd=workspace,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            children.append((role, child))
        print(f"Starting Studio at http://{HOST}:{port}", flush=True)
        print(f"Logs: {logs}\nKeep this terminal open. Ctrl+C stops these services.", flush=True)
        while not stopping:
            for role, child in children:
                if child.poll() is not None:
                    name = SERVICE_NAMES.get(role, role)
                    print(f"{name} exited ({child.returncode}); inspect {logs / (role + '.log')}", file=sys.stderr)
                    stopping, result = True, 1
            time.sleep(0.25)
    finally:
        for _, child in children:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 30
        for _, child in children:
            try:
                child.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for stream in streams:
            stream.close()
    return result
