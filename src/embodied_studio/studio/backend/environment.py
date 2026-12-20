"""Saved Studio defaults and bounded checks on the host that runs simulations.

This does not install software, open SSH connections, move credentials, or change
queued jobs. GUI, CLI, and Python callers share this service.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import uuid

from embodied_studio.json_files import write_json
from embodied_studio.models.agents.registry import agent_backend, family_runtimes
from embodied_studio.models.service_config import endpoint_for, with_endpoint
from embodied_studio.studio.backend.state import CLAIMED_STATES

# The format version of environment.json and of the environment Studio describes.
SCHEMA_VERSION = 1


def _command(argv, timeout=8):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return result.returncode == 0, (result.stdout or result.stderr).strip()[:1500]
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)[:300]


def gpu_devices():
    ok, output = _command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout=5,
    )
    devices = []
    if ok:
        for line in output.splitlines():
            fields = [s.strip() for s in line.split(",")]
            if len(fields) == 3 and fields[0].isdigit():
                devices.append({"id": fields[0], "name": fields[1], "memory_mib": fields[2]})
    return devices


def _writable_directory(value):
    path = Path(value)
    if path.exists() and not path.is_dir():
        raise ValueError("Choose a directory, not an existing file")
    parent = path
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir():
        raise ValueError("A parent of the output directory is not a directory")
    # Test the actual process permissions (including the deployment sandbox).
    with tempfile.TemporaryFile(dir=parent) as stream:
        stream.write(b"studio environment check")
        stream.flush()
    return str(path)


def _gpu_check(sim_gpu):
    found = next((g for g in gpu_devices() if g["id"] == sim_gpu), None)
    if not found:
        raise ValueError("The selected GPU is not visible to the Studio server. Check its driver and deployment.")
    return found["name"] + " · " + found["memory_mib"] + " MiB"


def _simulator_check(binary):
    executable = shutil.which(binary) or binary
    ok, output = _command(
        [executable, "-c", "from importlib.metadata import version; print('Isaac Sim ' + version('isaacsim'))"]
    )
    if not ok:
        raise ValueError("Isaac Sim is unavailable in the configured Python. " + output)
    return output


def _blender_check(binary):
    ok, output = _command([binary, "--version"])
    if not ok:
        raise ValueError("Blender could not start. " + output)
    return output.splitlines()[0]


def _service_checks(settings):
    # Each profile's service is shown by its display name; the id keeps the profile's key.
    return [
        (f"service-{key}", "Model service", lambda a=address: check_service(a), "service_connection")
        for key, address in settings["service_endpoints"].items()
    ]


def check_service(address):
    """Handshake from the simulator host, without running model inference."""
    from embodied_studio.transport.client import ServiceClient

    identity = uuid.uuid4().hex
    client = ServiceClient(
        url=address,
        client_id=identity,
        connect_timeout_s=5,
        request_timeout_s=8,
        max_connect_attempts=1,
    )
    try:
        result = client.call("connection_action", {"operation": "list", "payload": {}})
        if not isinstance(result, dict) or not isinstance(result.get("connections"), list):
            raise ValueError("The service does not provide the expected model account interface")
    finally:
        client.close()
    return "Model service connected; sign-in and a model call are checked separately in Accounts."


def runtime_executable(author, backend):
    """The executable a runtime builds with here: the deployment's for its own runtime, else its default."""
    if backend.name == author.backend:
        return author.executable
    from embodied_studio.models.agents.registry import agent_executable

    found = agent_executable(backend=backend.name)
    return str(found) if found else None


class EnvironmentService:
    def __init__(self, studio):
        self.studio = studio
        self.path = studio.directory / "environment.json"
        self.check_path = studio.directory / "environment-check.json"
        self.lock = threading.RLock()

    def running_device(self, job_id):
        """Report GPU usage for this evaluation's local process group."""
        job = self.studio.store.get_job(job_id)
        if job["kind"] != "evaluation" or job["state"] not in CLAIMED_STATES:
            return None
        start = next((e for e in self.studio.store.events(job_id) if e["kind"] == "progress.evaluation_started"), None)
        if not start:
            return None
        leader = start["details"]["process_id"]
        try:
            argv = Path(f"/proc/{leader}/cmdline").read_bytes().split(b"\0")
            index = argv.index(b"--run-id")
            if argv[index + 1] != job_id.encode():
                return None
        except (OSError, ValueError, IndexError):
            return None
        ok, output = _command(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"], timeout=2
        )
        if not ok:
            return None
        for line in output.splitlines():
            pid, _, uuid = line.partition(",")
            if not pid.strip().isdigit():
                continue
            try:
                if os.getpgid(int(pid)) != leader:
                    continue
            except OSError:
                continue
            ok, device = _command(
                ["nvidia-smi", "-i", uuid.strip(), "--query-gpu=index,name", "--format=csv,noheader,nounits"], timeout=2
            )
            index, _, name = device.partition(",")
            if ok and index.strip().isdigit() and name.strip():
                return {"host": platform.node(), "gpu": index.strip(), "name": name.strip()}
        return None

    def read(self):
        if self.path.exists():
            value = json.loads(self.path.read_text())
            if value.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("Unsupported environment settings version")
            return value
        return {"schema_version": SCHEMA_VERSION, "revision": 0, "settings": {}}

    def defaults(self):
        author = self.studio.authoring.config if self.studio.authoring else None
        first = next(iter(self.studio.profiles.values()), (None, None))[1]
        return {
            "sim_gpu": author.gpu if author else (first.sim_gpu if first else "0"),
            "results_root": "",
            "service_endpoints": {key: endpoint_for(config) for key, (_, config) in self.studio.profiles.items()},
        }

    def settings(self):
        defaults, saved = self.defaults(), self.read()["settings"]
        return {
            **defaults,
            **saved,
            "service_endpoints": {
                key: saved.get("service_endpoints", {}).get(key, address)
                for key, address in defaults["service_endpoints"].items()
            },
        }

    def validate(self, settings):
        if not isinstance(settings, dict) or set(settings) != {
            "sim_gpu",
            "results_root",
            "service_endpoints",
        }:
            raise ValueError("Provide sim_gpu, results_root and service_endpoints")
        gpu = settings["sim_gpu"]
        if not isinstance(gpu, str) or not re.fullmatch(r"[0-9]+", gpu):
            raise ValueError("Select one GPU index, for example 0")
        output = settings["results_root"]
        if not isinstance(output, str) or "\0" in output or (output and not Path(output).is_absolute()):
            raise ValueError("Results directory must be an absolute path on the Studio server, or blank")
        endpoints = settings["service_endpoints"]
        if not isinstance(endpoints, dict) or set(endpoints) != set(self.studio.profiles):
            raise ValueError("Provide one service address for every configured policy profile")
        for key, address in endpoints.items():
            if not isinstance(address, str) or not address:
                raise ValueError("Provide the policy service address")
            with_endpoint(self.studio.profiles[key][1], address)
        return {"sim_gpu": gpu, "results_root": output, "service_endpoints": dict(endpoints)}

    def save(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"revision", "settings"}:
            raise ValueError("Provide the current revision and new settings")
        settings = self.validate(payload["settings"])
        self.studio.directory.mkdir(parents=True, exist_ok=True)
        with self.lock, (self.studio.directory / "environment.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = self.read()
            if type(payload["revision"]) is not int or payload["revision"] != previous["revision"]:
                raise ValueError("Environment changed in another window. Reload before saving.")
            write_json(
                self.path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "revision": previous["revision"] + 1,
                    "settings": settings,
                    "saved_at": datetime.now(UTC).isoformat(),
                },
            )
        return self.describe()

    def authoring_config(self, config):
        settings = self.read()["settings"]
        return replace(config, gpu=settings["sim_gpu"]) if "sim_gpu" in settings else config

    def evaluation_config(self, profile):
        config = self.studio.profiles[profile][1]
        settings = self.read()["settings"]
        if "sim_gpu" in settings:
            config = replace(config, sim_gpu=settings["sim_gpu"])
        if settings.get("results_root"):
            config = replace(config, results_root=settings["results_root"])
        if config.results_root is None:
            config = replace(config, results_root=str(self.studio.default_results_root))
        address = settings.get("service_endpoints", {}).get(profile)
        return with_endpoint(config, address) if address else config

    def describe(self):
        saved = self.read()
        settings = self.settings()
        author = self.studio.authoring.config if self.studio.authoring else None
        profiles = []
        for key, (title, config) in self.studio.profiles.items():
            effective = self.evaluation_config(key)
            profiles.append(
                {
                    "id": key,
                    "title": title,
                    "endpoint": endpoint_for(effective),
                    "results_root": effective.results_root,
                    "assets_root": effective.assets_root,
                    "sim_python": effective.sim_python,
                }
            )
        previous = json.loads(self.check_path.read_text()) if self.check_path.exists() else None
        if previous and previous.get("settings") != settings:
            previous = None
        return {
            "schema_version": SCHEMA_VERSION,
            "revision": saved["revision"],
            "configured": saved["revision"] > 0,
            "settings": settings,
            "saved_at": saved.get("saved_at"),
            "host": {
                "name": platform.node(),
                "system": platform.system(),
                "code_directory": str(self.studio.root),
                "workspace_directory": str(self.studio.directory),
                "project_directory": str(self.studio.directory / "projects"),
            },
            "authoring": None
            if author is None
            else {
                "sim_python": author.sim_python,
                "blender": author.blender_binary,
                "agents": [
                    {"runtime": backend.display_name, "executable": runtime_executable(author, backend)}
                    for backend in family_runtimes().values()
                ],
            },
            "gpus": gpu_devices(),
            "profiles": profiles,
            "last_check": previous,
        }

    def check(self, settings=None):
        settings = self.validate(settings if settings is not None else self.settings())
        author = self.studio.authoring.config if self.studio.authoring else None

        def result(identity, label, operation, scope):
            try:
                detail = operation()
                return {"id": identity, "label": label, "status": "passed", "detail": detail, "scope": scope}
            except Exception as error:
                return {"id": identity, "label": label, "status": "failed", "detail": str(error)[:500], "scope": scope}

        operations = [
            ("gpu", "Simulation GPU", lambda: _gpu_check(settings["sim_gpu"]), "driver_visibility"),
            ("workspace", "Project directory", lambda: _writable_directory(str(self.studio.directory)), "write_access"),
        ]
        binaries = {p.sim_python for _, p in self.studio.profiles.values()}
        if author:
            binaries.add(author.sim_python)
            operations.append(
                ("blender", "Blender", lambda: _blender_check(author.blender_binary), "executable_version")
            )
            operations.append(
                (
                    "agent-runtime",
                    "Authoring agent runtime",
                    lambda: agent_backend(author.backend).check_installation(author.executable),
                    "execution_components",
                )
            )
        for i, binary in enumerate(sorted(binaries)):
            operations.append((f"simulator-{i}", "Isaac Sim", lambda b=binary: _simulator_check(b), "package_presence"))
        operations += self._directory_checks(settings)
        operations += _service_checks(settings)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(result, *operation) for operation in operations]
            checks = [future.result() for future in futures]
        report = {
            "checked_at": datetime.now(UTC).isoformat(),
            "settings": settings,
            "status": "passed" if all(c["status"] == "passed" for c in checks) else "needs_attention",
            "checks": checks,
            "scope": "Installation and connection checks only; no simulation steps or model inference.",
        }
        with self.lock:
            write_json(self.check_path, report)
        return report

    def _directory_checks(self, settings):
        """A write check on each results directory and a read check on each shared asset directory."""
        outputs = (
            {settings["results_root"]}
            if settings["results_root"]
            else {
                config.results_root or str(self.studio.default_results_root)
                for _, config in self.studio.profiles.values()
            }
        )
        operations = [
            (f"results-{i}", "Results directory", lambda p=path: _writable_directory(p), "write_access")
            for i, path in enumerate(sorted(outputs))
        ]

        def assets_check(path):
            if not Path(path).is_dir() or not os.access(path, os.R_OK | os.X_OK):
                raise ValueError("The shared asset directory is missing or unreadable: " + path)
            return path

        assets = {config.assets_root for _, config in self.studio.profiles.values() if config.assets_root}
        operations += [
            (f"assets-{i}", "Shared assets", lambda p=path: assets_check(p), "directory_presence")
            for i, path in enumerate(sorted(assets))
        ]
        return operations
