"""Bounded, model-free checks for the Codex agent runtime installation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from embodied_studio.models.agents.runtime import AgentRuntimeError

PROTOCOL_PROFILE = "studio-app-server-images-tools-compaction"
_SCHEMA_CACHE = {}


def validate_protocol_schema(document):
    """Check consumed protocol capabilities, not a guessed CLI version range."""
    methods = {}
    for branch in document.get("oneOf", []):
        properties = branch.get("properties", {})
        for name in properties.get("method", {}).get("enum", []):
            methods[name] = properties.get("params", {})
    required = {
        "initialize": {"clientInfo", "capabilities"},
        "thread/start": {"cwd", "model", "modelProvider", "baseInstructions", "dynamicTools"},
        "thread/resume": {"threadId", "excludeTurns"},
        "turn/start": {"threadId", "input", "effort", "outputSchema"},
        "thread/compact/start": {"threadId"},
    }
    for method, fields in required.items():
        params = methods.get(method, {})
        reference = params.get("$ref", "")
        if not reference.startswith("#/definitions/"):
            raise AgentRuntimeError("Codex protocol lacks a recognized " + method + " parameter schema.")
        definition = document.get("definitions", {}).get(reference.split("/")[-1], {})
        missing = fields - set(definition.get("properties", {}))
        if missing:
            raise AgentRuntimeError(
                "Codex protocol lacks required " + method + " fields: " + ", ".join(sorted(missing))
            )
    inputs = document.get("definitions", {}).get("UserInput", {})
    kinds = {
        kind
        for branch in inputs.get("oneOf", [])
        for kind in branch.get("properties", {}).get("type", {}).get("enum", [])
    }
    if not {"text", "localImage"} <= kinds:
        raise AgentRuntimeError("Codex protocol lacks required text/localImage input support.")
    return {
        "profile": PROTOCOL_PROFILE,
        "methods": sorted(required),
        "input_types": sorted(kinds),
        "scope": "Schema capabilities only; actual execution and native history are checked separately.",
    }


def protocol_capabilities(binary, *, environment=None):
    binary = Path(binary).resolve(strict=True)
    status = binary.stat()
    key = (str(binary), status.st_size, status.st_mtime_ns)
    if key in _SCHEMA_CACHE:
        return dict(_SCHEMA_CACHE[key])
    with tempfile.TemporaryDirectory(prefix="studio-codex-schema-") as directory:
        try:
            result = subprocess.run(
                [str(binary), "app-server", "generate-json-schema", "--experimental", "--out", directory],
                env=environment,
                capture_output=True,
                timeout=20,
            )
            source = Path(directory) / "ClientRequest.json"
            if result.returncode or not source.is_file():
                raise AgentRuntimeError("Cannot inspect the selected Codex App Server protocol capabilities.")
            report = validate_protocol_schema(json.loads(source.read_bytes()))
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            raise AgentRuntimeError("Cannot inspect the selected Codex App Server protocol capabilities.") from error
    _SCHEMA_CACHE[key] = report
    return dict(report)


def check_installation(binary, *, environment=None):
    """Check the CLI and its required companion without authentication or inference.

    Use the selected binary's features and generated schema. Its version must lie in
    the range configs/agent-clients.json pins; check_distribution and every launch
    check it. Enabled external Code Mode requires its matching executable.
    """
    binary = Path(binary).resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise AgentRuntimeError("The configured Codex executable is missing or cannot run.")

    def invoke(path, *options):
        try:
            result = subprocess.run(
                [str(path), *options],
                env=environment,
                capture_output=True,
                text=True,
                timeout=8,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise AgentRuntimeError("The Codex execution runtime could not start.") from error
        if result.returncode:
            raise AgentRuntimeError("The Codex execution runtime could not start.")
        return result.stdout.strip()

    version = invoke(binary, "--version")
    match = re.fullmatch(r"codex-cli\s+(\d+)\.(\d+)\.(\d+)(?:[^\s]*)", version)
    if not match:
        raise AgentRuntimeError("The configured program did not identify itself as Codex CLI.")
    features = {}
    for line in invoke(binary, "features", "list").splitlines():
        feature = re.fullmatch(r"(\S+)\s+.+?\s+(true|false)", line.strip())
        if feature:
            features[feature[1]] = feature[2] == "true"
    if features.get("code_mode_host"):
        helper = binary.with_name("codex-code-mode-host")
        if not helper.is_file() or not os.access(helper, os.X_OK):
            raise AgentRuntimeError(
                "Codex is missing its executable codex-code-mode-host companion. "
                "Extract the complete matching package beside the Codex executable."
            )
        invoke(helper, "--help")
        execution = "Code Mode host available"
    elif features.get("shell_tool") or features.get("unified_exec"):
        execution = "integrated shell execution runtime"
    else:
        raise AgentRuntimeError("Codex did not expose a recognized enabled build execution capability.")
    capabilities = protocol_capabilities(binary, environment=environment)
    return version + " · " + execution + " · " + capabilities["profile"]


def execution_warning(event):
    """Recognize a runtime notification, never a model's prose or task rule."""
    if event.get("method") != "warning":
        return None
    text = event.get("params", {}).get("message", "")
    if not isinstance(text, str):
        return None
    text = text.lower()
    if (
        "code mode is unavailable" in text
        or "failed to spawn code-mode host" in text
        or ("codex-code-mode-host" in text and "not found" in text)
    ):
        return AgentRuntimeError(
            "Codex reported that its Code Mode execution host is unavailable. "
            "The build has stopped; repair the runtime before continuing."
        )
    return None


def bundled_sandbox(binary: Path) -> Path:
    """Recognize both native distribution and flattened complete-tool layouts."""
    for root in (binary.parent, binary.parent.parent):
        path = root / "codex-resources" / "bwrap"
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise ValueError(
        "The Linux distribution is missing executable codex-resources/bwrap. "
        "Restore the complete matching native package; do not copy only codex."
    )


def check_distribution(binary: Path) -> dict:
    """Check the complete native distribution and its Linux sandbox without a model request."""
    binary = binary.expanduser().resolve(strict=True)
    if not os.access(binary, os.X_OK):
        raise ValueError("The native Codex executable is not executable.")
    from embodied_studio.models.client_versions import require_command_version

    require_command_version("gpt", str(binary))
    with tempfile.TemporaryDirectory(prefix="codex-installation-check-") as directory:
        scratch = Path(directory)
        home = scratch / "home"
        home.mkdir()
        codex_home = home / ".codex"
        codex_home.mkdir(mode=0o700)
        temporary = scratch / "tmp"
        temporary.mkdir(mode=0o700)
        environment = {
            "PATH": os.defpath,
            "HOME": str(home),
            "CODEX_HOME": str(codex_home),
            "TMPDIR": str(temporary),
            "LANG": "C.UTF-8",
        }
        protocol = check_installation(binary, environment=environment)
        report = {
            "binary": str(binary),
            "protocol": protocol,
            "model_requests": 0,
            "authentication_used": False,
            "sandbox_permissions_changed": False,
        }
        if sys.platform == "linux":
            sandbox = bundled_sandbox(binary)
            result = subprocess.run(
                [str(binary), "sandbox", "--", "/usr/bin/true"],
                cwd=scratch,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode:
                raise ValueError(
                    "The native Linux sandbox could not execute /usr/bin/true. "
                    "Check the complete distribution and host sandbox prerequisites. "
                    "Do not disable sandboxing to pass this check."
                )
            report["linux_sandbox"] = {
                "status": "passed",
                "resource": str(sandbox),
                "returncode": result.returncode,
                "scope": "Model-free default read-only command; not a task build acceptance.",
            }
        else:
            report["linux_sandbox"] = {"status": "not_applicable_on_this_host"}
    return report
