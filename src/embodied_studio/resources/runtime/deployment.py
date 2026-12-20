"""Create deployment profiles for authoring and the selected evaluation routes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shlex
import sys

from embodied_studio.json_files import write_json
from embodied_studio.policies.selection import DESKTOP_ROUTE, STRATEGIES

# The default local addresses of the model service and the Studio server.
HOST = "127.0.0.1"
MODEL_SERVICE_PORT = 19001
STUDIO_PORT = 8080
# Defaults of the deployment settings, shared by configure() and its command line.
DEFAULT_POLICIES = ("vlm",)
DEFAULT_GPU = "0"
DEFAULT_TIMEOUT = 600
DEFAULT_BUILD_TIMEOUT = 180
DEFAULT_NATIVE_TIMEOUT = 1800
POLICIES = tuple(strategy.id for strategy in STRATEGIES)


def configure(
    output,
    *,
    agent_executable=None,
    agent_backend=None,
    blender=None,
    sim_python=None,
    policy_python=None,
    assets_root=None,
    policies=DEFAULT_POLICIES,
    authoring=True,
    remote_model_service=False,
    write_root=None,
    sim_gpu=DEFAULT_GPU,
    policy_port=MODEL_SERVICE_PORT,
    policy_host=HOST,
    author_model=None,
    author_effort=None,
    policy_model=None,
    policy_effort=None,
    author_connection=None,
    author_provider=None,
    policy_connection=None,
    policy_provider=None,
    timeout=DEFAULT_TIMEOUT,
    build_timeout=DEFAULT_BUILD_TIMEOUT,
    native_timeout=DEFAULT_NATIVE_TIMEOUT,
    results_root=None,
):
    """Write configuration without starting services or changing any task rules.

    Empty policies select authoring only. External model services need no local
    model-service interpreter. Unset models come from ``configs/agent.json`` and
    ``configs/policies/gpt.json``; the model host binds them to its connection.
    """
    from embodied_studio.authoring.config import AuthoringConfig
    from embodied_studio.evaluation.evaluation import ROOT, EvaluationConfig
    from embodied_studio.resources.runtime.isolation import isolation_plan

    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new deployment directory; existing configuration is preserved")
    if not isinstance(policies, (list, tuple)) or set(policies) - set(POLICIES):
        raise ValueError("Select supported desktop, mobile or cooperation policy profiles")
    if len(set(policies)) != len(policies):
        raise ValueError("Select each policy only once")
    if not policies and not authoring:
        raise ValueError("Select authoring or at least one policy")
    for name, value in (("authoring", authoring), ("remote_model_service", remote_model_service)):
        if type(value) is not bool:
            raise ValueError(f"{name} must be boolean")
    packaged = not (ROOT / "pyproject.toml").is_file()
    write_root = Path(write_root).absolute() if write_root is not None else (Path.cwd() if packaged else ROOT)
    isolation_plan(write_root, [sys.executable], **({"resources": ROOT} if packaged else {"checkout": ROOT}))
    if packaged and output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Deployment output must be outside the installed resources")

    def executable(name, value):
        if value is None:
            raise ValueError(f"{name} is required for the selected deployment roles")
        path = Path(value).absolute()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"{name} must name an existing executable")
        # Preserve venv entry paths: resolving their symlinks changes the environment.
        return str(path)

    def directory(name, value):
        if value is None or not Path(value).is_dir():
            raise ValueError(f"{name} must name an existing directory")
        return str(Path(value).absolute())

    from embodied_studio.models.agents.registry import (
        ACCOUNT_BACKEND,
        agent_backend as registered_backend,
        agent_defaults,
    )
    from embodied_studio.models.providers.selection import needs_client_executable
    from embodied_studio.models.service.settings import policy_template

    simulator = executable("sim_python", sim_python)
    assets = directory("assets_root", assets_root)
    local_vlm = bool(policies) and not remote_model_service
    defaults = agent_defaults()
    backend = agent_backend or defaults["backend"]
    template = policy_template("gpt")
    from embodied_studio.models.connections import validate_identity

    validate_identity(policy_connection, policy_provider)
    # The model host binds the selector to its connection when it loads this file.
    from embodied_studio.models.providers.selection import selection
    from embodied_studio.models.service.settings import bind_model_route

    policy_model = policy_model or template["model"]
    # Unregistered native catalog IDs are kept verbatim; the model host validates them.
    family_template = policy_template(selection({"model": policy_model})["model_family"])
    model = {**family_template, "model": policy_model, "effort": policy_effort or family_template["effort"]}
    model.update(
        {
            key: value
            for key, value in (("connection", policy_connection), ("provider", policy_provider))
            if value is not None
        }
    )
    if policy_provider is not None:
        model = bind_model_route(model)
    # The GPT policy client is Codex: the agent executable when the agent runs on Codex, else codex on PATH.
    gpt_client = local_vlm and needs_client_executable(model)
    needs_agent = authoring or (gpt_client and backend == ACCOUNT_BACKEND)
    if needs_agent and agent_executable is None:
        agent_executable = registered_backend(backend).default_executable()
    agent_path = executable("agent_executable", agent_executable) if needs_agent else None
    if gpt_client and backend != ACCOUNT_BACKEND:
        client_path = executable("codex on PATH", registered_backend(ACCOUNT_BACKEND).default_executable())
    else:
        client_path = agent_path
    author = (
        AuthoringConfig(
            agent={
                "backend": backend,
                "executable": agent_path,
                "model": author_model or defaults["model"],
                "effort": author_effort or defaults["effort"],
                "connection": author_connection,
                "provider": author_provider,
            },
            blender_binary=executable("blender", blender),
            sim_python=simulator,
            timeout=timeout,
            build_timeout=build_timeout,
            native_timeout=native_timeout,
            gpu=sim_gpu,
        )
        if authoring
        else None
    )
    policy_runtime = executable("policy_python", policy_python) if local_vlm else sys.executable
    common = dict(
        tasks=(),
        sim_python=simulator,
        sim_gpu=sim_gpu,
        assets_root=assets,
        results_root=str(Path(results_root).absolute()) if results_root else None,
    )
    files, profiles = {}, []
    if policies:
        remote = {**model, "endpoint": f"ws://{policy_host}:{policy_port}"}
        if gpt_client:
            model = {**model, "client": {"executable": client_path}}
        # Session limits come from the selected task, including unlimited/null.
        files["vlm-client.json"] = {**remote, "max_calls": template["max_calls"]}
        vlm = EvaluationConfig(
            **common,
            policy_host=policy_host,
            policy_port=policy_port,
            policy_python=policy_runtime,
            policy_config=str(output / "vlm-client.json"),
        )
        for strategy in STRATEGIES:
            if strategy.id not in policies:
                continue
            config = replace(vlm, vlm_route=strategy.route, env_config=strategy.environment)
            files[strategy.id + ".json"] = asdict(config)
            # Studio shows the strategy's display title; the id stays the profile's key.
            profiles.append(
                {"id": strategy.id, "title": strategy.title, "config": str(output / (strategy.id + ".json"))}
            )
        if local_vlm:
            files["vlm-server.json"] = asdict(
                replace(
                    vlm,
                    policy_config=str(output / "vlm-model.json"),
                    vlm_route=DESKTOP_ROUTE,
                )
            )
            files["vlm-model.json"] = model
    files["profiles.json"] = {"authoring": asdict(author) if author else None, "profiles": profiles}
    from embodied_studio.resources.paths import source_root

    environment = {
        "STUDIO_ROOT": str(write_root),
        "STUDIO_CODE": str(source_root(ROOT)),
        "STUDIO_RELEASE": str(ROOT),
        "STUDIO_PY": sys.executable,
        "STUDIO_DEPLOY": str(output),
        "EMBODIED_STUDIO_ASSETS_ROOT": assets,
        "EMBODIED_STUDIO_CONNECTIONS": str(write_root / "runtime/connections"),
    }
    if agent_path:
        environment["EMBODIED_STUDIO_AGENT_EXECUTABLE"] = agent_path
    shell = "# Deployment paths only. Credentials and EULA acceptance stay with the operator.\n"
    shell += "".join(f"export {key}={shlex.quote(value)}\n" for key, value in environment.items())
    application_option = "--resources" if packaged else "--checkout"
    shell += (
        """studio_run() {
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$STUDIO_CODE" "$STUDIO_PY" \\
    -m embodied_studio.resources.runtime.isolation --root "$STUDIO_ROOT" """
        + application_option
        + """ "$STUDIO_RELEASE" -- "$@"
}
"""
    )
    # Validate every selected role before creating output files.
    output.mkdir(parents=True)
    for name, data in files.items():
        write_json(output / name, data, ensure_ascii=False)
    (output / "environment.sh").write_text(shell)
    return {
        "status": "configured_not_started",
        "directory": str(output),
        "profiles": str(output / "profiles.json"),
        "files": [*files, "environment.sh"],
        "assets_root": assets,
        "credentials_stored": False,
        "authoring": authoring,
        "policies": list(policies),
        "remote_model_service": remote_model_service,
        "note": "Configuration only; model connectivity and native execution require separate checks.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="embodied-studio environment configure",
        description="Write a deployment profile for authoring and the selected policies",
    )
    parser.add_argument("--output", required=True, type=Path, help="New directory for the deployment profile")
    parser.add_argument(
        "--results-root",
        type=Path,
        help="Evaluation results directory (default: results in Studio's working directory)",
    )
    parser.add_argument(
        "--write-root", type=Path, help="Writable deployment workspace; source installations must contain the checkout"
    )
    for name, text in (
        ("agent-executable", "Agent runtime executable (default: the backend's executable on PATH)"),
        ("blender", "Blender executable for scene builds"),
        ("sim-python", "Python of the simulator environment"),
        ("policy-python", "Python that runs the local model service"),
        ("assets-root", "Shared robot assets, e.g. datasets/robocha-40/assets"),
    ):
        parser.add_argument("--" + name, type=Path, help=text)
    parser.add_argument(
        "--agent-backend",
        help="Runtime of --agent-executable for the default authoring model (default: configs/agent.json)",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=POLICIES,
        default=list(DEFAULT_POLICIES),
        help=f"Policy profiles to create for evaluation (default: {' '.join(DEFAULT_POLICIES)})",
    )
    parser.add_argument("--author-only", action="store_true", help="Generate authoring with no evaluation profiles")
    parser.add_argument("--no-authoring", action="store_true", help="Generate evaluation profiles only")
    parser.add_argument(
        "--remote-model-service",
        action="store_true",
        help="The model service runs on another host; no local model-service interpreter is needed",
    )
    for key, text in (
        ("author-connection", "Default connection for the authoring agent and critics"),
        ("policy-connection", "Default connection for the evaluated model"),
    ):
        parser.add_argument("--" + key, help=text)
    from embodied_studio.models.connections import PROVIDERS

    for key, text in (
        ("author-provider", "Provider route of the author connection"),
        ("policy-provider", "Provider route of the policy connection"),
    ):
        parser.add_argument("--" + key, choices=PROVIDERS, help=text)
    for name, default, text in (
        ("sim-gpu", DEFAULT_GPU, f"GPU index for simulations (default: {DEFAULT_GPU})"),
        ("policy-host", HOST, f"Model service host (default: {HOST})"),
    ):
        parser.add_argument("--" + name, default=default, help=text)
    for name, text in (
        ("author-model", "Authoring agent model (default: configs/agent.json)"),
        ("author-effort", "Authoring agent thinking effort (default: configs/agent.json)"),
        ("policy-model", "Evaluated model (default: configs/policies/gpt.json)"),
        ("policy-effort", "Evaluated model thinking effort (default: configs/policies/<family>.json)"),
    ):
        parser.add_argument("--" + name, help=text)
    parser.add_argument(
        "--policy-port",
        type=int,
        default=MODEL_SERVICE_PORT,
        help=f"Model service port (default: {MODEL_SERVICE_PORT})",
    )
    for name, default, text in (
        ("timeout", DEFAULT_TIMEOUT, f"Seconds per authoring agent or critic turn (default: {DEFAULT_TIMEOUT})"),
        ("build-timeout", DEFAULT_BUILD_TIMEOUT, f"Seconds per Blender scene build (default: {DEFAULT_BUILD_TIMEOUT})"),
        (
            "native-timeout",
            DEFAULT_NATIVE_TIMEOUT,
            f"Seconds per native simulator operation (default: {DEFAULT_NATIVE_TIMEOUT})",
        ),
    ):
        parser.add_argument("--" + name, type=float, default=default, help=text)
    args = vars(parser.parse_args(argv))
    author_only, no_authoring = args.pop("author_only"), args.pop("no_authoring")
    if author_only and no_authoring:
        parser.error("--author-only and --no-authoring cannot be combined")
    args["authoring"] = not no_authoring
    if author_only:
        args["policies"] = []
    print(json.dumps(configure(**args), indent=2))
    return 0
